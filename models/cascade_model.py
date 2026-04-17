import math
from collections import Counter
from typing import Dict, List

import torch
import torch.nn as nn
from torch.utils.data import Dataset

from utils import load_json


PAD_ID = 0
UNK_ID = 1


def load_samples(path: str) -> List[Dict]:
    """
    读取样本 JSON
    """
    return load_json(path)


def build_user_mapping(samples: List[Dict], min_freq: int = 1) -> Dict:
    """
    只使用训练集构建 user2id，避免数据泄漏
    """
    counter = Counter()

    for sample in samples:
        for user in sample["observed_users"]:
            counter[user] += 1

    user2id = {
        "<PAD>": PAD_ID,
        "<UNK>": UNK_ID,
    }

    next_id = 2
    for user, freq in counter.items():
        if freq >= min_freq:
            user2id[user] = next_id
            next_id += 1

    return user2id


class CascadeDataset(Dataset):
    def __init__(self, samples: List[Dict], user2id: Dict, log_label: bool = True):
        self.samples = samples
        self.user2id = user2id
        self.log_label = log_label

    def __len__(self) -> int:
        return len(self.samples)

    def encode_users(self, users: List[int]) -> List[int]:
        """
        原始用户 ID -> embedding 下标
        """
        return [self.user2id.get(user, UNK_ID) for user in users]

    def transform_times(self, deltas: List[float]) -> List[float]:
        """
        时间间隔做 log(1+x) 变换，缓解长尾
        """
        return [math.log1p(float(x)) for x in deltas]

    def build_graph_features(self, sample: Dict) -> List[float]:
        """
        构造固定维度图统计特征
        """
        return [
            float(sample["observed_size"]),
            float(sample["depth"]),
            float(sample["leaf_count"]),
            float(sample["max_width"]),
            float(sample["avg_out_degree"]),
        ]

    def transform_label(self, label: float) -> float:
        """
        标签做 log(1+x) 变换，训练更稳定
        """
        if self.log_label:
            return math.log1p(float(label))
        return float(label)

    def __getitem__(self, idx: int) -> Dict:
        sample = self.samples[idx]

        user_seq = self.encode_users(sample["observed_users"])
        time_seq = self.transform_times(sample["observed_deltas"])
        graph_feat = self.build_graph_features(sample)
        label = self.transform_label(sample["label_increment"])

        return {
            "cascade_id": sample["cascade_id"],
            "user_seq": user_seq,
            "time_seq": time_seq,
            "graph_feat": graph_feat,
            "label": label,
            "seq_len": len(user_seq),
        }


def cascade_collate_fn(batch: List[Dict]) -> Dict[str, torch.Tensor]:
    """
    将变长序列 padding 成 batch
    """
    batch_size = len(batch)
    seq_lens = [item["seq_len"] for item in batch]
    max_len = max(seq_lens)

    user_tensor = torch.full((batch_size, max_len), PAD_ID, dtype=torch.long)
    time_tensor = torch.zeros((batch_size, max_len), dtype=torch.float)
    graph_tensor = torch.zeros((batch_size, 5), dtype=torch.float)
    label_tensor = torch.zeros((batch_size,), dtype=torch.float)

    cascade_ids = []

    for i, item in enumerate(batch):
        length = item["seq_len"]

        user_tensor[i, :length] = torch.tensor(item["user_seq"], dtype=torch.long)
        time_tensor[i, :length] = torch.tensor(item["time_seq"], dtype=torch.float)
        graph_tensor[i] = torch.tensor(item["graph_feat"], dtype=torch.float)
        label_tensor[i] = torch.tensor(item["label"], dtype=torch.float)
        cascade_ids.append(item["cascade_id"])

    seq_len_tensor = torch.tensor(seq_lens, dtype=torch.long)

    return {
        "cascade_id": cascade_ids,
        "user_seq": user_tensor,
        "time_seq": time_tensor,
        "graph_feat": graph_tensor,
        "label": label_tensor,
        "seq_len": seq_len_tensor,
    }


class CascadePredictor(nn.Module):
    def __init__(
        self,
        num_users: int,
        user_embed_dim: int = 32,
        time_embed_dim: int = 32,
        user_hidden_dim: int = 64,
        time_hidden_dim: int = 64,
        graph_hidden_dim: int = 32,
        fusion_hidden_dim: int = 64,
        dropout: float = 0.2,
    ):
        super().__init__()

        # 用户序列分支
        self.user_embedding = nn.Embedding(
            num_embeddings=num_users,
            embedding_dim=user_embed_dim,
            padding_idx=PAD_ID,
        )
        self.user_gru = nn.GRU(
            input_size=user_embed_dim,
            hidden_size=user_hidden_dim,
            batch_first=True,
        )

        # 时间序列分支
        self.time_proj = nn.Linear(1, time_embed_dim)
        self.time_gru = nn.GRU(
            input_size=time_embed_dim,
            hidden_size=time_hidden_dim,
            batch_first=True,
        )

        # 图统计特征分支
        self.graph_mlp = nn.Sequential(
            nn.Linear(5, graph_hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(graph_hidden_dim, graph_hidden_dim),
            nn.ReLU(),
        )

        # 融合预测层
        fusion_input_dim = user_hidden_dim + time_hidden_dim + graph_hidden_dim
        self.fusion_mlp = nn.Sequential(
            nn.Linear(fusion_input_dim, fusion_hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_hidden_dim, 1),
        )

    def encode_user_branch(self, user_seq: torch.Tensor, seq_len: torch.Tensor) -> torch.Tensor:
        """
        用户序列 -> Embedding -> GRU -> 最终隐藏状态
        """
        user_emb = self.user_embedding(user_seq)

        packed = nn.utils.rnn.pack_padded_sequence(
            user_emb,
            lengths=seq_len.cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        _, hidden = self.user_gru(packed)
        return hidden[-1]

    def encode_time_branch(self, time_seq: torch.Tensor, seq_len: torch.Tensor) -> torch.Tensor:
        """
        时间序列 -> 线性投影 -> GRU -> 最终隐藏状态
        """
        time_seq = time_seq.unsqueeze(-1)          # [B, L] -> [B, L, 1]
        time_emb = self.time_proj(time_seq)        # [B, L, 1] -> [B, L, D]

        packed = nn.utils.rnn.pack_padded_sequence(
            time_emb,
            lengths=seq_len.cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        _, hidden = self.time_gru(packed)
        return hidden[-1]

    def encode_graph_branch(self, graph_feat: torch.Tensor) -> torch.Tensor:
        """
        图统计特征 -> MLP
        """
        return self.graph_mlp(graph_feat)

    def forward(
        self,
        user_seq: torch.Tensor,
        time_seq: torch.Tensor,
        graph_feat: torch.Tensor,
        seq_len: torch.Tensor,
    ) -> torch.Tensor:
        h_user = self.encode_user_branch(user_seq, seq_len)
        h_time = self.encode_time_branch(time_seq, seq_len)
        h_graph = self.encode_graph_branch(graph_feat)

        fusion = torch.cat([h_user, h_time, h_graph], dim=-1)
        out = self.fusion_mlp(fusion).squeeze(-1)
        return out