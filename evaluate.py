import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from models.cascade_model import (
    load_samples,
    build_user_mapping,
    CascadeDataset,
    cascade_collate_fn,
    CascadePredictor,
)
from utils import (
    get_device,
    load_checkpoint,
    compute_regression_metrics,
    format_metrics,
    inverse_log1p,
)

TRAIN_JSON_PATH = "data/processed/train_samples.json"
TEST_JSON_PATH = "data/processed/test_samples.json"
BEST_MODEL_PATH = "checkpoints/best_cascade_model.pt"

BATCH_SIZE = 32
MIN_USER_FREQ = 5


def move_batch_to_device(batch, device):
    return {
        "cascade_id": batch["cascade_id"],
        "user_seq": batch["user_seq"].to(device),
        "time_seq": batch["time_seq"].to(device),
        "graph_feat": batch["graph_feat"].to(device),
        "label": batch["label"].to(device),
        "seq_len": batch["seq_len"].to(device),
    }


@torch.no_grad()
def evaluate(model, dataloader, criterion, device):
    model.eval()

    total_loss = 0.0
    total_count = 0

    all_preds = []
    all_labels = []
    all_cascade_ids = []

    for batch in dataloader:
        batch = move_batch_to_device(batch, device)

        preds = model(
            user_seq=batch["user_seq"],
            time_seq=batch["time_seq"],
            graph_feat=batch["graph_feat"],
            seq_len=batch["seq_len"],
        )

        loss = criterion(preds, batch["label"])

        batch_size = batch["label"].size(0)
        total_loss += loss.item() * batch_size
        total_count += batch_size

        all_preds.append(preds.cpu().numpy())
        all_labels.append(batch["label"].cpu().numpy())
        all_cascade_ids.extend(batch["cascade_id"])

    avg_loss = total_loss / total_count

    all_preds = np.concatenate(all_preds, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)

    raw_preds = inverse_log1p(all_preds)
    raw_labels = inverse_log1p(all_labels)

    metrics = compute_regression_metrics(raw_labels, raw_preds)

    return avg_loss, metrics, all_cascade_ids, raw_preds, raw_labels


def main():
    device = get_device()
    print(f"Using device: {device}")

    print("Loading train/test samples...")
    train_samples = load_samples(TRAIN_JSON_PATH)
    test_samples = load_samples(TEST_JSON_PATH)

    print("Building user mapping from train set...")
    user2id = build_user_mapping(train_samples, min_freq=MIN_USER_FREQ)
    print(f"Number of users in mapping: {len(user2id)}")

    test_dataset = CascadeDataset(test_samples, user2id, log_label=True)

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=cascade_collate_fn,
        num_workers=2,
        pin_memory=True,
    )

    print("Building model...")
    model = CascadePredictor(
        num_users=len(user2id),
        user_embed_dim=64,
        time_embed_dim=32,
        user_hidden_dim=64,
        time_hidden_dim=64,
        graph_hidden_dim=32,
        fusion_hidden_dim=64,
        dropout=0.2,
    ).to(device)
    
    print(f"Loading checkpoint from: {BEST_MODEL_PATH}")
    model = load_checkpoint(model, BEST_MODEL_PATH, device)

    criterion = nn.MSELoss()

    print("Evaluating on test set...")
    test_loss, test_metrics, _, _, _ = evaluate(
        model=model,
        dataloader=test_loader,
        criterion=criterion,
        device=device,
    )

    print(f"TestLoss={test_loss:.4f} {format_metrics(test_metrics, prefix='Test')}")


if __name__ == "__main__":
    main()