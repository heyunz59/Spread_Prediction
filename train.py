import os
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
    set_seed,
    get_device,
    ensure_dir,
    save_checkpoint,
    compute_regression_metrics,
    format_metrics,
    inverse_log1p,
)

TRAIN_JSON_PATH = "data/processed/train_samples.json"
VAL_JSON_PATH = "data/processed/val_samples.json"
TEST_JSON_PATH = "data/processed/test_samples.json"

CHECKPOINT_DIR = "checkpoints"
BEST_MODEL_PATH = os.path.join(CHECKPOINT_DIR, "best_cascade_model.pt")

SEED = 42
BATCH_SIZE = 32
EPOCHS = 20
LEARNING_RATE = 1e-3
MIN_USER_FREQ = 5


def build_dataloaders():
    train_samples = load_samples(TRAIN_JSON_PATH)
    val_samples = load_samples(VAL_JSON_PATH)
    test_samples = load_samples(TEST_JSON_PATH)

    user2id = build_user_mapping(train_samples, min_freq=MIN_USER_FREQ)

    train_dataset = CascadeDataset(train_samples, user2id, log_label=True)
    val_dataset = CascadeDataset(val_samples, user2id, log_label=True)
    test_dataset = CascadeDataset(test_samples, user2id, log_label=True)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=cascade_collate_fn,
        num_workers=2,
        pin_memory=True,   
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=cascade_collate_fn,
        num_workers=2,
        pin_memory=True,   
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=cascade_collate_fn,
        num_workers=2,
        pin_memory=True,   
    )

    return train_loader, val_loader, test_loader, user2id


def move_batch_to_device(batch, device):
    return {
        "cascade_id": batch["cascade_id"],
        "user_seq": batch["user_seq"].to(device),
        "time_seq": batch["time_seq"].to(device),
        "graph_feat": batch["graph_feat"].to(device),
        "label": batch["label"].to(device),
        "seq_len": batch["seq_len"].to(device),
    }


def train_one_epoch(model, dataloader, optimizer, criterion, device):
    model.train()

    total_loss = 0.0
    total_count = 0

    for batch in dataloader:
        batch = move_batch_to_device(batch, device)

        optimizer.zero_grad()

        preds = model(
            user_seq=batch["user_seq"],
            time_seq=batch["time_seq"],
            graph_feat=batch["graph_feat"],
            seq_len=batch["seq_len"],
        )

        loss = criterion(preds, batch["label"])
        loss.backward()
        optimizer.step()

        batch_size = batch["label"].size(0)
        total_loss += loss.item() * batch_size
        total_count += batch_size

    avg_loss = total_loss / total_count
    return avg_loss


@torch.no_grad()
def evaluate(model, dataloader, criterion, device):
    model.eval()

    total_loss = 0.0
    total_count = 0

    all_preds = []
    all_labels = []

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

        # 这里先存 log 空间下的预测值和标签
        all_preds.append(preds.cpu().numpy())
        all_labels.append(batch["label"].cpu().numpy())

    avg_loss = total_loss / total_count

    all_preds = np.concatenate(all_preds, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)

    # 反变换回原始传播增量空间
    raw_preds = inverse_log1p(all_preds)
    raw_labels = inverse_log1p(all_labels)

    metrics = compute_regression_metrics(raw_labels, raw_preds)
    return avg_loss, metrics


def main():
    set_seed(SEED)
    ensure_dir(CHECKPOINT_DIR)

    device = get_device()
    print(f"Using device: {device}")

    print("Building dataloaders...")
    train_loader, val_loader, test_loader, user2id = build_dataloaders()

    print(f"Number of users in mapping: {len(user2id)}")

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

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    best_val_mse = float("inf")

    print("Start training...")
    for epoch in range(1, EPOCHS + 1):
        train_loss = train_one_epoch(
            model=model,
            dataloader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
        )

        val_loss, val_metrics = evaluate(
            model=model,
            dataloader=val_loader,
            criterion=criterion,
            device=device,
        )

        print(
            f"Epoch [{epoch}/{EPOCHS}] "
            f"TrainLoss={train_loss:.4f} "
            f"ValLoss={val_loss:.4f} "
            f"{format_metrics(val_metrics, prefix='Val')}"
        )

        if val_metrics["mse"] < best_val_mse:
            best_val_mse = val_metrics["mse"]
            save_checkpoint(model, BEST_MODEL_PATH)
            print(f"Saved best model to: {BEST_MODEL_PATH}")

    print("\nTraining finished.")
    print("Loading best model for final test...")

    model.load_state_dict(torch.load(BEST_MODEL_PATH, map_location=device))

    test_loss, test_metrics = evaluate(
        model=model,
        dataloader=test_loader,
        criterion=criterion,
        device=device,
    )

    print(f"TestLoss={test_loss:.4f} {format_metrics(test_metrics, prefix='Test')}")


if __name__ == "__main__":
    main()