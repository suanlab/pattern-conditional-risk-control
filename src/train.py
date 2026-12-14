"""NAM training pipeline matching paper hyperparameters."""

from __future__ import annotations

import os
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import Adam
from tqdm import tqdm

from src.data import DatasetInfo, get_dataloader
from src.nam import NAM


def train_nam(
    dataset: DatasetInfo,
    hidden_sizes: tuple[int, ...] = (64, 64, 32),
    lr: float = 1e-3,
    epochs: int = 200,
    batch_size: int = 256,
    device: str = "cpu",
    save_dir: str = "models",
) -> tuple[NAM, float]:
    """Train a NAM on the given dataset.

    Returns:
        (model, test_accuracy)
    """
    dev = torch.device(device)
    model = NAM(dataset.num_features, hidden_sizes).to(dev)
    optimizer = Adam(model.parameters(), lr=lr)
    criterion = nn.BCEWithLogitsLoss()

    train_loader = get_dataloader(dataset.X_train, dataset.y_train, batch_size)

    model.train()
    for epoch in tqdm(range(epochs), desc=f"Training NAM ({dataset.name})"):
        epoch_loss = 0.0
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(dev), y_batch.to(dev).float()
            optimizer.zero_grad()
            logits = model(X_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

    model.eval()
    with torch.no_grad():
        X_test = dataset.X_test.to(dev)
        preds = model.predict(X_test)
        accuracy = (preds == dataset.y_test.to(dev)).float().mean().item()

    os.makedirs(save_dir, exist_ok=True)
    model_path = Path(save_dir) / f"nam_{dataset.name}.pt"
    torch.save(model.state_dict(), model_path)
    print(f"  {dataset.name}: accuracy={accuracy:.4f}, saved to {model_path}")

    return model, accuracy


def load_nam(
    dataset: DatasetInfo,
    hidden_sizes: tuple[int, ...] = (64, 64, 32),
    save_dir: str = "models",
    device: str = "cpu",
) -> NAM:
    dev = torch.device(device)
    model = NAM(dataset.num_features, hidden_sizes).to(dev)
    model_path = Path(save_dir) / f"nam_{dataset.name}.pt"
    model.load_state_dict(torch.load(model_path, map_location=dev, weights_only=True))
    model.eval()
    return model
