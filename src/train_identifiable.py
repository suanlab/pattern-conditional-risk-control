"""Identifiable NAM training pipeline with centering and TV regularization.

Extends the base NAM training (src/train.py) with:
  - Centering loss: penalizes E[f_i(X_i)] != 0
  - Total variation regularizer: promotes unique shape functions
  - Certification-aware training: minimizes bound width over uncertainty sets
  - Adaptive TV: per-feature TV coefficients from training-data quantile widths
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim.adam import Adam
from tqdm import tqdm

from src.data import DatasetInfo, get_dataloader
from src.identifiability import (
    compute_adaptive_tv_weights,
    compute_bound_width_loss,
    compute_centering_loss,
    compute_tv_regularizer,
)
from src.nam import FeatureNetwork
from src.nam_identifiable import IdentifiableNAM


def _compute_train_accuracy(
    model: IdentifiableNAM,
    train_loader: torch.utils.data.DataLoader,
    device: torch.device,
) -> float:
    """Compute train accuracy for epoch-level certification safety check."""
    model.eval()
    correct = 0.0
    total = 0
    with torch.no_grad():
        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)
            preds = model.predict(X_batch)
            correct += float((preds == y_batch).float().sum().item())
            total += int(y_batch.numel())
    model.train()
    if total == 0:
        return 0.0
    return correct / total


def train_identifiable_nam(
    dataset: DatasetInfo,
    hidden_sizes: tuple[int, ...] = (64, 64, 32),
    lr: float = 1e-3,
    epochs: int = 100,
    batch_size: int = 256,
    centering_weight: float = 1.0,
    tv_weight: float = 0.001,
    cert_weight: float = 0.0,
    adaptive_tv: bool = False,
    cert_warmup_fraction: float = 0.2,
    centering_mode: str = "batch",
    device: str = "cpu",
    save_dir: str = "models",
) -> tuple[IdentifiableNAM, float]:
    """Train an IdentifiableNAM on the given dataset.

    Args:
        dataset: Dataset container with train/test tensors and metadata.
        hidden_sizes: Hidden layer sizes for each feature sub-network.
        lr: Adam learning rate.
        epochs: Number of training epochs.
        batch_size: Batch size for training DataLoader.
        centering_weight: Weight for the centering loss term.
        tv_weight: Weight for the total variation regularization term.
        cert_weight: Weight for certification-aware bound width loss.
            When 0.0 (default), bound width loss is disabled for backward compat.
        adaptive_tv: If True, use per-feature TV coefficients from training-data
            quantile widths (Q10-Q90). If False, use uniform scalar tv_weight.
        cert_warmup_fraction: Fraction of epochs for cert loss warmup ramp.
            During warmup, cert_weight scales with a cosine ramp from 0 to cert_weight.
        centering_mode: Centering mode for IdentifiableNAM ("batch" or "running").
        device: Device string for PyTorch execution.
        save_dir: Directory where model checkpoint is saved.

    Returns:
        Tuple of (trained model, test accuracy).
    """
    dev = torch.device(device)
    model = IdentifiableNAM(dataset.num_features, hidden_sizes, centering_mode).to(dev)
    optimizer = Adam(model.parameters(), lr=lr)
    criterion = nn.BCEWithLogitsLoss()

    train_loader = get_dataloader(dataset.X_train, dataset.y_train, batch_size)

    # Pre-compute uncertainty bounds from training data (quantile 0.1-0.9)
    use_cert = cert_weight > 0.0
    uncertainty_bounds: dict[int, tuple[float, float]] = {}
    if use_cert:
        X_train_dev = dataset.X_train.to(dev)
        for i in range(dataset.num_features):
            q_low = float(torch.quantile(X_train_dev[:, i], 0.1).item())
            q_high = float(torch.quantile(X_train_dev[:, i], 0.9).item())
            if q_low < q_high:
                uncertainty_bounds[i] = (q_low, q_high)

    # Per-feature TV coefficients (uniform unless adaptive_tv=True)
    tv_feature_weights: torch.Tensor | None = None
    if adaptive_tv:
        tv_feature_weights = compute_adaptive_tv_weights(
            dataset.X_train.to(dev),
            tv_weight=tv_weight,
            q_low=0.1,
            q_high=0.9,
            eps=1e-8,
        )

    warmup_epochs = int(cert_warmup_fraction * epochs)

    model.train()
    for epoch in tqdm(range(epochs), desc=f"Training IdentifiableNAM ({dataset.name})"):
        # Cert loss warmup schedule: cosine ramp from 0 to cert_weight.
        if cert_weight > 0.0 and warmup_epochs > 0 and epoch < warmup_epochs:
            if warmup_epochs == 1:
                warmup_scale = 1.0
            else:
                progress = float(epoch) / float(warmup_epochs - 1)
                warmup_scale = 0.5 * (1.0 - math.cos(math.pi * progress))
            effective_cert_weight = cert_weight * warmup_scale
        else:
            effective_cert_weight = cert_weight

        # Safety gate: disable cert term for this epoch when train accuracy collapses.
        if effective_cert_weight > 0.0:
            train_accuracy = _compute_train_accuracy(model, train_loader, dev)
            if train_accuracy < 0.5:
                effective_cert_weight = 0.0

        epoch_loss = 0.0
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(dev), y_batch.to(dev).float()
            optimizer.zero_grad()
            logits = model(X_batch)
            bce_loss = criterion(logits, y_batch)
            centering_loss = compute_centering_loss(model, X_batch)

            empirical_tv_terms: list[torch.Tensor] = []
            for i, net in enumerate(model.feature_networks):
                if not isinstance(net, FeatureNetwork):
                    raise TypeError(
                        "feature_networks must contain FeatureNetwork modules"
                    )
                empirical_tv_terms.append(
                    compute_tv_regularizer(net, X_batch[:, i], num_points=batch_size)
                )

            # TV loss: adaptive per-feature coefficients or uniform scalar weight.
            if tv_feature_weights is not None:
                tv_loss_val = sum(
                    float(tv_feature_weights[i]) * empirical_tv_terms[i]
                    for i in range(model.num_features)
                )
            else:
                tv_loss_val = tv_weight * sum(empirical_tv_terms)

            total_loss = bce_loss + centering_weight * centering_loss + tv_loss_val

            # Certification-aware bound width loss
            if effective_cert_weight > 0.0 and uncertainty_bounds:
                bound_loss = compute_bound_width_loss(
                    model, uncertainty_bounds, num_grid=50
                )
                total_loss = total_loss + effective_cert_weight * bound_loss

            total_loss.backward()
            if effective_cert_weight > 0.0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            epoch_loss += total_loss.item()

    model.finalize_centering(dataset.X_train, batch_size=batch_size)
    model.eval()
    with torch.no_grad():
        X_test = dataset.X_test.to(dev)
        preds = model.predict(X_test)
        accuracy = (preds == dataset.y_test.to(dev)).float().mean().item()

    os.makedirs(save_dir, exist_ok=True)
    model_path = Path(save_dir) / f"identifiable_nam_{dataset.name}.pt"
    torch.save(model.state_dict(), model_path)
    print(f"  {dataset.name}: accuracy={accuracy:.4f}, saved to {model_path}")

    return model, accuracy


def tune_and_train_identifiable_nam(
    dataset: DatasetInfo,
    centering_grid: list[float] | None = None,
    tv_grid: list[float] | None = None,
    val_fraction: float = 0.2,
    hidden_sizes: tuple[int, ...] = (64, 64, 32),
    lr: float = 1e-3,
    epochs: int = 100,
    batch_size: int = 256,
    adaptive_tv: bool = False,
    centering_mode: str = "batch",
    device: str = "cpu",
    save_dir: str = "models",
    random_state: int = 42,
) -> tuple[IdentifiableNAM, float, dict[str, float]]:
    """Train IdentifiableNAM with validation-based hyperparameter selection.

    Performs grid search over (centering_weight, tv_weight) using a held-out
    validation split, then retrains on the full training set with the best
    hyperparameters.

    Args:
        dataset: Dataset container with train/test tensors and metadata.
        centering_grid: Candidate centering_weight values.
        tv_grid: Candidate tv_weight values.
        val_fraction: Fraction of training data for validation.
        hidden_sizes: Hidden layer sizes for each feature sub-network.
        lr: Adam learning rate.
        epochs: Number of training epochs.
        batch_size: Batch size for training DataLoader.
        adaptive_tv: If True, use per-feature TV coefficients.
        centering_mode: Centering mode ("batch" or "running").
        device: Device string for PyTorch execution.
        save_dir: Directory where model checkpoint is saved.
        random_state: Random seed for the train/validation split.

    Returns:
        Tuple of (trained model, test accuracy, selected hyperparameters dict).
    """
    from sklearn.model_selection import train_test_split as _split

    if centering_grid is None:
        centering_grid = [0.01, 0.1, 0.5, 1.0, 5.0]
    if tv_grid is None:
        tv_grid = [0.0001, 0.001, 0.01]

    X_tr_np = dataset.X_train.numpy()
    y_tr_np = dataset.y_train.numpy()

    X_sub, X_val, y_sub, y_val = _split(
        X_tr_np, y_tr_np, test_size=val_fraction, stratify=y_tr_np,
        random_state=random_state,
    )

    # Build a temporary DatasetInfo for the train subset.
    sub_dataset = DatasetInfo(
        name=dataset.name + "_sub",
        X_train=torch.tensor(X_sub, dtype=torch.float32),
        X_test=torch.tensor(X_val, dtype=torch.float32),
        y_train=torch.tensor(y_sub, dtype=torch.float32),
        y_test=torch.tensor(y_val, dtype=torch.float32),
        feature_names=dataset.feature_names,
        num_features=dataset.num_features,
        scaler=dataset.scaler,
    )

    best_val_acc = -1.0
    best_cw, best_tw = centering_grid[0], tv_grid[0]

    for cw in centering_grid:
        for tw in tv_grid:
            _, val_acc = train_identifiable_nam(
                sub_dataset,
                hidden_sizes=hidden_sizes,
                lr=lr,
                epochs=epochs,
                batch_size=batch_size,
                centering_weight=cw,
                tv_weight=tw,
                adaptive_tv=adaptive_tv,
                centering_mode=centering_mode,
                device=device,
                save_dir=save_dir,
            )
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_cw, best_tw = cw, tw

    print(
        f"  Tuning result: centering_weight={best_cw}, tv_weight={best_tw}, "
        f"val_acc={best_val_acc:.4f}"
    )

    # Retrain on full training set with best hyperparameters.
    model, test_acc = train_identifiable_nam(
        dataset,
        hidden_sizes=hidden_sizes,
        lr=lr,
        epochs=epochs,
        batch_size=batch_size,
        centering_weight=best_cw,
        tv_weight=best_tw,
        adaptive_tv=adaptive_tv,
        centering_mode=centering_mode,
        device=device,
        save_dir=save_dir,
    )

    selected = {
        "centering_weight": best_cw,
        "tv_weight": best_tw,
        "val_accuracy": best_val_acc,
    }
    return model, test_acc, selected


def load_identifiable_nam(
    dataset: DatasetInfo,
    hidden_sizes: tuple[int, ...] = (64, 64, 32),
    centering_mode: str = "batch",
    save_dir: str = "models",
    device: str = "cpu",
) -> IdentifiableNAM:
    """Load a trained IdentifiableNAM checkpoint for a dataset.

    Args:
        dataset: Dataset container used to determine feature count and name.
        hidden_sizes: Hidden layer sizes for each feature sub-network.
        centering_mode: Centering mode for IdentifiableNAM ("batch" or "running").
        save_dir: Directory containing saved model checkpoint.
        device: Device string for PyTorch execution.

    Returns:
        Loaded IdentifiableNAM in eval mode.
    """
    dev = torch.device(device)
    model = IdentifiableNAM(dataset.num_features, hidden_sizes, centering_mode).to(dev)
    model_path = Path(save_dir) / f"identifiable_nam_{dataset.name}.pt"
    model.load_state_dict(torch.load(model_path, map_location=dev, weights_only=True))
    model.eval()
    return model
