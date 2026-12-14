"""Ensemble NAM baseline for variance-based abstention.

Trains K vanilla NAMs with different seeds and uses prediction variance
as an uncertainty measure. High variance across ensemble members signals
unreliable predictions, enabling abstention (analogous to certification).

This baseline provides a natural comparison point for the formal
certification: ensemble disagreement is a heuristic, whereas IBP-based
certification provides provable guarantees under missing inputs.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.optim import Adam
from tqdm import tqdm

from src.data import DatasetInfo, get_dataloader
from src.nam import NAM


class EnsembleNAM:
    """Ensemble of K vanilla NAMs for variance-based abstention.

    Attributes:
        models: List of K trained NAM models.
        num_features: Number of input features.
    """

    def __init__(self, models: list[NAM]) -> None:
        if not models:
            raise ValueError("models list must be non-empty")
        self.models = models
        self.num_features = models[0].num_features

    def forward_all(self, x: torch.Tensor) -> torch.Tensor:
        """Compute logits from all ensemble members.

        Args:
            x: (batch, num_features) input tensor.

        Returns:
            (K, batch) tensor of logits from each ensemble member.
        """
        logits_list = []
        for model in self.models:
            model.eval()
            with torch.no_grad():
                logits_list.append(model(x))
        return torch.stack(logits_list, dim=0)

    def predict_with_variance(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Predict with ensemble variance.

        Args:
            x: (batch, num_features) input tensor.

        Returns:
            Tuple of:
                - preds: (batch,) majority vote predictions (0 or 1)
                - probs_mean: (batch,) mean predicted probability across ensemble
                - probs_var: (batch,) variance of predicted probabilities
        """
        all_logits = self.forward_all(x)  # (K, batch)
        all_probs = torch.sigmoid(all_logits)  # (K, batch)

        probs_mean = all_probs.mean(dim=0)  # (batch,)
        probs_var = all_probs.var(dim=0)  # (batch,)
        preds = (probs_mean > 0.5).long()  # (batch,)

        return preds, probs_mean, probs_var

    def certify_by_variance(
        self,
        x: torch.Tensor,
        variance_threshold: float = 0.01,
    ) -> tuple[bool, int, float]:
        """Certify a single prediction via ensemble variance.

        A prediction is "certified" (abstention-free) if the ensemble
        variance is below the threshold, meaning all members agree.

        Args:
            x: (num_features,) single input tensor.
            variance_threshold: Maximum variance for certification.

        Returns:
            Tuple of (is_certified, predicted_class, variance).
        """
        x_batch = x.unsqueeze(0)
        preds, probs_mean, probs_var = self.predict_with_variance(x_batch)

        var_val = float(probs_var.item())
        is_certified = var_val < variance_threshold
        pred_class = int(preds.item())

        return is_certified, pred_class, var_val

    def to(self, device: str | torch.device) -> EnsembleNAM:
        """Move all models to specified device."""
        dev = torch.device(device) if isinstance(device, str) else device
        self.models = [m.to(dev) for m in self.models]
        return self

    def eval(self) -> EnsembleNAM:
        """Set all models to eval mode."""
        for m in self.models:
            m.eval()
        return self


def train_ensemble_nam(
    dataset: DatasetInfo,
    k: int = 5,
    hidden_sizes: tuple[int, ...] = (64, 64, 32),
    lr: float = 1e-3,
    epochs: int = 200,
    batch_size: int = 256,
    device: str = "cpu",
    seeds: list[int] | None = None,
) -> tuple[EnsembleNAM, float]:
    """Train an ensemble of K vanilla NAMs with different random seeds.

    Args:
        dataset: Dataset container with train/test tensors and metadata.
        k: Number of ensemble members.
        hidden_sizes: Hidden layer sizes for each feature sub-network.
        lr: Adam learning rate.
        epochs: Number of training epochs per member.
        batch_size: Batch size for training DataLoader.
        device: Device string for PyTorch execution.
        seeds: Optional list of K random seeds. Defaults to [0, 1, ..., k-1].

    Returns:
        Tuple of (trained EnsembleNAM, mean test accuracy across members).
    """
    if seeds is None:
        seeds = list(range(k))
    if len(seeds) != k:
        raise ValueError(f"seeds length ({len(seeds)}) must equal k ({k})")

    dev = torch.device(device)
    criterion = nn.BCEWithLogitsLoss()
    models: list[NAM] = []
    accuracies: list[float] = []

    for member_idx, seed in enumerate(seeds):
        torch.manual_seed(seed)
        model = NAM(dataset.num_features, hidden_sizes).to(dev)
        optimizer = Adam(model.parameters(), lr=lr)

        train_loader = get_dataloader(dataset.X_train, dataset.y_train, batch_size)

        model.train()
        for _ in tqdm(
            range(epochs),
            desc=f"  Ensemble member {member_idx + 1}/{k} (seed={seed})",
            leave=False,
        ):
            for X_batch, y_batch in train_loader:
                X_batch, y_batch = X_batch.to(dev), y_batch.to(dev).float()
                optimizer.zero_grad()
                logits = model(X_batch)
                loss = criterion(logits, y_batch)
                loss.backward()
                optimizer.step()

        model.eval()
        with torch.no_grad():
            X_test = dataset.X_test.to(dev)
            preds = model.predict(X_test)
            acc = float((preds == dataset.y_test.to(dev)).float().mean().item())
            accuracies.append(acc)

        models.append(model)

    ensemble = EnsembleNAM(models)
    mean_acc = sum(accuracies) / len(accuracies)
    print(
        f"  Ensemble NAM ({dataset.name}): mean_acc={mean_acc:.4f}, "
        f"individual={[round(a, 4) for a in accuracies]}"
    )

    return ensemble, mean_acc
