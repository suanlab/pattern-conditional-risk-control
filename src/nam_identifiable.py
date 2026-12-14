"""Identifiable Neural Additive Model with centering constraints.

Reference context:
- Bassan et al., "Provably Explaining Neural Additive Models" (ICLR 2026)
- Direction 5: identifiable NAM via centered shape functions
"""

from __future__ import annotations

import torch

from src.nam import FeatureNetwork, NAM


class IdentifiableNAM(NAM):
    """NAM variant with training-time centering of feature contributions.

    During training, each feature contribution is centered with its batch mean,
    enforcing the constraint E[f_i(X_i)] = 0 in expectation.

    At evaluation time, the model subtracts stored per-feature means. In
    ``running`` mode these means are tracked as an EMA during training; in
    ``batch`` mode they are finalized from the training set after optimization.
    """

    def __init__(
        self,
        num_features: int,
        hidden_sizes: tuple[int, ...] = (64, 64, 32),
        centering_mode: str = "batch",
    ) -> None:
        """Initialize IdentifiableNAM.

        Args:
            num_features: Number of input features.
            hidden_sizes: Hidden layer sizes for each feature sub-network.
            centering_mode: One of {"batch", "running"}.

        Returns:
            None.
        """
        super().__init__(num_features=num_features, hidden_sizes=hidden_sizes)
        if centering_mode not in {"batch", "running"}:
            raise ValueError("centering_mode must be either 'batch' or 'running'")

        self.centering_mode = centering_mode
        self.running_momentum = 0.1
        self.register_buffer("running_means", torch.zeros(num_features))

    def finalize_centering(self, X: torch.Tensor, batch_size: int = 1024) -> None:
        """Estimate dataset-level feature means for evaluation-time centering.

        Args:
            X: Tensor of shape (num_samples, num_features) used to estimate the
                empirical means of the raw feature contributions.
            batch_size: Mini-batch size for the mean computation.
        """
        if X.numel() == 0:
            self.running_means.zero_()
            return

        device = next(self.parameters()).device
        was_training = self.training
        self.eval()

        total = torch.zeros(self.num_features, device=device)
        count = 0
        with torch.no_grad():
            for start in range(0, int(X.shape[0]), batch_size):
                X_batch = X[start : start + batch_size].to(device)
                raw = self._compute_raw_contributions(X_batch)
                total = total + raw.sum(dim=0)
                count += int(X_batch.shape[0])

        if count > 0:
            self.running_means.copy_(total / float(count))
        else:
            self.running_means.zero_()

        if was_training:
            self.train()

    def _compute_raw_contributions(self, x: torch.Tensor) -> torch.Tensor:
        """Compute per-feature contributions without centering.

        Args:
            x: Input tensor of shape (batch, num_features).

        Returns:
            Tensor of shape (batch, num_features) with raw contributions.
        """
        contributions: list[torch.Tensor] = []
        for i, net in enumerate(self.feature_networks):
            feature_net = net
            if not isinstance(feature_net, FeatureNetwork):
                raise TypeError("feature_networks must contain FeatureNetwork modules")
            contributions.append(feature_net(x[:, i]).squeeze(-1))
        return torch.stack(contributions, dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute IdentifiableNAM output (logit).

        Args:
            x: Input tensor of shape (batch, num_features).

        Returns:
            Tensor of shape (batch,) containing logits.
        """
        raw_contributions = self._compute_raw_contributions(x)

        if self.training:
            batch_means = raw_contributions.mean(dim=0)
            centered_contributions = raw_contributions - batch_means.unsqueeze(0)

            if self.centering_mode == "running":
                with torch.no_grad():
                    self.running_means.mul_(1.0 - self.running_momentum)
                    self.running_means.add_(
                        self.running_momentum * batch_means.detach()
                    )

            return self.bias + centered_contributions.sum(dim=-1)

        centered_contributions = raw_contributions - self.running_means.unsqueeze(0)
        return self.bias + centered_contributions.sum(dim=-1)

    def feature_contribution(self, x: torch.Tensor, i: int) -> torch.Tensor:
        contribution = super().feature_contribution(x, i)
        if self.training:
            return contribution
        return contribution - self.running_means[i]
