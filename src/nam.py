"""
Neural Additive Model (NAM) implementation.

Reference: Agarwal et al., "Neural Additive Models: Interpretable Machine Learning
with Neural Nets", NeurIPS 2021.

Architecture from paper (Bassan et al., ICLR 2026):
  - Each feature i gets a univariate sub-network f_i: R -> R
  - Sub-network architecture: Linear(1, 64) -> ReLU -> Linear(64, 64) -> ReLU -> Linear(64, 32) -> ReLU -> Linear(32, 1)
  - NAM output: f(x) = bias + sum_i f_i(x_i)
  - Binary classification: prediction = step(f(x)) i.e. f(x) > 0 => class 1
"""

from __future__ import annotations

import torch
import torch.nn as nn


class FeatureNetwork(nn.Module):
    """Univariate sub-network for a single feature.

    Maps a scalar input x_i to a scalar output f_i(x_i).
    Architecture: 1 -> 64 -> 64 -> 32 -> 1 with ReLU activations.
    """

    def __init__(self, hidden_sizes: tuple[int, ...] = (64, 64, 32)) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        in_dim = 1
        for h in hidden_sizes:
            layers.append(nn.Linear(in_dim, h))
            layers.append(nn.ReLU())
            in_dim = h
        layers.append(nn.Linear(in_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: (batch,) or (batch, 1) scalar feature values.

        Returns:
            (batch, 1) sub-network outputs.
        """
        if x.dim() == 1:
            x = x.unsqueeze(-1)
        return self.net(x)


class NAM(nn.Module):
    """Neural Additive Model.

    f(x) = bias + sum_{i=1}^{n} f_i(x_i)

    For binary classification, the prediction is sign(f(x)):
      f(x) > 0  =>  class 1
      f(x) <= 0 =>  class 0
    """

    def __init__(
        self,
        num_features: int,
        hidden_sizes: tuple[int, ...] = (64, 64, 32),
    ) -> None:
        super().__init__()
        self.num_features = num_features
        self.feature_networks = nn.ModuleList(
            [FeatureNetwork(hidden_sizes) for _ in range(num_features)]
        )
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute NAM output (logit).

        Args:
            x: (batch, num_features) input tensor.

        Returns:
            (batch,) logit values. Apply sigmoid for probabilities.
        """
        contributions = []
        for i, net in enumerate(self.feature_networks):
            contributions.append(net(x[:, i]).squeeze(-1))
        return self.bias + torch.stack(contributions, dim=-1).sum(dim=-1)

    def feature_contribution(self, x: torch.Tensor, i: int) -> torch.Tensor:
        """Compute f_i(x_i) for feature i.

        Args:
            x: (batch, num_features) or scalar x_i value.
            i: Feature index.

        Returns:
            (batch,) contribution of feature i.
        """
        if x.dim() == 0 or (x.dim() == 1 and x.shape[0] != self.num_features):
            # Scalar or batch of scalars for feature i directly
            return self.feature_networks[i](x).squeeze(-1)
        return self.feature_networks[i](x[:, i]).squeeze(-1)

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Binary classification prediction.

        Args:
            x: (batch, num_features) input tensor.

        Returns:
            (batch,) binary predictions (0 or 1).
        """
        return (self.forward(x) > 0).long()

    def get_feature_network(self, i: int) -> FeatureNetwork:
        return self.feature_networks[i]  # type: ignore[return-value]
