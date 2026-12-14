"""
Original NAM implementation (Agarwal et al., NeurIPS 2021) for comparison.

Two variants:
  1. OriginalNAM_ReLU: ReLU activations + Dropout (IBP-compatible for verification)
  2. OriginalNAM_ExU: ExU activations + Dropout (original paper, IBP-incompatible)

Reference: https://github.com/google-research/google-research/tree/master/neural_additive_models
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from src.nam import NAM



class ExULayer(nn.Module):
    """Exponential Unit: exp(w) * (x - bias), followed by ReLU_n (clamped ReLU).

    From Agarwal et al.: ExU provides sharper, more localized learned features
    compared to standard ReLU hidden units.
    """

    def __init__(self, in_features: int, out_features: int, n: float = 1.0) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(in_features, out_features))
        self.bias = nn.Parameter(torch.empty(1, out_features))
        self.n = n
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        nn.init.trunc_normal_(self.weight, mean=4.0, std=0.5)
        nn.init.trunc_normal_(self.bias, std=0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.exp(self.weight) * (x - self.bias)
        return torch.clamp(out, 0, self.n)



class FeatureNetworkReLUDropout(nn.Module):
    """Original NAM FeatureNN with ReLU activation and dropout.

    Architecture: Linear(1, h1) -> ReLU -> Dropout -> Linear(h1, h2) -> ReLU -> Dropout -> ... -> Linear(hN, 1)
    Matches Google Research 'deep' mode but with ReLU instead of ExU in first layer.
    """

    def __init__(
        self,
        hidden_sizes: tuple[int, ...] = (64, 64, 32),
        dropout: float = 0.5,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        in_dim = 1
        for h in hidden_sizes:
            layers.append(nn.Linear(in_dim, h))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(p=dropout))
            in_dim = h
        layers.append(nn.Linear(in_dim, 1, bias=False))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 1:
            x = x.unsqueeze(-1)
        return self.net(x)


class FeatureNetworkExU(nn.Module):
    """Original NAM FeatureNN with ExU first layer + ReLU deeper layers + dropout.

    Architecture: ExU(1, num_units) -> Dropout -> Dense(64, ReLU) -> Dropout -> Dense(32, ReLU) -> Dropout -> Linear(1)
    Matches Google Research 'deep' mode with ExU activation.
    """

    def __init__(
        self,
        num_units: int = 64,
        hidden_sizes: tuple[int, ...] = (64, 32),
        dropout: float = 0.5,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        layers.append(ExULayer(1, num_units))
        layers.append(nn.Dropout(p=dropout))
        in_dim = num_units
        for h in hidden_sizes:
            layers.append(nn.Linear(in_dim, h))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(p=dropout))
            in_dim = h
        layers.append(nn.Linear(in_dim, 1, bias=False))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 1:
            x = x.unsqueeze(-1)
        return self.net(x)



class OriginalNAM_ReLU(NAM):
    """Original NAM with ReLU activations and dropout.

    IBP-compatible: dropout is disabled during eval(), so verification
    works on the deterministic network.

    Inherits from NAM so it works with our verifier and algorithms.
    """

    def __init__(
        self,
        num_features: int,
        hidden_sizes: tuple[int, ...] = (64, 64, 32),
        dropout: float = 0.5,
        feature_dropout: float = 0.0,
    ) -> None:
        nn.Module.__init__(self)
        self.num_features = num_features
        self.feature_networks = nn.ModuleList(
            [
                FeatureNetworkReLUDropout(hidden_sizes, dropout)
                for _ in range(num_features)
            ]
        )
        self.bias = nn.Parameter(torch.zeros(1))
        self.feature_dropout_rate = feature_dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        contributions = []
        for i, net in enumerate(self.feature_networks):
            contributions.append(net(x[:, i]).squeeze(-1))
        stacked = torch.stack(contributions, dim=-1)
        if self.training and self.feature_dropout_rate > 0:
            mask = torch.bernoulli(
                torch.full(
                    (stacked.shape[-1],),
                    1.0 - self.feature_dropout_rate,
                    device=x.device,
                )
            )
            stacked = stacked * mask
        return self.bias + stacked.sum(dim=-1)



class OriginalNAM_ExU(nn.Module):
    """Original NAM with ExU activations and dropout.

    NOT IBP-compatible (ExU uses exp). For accuracy comparison only.
    """

    def __init__(
        self,
        num_features: int,
        num_units: int = 64,
        hidden_sizes: tuple[int, ...] = (64, 32),
        dropout: float = 0.5,
        feature_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.num_features = num_features
        self.feature_networks = nn.ModuleList(
            [
                FeatureNetworkExU(num_units, hidden_sizes, dropout)
                for _ in range(num_features)
            ]
        )
        self.bias = nn.Parameter(torch.zeros(1))
        self.feature_dropout_rate = feature_dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        contributions = []
        for i, net in enumerate(self.feature_networks):
            contributions.append(net(x[:, i]).squeeze(-1))
        stacked = torch.stack(contributions, dim=-1)
        if self.training and self.feature_dropout_rate > 0:
            mask = torch.bernoulli(
                torch.full(
                    (stacked.shape[-1],),
                    1.0 - self.feature_dropout_rate,
                    device=x.device,
                )
            )
            stacked = stacked * mask
        return self.bias + stacked.sum(dim=-1)

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        return (self.forward(x) > 0).long()
