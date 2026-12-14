from __future__ import annotations

import torch
import torch.nn as nn

from src.nam import FeatureNetwork


class _ClassNAM(nn.Module):
    def __init__(self, num_features: int, hidden_sizes: tuple[int, ...]) -> None:
        super().__init__()
        self.feature_networks = nn.ModuleList(
            [FeatureNetwork(hidden_sizes) for _ in range(num_features)]
        )
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        contributions: list[torch.Tensor] = []
        for i, net in enumerate(self.feature_networks):
            contributions.append(net(x[:, i]).squeeze(-1))
        return self.bias + torch.stack(contributions, dim=-1).sum(dim=-1)


class NAMMultiClass(nn.Module):
    def __init__(
        self,
        num_features: int,
        num_classes: int,
        hidden_sizes: tuple[int, ...] = (64, 64, 32),
    ) -> None:
        super().__init__()
        self.num_features = num_features
        self.num_classes = num_classes
        self.class_nams = nn.ModuleList(
            [_ClassNAM(num_features, hidden_sizes) for _ in range(num_classes)]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits: list[torch.Tensor] = []
        for class_nam in self.class_nams:
            logits.append(class_nam(x))
        return torch.stack(logits, dim=-1)

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward(x).argmax(dim=-1)

    def feature_contribution(
        self,
        x: torch.Tensor,
        class_idx: int,
        feature_idx: int,
    ) -> torch.Tensor:
        class_nam = self.class_nams[class_idx]
        if x.dim() == 0 or (x.dim() == 1 and x.shape[0] != self.num_features):
            return class_nam.feature_networks[feature_idx](x).squeeze(-1)
        return class_nam.feature_networks[feature_idx](x[:, feature_idx]).squeeze(-1)

    def get_feature_network(self, class_idx: int, feature_idx: int) -> FeatureNetwork:
        return self.class_nams[class_idx].feature_networks[feature_idx]  # type: ignore[return-value]

    def get_class_bias(self, class_idx: int) -> torch.Tensor:
        return self.class_nams[class_idx].bias
