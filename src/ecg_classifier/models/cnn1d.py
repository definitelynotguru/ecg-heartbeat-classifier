"""Lightweight 1D CNN architecture for ECG heartbeat morphology classification."""

from __future__ import annotations

from typing import Sequence

import torch
from torch import nn


class ECGCNN1D(nn.Module):
    """Lightweight 3-block 1D CNN operating on fixed-length ECG segments and optional RR timing.

    Input shape: (batch_size, 1, window_length), optional rr_features: (batch_size, num_rr_features)
    Output shape: (batch_size, num_classes) raw logits compatible with CrossEntropyLoss.
    """

    def __init__(
        self,
        num_classes: int = 4,
        channels: Sequence[int] = (16, 32, 64),
        kernel_sizes: Sequence[int] = (7, 5, 3),
        dropout: float = 0.3,
        num_rr_features: int = 0,
        in_channels: int = 1,
    ) -> None:
        super().__init__()
        if len(channels) != len(kernel_sizes) or len(channels) < 1:
            raise ValueError("channels and kernel_sizes must be non-empty sequences of equal length.")
        if num_rr_features < 0:
            raise ValueError(f"num_rr_features must be >= 0, got {num_rr_features}.")
        if in_channels < 1:
            raise ValueError(f"in_channels must be >= 1, got {in_channels}.")

        self.num_classes = int(num_classes)
        self.channels = tuple(int(c) for c in channels)
        self.kernel_sizes = tuple(int(k) for k in kernel_sizes)
        self.dropout_p = float(dropout)
        self.num_rr_features = int(num_rr_features)
        self.in_channels = int(in_channels)

        blocks: list[nn.Module] = []
        in_ch = self.in_channels
        for idx, (out_ch, k_size) in enumerate(zip(self.channels, self.kernel_sizes)):
            padding = k_size // 2
            layers: list[nn.Module] = [
                nn.Conv1d(in_ch, out_ch, kernel_size=k_size, padding=padding, bias=False),
                nn.BatchNorm1d(out_ch),
                nn.ReLU(inplace=True),
            ]
            # Pool after every block except the final one to preserve temporal resolution before GAP.
            if idx < len(self.channels) - 1:
                layers.append(nn.MaxPool1d(kernel_size=2, stride=2))
            blocks.append(nn.Sequential(*layers))
            in_ch = out_ch

        self.features = nn.Sequential(*blocks)
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        self.rr_norm = nn.BatchNorm1d(self.num_rr_features) if self.num_rr_features > 0 else None
        self.classifier = nn.Sequential(
            nn.Dropout(p=self.dropout_p),
            nn.Linear(in_ch + self.num_rr_features, self.num_classes),
        )

    def extract_embedding(self, x: torch.Tensor, rr_features: torch.Tensor | None = None) -> torch.Tensor:
        if x.ndim == 2:
            x = x.unsqueeze(1)
        if x.ndim != 3 or x.shape[1] != self.in_channels:
            raise ValueError(
                f"Expected input tensor of shape (B, {self.in_channels}, L), got {tuple(x.shape)}."
            )
        h = self.features(x)
        h = self.global_pool(h).flatten(1)
        if self.num_rr_features > 0:
            if rr_features is None:
                raise ValueError(
                    f"Model expects rr_features of shape (B, {self.num_rr_features}), received None."
                )
            if rr_features.ndim != 2 or rr_features.shape[1] != self.num_rr_features:
                raise ValueError(
                    f"Expected rr_features of shape (B, {self.num_rr_features}), got {tuple(rr_features.shape)}."
                )
            assert self.rr_norm is not None
            h = torch.cat([h, self.rr_norm(rr_features)], dim=1)
        return h

    def forward(self, x: torch.Tensor, rr_features: torch.Tensor | None = None) -> torch.Tensor:
        return self.classifier(self.extract_embedding(x, rr_features))

    def count_trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def model_config(self) -> dict[str, object]:
        return {
            "num_classes": self.num_classes,
            "channels": list(self.channels),
            "kernel_sizes": list(self.kernel_sizes),
            "dropout": self.dropout_p,
            "num_rr_features": self.num_rr_features,
            "in_channels": self.in_channels,
        }
