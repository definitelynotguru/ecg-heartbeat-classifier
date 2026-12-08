"""SphygmosNet: ~1M-parameter multi-scale dilated residual 1D CNN for beat-level ECG classification.

Design notes (empirical motivations):
- Wave-5 audit showed naive width scaling of the plain CNN (9k -> 877k) was flat/negative
  (DS2 MF1 ~0.48). Diagnosis: no residual pathways, no multi-scale inductive bias,
  weak regularization, and short training. SphygmosNet attacks exactly those four causes:
  pre-activation residual blocks, per-stage dilation for multi-scale context,
  squeeze-excitation channel attention, and a training protocol with heavy augmentation,
  label smoothing, cosine LR and long schedules.
- Every operator maps 1:1 onto a dependency-free C++ implementation:
  Conv1d, BatchNorm1d (folded at export), GELU, SE (global avg pool + 2 linear + sigmoid),
  residual add, global avg/max pool, Linear. No dynamic control flow.

Input shape: (B, in_channels, L) with L=256, plus aux features (B, num_aux).
Output shape: (B, num_classes) raw logits.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch import nn


class SEBlock1D(nn.Module):
    """Squeeze-excitation over channels for 1D feature maps."""

    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        hidden = max(4, channels // reduction)
        self.fc1 = nn.Linear(channels, hidden)
        self.fc2 = nn.Linear(hidden, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = x.mean(dim=2)  # (B, C) global average squeeze
        s = torch.relu(self.fc1(s))
        s = torch.sigmoid(self.fc2(s))
        return x * s[:, :, None]


class ResBlock1D(nn.Module):
    """Post-activation residual block: conv(k,dil)-BN-GELU-conv(k,dil)-BN-SE + skip, then GELU."""

    def __init__(self, channels: int, kernel_size: int = 5, dilation: int = 1, se_reduction: int = 8) -> None:
        super().__init__()
        pad = (kernel_size // 2) * dilation
        self.conv1 = nn.Conv1d(
            channels, channels, kernel_size, padding=pad, dilation=dilation, bias=False
        )
        self.bn1 = nn.BatchNorm1d(channels)
        self.conv2 = nn.Conv1d(
            channels, channels, kernel_size, padding=pad, dilation=dilation, bias=False
        )
        self.bn2 = nn.BatchNorm1d(channels)
        self.se = SEBlock1D(channels, reduction=se_reduction)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        h = torch.nn.functional.gelu(self.bn1(self.conv1(x)))
        h = self.bn2(self.conv2(h))
        h = self.se(h)
        return torch.nn.functional.gelu(h + identity)


@dataclass(frozen=True)
class SphygmosConfig:
    """Serializable architecture configuration."""

    num_classes: int = 4
    in_channels: int = 2
    num_aux: int = 9
    stem_channels: int = 64
    stem_kernel: int = 13
    stage_widths: tuple[int, ...] = (64, 96, 128, 160)
    stage_depths: tuple[int, ...] = (2, 3, 3, 2)
    stage_dilations: tuple[tuple[int, ...], ...] = ((1, 2), (1, 2, 4), (1, 2, 4), (1, 2))
    block_kernel: int = 3
    se_reduction: int = 8
    head_hidden: int = 192
    dropout: float = 0.25
    aux_embedding: int = 24

    def as_dict(self) -> dict[str, object]:
        return {
            "num_classes": self.num_classes,
            "in_channels": self.in_channels,
            "num_aux": self.num_aux,
            "stem_channels": self.stem_channels,
            "stem_kernel": self.stem_kernel,
            "stage_widths": list(self.stage_widths),
            "stage_depths": list(self.stage_depths),
            "stage_dilations": [list(d) for d in self.stage_dilations],
            "block_kernel": self.block_kernel,
            "se_reduction": self.se_reduction,
            "head_hidden": self.head_hidden,
            "dropout": self.dropout,
            "aux_embedding": self.aux_embedding,
        }

    @classmethod
    def from_dict(cls, d: dict[str, object]) -> "SphygmosConfig":
        return cls(
            num_classes=int(d.get("num_classes", 4)),
            in_channels=int(d.get("in_channels", 2)),
            num_aux=int(d.get("num_aux", 9)),
            stem_channels=int(d.get("stem_channels", 64)),
            stem_kernel=int(d.get("stem_kernel", 13)),
            stage_widths=tuple(int(w) for w in d.get("stage_widths", (64, 96, 128, 160))),
            stage_depths=tuple(int(x) for x in d.get("stage_depths", (2, 3, 3, 2))),
            stage_dilations=tuple(
                tuple(int(v) for v in dd) for dd in d.get("stage_dilations", ((1, 2), (1, 2, 4), (1, 2, 4), (1, 2)))
            ),
            block_kernel=int(d.get("block_kernel", 3)),
            se_reduction=int(d.get("se_reduction", 8)),
            head_hidden=int(d.get("head_hidden", 192)),
            dropout=float(d.get("dropout", 0.25)),
            aux_embedding=int(d.get("aux_embedding", 24)),
        )


class SphygmosNet(nn.Module):
    """Multi-scale dilated residual 1D CNN (~1M parameters at default config).

    Stem stride-2 conv, then stages of residual blocks separated by stride-2
    downsampling convs. Head: concatenated global avg+max pooling, fused with an
    aux-feature embedding, then MLP classifier.
    """

    def __init__(self, config: SphygmosConfig | None = None) -> None:
        super().__init__()
        self.config = config or SphygmosConfig()
        c = self.config
        if len(c.stage_widths) != len(c.stage_depths) or len(c.stage_widths) != len(c.stage_dilations):
            raise ValueError("stage_widths, stage_depths and stage_dilations must align.")
        for depth, dils in zip(c.stage_depths, c.stage_dilations):
            if depth != len(dils):
                raise ValueError(f"stage depth {depth} mismatches dilations {dils}.")

        self.stem = nn.Sequential(
            nn.Conv1d(c.in_channels, c.stem_channels, c.stem_kernel, stride=2, padding=c.stem_kernel // 2, bias=False),
            nn.BatchNorm1d(c.stem_channels),
            nn.GELU(),
        )

        stages: list[nn.Module] = []
        prev_width = c.stem_channels
        for width, depth, dils in zip(c.stage_widths, c.stage_depths, c.stage_dilations):
            blocks: list[nn.Module] = []
            if width != prev_width:
                blocks.append(
                    nn.Sequential(
                        nn.Conv1d(prev_width, width, kernel_size=3, stride=2, padding=1, bias=False),
                        nn.BatchNorm1d(width),
                        nn.GELU(),
                    )
                )
            for dil in dils:
                blocks.append(ResBlock1D(width, kernel_size=c.block_kernel, dilation=dil, se_reduction=c.se_reduction))
            stages.append(nn.Sequential(*blocks))
            prev_width = width
        self.stages = nn.ModuleList(stages)
        final_width = c.stage_widths[-1]

        self.aux_net = nn.Sequential(
            nn.BatchNorm1d(c.num_aux),
            nn.Linear(c.num_aux, c.aux_embedding),
            nn.GELU(),
        )
        fused = final_width * 2 + c.aux_embedding
        self.head = nn.Sequential(
            nn.Linear(fused, c.head_hidden),
            nn.GELU(),
            nn.Dropout(p=c.dropout),
            nn.Linear(c.head_hidden, c.num_classes),
        )

    @property
    def in_channels(self) -> int:
        return int(self.config.in_channels)

    @property
    def num_rr_features(self) -> int:
        return int(self.config.num_aux)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        for stage in self.stages:
            h = stage(h)
        avg = h.mean(dim=2)
        mx = h.amax(dim=2)
        return torch.cat([avg, mx], dim=1)

    @property
    def classifier(self) -> nn.Module:
        """Alias for the MLP head; exposes the interface the enrollment harness expects."""
        return self.head

    def extract_embedding(self, x: torch.Tensor, aux: torch.Tensor) -> torch.Tensor:
        """Fused backbone + aux embedding, pre-head (enrollment fine-tunes the head on top of this)."""
        feat = self.extract_features(x)
        return torch.cat([feat, self.aux_net(aux)], dim=1)

    def forward(self, x: torch.Tensor, aux: torch.Tensor | None = None) -> torch.Tensor:
        feat = self.extract_features(x)
        if aux is None:
            raise ValueError("SphygmosNet requires aux features of shape (B, num_aux).")
        fused = torch.cat([feat, self.aux_net(aux)], dim=1)
        return self.head(fused)

    def count_trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
