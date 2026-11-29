"""Class-imbalance weighting and loss helpers derived strictly from training labels."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import WeightedRandomSampler


class FocalLoss(nn.Module):
    """Multi-class focal loss with optional per-class alpha weights."""

    def __init__(self, weight: torch.Tensor | None = None, gamma: float = 2.0) -> None:
        super().__init__()
        self.register_buffer("weight", weight if weight is not None else None)
        self.gamma = float(gamma)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(logits, targets, weight=self.weight, reduction="none")
        pt = torch.exp(-F.cross_entropy(logits, targets, reduction="none"))
        focal = ((1.0 - pt) ** self.gamma) * ce
        return focal.mean()


def compute_class_weights(
    train_labels: np.ndarray,
    num_classes: int = 4,
    strategy: str = "sqrt_inverse",
) -> torch.Tensor | None:
    """Compute per-class loss weights strictly from training partition labels.

    Strategies:
    - 'unweighted': returns None (standard unweighted CrossEntropyLoss).
    - 'inverse': w_c = N / (K * N_c), normalized so mean(w) = 1.
    - 'sqrt_inverse': w_c = sqrt(N / (K * N_c)), normalized so mean(w) = 1.
    - 'focal_sqrt_inverse': sqrt_inverse weights paired with gamma=2.0 FocalLoss.
    - 'weighted_sampler': returns None (imbalance handled by WeightedRandomSampler instead).
    """
    if strategy in ("unweighted", "weighted_sampler"):
        return None

    labels = np.asarray(train_labels, dtype=np.int64)
    if labels.size == 0:
        raise ValueError("Cannot compute class weights from an empty training label array.")

    counts = np.bincount(labels, minlength=num_classes).astype(np.float64)
    if np.any(counts == 0):
        missing = np.flatnonzero(counts == 0).tolist()
        raise ValueError(f"Training split is missing samples for class indices {missing}.")

    total = float(labels.size)
    inv_freq = total / (float(num_classes) * counts)

    if strategy == "inverse":
        raw_weights = inv_freq
    elif strategy in ("sqrt_inverse", "focal_sqrt_inverse"):
        raw_weights = np.sqrt(inv_freq)
    else:
        raise ValueError(
            f"Unknown imbalance strategy: {strategy!r}. "
            "Expected 'unweighted', 'inverse', 'sqrt_inverse', 'focal_sqrt_inverse', or 'weighted_sampler'."
        )

    normalized = raw_weights / np.mean(raw_weights)
    return torch.tensor(normalized, dtype=torch.float32)


def build_weighted_sampler(
    train_labels: np.ndarray,
    num_classes: int = 4,
    seed: int = 42,
) -> WeightedRandomSampler:
    """Build a deterministic WeightedRandomSampler using training label inverse frequencies."""
    labels = np.asarray(train_labels, dtype=np.int64)
    counts = np.bincount(labels, minlength=num_classes).astype(np.float64)
    if np.any(counts == 0):
        missing = np.flatnonzero(counts == 0).tolist()
        raise ValueError(f"Training split is missing samples for class indices {missing}.")
    class_sample_weights = 1.0 / np.sqrt(counts)
    sample_weights = torch.as_tensor(class_sample_weights[labels], dtype=torch.double)
    generator = torch.Generator()
    generator.manual_seed(seed)
    return WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(labels),
        replacement=True,
        generator=generator,
    )


def build_criterion(
    train_labels: np.ndarray,
    num_classes: int = 4,
    strategy: str = "sqrt_inverse",
    device: torch.device | str = "cpu",
) -> tuple[nn.Module, list[float] | None]:
    """Construct loss module and return (criterion, weight_list_or_None)."""
    weights = compute_class_weights(train_labels, num_classes=num_classes, strategy=strategy)
    if strategy == "focal_sqrt_inverse":
        assert weights is not None
        criterion: nn.Module = FocalLoss(weight=weights.to(device), gamma=2.0)
        return criterion, [round(float(w), 6) for w in weights.tolist()]
    if weights is not None:
        criterion = nn.CrossEntropyLoss(weight=weights.to(device))
        return criterion, [round(float(w), 6) for w in weights.tolist()]
    return nn.CrossEntropyLoss(), None
