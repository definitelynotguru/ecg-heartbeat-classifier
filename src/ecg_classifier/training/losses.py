"""Class-imbalance weighting and loss helpers derived strictly from training labels."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.utils.data import WeightedRandomSampler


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
    elif strategy == "sqrt_inverse":
        raw_weights = np.sqrt(inv_freq)
    else:
        raise ValueError(
            f"Unknown imbalance strategy: {strategy!r}. "
            "Expected 'unweighted', 'inverse', 'sqrt_inverse', or 'weighted_sampler'."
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
) -> tuple[nn.CrossEntropyLoss, list[float] | None]:
    """Construct CrossEntropyLoss and return (criterion, weight_list_or_None)."""
    weights = compute_class_weights(train_labels, num_classes=num_classes, strategy=strategy)
    if weights is not None:
        criterion = nn.CrossEntropyLoss(weight=weights.to(device))
        return criterion, [round(float(w), 6) for w in weights.tolist()]
    return nn.CrossEntropyLoss(), None
