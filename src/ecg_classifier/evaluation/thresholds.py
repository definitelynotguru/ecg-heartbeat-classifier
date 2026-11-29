"""Validation-only per-class probability multiplier tuning (never fit on test)."""

from __future__ import annotations

import numpy as np

from ecg_classifier.evaluation.metrics import compute_classification_metrics


def tune_class_multipliers(
    y_val_true: np.ndarray,
    val_probs: np.ndarray,
    grid: np.ndarray | None = None,
    n_passes: int = 3,
) -> tuple[np.ndarray, float]:
    """Coordinate-ascent search for per-class probability multipliers maximizing val Macro F1.

    Fixes class 0 (N) multiplier at 1.0 and tunes multipliers for classes 1..K-1 on
    the validation set only. Returns (multipliers, best_val_macro_f1).
    """
    probs = np.asarray(val_probs, dtype=np.float64)
    y_true = np.asarray(y_val_true, dtype=np.int64)
    n_classes = int(probs.shape[1])
    if grid is None:
        grid = np.array([0.2, 0.35, 0.5, 0.7, 0.85, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0], dtype=np.float64)

    multipliers = np.ones(n_classes, dtype=np.float64)
    base_preds = np.argmax(probs * multipliers[None, :], axis=1)
    best_f1 = float(compute_classification_metrics(y_true, base_preds)["overall"]["macro_f1"])

    for _ in range(n_passes):
        improved_any = False
        for c in range(1, n_classes):
            best_m = multipliers[c]
            for m in grid:
                trial = multipliers.copy()
                trial[c] = float(m)
                preds = np.argmax(probs * trial[None, :], axis=1)
                f1 = float(compute_classification_metrics(y_true, preds)["overall"]["macro_f1"])
                if f1 > best_f1 + 1e-6:
                    best_f1 = f1
                    best_m = float(m)
                    improved_any = True
            multipliers[c] = best_m
        if not improved_any:
            break

    return multipliers.astype(np.float32), best_f1
