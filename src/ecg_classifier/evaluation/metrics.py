"""Imbalance-aware classification metrics for multi-class ECG evaluation."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    matthews_corrcoef,
    precision_recall_fscore_support,
)

from ecg_classifier.data.annotations import CLASS_NAMES


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: tuple[str, ...] = CLASS_NAMES,
) -> dict[str, Any]:
    """Compute overall, macro, balanced, MCC, per-class (including specificity), and confusion matrix metrics."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    if yt.shape != yp.shape or yt.ndim != 1:
        raise ValueError(f"Expected 1D arrays of equal shape, got {yt.shape} and {yp.shape}.")

    num_classes = len(class_names)
    labels = list(range(num_classes))

    cm = confusion_matrix(yt, yp, labels=labels)
    precision, recall, f1, support = precision_recall_fscore_support(
        yt,
        yp,
        labels=labels,
        zero_division=0,
    )

    total = int(cm.sum())
    per_class: dict[str, dict[str, float | int]] = {}
    for idx, cname in enumerate(class_names):
        tp = int(cm[idx, idx])
        fp = int(cm[:, idx].sum() - tp)
        fn = int(cm[idx, :].sum() - tp)
        tn = int(total - tp - fp - fn)
        specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
        per_class[cname] = {
            "precision": float(precision[idx]),
            "recall": float(recall[idx]),
            "specificity": specificity,
            "f1": float(f1[idx]),
            "support": int(support[idx]),
        }

    overall_acc = float(accuracy_score(yt, yp))
    macro_precision = float(np.mean(precision))
    macro_recall = float(np.mean(recall))
    macro_f1 = float(np.mean(f1))
    # Fixed-class balanced accuracy equals macro recall over all num_classes,
    # keeping bootstrap resamples consistent even when a rare class has zero support.
    bal_acc = macro_recall
    mcc = float(matthews_corrcoef(yt, yp))

    return {
        "num_samples": total,
        "overall": {
            "accuracy": overall_acc,
            "macro_precision": macro_precision,
            "macro_recall": macro_recall,
            "macro_f1": macro_f1,
            "balanced_accuracy": bal_acc,
            "mcc": mcc,
        },
        "per_class": per_class,
        "class_names": list(class_names),
        "confusion_matrix": cm.tolist(),
    }
