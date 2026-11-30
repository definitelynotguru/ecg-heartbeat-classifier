"""Patient-level cluster bootstrap confidence intervals for inter-patient ECG evaluation."""

from __future__ import annotations

from typing import Any

import numpy as np

from ecg_classifier.data.annotations import CLASS_NAMES


def _metrics_from_cm(cm: np.ndarray) -> tuple[float, float, float, float, np.ndarray]:
    """Exact accuracy, macro_f1, fixed-class balanced_accuracy, MCC, and per-class F1 from a (C, C) confusion matrix."""
    c_f = cm.astype(np.float64)
    total = float(c_f.sum())
    if total <= 0.0:
        return 0.0, 0.0, 0.0, 0.0, np.zeros(cm.shape[0], dtype=np.float64)

    tp = np.diag(c_f)
    row_sum = c_f.sum(axis=1)  # true counts per class
    col_sum = c_f.sum(axis=0)  # predicted counts per class

    acc = float(tp.sum() / total)
    recall = np.divide(tp, row_sum, out=np.zeros_like(tp), where=row_sum > 0)
    precision = np.divide(tp, col_sum, out=np.zeros_like(tp), where=col_sum > 0)
    denom_f1 = precision + recall
    f1 = np.divide(2.0 * precision * recall, denom_f1, out=np.zeros_like(tp), where=denom_f1 > 0)

    macro_f1 = float(f1.mean())
    bal_acc = float(recall.mean())

    # Multiclass Matthews correlation coefficient (Gorodkin / sklearn exact formula)
    c_correct = float(tp.sum())
    sum_pk_tk = float(np.dot(col_sum, row_sum))
    num = c_correct * total - sum_pk_tk
    den_a = total * total - float(np.dot(col_sum, col_sum))
    den_b = total * total - float(np.dot(row_sum, row_sum))
    denom_mcc = np.sqrt(max(den_a * den_b, 0.0))
    mcc = float(num / denom_mcc) if denom_mcc > 0.0 else 0.0
    return acc, macro_f1, bal_acc, mcc, f1


def patient_bootstrap_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    subject_ids: np.ndarray,
    n_bootstrap: int = 1000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Compute 95% confidence intervals by resampling subjects with replacement.

    Precomputes each subject's exact (C, C) confusion matrix once and sums resampled
    subject matrices per replicate (mathematically identical to beat concatenation,
    ~1000x faster on large external databases like INCART and EDB).
    """
    rng = np.random.default_rng(seed)
    n_classes = len(CLASS_NAMES)
    unique_subjects = np.unique(subject_ids)
    n_subjects = int(unique_subjects.shape[0])

    # Precompute exact (n_subjects, C, C) confusion matrices once.
    sub_cms = np.zeros((n_subjects, n_classes, n_classes), dtype=np.int64)
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    for idx_s, sub in enumerate(unique_subjects):
        mask = subject_ids == sub
        flat = yt[mask] * n_classes + yp[mask]
        counts = np.bincount(flat, minlength=n_classes * n_classes)
        sub_cms[idx_s] = counts.reshape(n_classes, n_classes)

    agg_keys = ("accuracy", "macro_f1", "balanced_accuracy", "mcc")
    agg_samples: dict[str, list[float]] = {k: [] for k in agg_keys}
    class_f1_samples: dict[str, list[float]] = {c: [] for c in CLASS_NAMES}

    for _ in range(n_bootstrap):
        sampled_idx = rng.integers(0, n_subjects, size=n_subjects)
        cm = sub_cms[sampled_idx].sum(axis=0)
        acc, macro_f1, bal_acc, mcc, f1 = _metrics_from_cm(cm)
        agg_samples["accuracy"].append(acc)
        agg_samples["macro_f1"].append(macro_f1)
        agg_samples["balanced_accuracy"].append(bal_acc)
        agg_samples["mcc"].append(mcc)
        for ci, c in enumerate(CLASS_NAMES):
            class_f1_samples[c].append(float(f1[ci]))

    lo_q = 100.0 * (alpha / 2.0)
    hi_q = 100.0 * (1.0 - alpha / 2.0)

    def summarize(vals: list[float]) -> dict[str, float]:
        arr = np.asarray(vals, dtype=np.float64)
        return {
            "median": round(float(np.median(arr)), 4),
            "ci_low": round(float(np.percentile(arr, lo_q)), 4),
            "ci_high": round(float(np.percentile(arr, hi_q)), 4),
        }

    return {
        "n_bootstrap": n_bootstrap,
        "n_subjects": n_subjects,
        "confidence_level": round(1.0 - alpha, 2),
        "overall": {k: summarize(agg_samples[k]) for k in agg_keys},
        "per_class_f1": {c: summarize(class_f1_samples[c]) for c in CLASS_NAMES},
    }
