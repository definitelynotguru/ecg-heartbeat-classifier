"""Patient-level cluster bootstrap confidence intervals for inter-patient ECG evaluation."""

from __future__ import annotations

from typing import Any

import numpy as np

from ecg_classifier.data.annotations import CLASS_NAMES
from ecg_classifier.evaluation.metrics import compute_classification_metrics


def patient_bootstrap_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    subject_ids: np.ndarray,
    n_bootstrap: int = 1000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Compute 95% confidence intervals by resampling subjects with replacement."""
    rng = np.random.default_rng(seed)
    unique_subjects = np.unique(subject_ids)
    n_subjects = int(unique_subjects.shape[0])

    # Pre-index beats per subject for fast resampling.
    subject_indices = {sub: np.flatnonzero(subject_ids == sub) for sub in unique_subjects}

    agg_keys = ("accuracy", "macro_f1", "balanced_accuracy", "mcc")
    agg_samples: dict[str, list[float]] = {k: [] for k in agg_keys}
    class_f1_samples: dict[str, list[float]] = {c: [] for c in CLASS_NAMES}

    for _ in range(n_bootstrap):
        sampled_subs = rng.choice(unique_subjects, size=n_subjects, replace=True)
        idx = np.concatenate([subject_indices[s] for s in sampled_subs])
        m = compute_classification_metrics(y_true[idx], y_pred[idx])
        for k in agg_keys:
            agg_samples[k].append(float(m["overall"][k]))
        for c in CLASS_NAMES:
            class_f1_samples[c].append(float(m["per_class"][c]["f1"]))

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
