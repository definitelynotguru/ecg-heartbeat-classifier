"""Wave 5.1: Alarm-first metrics (FP/hour) and review-budget abstention evaluation."""

from __future__ import annotations

from typing import Any

import numpy as np

from ecg_classifier.evaluation.metrics import compute_classification_metrics

AAMI_CLASSES: tuple[str, ...] = ("N", "S", "V", "F")


def predictive_uncertainty(probs: np.ndarray, method: str = "entropy") -> np.ndarray:
    """Return per-beat uncertainty scores (higher = more uncertain / send to review)."""
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0)
    p = p / p.sum(axis=1, keepdims=True)
    if method == "entropy":
        return (-np.sum(p * np.log(p), axis=1)).astype(np.float64)
    if method == "margin":
        part = np.sort(p, axis=1)
        return (1.0 - (part[:, -1] - part[:, -2])).astype(np.float64)
    if method == "one_minus_max":
        return (1.0 - np.max(p, axis=1)).astype(np.float64)
    raise ValueError(f"Unknown uncertainty method: {method}")


def compute_alarm_rates(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    r_peaks: np.ndarray,
    record_ids: np.ndarray,
    fs: float = 360.0,
) -> dict[str, Any]:
    """Compute pooled and per-record false alarm rates (FP/hour) per AAMI class.

    Exposure hours per record are measured from the annotated beat span
    `(max(r_peak) - min(r_peak)) / (fs * 3600.0)` so rates reflect annotated exposure.
    """
    y_t = np.asarray(y_true, dtype=np.int64)
    y_p = np.asarray(y_pred, dtype=np.int64)
    peaks = np.asarray(r_peaks, dtype=np.int64)
    recs = np.asarray(record_ids)

    unique_recs = np.unique(recs)
    total_hours = 0.0
    per_rec_s_fph: list[float] = []
    per_rec_v_fph: list[float] = []

    for rec in unique_recs:
        mask = recs == rec
        rp = peaks[mask]
        span_sec = float(max(int(rp.max()) - int(rp.min()), 1)) / float(fs) if rp.size > 1 else 1.0
        hrs = span_sec / 3600.0
        total_hours += hrs
        s_fp = int(np.sum((y_p[mask] == 1) & (y_t[mask] != 1)))
        v_fp = int(np.sum((y_p[mask] == 2) & (y_t[mask] != 2)))
        per_rec_s_fph.append(s_fp / hrs)
        per_rec_v_fph.append(v_fp / hrs)

    total_hours = max(total_hours, 1e-6)
    pooled_fp_per_hour: dict[str, float] = {}
    pooled_fp_counts: dict[str, int] = {}
    for idx, cls in enumerate(AAMI_CLASSES):
        fp = int(np.sum((y_p == idx) & (y_t != idx)))
        pooled_fp_counts[cls] = fp
        pooled_fp_per_hour[cls] = float(fp / total_hours)

    return {
        "total_annotated_hours": float(total_hours),
        "num_records": int(len(unique_recs)),
        "pooled_fp_counts": pooled_fp_counts,
        "pooled_fp_per_hour": pooled_fp_per_hour,
        "per_record_S_fp_per_hour": {
            "mean": float(np.mean(per_rec_s_fph)),
            "median": float(np.median(per_rec_s_fph)),
            "p90": float(np.percentile(per_rec_s_fph, 90)),
        },
        "per_record_V_fp_per_hour": {
            "mean": float(np.mean(per_rec_v_fph)),
            "median": float(np.median(per_rec_v_fph)),
            "p90": float(np.percentile(per_rec_v_fph, 90)),
        },
    }


def fit_review_threshold(probs_val: np.ndarray, target_review_fraction: float = 0.05, method: str = "entropy") -> float:
    """Fit a frozen uncertainty threshold on validation probabilities to route ~target_review_fraction to review."""
    if not (0.0 < target_review_fraction < 1.0):
        raise ValueError(f"target_review_fraction must be in (0, 1), got {target_review_fraction}")
    scores = predictive_uncertainty(probs_val, method=method)
    return float(np.quantile(scores, 1.0 - target_review_fraction))


def _summarize_abstention(y_true: np.ndarray, probs: np.ndarray, review_mask: np.ndarray) -> dict[str, Any]:
    y_t = np.asarray(y_true, dtype=np.int64)
    y_p = np.argmax(probs, axis=1)
    acc_mask = ~review_mask
    n_total = int(len(y_t))
    n_rev = int(np.sum(review_mask))
    n_acc = int(np.sum(acc_mask))

    if n_acc == 0:
        return {
            "realized_review_fraction": 1.0,
            "accepted_beats": 0,
            "reviewed_beats": n_rev,
        }

    m = compute_classification_metrics(y_t[acc_mask], y_p[acc_mask])
    s_tp = int(np.sum((y_t[acc_mask] == 1) & (y_p[acc_mask] == 1)))
    s_fp = int(np.sum((y_t[acc_mask] != 1) & (y_p[acc_mask] == 1)))
    s_fn_acc = int(np.sum((y_t[acc_mask] == 1) & (y_p[acc_mask] != 1)))
    v_fn_acc = int(np.sum((y_t[acc_mask] == 2) & (y_p[acc_mask] != 2)))
    f_fn_acc = int(np.sum((y_t[acc_mask] == 3) & (y_p[acc_mask] != 3)))

    s_total = int(np.sum(y_t == 1))
    s_sent_review = int(np.sum((y_t == 1) & review_mask))

    return {
        "realized_review_fraction": float(n_rev / max(n_total, 1)),
        "accepted_beats": n_acc,
        "reviewed_beats": n_rev,
        "accepted_accuracy": float(m["overall"]["accuracy"]),
        "accepted_macro_f1": float(m["overall"]["macro_f1"]),
        "accepted_mcc": float(m["overall"]["mcc"]),
        "accepted_S_precision": float(s_tp / max(s_tp + s_fp, 1)),
        "accepted_S_sensitivity": float(m["per_class"]["S"]["recall"]),
        "accepted_V_precision": float(m["per_class"]["V"]["precision"]),
        "accepted_V_sensitivity": float(m["per_class"]["V"]["recall"]),
        "accepted_misses": {"S": s_fn_acc, "V": v_fn_acc, "F": f_fn_acc},
        "true_S_routed_to_review_fraction": float(s_sent_review / max(s_total, 1)),
    }


def evaluate_review_budget(
    y_true: np.ndarray,
    probs: np.ndarray,
    review_fractions: tuple[float, ...] = (0.02, 0.05, 0.10),
    frozen_thresholds: dict[float, float] | None = None,
    method: str = "entropy",
) -> dict[str, Any]:
    """Evaluate both exact-budget ranking and (optionally) frozen validation thresholds."""
    scores = predictive_uncertainty(probs, method=method)
    n = len(scores)
    order = np.argsort(-scores)  # highest uncertainty first

    exact_budget: dict[str, Any] = {}
    for frac in review_fractions:
        k = int(round(frac * n))
        mask = np.zeros(n, dtype=bool)
        if k > 0:
            mask[order[:k]] = True
        exact_budget[f"{int(round(frac * 100))}%"] = _summarize_abstention(y_true, probs, mask)

    frozen_out: dict[str, Any] = {}
    if frozen_thresholds:
        for frac, thr in frozen_thresholds.items():
            mask = scores >= float(thr)
            frozen_out[f"{int(round(frac * 100))}%_val_thr"] = {
                "threshold": float(thr),
                **_summarize_abstention(y_true, probs, mask),
            }

    return {
        "uncertainty_method": method,
        "exact_budget": exact_budget,
        "frozen_val_threshold": frozen_out,
    }
