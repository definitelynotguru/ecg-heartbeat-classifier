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


def tune_class_multipliers_patient_cv(
    y_true: np.ndarray,
    probs: np.ndarray,
    subject_ids: np.ndarray,
    n_splits: int = 5,
    grid: np.ndarray | None = None,
    n_passes: int = 3,
) -> tuple[np.ndarray, float, list[dict[str, object]]]:
    """Tune per-class probability multipliers with patient-grouped K-fold CV.

    Splits subjects into K disjoint folds, fits multipliers on K-1 folds, evaluates
    on the held-out fold, and aggregates fold multipliers via element-wise median.
    """
    from sklearn.model_selection import GroupKFold

    y_arr = np.asarray(y_true, dtype=np.int64)
    p_arr = np.asarray(probs, dtype=np.float64)
    groups = np.asarray(subject_ids)
    unique_subjects = np.unique(groups)
    k = min(int(n_splits), int(unique_subjects.shape[0]))
    if k < 2:
        mult, f1 = tune_class_multipliers(y_arr, p_arr, grid=grid, n_passes=n_passes)
        return mult, f1, [{"fold": 0, "oof_macro_f1": round(f1, 6), "multipliers": [round(float(v), 4) for v in mult]}]

    gkf = GroupKFold(n_splits=k)
    fold_mults: list[np.ndarray] = []
    fold_details: list[dict[str, object]] = []
    oof_preds = np.zeros_like(y_arr)

    for fold_idx, (tr_idx, va_idx) in enumerate(gkf.split(p_arr, y_arr, groups=groups)):
        mult, _ = tune_class_multipliers(y_arr[tr_idx], p_arr[tr_idx], grid=grid, n_passes=n_passes)
        va_preds = np.argmax(p_arr[va_idx] * mult[None, :], axis=1).astype(np.int64)
        oof_preds[va_idx] = va_preds
        fold_f1 = float(compute_classification_metrics(y_arr[va_idx], va_preds)["overall"]["macro_f1"])
        fold_mults.append(mult)
        fold_details.append(
            {
                "fold": fold_idx,
                "num_val_subjects": int(np.unique(groups[va_idx]).shape[0]),
                "oof_macro_f1": round(fold_f1, 6),
                "multipliers": [round(float(v), 4) for v in mult],
            }
        )

    agg_mult = np.median(np.stack(fold_mults, axis=0), axis=0).astype(np.float32)
    agg_mult[0] = 1.0
    oof_macro_f1 = float(compute_classification_metrics(y_arr, oof_preds)["overall"]["macro_f1"])
    return agg_mult, oof_macro_f1, fold_details
