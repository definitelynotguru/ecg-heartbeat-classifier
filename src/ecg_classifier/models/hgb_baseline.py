"""Wave 5.2: Permanent handcrafted morphology + causal RR/template HistGradientBoosting baseline."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from ecg_classifier.data.dataset import BeatPartition


def extract_handcrafted_features(part: BeatPartition) -> np.ndarray:
    """Extract 27 strictly per-beat + causal RR/template features of shape (N, 27)."""
    x = part.X.astype(np.float32)  # (N, 256)
    aux = part.aux_feature_array(use_template_scalars=True).astype(np.float32)  # (N, 9)
    res = (
        part.template_residuals.astype(np.float32)
        if part.template_residuals is not None
        else np.zeros_like(x, dtype=np.float32)
    )

    p_win = x[:, 20:70]
    qrs_win = x[:, 70:115]
    stt_win = x[:, 115:210]

    p_feats = np.stack(
        [
            p_win.mean(axis=1),
            p_win.std(axis=1),
            p_win.max(axis=1),
            p_win.min(axis=1),
        ],
        axis=1,
    )
    qrs_max = qrs_win.max(axis=1)
    qrs_min = qrs_win.min(axis=1)
    qrs_feats = np.stack(
        [
            qrs_max,
            qrs_min,
            qrs_max - qrs_min,
            np.sqrt(np.mean(qrs_win**2, axis=1) + 1e-8),
            x[:, 90],
            x[:, 70:90].mean(axis=1) - x[:, 90:115].mean(axis=1),
        ],
        axis=1,
    )
    stt_feats = np.stack([stt_win.mean(axis=1), stt_win.std(axis=1)], axis=1)

    res_qrs = res[:, 70:115]
    res_stt = res[:, 115:210]
    res_feats = np.stack(
        [
            np.max(np.abs(res_qrs), axis=1),
            res_qrs.mean(axis=1),
            res_qrs.std(axis=1),
            np.sqrt(np.mean(res_stt**2, axis=1) + 1e-8),
            res_stt.mean(axis=1),
            np.sqrt(np.mean(res**2, axis=1) + 1e-8),
        ],
        axis=1,
    )

    feats = np.concatenate([aux, p_feats, qrs_feats, stt_feats, res_feats], axis=1)
    return np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def fit_hgb_baseline(
    train_part: BeatPartition,
    seed: int = 42,
    max_iter: int = 200,
    max_depth: int = 6,
    learning_rate: float = 0.08,
) -> HistGradientBoostingClassifier:
    """Train a balanced HistGradientBoostingClassifier on handcrafted beat features."""
    x_tr = extract_handcrafted_features(train_part)
    y_tr = train_part.y.astype(np.int64)
    # Sqrt-inverse sample weights (matching CNN 3.1's class weighting discipline)
    counts = np.bincount(y_tr, minlength=4).astype(np.float64)
    inv_sqrt = np.where(counts > 0, 1.0 / np.sqrt(np.maximum(counts, 1.0)), 0.0)
    inv_sqrt = inv_sqrt / np.mean(inv_sqrt[inv_sqrt > 0])
    sample_weight = inv_sqrt[y_tr]

    clf = HistGradientBoostingClassifier(
        max_iter=max_iter,
        max_depth=max_depth,
        learning_rate=learning_rate,
        l2_regularization=1.0,
        random_state=seed,
    )
    clf.fit(x_tr, y_tr, sample_weight=sample_weight)
    return clf


def predict_hgb_baseline(clf: HistGradientBoostingClassifier, part: BeatPartition) -> tuple[np.ndarray, np.ndarray]:
    """Return (y_pred, probs) for a BeatPartition."""
    x = extract_handcrafted_features(part)
    probs = clf.predict_proba(x)
    # Ensure 4 columns even if a class were absent
    if probs.shape[1] < 4:
        full = np.zeros((len(x), 4), dtype=np.float64)
        for col_idx, cls in enumerate(clf.classes_):
            full[:, int(cls)] = probs[:, col_idx]
        probs = full
    preds = np.argmax(probs, axis=1).astype(np.int64)
    return preds, probs.astype(np.float64)
