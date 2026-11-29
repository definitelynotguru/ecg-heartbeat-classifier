"""Reference baselines (majority-class and lightweight classical ML) for fair comparison."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression

from ecg_classifier.data.dataset import BeatPartition
from ecg_classifier.evaluation.metrics import compute_classification_metrics


def evaluate_majority_baseline(
    train_part: BeatPartition,
    eval_part: BeatPartition,
) -> dict[str, Any]:
    """Predict the most frequent class in train_part for every sample in eval_part."""
    counts = np.bincount(train_part.y)
    majority_class = int(np.argmax(counts))
    preds = np.full_like(eval_part.y, fill_value=majority_class)
    metrics = compute_classification_metrics(eval_part.y, preds)
    metrics["model_name"] = "MajorityClassBaseline"
    metrics["majority_class_idx"] = majority_class
    return metrics


def evaluate_logistic_regression_baseline(
    train_part: BeatPartition,
    eval_part: BeatPartition,
    seed: int = 42,
) -> dict[str, Any]:
    """Fit a balanced linear LogisticRegression on flattened per-window-normalized ECG beats."""
    clf = LogisticRegression(
        class_weight="balanced",
        max_iter=500,
        C=1.0,
        random_state=seed,
    )
    clf.fit(train_part.X, train_part.y)
    preds = clf.predict(eval_part.X)
    metrics = compute_classification_metrics(eval_part.y, preds)
    metrics["model_name"] = "LogisticRegression(balanced)"
    return metrics
