"""Tests for multi-class imbalanced evaluation metrics and specificity."""

import numpy as np

from ecg_classifier.evaluation.metrics import compute_classification_metrics


def test_compute_classification_metrics_exact_values():
    # 4 classes: N=0, S=1, V=2, F=3
    y_true = np.array([0, 0, 0, 0, 1, 1, 2, 2, 3, 3], dtype=np.int64)
    y_pred = np.array([0, 0, 0, 1, 1, 0, 2, 2, 3, 2], dtype=np.int64)

    m = compute_classification_metrics(y_true, y_pred)
    assert m["num_samples"] == 10
    assert abs(m["overall"]["accuracy"] - 0.7) < 1e-6

    # Class V (idx=2): TP=2, FN=0, FP=1 (true=3, pred=2), TN=7 -> recall=1.0, precision=2/3, spec=7/8
    v = m["per_class"]["V"]
    assert v["support"] == 2
    assert abs(v["recall"] - 1.0) < 1e-6
    assert abs(v["precision"] - (2.0 / 3.0)) < 1e-6
    assert abs(v["specificity"] - (7.0 / 8.0)) < 1e-6

    # Class F (idx=3): TP=1, FN=1, FP=0, TN=8 -> recall=0.5, precision=1.0, spec=1.0
    f = m["per_class"]["F"]
    assert f["support"] == 2
    assert abs(f["recall"] - 0.5) < 1e-6
    assert abs(f["precision"] - 1.0) < 1e-6
    assert abs(f["specificity"] - 1.0) < 1e-6
