"""Unit tests for Wave 5 alarm-rate (FP/h) and review-budget abstention metrics."""

from __future__ import annotations

import numpy as np

from ecg_classifier.evaluation.alarm_metrics import (
    compute_alarm_rates,
    evaluate_review_budget,
    fit_review_threshold,
)


def test_compute_alarm_rates_exact_one_hour_span() -> None:
    # Two records, each exactly 0.5 hours (360 * 1800 samples) -> total 1.0 hour
    fs = 360.0
    half_hour = int(fs * 1800)
    r_peaks = np.array([0, half_hour, 0, half_hour], dtype=np.int64)
    record_ids = np.array(["100", "100", "101", "101"])
    y_true = np.array([0, 0, 0, 2], dtype=np.int64)
    # 2 false S alarms (pred=1 when true=0) across 1.0 hour -> 2.0 S FP/h
    y_pred = np.array([1, 1, 0, 2], dtype=np.int64)

    res = compute_alarm_rates(y_true, y_pred, r_peaks, record_ids, fs=fs)
    assert np.isclose(res["total_annotated_hours"], 1.0, atol=1e-6)
    assert np.isclose(res["pooled_fp_per_hour"]["S"], 2.0, atol=1e-6)
    assert np.isclose(res["pooled_fp_per_hour"]["V"], 0.0, atol=1e-6)


def test_review_budget_routes_uncertain_errors_and_improves_accepted_precision() -> None:
    # 95 confident correct beats + 5 uncertain wrong S-false-alarm beats
    y_true = np.array([0] * 90 + [1] * 5 + [0] * 5, dtype=np.int64)
    probs = np.zeros((100, 4), dtype=np.float64)
    probs[:90, 0] = 0.99
    probs[:90, 1:] = 0.01 / 3
    probs[90:95, 1] = 0.99
    probs[90:95, [0, 2, 3]] = 0.01 / 3
    # 5 uncertain false S alarms
    probs[95:, 1] = 0.40
    probs[95:, 0] = 0.35
    probs[95:, 2] = 0.15
    probs[95:, 3] = 0.10

    thr = fit_review_threshold(probs, target_review_fraction=0.05)
    res = evaluate_review_budget(y_true, probs, review_fractions=(0.05,), frozen_thresholds={0.05: thr})
    exact5 = res["exact_budget"]["5%"]
    assert np.isclose(exact5["realized_review_fraction"], 0.05)
    assert np.isclose(exact5["accepted_S_precision"], 1.0)
    assert np.isclose(exact5["accepted_accuracy"], 1.0)
