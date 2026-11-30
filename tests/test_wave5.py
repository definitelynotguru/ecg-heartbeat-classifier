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


def test_enrollment_split_has_strict_zero_temporal_overlap() -> None:
    from ecg_classifier.training.enrollment import split_record_enrollment_indices

    fs = 360.0
    # 10 minutes of beats at 1 Hz (600 beats) across 2 records
    peaks_a = np.arange(0, 600) * 360
    peaks_b = np.arange(0, 600) * 360 + 100
    r_peaks = np.concatenate([peaks_a, peaks_b])
    rec_ids = np.array(["100"] * 600 + ["101"] * 600)

    splits = split_record_enrollment_indices(r_peaks, rec_ids, enrollment_seconds=300.0, fs=fs)
    assert set(splits.keys()) == {"100", "101"}
    for rec, (enr_idx, ev_idx) in splits.items():
        assert len(set(enr_idx.tolist()) & set(ev_idx.tolist())) == 0
        assert r_peaks[enr_idx].max() < r_peaks[ev_idx].min()
        assert np.all(rec_ids[enr_idx] == rec)
        assert np.all(rec_ids[ev_idx] == rec)


def test_handcrafted_hgb_features_shape_and_finiteness() -> None:
    from ecg_classifier.data.dataset import BeatPartition
    from ecg_classifier.models.hgb_baseline import extract_handcrafted_features

    rng = np.random.default_rng(0)
    n = 32
    part = BeatPartition(
        X=rng.standard_normal((n, 256)).astype(np.float32),
        y=rng.integers(0, 4, size=n, dtype=np.int64),
        record_ids=np.array(["100"] * n),
        subject_ids=np.array(["100"] * n),
        raw_symbols=np.array(["N"] * n),
        r_peaks=np.arange(n, dtype=np.int64) * 300,
        rr_features=rng.standard_normal((n, 6)).astype(np.float32),
        template_residuals=rng.standard_normal((n, 256)).astype(np.float32),
        template_scalars=rng.standard_normal((n, 3)).astype(np.float32),
    )
    feats = extract_handcrafted_features(part)
    assert feats.shape == (n, 27)
    assert np.all(np.isfinite(feats))


def test_causal_qrs_detector_has_zero_future_sample_leakage() -> None:
    from ecg_classifier.data.causal_qrs import detect_qrs_causal, match_detected_to_reference

    fs = 360
    t = np.arange(0, 10 * fs, dtype=np.float64) / fs
    # Synthetic 1 Hz ECG with sharp Gaussian R-peaks
    raw_a = np.zeros_like(t)
    true_peaks = np.arange(1, 10) * fs
    for pk in true_peaks:
        raw_a += 1.5 * np.exp(-0.5 * ((np.arange(len(t)) - pk) / 4.0) ** 2)

    res_a = detect_qrs_causal(raw_a, fs=fs, post_samples=18)
    _, _, tp, fp, fn = match_detected_to_reference(res_a.r_peaks, true_peaks, tolerance_samples=54)
    assert tp >= 7, f"Expected >=7 detected peaks, got tp={tp}, fp={fp}, fn={fn}"

    # Strict prefix-invariance test across startup (t < 1.5s), boundary (t == 1.5s), and steady state (t > 1.5s):
    # For EVERY cutoff t, detections emitted with detect_samples <= t on the full signal MUST
    # equal detections produced when the detector receives ONLY raw_a[:t + 1].
    for cutoff_sec in (0.5, 1.0, 1.49, 1.50, 2.2, 3.8, 6.5):
        cutoff = int(round(cutoff_sec * fs))
        res_prefix = detect_qrs_causal(raw_a[: cutoff + 1], fs=fs, post_samples=18)
        mask = res_a.detect_samples <= cutoff
        np.testing.assert_array_equal(res_prefix.r_peaks, res_a.r_peaks[mask])
        np.testing.assert_array_equal(res_prefix.detect_samples, res_a.detect_samples[mask])
        np.testing.assert_array_equal(res_prefix.decision_samples, res_a.decision_samples[mask])

    # Zero detections may ever be emitted during the 1.5 s warm-up window
    assert np.all(res_a.detect_samples >= int(round(1.5 * fs)))
