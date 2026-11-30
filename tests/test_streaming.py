"""Unit tests for Wave 4.3 strictly online-causal streaming mode (50 ms post-R, zero post-RR)."""

from __future__ import annotations

import numpy as np

from ecg_classifier.data.dataset import BeatPartition
from ecg_classifier.data.preprocessing import causal_bandpass_filter
from ecg_classifier.data.streaming import (
    STREAMING_WINDOW_LEN,
    build_streaming_partition,
    compute_strict_causal_rr_features,
    extract_causal_streaming_record,
)
from ecg_classifier.models.cnn1d import ECGCNN1D


def test_streaming_rr_has_zero_future_leakage_including_beat_zero() -> None:
    peaks_a = np.array([100, 380, 660, 940, 1220], dtype=np.int64)
    peaks_b = np.array([100, 999, 1800, 2600, 3400], dtype=np.int64)
    rr_a = compute_strict_causal_rr_features(peaks_a, fs=360)
    rr_b = compute_strict_causal_rr_features(peaks_b, fs=360)

    assert rr_a.shape == (5, 4)
    # Beat 0 must not depend on beat 1 at all
    np.testing.assert_allclose(rr_a[0], rr_b[0], atol=1e-7)

    # Perturbing beat 3 and 4 must not change beats 0, 1, 2
    peaks_c = peaks_a.copy()
    peaks_c[3:] += 500
    rr_c = compute_strict_causal_rr_features(peaks_c, fs=360)
    np.testing.assert_allclose(rr_a[:3], rr_c[:3], atol=1e-7)


def test_streaming_partition_ignores_post_50ms_waveform_and_future_beats() -> None:
    rng = np.random.default_rng(5)
    n = 15
    X_a = rng.standard_normal((n, 256)).astype(np.float32)
    X_b = X_a.copy()
    # Corrupt everything after sample 108 (post-50ms) and corrupt future beats [10:]
    X_b[:, STREAMING_WINDOW_LEN:] = 999.0
    X_b[10:, :] *= -50.0

    r_peaks_a = np.arange(n, dtype=np.int64) * 300
    r_peaks_b = r_peaks_a.copy()
    r_peaks_b[10:] += 10000

    part_a = BeatPartition(
        X=X_a,
        y=np.zeros(n, dtype=np.int64),
        record_ids=np.array(["100"] * n),
        subject_ids=np.array(["100"] * n),
        r_peaks=r_peaks_a,
        raw_symbols=np.array(["N"] * n),
    )
    part_b = BeatPartition(
        X=X_b,
        y=np.zeros(n, dtype=np.int64),
        record_ids=np.array(["100"] * n),
        subject_ids=np.array(["100"] * n),
        r_peaks=r_peaks_b,
        raw_symbols=np.array(["N"] * n),
    )

    s_a = build_streaming_partition(part_a)
    s_b = build_streaming_partition(part_b)

    assert s_a.X.shape == (n, STREAMING_WINDOW_LEN)
    assert s_a.aux_feature_array(use_template_scalars=True).shape == (n, 7)
    # First 10 beats must be bitwise identical despite post-50ms and future-beat corruption
    np.testing.assert_allclose(s_a.X[:10], s_b.X[:10], atol=1e-6)
    np.testing.assert_allclose(s_a.rr_features[:10], s_b.rr_features[:10], atol=1e-6)
    np.testing.assert_allclose(s_a.template_residuals[:10], s_b.template_residuals[:10], atol=1e-6)
    np.testing.assert_allclose(s_a.template_scalars[:10], s_b.template_scalars[:10], atol=1e-6)

    # Confirm ECGCNN1D runs cleanly on 108-sample 2-channel streaming input + 7 aux features
    model = ECGCNN1D(num_classes=4, num_rr_features=7, in_channels=2)
    import torch

    logits = model(
        torch.from_numpy(s_a.waveform_tensor_array(use_template_channel=True)),
        torch.from_numpy(s_a.aux_feature_array(use_template_scalars=True)),
    )
    assert logits.shape == (n, 4)


def test_end_to_end_raw_streaming_has_zero_future_sample_leakage() -> None:
    """Perturbing raw ECG samples strictly after r_peak[k] + 18 must not change beat k or any earlier beat."""
    rng = np.random.default_rng(123)
    n_samples = 4000
    raw_a = rng.standard_normal(n_samples).astype(np.float64)
    peaks = np.array([300, 600, 900, 1200, 1500, 1800, 2100, 2400], dtype=np.int64)
    syms = ["N"] * len(peaks)

    # Corrupt raw ECG strictly AFTER beat 3's +50 ms horizon (peak=1200 -> horizon=1218)
    cutoff = int(peaks[3]) + 18
    raw_b = raw_a.copy()
    raw_b[cutoff:] += 500.0 * rng.standard_normal(n_samples - cutoff)
    peaks_b = peaks.copy()
    peaks_b[4:] += 90  # Also shift all future R-peaks

    # 1. Causal bandpass filter alone must be bitwise identical up to cutoff
    filt_a = causal_bandpass_filter(raw_a, fs=360)
    filt_b = causal_bandpass_filter(raw_b, fs=360)
    np.testing.assert_allclose(filt_a[:cutoff], filt_b[:cutoff], atol=1e-7)

    # 2. Full end-to-end streaming extraction must be bitwise identical for beats 0..3
    part_a = extract_causal_streaming_record(raw_a, peaks, syms, record_id="100", subject_id="100", orig_fs=360)
    part_b = extract_causal_streaming_record(raw_b, peaks_b, syms, record_id="100", subject_id="100", orig_fs=360)
    np.testing.assert_allclose(part_a.X[:4], part_b.X[:4], atol=1e-6)
    np.testing.assert_allclose(part_a.rr_features[:4], part_b.rr_features[:4], atol=1e-6)
    np.testing.assert_allclose(part_a.template_residuals[:4], part_b.template_residuals[:4], atol=1e-6)
    np.testing.assert_allclose(part_a.template_scalars[:4], part_b.template_scalars[:4], atol=1e-6)
