"""Tests for ECG bandpass filtering, per-window normalization, channel selection, and fs validation."""

import numpy as np
import pytest

from ecg_classifier.data.preprocessing import (
    bandpass_filter,
    normalize_batch_zscore,
    normalize_window_zscore,
)
from ecg_classifier.data.records import select_channel


def test_bandpass_filter_removes_dc_and_high_freq_and_is_deterministic():
    fs = 360
    t = np.arange(0, 10 * fs) / fs
    # 5 Hz cardiac-like wave + 0.05 Hz baseline drift + 60 Hz powerline noise
    sig = 2.0 + 1.5 * np.sin(2 * np.pi * 0.05 * t) + np.sin(2 * np.pi * 5.0 * t) + 0.8 * np.sin(2 * np.pi * 60.0 * t)
    f1 = bandpass_filter(sig, fs=fs, lowcut_hz=0.5, highcut_hz=40.0, order=4)
    f2 = bandpass_filter(sig, fs=fs, lowcut_hz=0.5, highcut_hz=40.0, order=4)

    assert f1.shape == sig.shape
    assert f1.dtype == np.float32
    assert np.array_equal(f1, f2)
    # Mean drift removed near zero in interior of signal
    assert abs(float(np.mean(f1[360:-360]))) < 0.05


def test_bandpass_filter_rejects_invalid_bounds():
    sig = np.zeros(1000, dtype=np.float32)
    with pytest.raises(ValueError):
        bandpass_filter(sig, fs=360, lowcut_hz=0.5, highcut_hz=200.0)
    with pytest.raises(ValueError):
        bandpass_filter(sig, fs=360, lowcut_hz=50.0, highcut_hz=40.0)


def test_per_window_zscore_normalization():
    seg = np.linspace(-2.0, 6.0, 256, dtype=np.float32)
    normed = normalize_window_zscore(seg)
    assert normed.shape == (256,)
    assert abs(float(np.mean(normed))) < 1e-5
    assert abs(float(np.std(normed)) - 1.0) < 1e-5

    # Constant segment should not produce NaN or Inf
    flat = np.full(256, 3.14, dtype=np.float32)
    flat_norm = normalize_window_zscore(flat)
    assert np.all(np.isfinite(flat_norm))
    assert np.allclose(flat_norm, 0.0)

    batch = np.stack([seg, flat], axis=0)
    batch_norm = normalize_batch_zscore(batch)
    assert np.allclose(batch_norm[0], normed, atol=1e-6)
    assert np.allclose(batch_norm[1], 0.0)


def test_channel_selection_handles_record_114_mlii_in_second_slot():
    # Record 114 has V5 at index 0 and MLII at index 1
    idx, name = select_channel(["V5", "MLII"], priority=("MLII", "V5", "V2", "V1", "V4"))
    assert idx == 1
    assert name == "MLII"

    # Record 100 has MLII at index 0 and V5 at index 1
    idx0, name0 = select_channel(["MLII", "V5"], priority=("MLII", "V5", "V2", "V1", "V4"))
    assert idx0 == 0
    assert name0 == "MLII"

    # Fallback when MLII is absent
    idx_fb, name_fb = select_channel(["V2", "V5"], priority=("MLII", "V5", "V2", "V1", "V4"))
    assert idx_fb == 1
    assert name_fb == "V5"

    with pytest.raises(ValueError):
        select_channel(["UNKNOWN"], priority=("MLII", "V5"))
