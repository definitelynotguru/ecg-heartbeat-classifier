"""Causal, patient-normalized RR-interval feature extraction for ECG heartbeats."""

from __future__ import annotations

import numpy as np

RR_FEATURE_NAMES: tuple[str, ...] = (
    "pre_rr_sec",
    "post_rr_sec",
    "local_mean_rr_sec",
    "pre_rr_ratio",
    "post_rr_ratio",
    "local_rr_ratio",
)
NUM_RR_FEATURES: int = len(RR_FEATURE_NAMES)

# Neutral sinus rhythm fallback (~75 bpm) when a single isolated beat has no RR history.
DEFAULT_RR_FEATURES: np.ndarray = np.array(
    [0.8, 0.8, 0.8, 1.0, 1.0, 1.0],
    dtype=np.float32,
)


def compute_record_rr_features(
    beat_r_peaks: np.ndarray,
    fs: int = 360,
    local_window: int = 10,
    causal_median_window: int = 32,
    min_rr_sec: float = 0.15,
    max_rr_sec: float = 3.0,
) -> np.ndarray:
    """Compute 6 beat-timing features per beat using strictly causal patient normalization.

    Features per beat i:
      0. pre_rr_sec:        (r[i] - r[i-1]) / fs, clipped to [min_rr_sec, max_rr_sec]
      1. post_rr_sec:       (r[i+1] - r[i]) / fs, clipped to [min_rr_sec, max_rr_sec]
      2. local_mean_rr_sec: causal mean of up to `local_window` preceding pre_rr intervals
      3. pre_rr_ratio:      pre_rr_sec / causal_patient_median_rr
      4. post_rr_ratio:     post_rr_sec / causal_patient_median_rr
      5. local_rr_ratio:    local_mean_rr_sec / causal_patient_median_rr

    Patient normalization uses only beats <= i (causal running median over up to
    `causal_median_window` beats), avoiding future-recording leakage.
    """
    peaks = np.asarray(beat_r_peaks, dtype=np.int64).reshape(-1)
    n = int(peaks.shape[0])
    if n == 0:
        return np.empty((0, NUM_RR_FEATURES), dtype=np.float32)
    if fs <= 0:
        raise ValueError(f"Sampling rate fs must be positive, got {fs}.")

    if n == 1:
        return np.tile(DEFAULT_RR_FEATURES, (1, 1))

    diffs = np.diff(peaks).astype(np.float64) / float(fs)
    diffs = np.clip(diffs, min_rr_sec, max_rr_sec)

    pre_rr = np.empty(n, dtype=np.float64)
    pre_rr[1:] = diffs
    pre_rr[0] = diffs[0]

    post_rr = np.empty(n, dtype=np.float64)
    post_rr[:-1] = diffs
    post_rr[-1] = diffs[-1]

    local_mean = np.empty(n, dtype=np.float64)
    patient_med = np.empty(n, dtype=np.float64)
    for i in range(n):
        loc_start = max(0, i - local_window + 1)
        med_start = max(0, i - causal_median_window + 1)
        local_mean[i] = float(np.mean(pre_rr[loc_start : i + 1]))
        patient_med[i] = max(0.25, float(np.median(pre_rr[med_start : i + 1])))

    pre_ratio = np.clip(pre_rr / patient_med, 0.2, 4.0)
    post_ratio = np.clip(post_rr / patient_med, 0.2, 4.0)
    local_ratio = np.clip(local_mean / patient_med, 0.2, 4.0)

    feats = np.stack(
        [pre_rr, post_rr, local_mean, pre_ratio, post_ratio, local_ratio],
        axis=1,
    ).astype(np.float32)
    return feats
