"""Wave 4.3: Strictly online-causal streaming ECG representation (50 ms post-R, zero post-RR)."""

from __future__ import annotations

import numpy as np

from ecg_classifier.data.dataset import BeatPartition
from ecg_classifier.data.template_features import compute_record_template_features

STREAMING_PRE_SAMPLES: int = 90   # 250 ms before R peak at 360 Hz
STREAMING_POST_SAMPLES: int = 18  # 50 ms after R peak at 360 Hz
STREAMING_WINDOW_LEN: int = STREAMING_PRE_SAMPLES + STREAMING_POST_SAMPLES  # 108 samples
STREAMING_RR_NAMES: tuple[str, ...] = (
    "pre_rr_sec",
    "local_mean_rr_sec",
    "pre_rr_ratio",
    "local_rr_ratio",
)
NUM_STREAMING_RR_FEATURES: int = len(STREAMING_RR_NAMES)  # 4


def compute_strict_causal_rr_features(
    beat_r_peaks: np.ndarray,
    fs: int = 360,
    local_window: int = 10,
    causal_median_window: int = 32,
    min_rr_sec: float = 0.15,
    max_rr_sec: float = 3.0,
    default_rr_sec: float = 0.8,
) -> np.ndarray:
    """Compute 4 strictly causal RR features per beat with zero future-beat lookahead (even on beat 0)."""
    peaks = np.asarray(beat_r_peaks, dtype=np.int64).reshape(-1)
    n = int(peaks.shape[0])
    if n == 0:
        return np.empty((0, NUM_STREAMING_RR_FEATURES), dtype=np.float32)

    pre_rr = np.empty(n, dtype=np.float64)
    pre_rr[0] = default_rr_sec
    if n > 1:
        diffs = np.diff(peaks).astype(np.float64) / float(fs)
        pre_rr[1:] = np.clip(diffs, min_rr_sec, max_rr_sec)

    local_mean = np.empty(n, dtype=np.float64)
    patient_med = np.empty(n, dtype=np.float64)
    for i in range(n):
        loc_start = max(0, i - local_window + 1)
        med_start = max(0, i - causal_median_window + 1)
        local_mean[i] = float(np.mean(pre_rr[loc_start : i + 1]))
        patient_med[i] = max(0.25, float(np.median(pre_rr[med_start : i + 1])))

    pre_ratio = np.clip(pre_rr / patient_med, 0.2, 4.0)
    local_ratio = np.clip(local_mean / patient_med, 0.2, 4.0)
    return np.stack([pre_rr, local_mean, pre_ratio, local_ratio], axis=1).astype(np.float32)


def build_streaming_partition(
    part: BeatPartition,
    pre_samples: int = STREAMING_PRE_SAMPLES,
    post_samples: int = STREAMING_POST_SAMPLES,
    fs: int = 360,
    causal_window: int = 32,
) -> BeatPartition:
    """Convert a BeatPartition into a strictly online-causal streaming partition (50 ms post-R, no post-RR).

    - Truncates every waveform to [0 : pre_samples + post_samples] (108 samples at 360 Hz)
      and re-z-scores strictly within that causal window.
    - Computes 4 strictly causal RR features per record (no post_rr_sec / post_rr_ratio).
    - Recomputes causal 32-beat patient template residuals and 3 scalars strictly over the 108-sample window.
    """
    win_len = pre_samples + post_samples
    if part.X.shape[1] < win_len:
        raise ValueError(f"Input window length {part.X.shape[1]} < requested streaming length {win_len}.")

    raw_slice = part.X[:, :win_len].astype(np.float32, copy=True)
    means = raw_slice.mean(axis=1, keepdims=True)
    stds = raw_slice.std(axis=1, keepdims=True) + 1e-6
    x_stream = ((raw_slice - means) / stds).astype(np.float32)

    n = len(part.y)
    rr_stream = np.empty((n, NUM_STREAMING_RR_FEATURES), dtype=np.float32)
    resid_stream = np.empty((n, win_len), dtype=np.float32)
    scalars_stream = np.empty((n, 3), dtype=np.float32)

    p_slice = (min(20, win_len), min(70, win_len))
    qrs_slice = (min(70, win_len), win_len)

    # Preserve exact beat order within each record while isolating records from one another.
    order_by_rec: dict[str, list[int]] = {}
    for idx, rid in enumerate(part.record_ids):
        order_by_rec.setdefault(str(rid), []).append(idx)

    for _, indices in order_by_rec.items():
        idx_arr = np.asarray(indices, dtype=np.int64)
        rr_stream[idx_arr] = compute_strict_causal_rr_features(part.r_peaks[idx_arr], fs=fs)
        res, sca = compute_record_template_features(
            x_stream[idx_arr],
            causal_window=causal_window,
            p_slice=p_slice,
            qrs_slice=qrs_slice,
        )
        resid_stream[idx_arr] = res
        scalars_stream[idx_arr] = sca

    return BeatPartition(
        X=x_stream,
        y=part.y.copy(),
        record_ids=part.record_ids.copy(),
        subject_ids=part.subject_ids.copy(),
        r_peaks=part.r_peaks.copy(),
        raw_symbols=part.raw_symbols.copy(),
        rr_features=rr_stream,
        template_residuals=resid_stream,
        template_scalars=scalars_stream,
    )
