"""Wave 4.3 / P0: End-to-end strictly causal streaming ECG pipeline (sosfilt + 50 ms post-R, zero post-RR).

Timing & R-peak contract:
- Evaluation uses WFDB cardiologist-reviewed R-peak timestamps (`t_R`) as the trigger so beat
  classification accuracy is decoupled from QRS detector error.
- Every signal-processing and feature step reads ZERO samples after `t_R + 50 ms` (+18 samples at 360 Hz)
  and ZERO future R-peak timestamps (`t_{R+1}`):
    1. Strictly causal 4th-order Butterworth IIR bandpass (`sosfilt`, 0.5-40 Hz) on raw ECG.
    2. Window extraction `[t_R - 250 ms, t_R + 50 ms]` (108 samples) with strictly intra-window z-score.
    3. 4 strictly causal RR features (no `post_rr`, beat 0 uses neutral 0.8 s).
    4. Strictly causal 32-beat running median patient template residual + 3 scalars.
- In live deployment with a real-time QRS detector, total end-to-end latency is:
  `QRS_detector_delay + 50 ms + model_inference_ms (~0.17 ms CPU)`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import wfdb

from ecg_classifier.data.annotations import map_symbol_to_aami, map_symbol_to_target
from ecg_classifier.data.dataset import BeatPartition, _concat_partitions
from ecg_classifier.data.external_dbs import _extract_patient_id, _select_external_channel
from ecg_classifier.data.preprocessing import causal_bandpass_filter, normalize_window_zscore
from ecg_classifier.data.segmentation import extract_single_window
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


def causal_resample_linear(
    signal: np.ndarray,
    ann_samples: np.ndarray,
    orig_fs: int,
    target_fs: int = 360,
) -> tuple[np.ndarray, np.ndarray]:
    """Low-latency linear resampling to target_fs (max 1 native sample lookahead vs multi-tap polyphase FIR)."""
    sig = np.asarray(signal, dtype=np.float64)
    peaks = np.asarray(ann_samples, dtype=np.int64)
    if int(orig_fs) == int(target_fs):
        return sig, peaks
    n_in = sig.shape[0]
    n_out = int(round(n_in * float(target_fs) / float(orig_fs)))
    t_in = np.arange(n_in, dtype=np.float64) / float(orig_fs)
    t_out = np.arange(n_out, dtype=np.float64) / float(target_fs)
    resampled = np.interp(t_out, t_in, sig)
    scale = float(target_fs) / float(orig_fs)
    new_peaks = np.clip(np.rint(peaks.astype(np.float64) * scale).astype(np.int64), 0, max(0, n_out - 1))
    return resampled, new_peaks


def extract_causal_streaming_record(
    raw_signal: np.ndarray,
    annotation_samples: np.ndarray,
    annotation_symbols: list[str],
    record_id: str,
    subject_id: str,
    orig_fs: int = 360,
    target_fs: int = 360,
    pre_samples: int = STREAMING_PRE_SAMPLES,
    post_samples: int = STREAMING_POST_SAMPLES,
    lowcut_hz: float = 0.5,
    highcut_hz: float = 40.0,
    bandpass_order: int = 4,
    causal_window: int = 32,
) -> BeatPartition:
    """Build a strictly end-to-end causal streaming BeatPartition directly from a raw 1D ECG signal."""
    sig = np.asarray(raw_signal, dtype=np.float64)
    if np.any(~np.isfinite(sig)):
        finite = np.isfinite(sig)
        fill = float(np.median(sig[finite])) if np.any(finite) else 0.0
        sig = np.where(finite, sig, fill)

    sig_360, peaks_360 = causal_resample_linear(sig, annotation_samples, orig_fs=orig_fs, target_fs=target_fs)
    filtered = causal_bandpass_filter(
        sig_360,
        fs=target_fs,
        lowcut_hz=lowcut_hz,
        highcut_hz=highcut_hz,
        order=bandpass_order,
    )

    # Compute strictly causal 4-feature RR across all AAMI beat peaks (no future R-peak lookahead).
    beat_indices: list[int] = []
    beat_peaks: list[int] = []
    for ann_idx, (sample_idx, sym) in enumerate(zip(peaks_360, annotation_symbols)):
        if map_symbol_to_aami(sym) is not None:
            beat_indices.append(ann_idx)
            beat_peaks.append(int(sample_idx))
    all_rr = compute_strict_causal_rr_features(np.asarray(beat_peaks, dtype=np.int64), fs=target_fs)
    rr_by_ann = {ann_idx: all_rr[pos] for pos, ann_idx in enumerate(beat_indices)}

    win_len = pre_samples + post_samples
    segs_list: list[np.ndarray] = []
    labels_list: list[int] = []
    peaks_list: list[int] = []
    syms_list: list[str] = []
    rr_list: list[np.ndarray] = []

    for ann_idx, (sample_idx, sym) in enumerate(zip(peaks_360, annotation_symbols)):
        target = map_symbol_to_target(sym)
        if target is None:
            continue
        seg, _ = extract_single_window(
            signal=filtered,
            r_peak=int(sample_idx),
            pre_samples=pre_samples,
            post_samples=post_samples,
            boundary_mode="drop",
        )
        if seg is None:
            continue
        segs_list.append(normalize_window_zscore(seg))
        labels_list.append(target)
        peaks_list.append(int(sample_idx))
        syms_list.append(sym)
        rr_list.append(rr_by_ann[ann_idx])

    if not segs_list:
        return BeatPartition(
            X=np.empty((0, win_len), dtype=np.float32),
            y=np.empty((0,), dtype=np.int64),
            record_ids=np.empty((0,), dtype="<U16"),
            subject_ids=np.empty((0,), dtype="<U16"),
            r_peaks=np.empty((0,), dtype=np.int64),
            raw_symbols=np.empty((0,), dtype="<U4"),
            rr_features=np.empty((0, NUM_STREAMING_RR_FEATURES), dtype=np.float32),
            template_residuals=np.empty((0, win_len), dtype=np.float32),
            template_scalars=np.empty((0, 3), dtype=np.float32),
        )

    X = np.stack(segs_list, axis=0).astype(np.float32)
    y = np.asarray(labels_list, dtype=np.int64)
    n_beats = len(y)
    p_slice = (min(20, win_len), min(70, win_len))
    qrs_slice = (min(70, win_len), win_len)
    resid, scalars = compute_record_template_features(
        X, causal_window=causal_window, p_slice=p_slice, qrs_slice=qrs_slice
    )
    return BeatPartition(
        X=X,
        y=y,
        record_ids=np.full(n_beats, record_id, dtype="<U16"),
        subject_ids=np.full(n_beats, subject_id, dtype="<U16"),
        r_peaks=np.asarray(peaks_list, dtype=np.int64),
        raw_symbols=np.asarray(syms_list, dtype="<U4"),
        rr_features=np.stack(rr_list, axis=0).astype(np.float32),
        template_residuals=resid,
        template_scalars=scalars,
    )


def load_causal_streaming_wfdb_records(
    raw_dir: str | Path,
    record_ids: list[str],
    db_name: str,
    subject_map: dict[str, str] | None = None,
    channel_priority: tuple[str, ...] | None = None,
) -> BeatPartition:
    """Load raw WFDB recordings and apply the strictly causal end-to-end streaming pipeline."""
    raw_p = Path(raw_dir)
    parts: list[BeatPartition] = []
    for rec_id in record_ids:
        rec_base = str(raw_p / rec_id)
        rec = wfdb.rdrecord(rec_base)
        ann = wfdb.rdann(rec_base, "atr")
        if channel_priority is not None:
            ch_idx, _ = _select_external_channel(rec.sig_name, priority=channel_priority)
        else:
            ch_idx, _ = _select_external_channel(rec.sig_name)
        raw_sig = np.asarray(rec.p_signal[:, ch_idx], dtype=np.float64)
        subj_id = (
            subject_map[rec_id]
            if subject_map is not None and rec_id in subject_map
            else _extract_patient_id(db_name, rec_id, getattr(rec, "comments", None))
        )
        rec_tag = rec_id if db_name == "mitdb" else f"{db_name}_{rec_id}"
        part = extract_causal_streaming_record(
            raw_signal=raw_sig,
            annotation_samples=np.asarray(ann.sample, dtype=np.int64),
            annotation_symbols=[str(s) for s in ann.symbol],
            record_id=rec_tag,
            subject_id=subj_id,
            orig_fs=int(round(float(rec.fs))),
            target_fs=360,
        )
        if len(part.y) > 0:
            parts.append(part)
    return _concat_partitions(parts, window_len=STREAMING_WINDOW_LEN)
