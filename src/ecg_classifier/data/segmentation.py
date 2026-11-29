"""Fixed-window R-peak-centered heartbeat segmentation with safe boundary handling."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ecg_classifier.data.annotations import map_symbol_to_aami, map_symbol_to_target
from ecg_classifier.data.preprocessing import normalize_window_zscore
from ecg_classifier.data.rr_features import NUM_RR_FEATURES, compute_record_rr_features


@dataclass(frozen=True)
class SegmentationResult:
    segments: np.ndarray  # float32, shape (N, window_len)
    labels: np.ndarray  # int64, shape (N,)
    r_peaks: np.ndarray  # int64, shape (N,)
    raw_symbols: np.ndarray  # str, shape (N,)
    rr_features: np.ndarray  # float32, shape (N, 6)
    dropped_boundary_count: int
    padded_boundary_count: int


def extract_single_window(
    signal: np.ndarray,
    r_peak: int,
    pre_samples: int = 90,
    post_samples: int = 166,
    boundary_mode: str = "drop",
) -> tuple[np.ndarray | None, str]:
    """Extract a fixed-size segment [r_peak - pre_samples, r_peak + post_samples).

    Returns (segment, status) where status is 'ok', 'dropped', or 'padded'.
    """
    n_samples = int(signal.shape[0])
    start = int(r_peak) - pre_samples
    end = int(r_peak) + post_samples
    expected_len = pre_samples + post_samples

    if start >= 0 and end <= n_samples:
        seg = np.asarray(signal[start:end], dtype=np.float32)
        return seg, "ok"

    if boundary_mode == "drop":
        return None, "dropped"

    if boundary_mode == "edge":
        pad_left = max(0, -start)
        pad_right = max(0, end - n_samples)
        clipped_start = max(0, start)
        clipped_end = min(n_samples, end)
        if clipped_start >= clipped_end:
            return None, "dropped"
        core = np.asarray(signal[clipped_start:clipped_end], dtype=np.float32)
        seg = np.pad(core, (pad_left, pad_right), mode="edge").astype(np.float32)
        assert seg.shape[0] == expected_len, f"Expected {expected_len}, got {seg.shape[0]}"
        return seg, "padded"

    raise ValueError(f"Unsupported boundary_mode: {boundary_mode!r}. Expected 'drop' or 'edge'.")


def segment_record_beats(
    signal: np.ndarray,
    annotation_samples: np.ndarray,
    annotation_symbols: list[str],
    pre_samples: int = 90,
    post_samples: int = 166,
    boundary_mode: str = "drop",
    normalize: bool = True,
    fs: int = 360,
) -> SegmentationResult:
    """Extract all valid 4-class AAMI beat windows and causal RR features from one recording."""
    window_len = pre_samples + post_samples

    # Compute RR intervals across ALL beat annotations (including Q and boundary beats)
    # so adjacent beat timing stays exact even when a neighboring beat is filtered out.
    beat_indices: list[int] = []
    beat_peaks: list[int] = []
    for ann_idx, (sample_idx, sym) in enumerate(zip(annotation_samples, annotation_symbols)):
        if map_symbol_to_aami(sym) is not None:
            beat_indices.append(ann_idx)
            beat_peaks.append(int(sample_idx))
    all_beat_rr = compute_record_rr_features(np.asarray(beat_peaks, dtype=np.int64), fs=fs)
    rr_by_ann_idx = {ann_idx: all_beat_rr[pos] for pos, ann_idx in enumerate(beat_indices)}

    segments_list: list[np.ndarray] = []
    labels_list: list[int] = []
    peaks_list: list[int] = []
    symbols_list: list[str] = []
    rr_list: list[np.ndarray] = []
    dropped_count = 0
    padded_count = 0

    for ann_idx, (sample_idx, sym) in enumerate(zip(annotation_samples, annotation_symbols)):
        target = map_symbol_to_target(sym)
        if target is None:
            continue

        seg, status = extract_single_window(
            signal=signal,
            r_peak=int(sample_idx),
            pre_samples=pre_samples,
            post_samples=post_samples,
            boundary_mode=boundary_mode,
        )
        if seg is None:
            dropped_count += 1
            continue
        if status == "padded":
            padded_count += 1

        if normalize:
            seg = normalize_window_zscore(seg)

        segments_list.append(seg)
        labels_list.append(target)
        peaks_list.append(int(sample_idx))
        symbols_list.append(sym)
        rr_list.append(rr_by_ann_idx[ann_idx])

    if segments_list:
        segments = np.stack(segments_list, axis=0).astype(np.float32)
        labels = np.asarray(labels_list, dtype=np.int64)
        r_peaks = np.asarray(peaks_list, dtype=np.int64)
        raw_symbols = np.asarray(symbols_list, dtype="<U4")
        rr_features = np.stack(rr_list, axis=0).astype(np.float32)
    else:
        segments = np.empty((0, window_len), dtype=np.float32)
        labels = np.empty((0,), dtype=np.int64)
        r_peaks = np.empty((0,), dtype=np.int64)
        raw_symbols = np.empty((0,), dtype="<U4")
        rr_features = np.empty((0, NUM_RR_FEATURES), dtype=np.float32)

    return SegmentationResult(
        segments=segments,
        labels=labels,
        r_peaks=r_peaks,
        raw_symbols=raw_symbols,
        rr_features=rr_features,
        dropped_boundary_count=dropped_count,
        padded_boundary_count=padded_count,
    )
