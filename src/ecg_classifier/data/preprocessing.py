"""ECG signal filtering and per-window normalization."""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfilt, sosfilt_zi, sosfiltfilt


def bandpass_filter(
    signal: np.ndarray,
    fs: int = 360,
    lowcut_hz: float = 0.5,
    highcut_hz: float = 40.0,
    order: int = 4,
) -> np.ndarray:
    """Apply a zero-phase Butterworth bandpass filter to a 1D ECG signal."""
    arr = np.asarray(signal, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1D signal, got shape {arr.shape}")
    nyquist = 0.5 * fs
    if not (0.0 < lowcut_hz < highcut_hz < nyquist):
        raise ValueError(
            f"Invalid bandpass bounds ({lowcut_hz}, {highcut_hz}) for fs={fs} Hz (Nyquist={nyquist} Hz)."
        )
    sos = butter(order, [lowcut_hz / nyquist, highcut_hz / nyquist], btype="bandpass", output="sos")
    filtered = sosfiltfilt(sos, arr)
    return filtered.astype(np.float32)


def causal_bandpass_filter(
    signal: np.ndarray,
    fs: int = 360,
    lowcut_hz: float = 0.5,
    highcut_hz: float = 40.0,
    order: int = 4,
) -> np.ndarray:
    """Apply a strictly causal one-pass IIR Butterworth bandpass filter (sosfilt) to a 1D ECG signal.

    Output sample y[t] depends exclusively on input samples x[0..t] (zero future-sample lookahead).
    Initial state zi is scaled by x[0] to suppress startup step transients without reading x[1:].
    """
    arr = np.asarray(signal, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1D signal, got shape {arr.shape}")
    if arr.shape[0] == 0:
        return np.empty((0,), dtype=np.float32)
    nyquist = 0.5 * fs
    if not (0.0 < lowcut_hz < highcut_hz < nyquist):
        raise ValueError(
            f"Invalid bandpass bounds ({lowcut_hz}, {highcut_hz}) for fs={fs} Hz (Nyquist={nyquist} Hz)."
        )
    sos = butter(order, [lowcut_hz / nyquist, highcut_hz / nyquist], btype="bandpass", output="sos")
    zi = sosfilt_zi(sos) * arr[0]
    filtered, _ = sosfilt(sos, arr, zi=zi)
    return filtered.astype(np.float32)


def normalize_window_zscore(segment: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Normalize a single 1D beat segment to zero mean and unit variance."""
    arr = np.asarray(segment, dtype=np.float64)
    mean = float(np.mean(arr))
    std = float(np.std(arr))
    if std < eps:
        return np.zeros(arr.shape, dtype=np.float32)
    return ((arr - mean) / std).astype(np.float32)


def normalize_batch_zscore(segments: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Normalize a 2D array of beat segments of shape (N, L) independently per window."""
    arr = np.asarray(segments, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array (N, L), got shape {arr.shape}")
    if arr.shape[0] == 0:
        return np.empty(arr.shape, dtype=np.float32)
    mean = np.mean(arr, axis=1, keepdims=True)
    std = np.std(arr, axis=1, keepdims=True)
    safe_std = np.where(std < eps, 1.0, std)
    out = np.where(std < eps, 0.0, (arr - mean) / safe_std)
    return out.astype(np.float32)
