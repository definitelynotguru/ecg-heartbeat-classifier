"""Wave 5.3: Strictly causal online Pan-Tompkins-style QRS detector and EC57 event matcher.

Every signal processing and thresholding step depends exclusively on samples x[0..t]:
  1. Causal 5-15 Hz Butterworth bandpass (one-pass sosfilt)
  2. Causal backward difference + squaring
  3. Causal 150 ms moving-window integrator (lfilter)
  4. Online adaptive signal/noise peak thresholding with 200 ms refractory period
  5. Backward-only R-peak refinement inside [t_detect - 90 ms, t_detect] on the 0.5-40 Hz causal signal

No future samples beyond `t_detect` are ever read to emit a detection.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, lfilter, sosfilt, sosfilt_zi

from ecg_classifier.data.preprocessing import causal_bandpass_filter


@dataclass
class CausalQRSResult:
    r_peaks: np.ndarray          # Refined R-peak sample indices (int64)
    detect_samples: np.ndarray   # Exact sample index t_detect when the online detector triggered (int64)
    decision_samples: np.ndarray # max(t_detect, r_peak + post_samples) when 50 ms streaming window is ready
    delay_ms: np.ndarray         # (decision_samples - r_peaks) / fs * 1000.0


def detect_qrs_causal(
    raw_signal: np.ndarray,
    fs: int = 360,
    post_samples: int = 18,
    refractory_ms: float = 200.0,
    mwi_ms: float = 150.0,
    refine_back_ms: float = 90.0,
    warmup_seconds: float = 1.5,
) -> CausalQRSResult:
    """Detect QRS complexes strictly prefix-causally on a 1D ECG signal at `fs` Hz.

    Strict prefix-invariance guarantee:
      - Samples [0, warmup_samples) are used solely to warm up the adaptive threshold;
        zero detections are emitted during warm-up.
      - For every cutoff t >= 0, detections with detect_samples <= t on raw_signal
        are identical to detections produced on raw_signal[:t + 1].
    """
    arr = np.asarray(raw_signal, dtype=np.float64)
    n = arr.shape[0]
    warmup_samples = max(1, int(round(warmup_seconds * fs)))
    if n <= warmup_samples:
        empty = np.empty((0,), dtype=np.int64)
        return CausalQRSResult(empty, empty, empty, np.empty((0,), dtype=np.float64))

    # 1. Causal 5-15 Hz QRS bandpass
    nyq = 0.5 * fs
    sos_qrs = butter(2, [5.0 / nyq, 15.0 / nyq], btype="bandpass", output="sos")
    zi = sosfilt_zi(sos_qrs) * arr[0]
    qrs_bp, _ = sosfilt(sos_qrs, arr, zi=zi)

    # Also compute causal 0.5-40 Hz signal for backward-only R-peak refinement
    ecg_filt = causal_bandpass_filter(arr, fs=fs).astype(np.float64)

    # 2. Causal backward difference + squaring
    diff = np.empty_like(qrs_bp)
    diff[0] = 0.0
    diff[1:] = qrs_bp[1:] - qrs_bp[:-1]
    sq = diff * diff

    # 3. Causal moving-window integrator
    win = max(1, int(round(mwi_ms * fs / 1000.0)))
    mwi = lfilter(np.ones(win, dtype=np.float64) / win, [1.0], sq)

    # 4. Strictly prefix-causal peak state machine:
    #    warm up thresholds on mwi[:warmup_samples], emit detections ONLY for t >= warmup_samples.
    init_max = float(np.max(mwi[:warmup_samples]))
    spki = 0.5 * max(init_max, 1e-8)
    npki = 0.1 * max(init_max, 1e-8)
    thr = npki + 0.25 * (spki - npki)

    refrac = int(round(refractory_ms * fs / 1000.0))
    refine_back = int(round(refine_back_ms * fs / 1000.0))
    peak_confirm_max = int(round(50.0 * fs / 1000.0))

    r_peaks: list[int] = []
    detect_samples: list[int] = []
    last_detect = -refrac - 1

    in_candidate = False
    cand_start = 0
    cand_peak_val = 0.0

    for t in range(warmup_samples, n):
        val = float(mwi[t])
        if not in_candidate:
            if (t - last_detect) >= refrac and val > thr:
                in_candidate = True
                cand_start = t
                cand_peak_val = val
            else:
                # Update noise estimate gently during quiet periods
                if val < thr:
                    npki = 0.05 * val + 0.95 * npki
                    thr = npki + 0.25 * (spki - npki)
        else:
            if val >= cand_peak_val:
                cand_peak_val = val
            # Trigger once MWI turns downward or max confirm window elapses (strictly causal)
            if val < cand_peak_val * 0.92 or (t - cand_start) >= peak_confirm_max:
                t_detect = t
                # Refine R-peak strictly backward inside [t_detect - refine_back, t_detect]
                lo = max(0, t_detect - refine_back)
                seg = np.abs(ecg_filt[lo : t_detect + 1])
                r_idx = lo + int(np.argmax(seg))

                if not r_peaks or (r_idx - r_peaks[-1]) >= refrac:
                    r_peaks.append(r_idx)
                    detect_samples.append(t_detect)
                    last_detect = t_detect
                    spki = 0.125 * cand_peak_val + 0.875 * spki
                else:
                    npki = 0.125 * cand_peak_val + 0.875 * npki
                thr = npki + 0.25 * (spki - npki)
                in_candidate = False

    rp = np.asarray(r_peaks, dtype=np.int64)
    ds = np.asarray(detect_samples, dtype=np.int64)
    dec = np.maximum(ds, rp + int(post_samples))
    delay_ms = (dec - rp).astype(np.float64) / float(fs) * 1000.0
    return CausalQRSResult(r_peaks=rp, detect_samples=ds, decision_samples=dec, delay_ms=delay_ms)


def match_detected_to_reference(
    det_peaks: np.ndarray,
    ref_peaks: np.ndarray,
    tolerance_samples: int = 54,
) -> tuple[np.ndarray, np.ndarray, int, int, int]:
    """Greedy sorted 1-to-1 EC57 beat matching within ±tolerance_samples (54 samples = 150 ms at 360 Hz).

    Returns (matched_det_indices, matched_ref_indices, tp, fp, fn).
    """
    det = np.asarray(det_peaks, dtype=np.int64)
    ref = np.asarray(ref_peaks, dtype=np.int64)
    i, j = 0, 0
    m_det: list[int] = []
    m_ref: list[int] = []
    while i < len(det) and j < len(ref):
        diff = int(det[i]) - int(ref[j])
        if abs(diff) <= tolerance_samples:
            m_det.append(i)
            m_ref.append(j)
            i += 1
            j += 1
        elif diff < -tolerance_samples:
            i += 1
        else:
            j += 1
    tp = len(m_det)
    fp = len(det) - tp
    fn = len(ref) - tp
    return np.asarray(m_det, dtype=np.int64), np.asarray(m_ref, dtype=np.int64), tp, fp, fn
