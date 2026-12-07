"""Wave 6.4: Causal multi-lead QRS detection with online lead-quality selection and search-back.

Empirical basis (scripts/analyze_qrs_failures.py + guard experiments):
  - Lead II / MLII is axis-dependent: on INCART failure records II recall was 29-55% while
    the best precordial lead reached 97-100%. A warmup-window MWI prominence ratio
    (p95/p50 of the first 10 s) picks a near-optimal lead causally.
  - Pan-Tompkins search-back (halved effective threshold once 1.66x running-median RR
    elapses without a detection) recovered amplitude-driven misses: MIT-BIH 228 recall
    29->81%, 108 85->94%, INCART I57 lead-II 33->98%.
  - npki-ratio noise guards were empirically REJECTED: they destroy recall on genuine
    low-amplitude beats before they meaningfully raise precision (noise FPs in record 104
    are large-amplitude, a different failure mode documented as a known limitation).

Everything is strictly prefix-causal: lead selection uses only the warmup window,
search-back uses only past detections.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, lfilter, sosfilt, sosfilt_zi

from ecg_classifier.data.preprocessing import causal_bandpass_filter


@dataclass
class MultiLeadQRSResult:
    r_peaks: np.ndarray
    detect_samples: np.ndarray
    decision_samples: np.ndarray
    delay_ms: np.ndarray
    selected_lead: int
    lead_scores: np.ndarray  # prominence score per lead (higher = better)


def _qrs_mwi(arr: np.ndarray, fs: int, mwi_ms: float = 150.0) -> np.ndarray:
    nyq = 0.5 * fs
    sos = butter(2, [5.0 / nyq, 15.0 / nyq], btype="bandpass", output="sos")
    zi = sosfilt_zi(sos) * arr[0]
    bp, _ = sosfilt(sos, arr, zi=zi)
    d = np.empty_like(bp)
    d[0] = 0.0
    d[1:] = bp[1:] - bp[:-1]
    sq = d * d
    win = max(1, int(round(mwi_ms * fs / 1000.0)))
    return lfilter(np.ones(win, dtype=np.float64) / win, [1.0], sq)


def _regular_peaks_score(mwi_w: np.ndarray) -> float:
    """Count of strong MWI peaks (above p90) weighted by inter-peak regularity (cv < 1).

    Empirically dominant over the raw p95/p50 prominence ratio: noise spikes are peaky but
    aperiodic, so prominence alone picks noisy leads on failure records (I43/I31/I27/I40),
    while heartbeat peaks are both strong and periodic. Measured on 8 hard INCART records,
    a 3 s window picks the oracle or near-oracle lead on every record.
    """
    if len(mwi_w) < 4:
        return 0.0
    thr = float(np.percentile(mwi_w, 90))
    above = mwi_w > thr
    peaks: list[int] = []
    i = 0
    n = len(mwi_w)
    while i < n:
        if above[i]:
            j = i
            best, bi = float(mwi_w[i]), i
            while j < n and above[j]:
                if float(mwi_w[j]) > best:
                    best, bi = float(mwi_w[j]), j
                j += 1
            peaks.append(bi)
            i = j
        else:
            i += 1
    if len(peaks) < 3:
        return 0.0
    rr = np.diff(np.asarray(peaks, dtype=np.float64))
    cv = float(np.std(rr) / (np.mean(rr) + 1e-9))
    return len(peaks) * max(0.0, 1.0 - cv)


def lead_quality_scores(signals: np.ndarray, fs: int = 360, warmup_seconds: float = 3.0) -> np.ndarray:
    """Regular-peak periodicity score per lead over the warmup window. Higher is better.

    signals: (n_samples, n_leads). Uses only samples [0, warmup) — strictly causal.
    """
    n_warm = int(round(warmup_seconds * fs))
    n_leads = signals.shape[1]
    scores = np.zeros(n_leads, dtype=np.float64)
    for ch in range(n_leads):
        sig = np.nan_to_num(signals[:n_warm, ch].astype(np.float64))
        if np.std(sig) < 1e-9:
            scores[ch] = 0.0
            continue
        mwi = _qrs_mwi(sig, fs)
        scores[ch] = _regular_peaks_score(mwi[:n_warm])
    return scores


def detect_qrs_causal_v2(
    raw_signal: np.ndarray,
    fs: int = 360,
    post_samples: int = 18,
    refractory_ms: float = 200.0,
    mwi_ms: float = 150.0,
    refine_back_ms: float = 90.0,
    warmup_seconds: float = 1.5,
    searchback_rr_factor: float = 1.66,
    searchback_thr_frac: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Single-lead strictly causal detection with Pan-Tompkins search-back.

    Same prefix-invariance contract as detect_qrs_causal, plus: when no detection has
    fired for 1.66x the running median RR interval, the effective threshold halves
    until the next detection. Returns (r_peaks, detect_samples, decision_samples, delay_ms).
    """
    from ecg_classifier.data.causal_qrs import CausalQRSResult  # noqa: F401  (kept for API symmetry)

    arr = np.asarray(raw_signal, dtype=np.float64)
    n = arr.shape[0]
    warmup_samples = max(1, int(round(warmup_seconds * fs)))
    if n <= warmup_samples:
        empty = np.empty((0,), dtype=np.int64)
        return empty, empty, empty, np.empty((0,), dtype=np.float64)

    mwi = _qrs_mwi(arr, fs, mwi_ms)
    ecg_filt = causal_bandpass_filter(arr, fs=fs).astype(np.float64)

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
    rr_hist: list[int] = []
    mean_rr = 0.8 * fs

    in_candidate = False
    cand_start = 0
    cand_peak_val = 0.0

    for t in range(warmup_samples, n):
        val = float(mwi[t])
        overdue = (t - last_detect) > searchback_rr_factor * mean_rr
        eff_thr = thr * searchback_thr_frac if overdue else thr
        if not in_candidate:
            if (t - last_detect) >= refrac and val > eff_thr:
                in_candidate = True
                cand_start = t
                cand_peak_val = val
            else:
                if val < thr:
                    npki = 0.05 * val + 0.95 * npki
                    thr = npki + 0.25 * (spki - npki)
        else:
            if val >= cand_peak_val:
                cand_peak_val = val
            if val < cand_peak_val * 0.92 or (t - cand_start) >= peak_confirm_max:
                t_detect = t
                lo = max(0, t_detect - refine_back)
                seg = np.abs(ecg_filt[lo : t_detect + 1])
                r_idx = lo + int(np.argmax(seg))

                if not r_peaks or (r_idx - r_peaks[-1]) >= refrac:
                    r_peaks.append(r_idx)
                    detect_samples.append(t_detect)
                    last_detect = t_detect
                    spki = 0.125 * cand_peak_val + 0.875 * spki
                    if len(r_peaks) > 1:
                        rr_hist.append(r_idx - r_peaks[-2])
                        mean_rr = float(np.median(rr_hist[-8:]))
                else:
                    npki = 0.125 * cand_peak_val + 0.875 * npki
                thr = npki + 0.25 * (spki - npki)
                in_candidate = False

    rp = np.asarray(r_peaks, dtype=np.int64)
    ds = np.asarray(detect_samples, dtype=np.int64)
    dec = np.maximum(ds, rp + int(post_samples))
    delay_ms = (dec - rp).astype(np.float64) / float(fs) * 1000.0
    return rp, ds, dec, delay_ms


def detect_qrs_multilead_causal(
    signals: np.ndarray,
    fs: int = 360,
    post_samples: int = 18,
    warmup_seconds: float = 3.0,
) -> MultiLeadQRSResult:
    """Full strictly prefix-causal multi-lead detection.

    Lead scoring reads ONLY the first `warmup_seconds` — the exact same window during which
    the detector itself emits zero detections — so the emitted detections for every prefix
    of the recording are identical to running the detector on that prefix alone. Measured on INCART failure
    records, a 3 s selection window picks the oracle or near-oracle lead (a 1.5 s window
    is too short to estimate inter-peak regularity).
    """
    sigs = np.asarray(signals, dtype=np.float64)
    if sigs.ndim == 1:
        sigs = sigs[:, None]
    scores = lead_quality_scores(sigs, fs=fs, warmup_seconds=warmup_seconds)
    best = int(np.argmax(scores))
    rp, ds, dec, delay = detect_qrs_causal_v2(
        sigs[:, best], fs=fs, post_samples=post_samples, warmup_seconds=warmup_seconds
    )
    return MultiLeadQRSResult(
        r_peaks=rp,
        detect_samples=ds,
        decision_samples=dec,
        delay_ms=delay,
        selected_lead=best,
        lead_scores=scores,
    )


def merge_detection_streams_causal(
    peaks_a: np.ndarray,
    peaks_b: np.ndarray,
    detect_a: np.ndarray,
    detect_b: np.ndarray,
    merge_gap_samples: int = 80,
) -> tuple[np.ndarray, np.ndarray]:
    """First-wins causal merge of two detection streams.

    Emit the first detection immediately; suppress any detection in the other stream that
    fires within `merge_gap_samples` of an already-emitted detection. Exactly implementable
    online with zero added latency — no offline peeking — which is why positions come from
    the first firing lead rather than a cluster consensus.
    """
    events = sorted(
        [(int(d), 0, i) for i, d in enumerate(detect_a)] + [(int(d), 1, i) for i, d in enumerate(detect_b)],
        key=lambda e: e[0],
    )
    out_peaks: list[int] = []
    out_detect: list[int] = []
    last_emit = -10**9
    for d, src, i in events:
        if d - last_emit <= merge_gap_samples:
            continue
        peak = int(peaks_a[i]) if src == 0 else int(peaks_b[i])
        out_peaks.append(peak)
        out_detect.append(int(d))
        last_emit = int(d)
    return np.asarray(out_peaks, dtype=np.int64), np.asarray(out_detect, dtype=np.int64)


def detect_qrs_union_causal(
    signals: np.ndarray,
    fs: int = 360,
    post_samples: int = 18,
    warmup_seconds: float = 3.0,
    merge_gap_ms: float = 222.0,
    n_voting: int = 2,
) -> MultiLeadQRSResult:
    """Union detection over the top-`n_voting` warmup-scored leads with first-wins merging.

    Empirical basis: precision of the single-lead v2 detector is 99-100% on most records, so
    the union imports little noise while recovering amplitude-modulated misses — measured on
    failure records: 201 recall 74->93%, 114 84->99%, I14 69->99.9%, I02 92->99.9%. The cost
    is precision on noise-spike records (203: fp 17->199), an end-to-end tradeoff scored by
    the joint evaluation, since artifact detections lack ectopic morphology downstream.
    """
    sigs = np.asarray(signals, dtype=np.float64)
    if sigs.ndim == 1:
        sigs = sigs[:, None]
    scores = lead_quality_scores(sigs, fs=fs, warmup_seconds=warmup_seconds)
    order = np.argsort(scores)[::-1]
    top = order[: max(1, min(n_voting, sigs.shape[1]))]

    per_lead = []
    for ch in top:
        rp, ds, dec, delay = detect_qrs_causal_v2(sigs[:, ch], fs=fs, post_samples=post_samples, warmup_seconds=warmup_seconds)
        per_lead.append((rp, ds))

    if len(per_lead) == 1:
        rp, ds = per_lead[0]
    else:
        gap = int(round(merge_gap_ms * fs / 1000.0))
        rp, ds = merge_detection_streams_causal(per_lead[0][0], per_lead[1][0], per_lead[0][1], per_lead[1][1], gap)

    dec = np.maximum(ds, rp + int(post_samples))
    delay = (dec - rp).astype(np.float64) / float(fs) * 1000.0
    return MultiLeadQRSResult(
        r_peaks=rp,
        detect_samples=ds,
        decision_samples=dec,
        delay_ms=delay,
        selected_lead=int(top[0]),
        lead_scores=scores,
    )
