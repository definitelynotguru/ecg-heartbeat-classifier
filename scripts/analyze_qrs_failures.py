"""Empirical failure analysis of the causal QRS detector across databases.

For each record: resample to 360 Hz, run the causal detection chain, match against
reference annotations, and for every missed (FN) reference beat measure:
  - the local MWI maximum within +-80 ms of the reference peak
  - the instantaneous adaptive threshold at that time
  - whether the miss is amplitude-driven (peak below threshold), refractory-driven
    (too close to previous detection), or morphology-driven (no local peak at all)

Outputs per-DB summary stats + a JSON artifact for downstream experiments.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import wfdb
from scipy.signal import butter, lfilter, sosfilt, sosfilt_zi

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ecg_classifier.data.causal_qrs import detect_qrs_causal, match_detected_to_reference
from ecg_classifier.data.preprocessing import causal_bandpass_filter
from ecg_classifier.data.streaming import causal_resample_linear



def traced_detection(arr: np.ndarray, fs: int = 360):
    """Copy of the causal detection chain that also exposes the mwi signal and threshold trajectory."""
    arr = np.asarray(arr, dtype=np.float64)
    nyq = 0.5 * fs
    sos_qrs = butter(2, [5.0 / nyq, 15.0 / nyq], btype="bandpass", output="sos")
    zi = sosfilt_zi(sos_qrs) * arr[0]
    qrs_bp, _ = sosfilt(sos_qrs, arr, zi=zi)
    diff = np.empty_like(qrs_bp)
    diff[0] = 0.0
    diff[1:] = qrs_bp[1:] - qrs_bp[:-1]
    sq = diff * diff
    win = int(round(150.0 * fs / 1000.0))
    mwi = lfilter(np.ones(win) / win, [1.0], sq)

    # replay the state machine, tracking thr
    warmup = int(round(1.5 * fs))
    init_max = float(np.max(mwi[:warmup]))
    spki = 0.5 * max(init_max, 1e-8)
    npki = 0.1 * max(init_max, 1e-8)
    thr = npki + 0.25 * (spki - npki)
    thr_trace = np.zeros(len(arr))
    refrac = int(round(200.0 * fs / 1000.0))
    peak_confirm_max = int(round(50.0 * fs / 1000.0))
    last_detect = -refrac - 1
    in_cand = False
    cand_start = 0
    cand_peak_val = 0.0
    r_peaks: list[int] = []
    det_samples: list[int] = []
    ecg_filt = causal_bandpass_filter(arr, fs=fs).astype(np.float64)
    refine_back = int(round(90.0 * fs / 1000.0))

    for t in range(warmup, len(arr)):
        thr_trace[t] = thr
        val = float(mwi[t])
        if not in_cand:
            if (t - last_detect) >= refrac and val > thr:
                in_cand = True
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
                    det_samples.append(t_detect)
                    last_detect = t_detect
                    spki = 0.125 * cand_peak_val + 0.875 * spki
                else:
                    npki = 0.125 * cand_peak_val + 0.875 * npki
                thr = npki + 0.25 * (spki - npki)
                in_cand = False
    thr_trace[:warmup] = thr_trace[warmup] if len(arr) > warmup else thr
    return mwi, thr_trace, np.asarray(r_peaks), np.asarray(det_samples)


def analyze_record(rec_path: str, fs_orig: int) -> dict:
    rec = wfdb.rdrecord(rec_path)
    priority = ["MLII", "II", "V5", "V2", "V1", "V4"]
    lead = next((rec.sig_name.index(x) for x in priority if x in rec.sig_name), 0)
    sig = np.nan_to_num(rec.p_signal[:, lead].astype(np.float64))
    ann = wfdb.rdann(rec_path, "atr")
    ref = ann.sample.astype(np.int64)

    # resample signal + peaks to 360
    sig360, ref360 = causal_resample_linear(sig, ref, fs_orig, 360)
    ref360 = ref360[ref360 < len(sig360)]

    qrs = detect_qrs_causal(sig360, fs=360)
    mwi, thr, det, det_s = traced_detection(sig360, fs=360)

    m_det, m_ref, tp, fp, fn = match_detected_to_reference(qrs.r_peaks, ref360, tolerance_samples=54)

    # failure classification
    matched_refs = set(m_ref.tolist())
    fn_info = {"amplitude": 0, "refractory": 0, "no_peak": 0, "ratios": []}
    refrac = int(round(200.0 * 360 / 1000.0))
    search = int(round(80e-3 * 360))
    for j in range(len(ref360)):
        if j in matched_refs:
            continue
        r = int(ref360[j])
        lo, hi = max(0, r - search), min(len(mwi), r + search)
        local_max = float(np.max(mwi[lo:hi])) if hi > lo else 0.0
        thr_at = float(thr[min(r, len(thr) - 1)])
        ratio = local_max / max(thr_at, 1e-12)
        fn_info["ratios"].append(ratio)
        # refractory: a detection exists within < refrac before this ref peak
        prior_det = qrs.r_peaks[qrs.r_peaks < r]
        if len(prior_det) and (r - int(prior_det[-1])) < refrac:
            fn_info["refractory"] += 1
        elif local_max < 0.5 * thr_at:
            fn_info["no_peak"] += 1
        else:
            fn_info["amplitude"] += 1

    return {
        "record": Path(rec_path).name,
        "n_ref": int(len(ref360)),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "recall": tp / max(tp + fn, 1),
        "precision": tp / max(tp + fp, 1),
        "fn_amplitude": fn_info["amplitude"],
        "fn_refractory": fn_info["refractory"],
        "fn_no_peak": fn_info["no_peak"],
        "fn_ratio_median": float(np.median(fn_info["ratios"])) if fn_info["ratios"] else None,
    }


def run_db(db_dir: Path, fs_orig: int, max_records: int | None = None) -> list[dict]:
    heas = sorted(db_dir.glob("*.hea"))
    if max_records:
        heas = heas[:max_records]
    out = []
    for h in heas:
        path = str(h.with_suffix(""))
        try:
            out.append(analyze_record(path, fs_orig))
        except Exception as e:  # noqa: BLE001
            print(f"  skip {h.name}: {e}")
    return out


def summarize(rows: list[dict], name: str) -> dict:
    agg = {
        "db": name,
        "records": len(rows),
        "tp": sum(r["tp"] for r in rows),
        "fp": sum(r["fp"] for r in rows),
        "fn": sum(r["fn"] for r in rows),
        "fn_amplitude": sum(r["fn_amplitude"] for r in rows),
        "fn_refractory": sum(r["fn_refractory"] for r in rows),
        "fn_no_peak": sum(r["fn_no_peak"] for r in rows),
    }
    agg["recall"] = agg["tp"] / max(agg["tp"] + agg["fn"], 1)
    agg["precision"] = agg["tp"] / max(agg["tp"] + agg["fp"], 1)
    tot_fn = max(agg["fn"], 1)
    print(f"\n=== {name}: recall {agg['recall']*100:.1f}% precision {agg['precision']*100:.1f}% "
          f"(TP {agg['tp']} FP {agg['fp']} FN {agg['fn']})")
    print(f"  FN breakdown: amplitude {agg['fn_amplitude']} ({agg['fn_amplitude']/tot_fn*100:.0f}%), "
          f"refractory {agg['fn_refractory']} ({agg['fn_refractory']/tot_fn*100:.0f}%), "
          f"no_peak {agg['fn_no_peak']} ({agg['fn_no_peak']/tot_fn*100:.0f}%)")
    worst = sorted(rows, key=lambda r: r["recall"])[:5]
    for w in worst:
        print(f"  worst: {w['record']} recall {w['recall']*100:.0f}% (fn {w['fn']}/{w['n_ref']}, "
              f"amp {w['fn_amplitude']} refr {w['fn_refractory']} nopeak {w['fn_no_peak']}, "
              f"ratio_med {w['fn_ratio_median']})")
    return agg


def main() -> None:
    results = {}
    mit = run_db(ROOT / "data" / "raw" / "mitdb", 360)
    results["mitdb"] = summarize(mit, "MIT-BIH (360Hz native)")
    incart = run_db(ROOT / "data" / "raw" / "incartdb", 257)
    results["incart"] = summarize(incart, "INCART (257Hz resampled)")

    out = ROOT / "artifacts" / "qrs_failure_analysis.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
