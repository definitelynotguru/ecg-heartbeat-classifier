"""Cache multilead v2 QRS detections for all evaluation records (detection is the compute
bottleneck in joint event-level evaluation; caching lets downstream classifier evals rerun instantly).

Saves per-record npz: detected r_peaks (360 Hz), detect/decision samples, reference peaks (360 Hz),
reference symbols, selected lead index/name, delay stats.
"""
import sys
from pathlib import Path

import numpy as np
import wfdb

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ecg_classifier.data.multilead_qrs import detect_qrs_multilead_causal
from ecg_classifier.data.streaming import causal_resample_linear

OUT = ROOT / "artifacts" / "detection_cache"
OUT.mkdir(parents=True, exist_ok=True)

# evaluation cohorts: MIT-BIH DS2 test records + full INCART
DS2_RECORDS = "200,201,202,203,205,207,208,209,210,212,213,214,215,217,219,220,221,222,223,228,230,231,232,233,234"


def cache_record(db: str, recname: str, fs_orig: int) -> None:
    out_path = OUT / f"{db}_{recname}.npz"
    if out_path.exists():
        print(f"skip {db}/{recname}", flush=True)
        return
    path = str(ROOT / "data" / "raw" / db / recname)
    rec = wfdb.rdrecord(path)
    ann = wfdb.rdann(path, "atr")
    ref = ann.sample.astype(np.int64)
    sym = np.array(ann.symbol)
    sigs = []
    ref360 = None
    for ch in range(rec.p_signal.shape[1]):
        sig = np.nan_to_num(rec.p_signal[:, ch].astype(np.float64))
        s360, r360 = causal_resample_linear(sig, ref, fs_orig, 360)
        sigs.append(s360)
        ref360 = r360
    mat = np.stack(sigs, axis=1)
    res = detect_qrs_multilead_causal(mat, fs=360)
    np.savez_compressed(
        out_path,
        r_peaks=res.r_peaks,
        detect_samples=res.detect_samples,
        decision_samples=res.decision_samples,
        delay_ms=res.delay_ms,
        selected_lead=np.int64(res.selected_lead),
        lead_scores=res.lead_scores,
        lead_names=np.array(rec.sig_name),
        ref_peaks=ref360,
        ref_symbols=sym,
    )
    print(f"done {db}/{recname} lead={rec.sig_name[res.selected_lead]} det={len(res.r_peaks)} ref={len(ref360)}", flush=True)


def cache_annotations_only(db: str, recname: str, fs_orig: int) -> None:
    """Fast path: store ONLY reference annotations + record metadata (joint eval computes
    detection outputs from the C++ binary itself). Used for EDB where python detection would be slow."""
    out_path = OUT / f"{db}_{recname}.npz"
    if out_path.exists():
        print(f"skip {db}/{recname}", flush=True)
        return
    path = str(ROOT / "data" / "raw" / db / recname)
    rec = wfdb.rdrecord(path)
    ann = wfdb.rdann(path, "atr")
    ref = ann.sample.astype(np.int64)
    sym = np.array(ann.symbol)
    ref360 = np.clip(np.rint(ref.astype(np.float64) * 360.0 / fs_orig).astype(np.int64), 0, 2**31)
    np.savez_compressed(
        out_path,
        ref_peaks=ref360,
        ref_symbols=sym,
        selected_lead=np.int64(0),
        lead_names=np.array(rec.sig_name),
    )
    print(f"ann-cached {db}/{recname} ref={len(ref360)}", flush=True)


def main() -> None:
    import sys as _sys

    if len(_sys.argv) > 1 and _sys.argv[1] == "--annotations-only":
        for h in sorted((ROOT / "data" / "raw" / "edb").glob("*.hea")):
            cache_annotations_only("edb", h.stem, 250)
        print("annotation cache complete", flush=True)
        return
    for recname in DS2_RECORDS.split(","):
        cache_record("mitdb", recname, 360)
    for h in sorted((ROOT / "data" / "raw" / "incartdb").glob("*.hea")):
        cache_record("incartdb", h.stem, 257)
    print("cache complete", flush=True)


if __name__ == "__main__":
    main()
