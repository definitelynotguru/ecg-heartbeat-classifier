"""Full-database benchmark: baseline single-lead causal QRS vs v2 multilead+searchback."""
import json
import sys
from pathlib import Path

import numpy as np
import wfdb

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ecg_classifier.data.causal_qrs import match_detected_to_reference
from ecg_classifier.data.multilead_qrs import detect_qrs_multilead_causal
from ecg_classifier.data.streaming import causal_resample_linear


def bench_record(rec_path: str, fs_orig: int) -> dict:
    rec = wfdb.rdrecord(rec_path)
    ann = wfdb.rdann(rec_path, "atr")
    ref = ann.sample.astype(np.int64)
    sigs = []
    ref360 = None
    for ch in range(rec.p_signal.shape[1]):
        sig = np.nan_to_num(rec.p_signal[:, ch].astype(np.float64))
        s360, r360 = causal_resample_linear(sig, ref, fs_orig, 360)
        sigs.append(s360)
        ref360 = r360
    mat = np.stack(sigs, axis=1)
    res = detect_qrs_multilead_causal(mat, fs=360)
    _, _, tp, fp, fn = match_detected_to_reference(res.r_peaks, ref360, tolerance_samples=54)
    return {
        "record": Path(rec_path).name,
        "tp": tp, "fp": fp, "fn": fn,
        "selected_lead": rec.sig_name[res.selected_lead],
        "p95_delay_ms": float(np.percentile(res.delay_ms, 95)) if len(res.delay_ms) else None,
    }


def run(db: str, fs: int) -> dict:
    rows = []
    for h in sorted((ROOT / "data" / "raw" / db).glob("*.hea")):
        try:
            rows.append(bench_record(str(h.with_suffix("")), fs))
        except Exception as e:  # noqa: BLE001
            print(f"skip {h.name}: {e}", flush=True)
        print(f"done {db}/{h.stem}", flush=True)
    tp = sum(r["tp"] for r in rows)
    fp = sum(r["fp"] for r in rows)
    fn = sum(r["fn"] for r in rows)
    return {
        "records": rows,
        "recall": tp / max(tp + fn, 1),
        "precision": tp / max(tp + fp, 1),
        "tp": tp, "fp": fp, "fn": fn,
    }


def main() -> None:
    out = {}
    out["mitdb"] = run("mitdb", 360)
    print(f"MIT-BIH multilead+v2: recall {out['mitdb']['recall']*100:.2f}% precision {out['mitdb']['precision']*100:.2f}%")
    out["incartdb"] = run("incartdb", 257)
    print(f"INCART multilead+v2: recall {out['incartdb']['recall']*100:.2f}% precision {out['incartdb']['precision']*100:.2f}%")
    (ROOT / "artifacts").mkdir(exist_ok=True)
    (ROOT / "artifacts" / "multilead_qrs_benchmark.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
