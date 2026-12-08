"""Wave 7: end-to-end engine-level noise stress test.

Noise is injected into the RAW signal (the physically correct injection point: before
filtering, detection, windowing) and the full dependency-free C++ streaming engine
(causal resample -> causal filters -> causal QRS detection -> causal features ->
SphygmosNet inference) is run as a black box via its binary.

Metrics per config: detection recall/precision (EC57 +-150ms), matched-beat classification
macro F1, and joint event-level per-class TP/FP/FN (missed reference = FN, spurious
detection = FP counted in its predicted class).

Usage: python scripts/wave7_e2e_noise_eval.py [--records 200 232 213 233] [--snr 12 6 0]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import wfdb

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ecg_classifier.data.annotations import map_symbol_to_aami  # noqa: E402
from ecg_classifier.data.causal_qrs import match_detected_to_reference  # noqa: E402

AAMI_CLASS_TO_INDEX = {"N": 0, "S": 1, "V": 2, "F": 3}
BIN = ROOT / "cpp" / "sphygmos-stream"
def _weights_arg() -> str:
    """3-seed streaming ensemble when all exports exist (the shipped deployment artifact), else single."""
    seeds = [ROOT / "assets" / "exported" / f"sphygmos_stream_s{s}" for s in (42, 43, 44)]
    if all((p.parent / (p.name + ".bin")).exists() for p in seeds):
        return ",".join(str(p) for p in seeds)
    return str(ROOT / "assets" / "exported" / "sphygmos_stream")
NOISE_TYPES = ["bw", "em", "ma"]


def load_noise(nt: str) -> np.ndarray:
    rec = wfdb.rdrecord(str(ROOT / "data" / "raw" / "nstdb" / nt))
    return np.asarray(rec.p_signal[:, 0], dtype=np.float64)


def add_noise_to_raw(sig: np.ndarray, noise: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    """sig: (n, leads). Independent random noise segment per lead, scaled to SNR vs signal power."""
    out = sig.copy()
    n = len(sig)
    p_sig = np.mean(sig**2) + 1e-12
    for ch in range(sig.shape[1]):
        start = int(rng.integers(0, len(noise) - n - 1)) if len(noise) > n else 0
        seg = noise[start:start + n]
        if len(seg) < n:
            seg = np.tile(noise, int(np.ceil(n / len(noise))))[:n]
        p_noise = np.mean(seg**2) + 1e-12
        scale = np.sqrt(p_sig / ((10.0 ** (snr_db / 10.0)) * p_noise))
        out[:, ch] += scale * seg
    return out


def run_engine(sig: np.ndarray, fs: float, workdir: Path, tag: str) -> np.ndarray:
    """Write fp32 sample-major interleaved, run binary, return parsed CSV rows as ndarray."""
    raw_path = workdir / f"{tag}.f32"
    out_csv = workdir / f"{tag}.csv"
    sig.astype("<f4").tofile(raw_path)
    cmd = [
        str(BIN), "--weights", _weights_arg(), "--raw-input", str(raw_path),
        "--raw-fs", str(int(fs)), "--raw-leads", str(sig.shape[1]), "--out", str(out_csv), "--quiet",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if proc.returncode != 0:
        raise RuntimeError(f"engine failed: {proc.stderr[-500:]}")
    rows = []
    for line in out_csv.read_text().splitlines():
        if not line or line.startswith("beat_idx"):
            continue
        parts = line.split(",")
        rows.append((int(parts[1]), int(parts[4])))  # r_peak, pred_idx
    return np.asarray(rows, dtype=np.int64) if rows else np.zeros((0, 2), dtype=np.int64)


def evaluate_record(rec_id: str, noise_cfgs: list[tuple[str, float]], rng: np.random.Generator, workdir: Path) -> dict:
    rec = wfdb.rdrecord(str(ROOT / "data" / "raw" / "mitdb" / rec_id))
    ann = wfdb.rdann(str(ROOT / "data" / "raw" / "mitdb" / rec_id), "atr")
    fs = float(rec.fs)
    sig = np.asarray(rec.p_signal, dtype=np.float64)
    if sig.ndim == 1:
        sig = sig[:, None]

    ref_peaks, ref_labels = [], []
    for s, sym in zip(ann.sample, ann.symbol):
        cls = map_symbol_to_aami(str(sym))
        if cls is not None and cls in AAMI_CLASS_TO_INDEX:
            ref_peaks.append(int(round(s * 360.0 / fs)))
            ref_labels.append(AAMI_CLASS_TO_INDEX[cls])
    ref_peaks = np.asarray(ref_peaks, dtype=np.int64)
    ref_labels = np.asarray(ref_labels, dtype=np.int64)

    noise_bank = {nt: load_noise(nt) for nt in NOISE_TYPES}
    results = {}

    for tag, nt, snr in noise_cfgs:
        if nt == "clean":
            noisy = sig
        else:
            noisy = add_noise_to_raw(sig, noise_bank[nt], snr, rng)
        det = run_engine(noisy, fs, workdir, f"{rec_id}_{tag}")
        det_peaks = det[:, 0] if len(det) else np.array([], dtype=np.int64)
        det_preds = det[:, 1] if len(det) else np.array([], dtype=np.int64)

        m_det, m_ref, tp, fp, fn = match_detected_to_reference(det_peaks, ref_peaks, tolerance_samples=54)

        joint_tp = [0, 0, 0, 0]; joint_fp = [0, 0, 0, 0]; joint_fn = [0, 0, 0, 0]
        matched_det_set = set(m_det.tolist())
        matched_ref_set = set(m_ref.tolist())
        for d_idx in range(len(det_peaks)):
            if d_idx not in matched_det_set:
                joint_fp[int(det_preds[d_idx])] += 1
        for r_idx, r_cls in enumerate(ref_labels):
            if r_idx not in matched_ref_set:
                joint_fn[int(r_cls)] += 1
        yt, yp = [], []
        for d_i, r_i in zip(m_det, m_ref):
            c_ref = int(ref_labels[r_i]); c_pred = int(det_preds[d_i])
            yt.append(c_ref); yp.append(c_pred)
            if c_ref == c_pred:
                joint_tp[c_ref] += 1
            else:
                joint_fn[c_ref] += 1
                joint_fp[c_pred] += 1

        mf1 = 0.0
        if yt:
            from ecg_classifier.evaluation.metrics import compute_classification_metrics
            mf1 = float(compute_classification_metrics(np.asarray(yt), np.asarray(yp))["overall"]["macro_f1"])

        names = ("N", "S", "V", "F")
        joint_f1 = {}
        for i, nm in enumerate(names):
            p = joint_tp[i] / max(joint_tp[i] + joint_fp[i], 1)
            r = joint_tp[i] / max(joint_tp[i] + joint_fn[i], 1)
            joint_f1[nm] = float(2 * p * r / max(p + r, 1e-12)) if (p + r) > 0 else 0.0
        results[tag] = {
            "det_recall": float(tp / max(tp + fn, 1)),
            "det_precision": float(tp / max(tp + fp, 1)),
            "n_detected": int(len(det_peaks)),
            "n_reference": int(len(ref_peaks)),
            "matched_mf1": mf1,
            "joint_macro_f1": float(np.mean(list(joint_f1.values()))),
            "joint_per_class_f1": joint_f1,
        }
        print(f"  {rec_id} {tag}: detR={results[tag]['det_recall']:.3f} detP={results[tag]['det_precision']:.3f} "
              f"matchedMF1={mf1:.3f} jointMF1={results[tag]['joint_macro_f1']:.3f}", flush=True)
    return results


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", nargs="+", default=["200", "232", "213", "233"])
    ap.add_argument("--snr", nargs="+", type=float, default=[12, 0, -6])
    ap.add_argument("--out", default="artifacts/metrics/wave7_e2e_noise_eval.json")
    args = ap.parse_args()

    if not BIN.exists():
        print(f"engine binary missing: {BIN} (run make -C cpp)")
        return 1

    rng = np.random.default_rng(42)
    noise_cfgs = [("clean", "clean", 0.0)]
    for nt in NOISE_TYPES:
        for snr in args.snr:
            noise_cfgs.append((f"{nt}_{int(snr)}dB", nt, snr))

    all_results: dict = {"records": {}, "snr_levels": args.snr}
    with tempfile.TemporaryDirectory() as td:
        workdir = Path(td)
        for rec_id in args.records:
            print(f"record {rec_id}:", flush=True)
            all_results["records"][rec_id] = evaluate_record(rec_id, noise_cfgs, rng, workdir)

    # aggregate across records
    agg: dict = {}
    for rec_id, res in all_results["records"].items():
        for tag, r in res.items():
            a = agg.setdefault(tag, {"det_tp_weighted_recall": [], "joint_macro_f1": [], "matched_mf1": []})
            a["det_tp_weighted_recall"].append(r["det_recall"])
            a["joint_macro_f1"].append(r["joint_macro_f1"])
            a["matched_mf1"].append(r["matched_mf1"])
    summary = {tag: {k: float(np.mean(v)) for k, v in a.items()} for tag, a in agg.items()}
    all_results["aggregate_mean_over_records"] = summary

    out = ROOT / args.out
    out.write_text(json.dumps(all_results, indent=2))
    print(f"\nwrote {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
