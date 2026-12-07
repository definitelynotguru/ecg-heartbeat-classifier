"""Wave 6.5: End-to-end joint system evaluation driven by the C++ streaming engine.

For every evaluation record this runs the COMPLETE deployed system — WFDB raw signal in,
per-beat classifications out, all strictly causal, all in C++ — then scores the output:

  - detection recall/precision (EC57 matching)
  - matched classification metrics (conditional on detection, per wave-5 convention)
  - joint event-level metrics: matched pairs with wrong class count as FN(true)+FP(pred),
    unmatched detections count as FP(pred), unmatched reference beats as FN(true)
  - episode-based alarm metrics on the asynchronous detected-vs-reference sequences
  - decision latency including the causal resampling buffer (1000/orig_fs ms)

Usage:
  python scripts/evaluate_joint_system.py --weights <prefix> --out results.json [--cohorts mitdb incartdb]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ecg_classifier.evaluation.episode_metrics import compute_episode_metrics_async
from ecg_classifier.evaluation.metrics import compute_classification_metrics

AAMI_MAP = {"N": 0, "L": 0, "R": 0, "e": 0, "j": 0, "S": 1, "A": 1, "a": 1, "J": 1, "V": 2, "E": 2, "F": 3}

# WFDB symbols that denote actual heartbeats (vs non-beat markers: + ~ " ! | x s T etc.)
BEAT_SYMBOLS = frozenset("NLRBAaJSVrFejnE/fQ")
DS2_RECORDS = "200,201,202,203,205,207,208,209,210,212,213,214,215,217,219,220,221,222,223,228,230,231,232,233,234".split(",")
CACHE = ROOT / "artifacts" / "detection_cache"


def run_record(binary: Path, weights: str, db: str, recname: str, workdir: Path, use_union: bool = False) -> dict:
    cache_file = CACHE / f"{db}_{recname}.npz"
    z = np.load(cache_file, allow_pickle=True)
    ref_peaks_all = z["ref_peaks"]
    ref_symbols_all = [str(sym) for sym in z["ref_symbols"]]
    beat_mask = np.asarray([sym in BEAT_SYMBOLS for sym in ref_symbols_all], dtype=bool)
    ref_peaks = ref_peaks_all[beat_mask]
    ref_symbols = [sym for sym, keep in zip(ref_symbols_all, beat_mask) if keep]

    record_path = str(ROOT / "data" / "raw" / db / recname)
    csv_path = workdir / f"{db}_{recname}.csv"
    cmd = [str(binary), "--weights", weights, "--record", record_path, "--out", str(csv_path), "--quiet"]
    if use_union:
        cmd.append("--union")
    res = subprocess.run(cmd,
        capture_output=True,
        text=True,
        timeout=600,
    )
    if res.returncode != 0:
        raise RuntimeError(f"stream failed on {db}/{recname}: {res.stderr[-500:]}")

    rows = []
    for line in csv_path.read_text().strip().splitlines()[1:]:
        parts = line.split(",")
        rows.append(parts)
    det_peaks = np.asarray([int(r[1]) for r in rows], dtype=np.int64)
    preds = np.asarray([int(r[4]) for r in rows], dtype=np.int64)
    probs = np.asarray([[float(v) for v in r[5:9]] for r in rows], dtype=np.float64)
    infer_ms = np.asarray([float(r[9]) for r in rows], dtype=np.float64)
    decision_samples = np.asarray([int(r[3]) for r in rows], dtype=np.int64)

    # reference true classes in AAMI 4-class space (drop unmappable beats)
    ref_true = np.asarray([AAMI_MAP.get(s, -1) for s in ref_symbols], dtype=np.int64)

    delay_ms = (decision_samples - det_peaks).astype(np.float64) / 360.0 * 1000.0
    return {
        "record": recname,
        "db": db,
        "delay_ms": delay_ms,
        "det_peaks": det_peaks,
        "preds": preds,
        "probs": probs,
        "infer_ms": infer_ms,
        "decision_samples": decision_samples,
        "ref_peaks": ref_peaks.astype(np.int64),
        "ref_true": ref_true,
        "selected_lead": int(z["selected_lead"]),
        "stderr": res.stderr.strip(),
    }


def greedy_match(det: np.ndarray, ref: np.ndarray, tol: int = 54):
    i, j = 0, 0
    pairs = []
    while i < len(det) and j < len(ref):
        diff = int(det[i]) - int(ref[j])
        if abs(diff) <= tol:
            pairs.append((i, j))
            i += 1
            j += 1
        elif diff < -tol:
            i += 1
        else:
            j += 1
    return pairs


def evaluate_cohort(records: list[dict], name: str, orig_fs: int) -> dict:
    det_tp = det_fp = det_fn = 0
    joint_tp = np.zeros(4, dtype=np.int64)
    joint_fp = np.zeros(4, dtype=np.int64)
    joint_fn = np.zeros(4, dtype=np.int64)
    m_ytrue: list[int] = []
    m_ypred: list[int] = []
    m_probs: list[np.ndarray] = []
    all_infer: list[np.ndarray] = []
    all_delay: list[np.ndarray] = []
    # async episode inputs
    ep_yt: list[int] = []
    ep_pt: list[int] = []
    ep_rt: list[str] = []
    ep_yp: list[int] = []
    ep_pp: list[int] = []
    ep_rp: list[str] = []

    for rec in records:
        pairs = greedy_match(rec["det_peaks"], rec["ref_peaks"], 54)
        matched_det = {p[0] for p in pairs}
        matched_ref = {p[1] for p in pairs}
        det_tp += len(pairs)
        det_fp += len(rec["det_peaks"]) - len(pairs)
        det_fn += len(rec["ref_peaks"]) - len(pairs)

        for di, rj in pairs:
            t = int(rec["ref_true"][rj])
            if t < 0:
                continue  # unmappable annotation class
            p = int(rec["preds"][di])
            m_ytrue.append(t)
            m_ypred.append(p)
            m_probs.append(rec["probs"][di])
            if t == p:
                joint_tp[t] += 1
            else:
                joint_fn[t] += 1
                joint_fp[p] += 1
        for di in range(len(rec["det_peaks"])):
            if di not in matched_det:
                joint_fp[int(rec["preds"][di])] += 1
        for rj in range(len(rec["ref_peaks"])):
            if rj not in matched_ref and int(rec["ref_true"][rj]) >= 0:
                joint_fn[int(rec["ref_true"][rj])] += 1

        all_infer.append(rec["infer_ms"])
        all_delay.append(rec["delay_ms"])
        valid = rec["ref_true"] >= 0
        ep_yt.extend(int(x) for x in rec["ref_true"][valid])
        ep_pt.extend(int(x) for x in rec["ref_peaks"][valid])
        ep_rt.extend([f'{rec["db"]}/{rec["record"]}'] * int(np.sum(valid)))
        ep_yp.extend(int(x) for x in rec["preds"])
        ep_pp.extend(int(x) for x in rec["det_peaks"])
        ep_rp.extend([f'{rec["db"]}/{rec["record"]}'] * len(rec["preds"]))

    # detection
    det_recall = det_tp / max(det_tp + det_fn, 1)
    det_prec = det_tp / max(det_tp + det_fp, 1)

    # matched classification
    cls = compute_classification_metrics(np.asarray(m_ytrue), np.asarray(m_ypred))
    overall = cls.get("overall", {})
    macro_f1 = overall.get("macro_f1", overall.get("macro avg f1", 0.0))
    mcc = overall.get("mcc", 0.0)

    # joint event-level
    per_class = {}
    f1s = []
    for c, cname in enumerate(["N", "S", "V", "F"]):
        tp, fp, fn = int(joint_tp[c]), int(joint_fp[c]), int(joint_fn[c])
        prec = tp / max(tp + fp, 1)
        rec_ = tp / max(tp + fn, 1)
        f1 = 2 * prec * rec_ / max(prec + rec_, 1e-9)
        per_class[cname] = {"tp": tp, "fp": fp, "fn": fn, "precision": prec, "recall": rec_, "f1": f1}
        f1s.append(f1)

    episodes = compute_episode_metrics_async(
        np.asarray(ep_yt), np.asarray(ep_pt), np.asarray(ep_yp), np.asarray(ep_pp),
        np.asarray(ep_rt), np.asarray(ep_rp), min_run=3,
    )

    infer = np.concatenate(all_infer) if all_infer else np.zeros(1)
    delay = np.concatenate(all_delay) if all_delay else np.zeros(1)
    resample_buffer_ms = 1000.0 / orig_fs
    return {
        "cohort": name,
        "records": len(records),
        "detection": {"recall": det_recall, "precision": det_prec, "tp": det_tp, "fp": det_fp, "fn": det_fn},
        "matched_classification": {
            "macro_f1": float(macro_f1),
            "mcc": float(mcc),
            "n": len(m_ytrue),
        },
        "joint_event_level": {
            "macro_f1": float(np.mean(f1s)),
            "per_class": per_class,
        },
        "episodes": episodes["classes"],
        "latency_ms": {
            "infer_p50": float(np.percentile(infer, 50)),
            "infer_p95": float(np.percentile(infer, 95)),
            "qrs_decision_p50": float(np.percentile(delay, 50)),
            "qrs_decision_p95": float(np.percentile(delay, 95)),
            "resample_buffer_ms": float(resample_buffer_ms),
            "end_to_end_p95": float(np.percentile(delay, 95) + np.percentile(infer, 95) + resample_buffer_ms),
        },
    }


def compile_binary(workdir: Path) -> Path:
    import platform

    binary = workdir / "sphygmos-stream"
    cpp = ROOT / "cpp"
    cmd = ["c++", "-O3", "-std=c++17", "-I", str(cpp)]
    if platform.system() == "Darwin":
        cmd += ["-march=native", "-DSPHYG_USE_ACCELERATE", "-framework", "Accelerate"]
    cmd += [
        str(cpp / "wfdb.cpp"), str(cpp / "dsp.cpp"), str(cpp / "qrs.cpp"),
        str(cpp / "features.cpp"), str(cpp / "sphygmos_runtime.cpp"), str(cpp / "sphygmos_stream.cpp"),
        "-o", str(binary),
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    return binary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True, help="exported weights prefix (no extension)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cohorts", nargs="+", default=["mitdb", "incartdb"])
    ap.add_argument("--max-records", type=int, default=0)
    ap.add_argument("--union", action="store_true", help="use union multi-lead detection instead of single best lead")
    ap.add_argument("--workers", type=int, default=8, help="parallel record workers (subprocess-bound)")
    args = ap.parse_args()

    workdir = Path(tempfile.mkdtemp(prefix="joint_eval_"))
    binary = compile_binary(workdir)

    cohorts: dict[str, list[tuple[str, str, int]]] = {
        "mitdb": [("mitdb", r, 360) for r in DS2_RECORDS],
        "incartdb": [("incartdb", h.stem, 257) for h in sorted((ROOT / "data" / "raw" / "incartdb").glob("*.hea"))],
        "edb": [("edb", h.stem, 250) for h in sorted((ROOT / "data" / "raw" / "edb").glob("*.hea"))],
    }

    out = {"detection_mode": "union" if args.union else "single"}
    for name in args.cohorts:
        entries = cohorts[name]
        if args.max_records:
            entries = entries[: args.max_records]
        entries = [e for e in entries if (CACHE / f"{e[0]}_{e[1]}.npz").exists()]
        skipped = len(cohorts[name]) - len(entries) if not args.max_records else 0
        if skipped:
            print(f"{name}: {skipped} records skipped (no detection cache)", flush=True)

        def _run_one(e):
            db, recname, _fs = e
            return run_record(binary, args.weights, db, recname, workdir, use_union=args.union)

        from concurrent.futures import ThreadPoolExecutor
        workers = min(args.workers, max(1, len(entries)))
        records = []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for rec in pool.map(_run_one, entries):
                records.append(rec)
                print(f"evaluated {rec.get('db', '?')}/{rec.get('record', '?')} ({len(records)}/{len(entries)})", flush=True)
        out[name] = evaluate_cohort(records, name, entries[0][2])
        print(
            f"{name}: det R/P {out[name]['detection']['recall']*100:.1f}/{out[name]['detection']['precision']*100:.1f}% "
            f"jointMF1 {out[name]['joint_event_level']['macro_f1']:.3f} "
            f"matchedMF1 {out[name]['matched_classification']['macro_f1']:.3f}",
            flush=True,
        )

    Path(args.out).write_text(json.dumps(out, indent=2))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
