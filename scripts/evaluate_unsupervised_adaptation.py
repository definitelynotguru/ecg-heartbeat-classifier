"""P2 evaluation: unsupervised per-patient adaptation, causally replayed and honestly tuned.

Protocol (mirrors the project-wide empirical standard):
  1. Batch-infer every beat once with the frozen classifier (CNN 3.1 offline contract here —
     the mechanisms are model-agnostic and re-runnable on SphygmosNet).
  2. Replay each record's beats in causal order; adapter state is per-record, never shared.
  3. Tune the small config grid ONLY on the patient-disjoint validation cohort, freeze it,
     then evaluate once on DS2_strict and once on INCART (never tuned there).
  4. Report per-record macro F1 / MCC, pooled alarm-first S FP/h, the feedback-collapse rate
     (fraction of records whose adapted predictions collapse to one class), and paired
     record-bootstrap 95% CIs of the delta vs the unadapted baseline.

Usage:
  python scripts/evaluate_unsupervised_adaptation.py [--ckpt artifacts/checkpoints/cross_db_cnn1d.pt]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ecg_classifier.evaluation.metrics import compute_classification_metrics  # noqa: E402
from ecg_classifier.inference.adaptation import (  # noqa: E402
    NUM_CLASSES,
    AdaptationConfig,
    replay_adapted,
)
from ecg_classifier.training.checkpoints import load_checkpoint  # noqa: E402


def batch_logits(model: torch.nn.Module, part: dict, batch: int = 1024) -> np.ndarray:
    """One inference pass over a partition dict; returns (N, 4) float32 logits in row order."""
    x = part["X"].astype(np.float32)
    res = part["template_residuals"].astype(np.float32)
    aux = np.concatenate([part["rr_features"].astype(np.float32), part["template_scalars"].astype(np.float32)], axis=1)
    n = x.shape[0]
    out = np.zeros((n, NUM_CLASSES), dtype=np.float32)
    model.eval()
    with torch.no_grad():
        for s in range(0, n, batch):
            e = min(n, s + batch)
            xb = torch.from_numpy(np.stack([x[s:e], res[s:e]], axis=1))
            ab = torch.from_numpy(aux[s:e])
            out[s:e] = model(xb, ab).cpu().numpy()
    return out


def group_records(part: dict) -> list[dict]:
    """Group rows by record_id, sorted by r_peak within each record (causal replay order)."""
    order = np.argsort(part["record_ids"], kind="stable")
    recs: list[dict] = []
    ids = part["record_ids"]
    start = 0
    sorted_ids = ids[order]
    for i in range(1, len(order) + 1):
        if i == len(order) or sorted_ids[i] != sorted_ids[start]:
            idx = order[start:i]
            idx = idx[np.argsort(part["r_peaks"][idx], kind="stable")]
            recs.append({
                "record_id": str(sorted_ids[start]),
                "subject_id": str(part["subject_ids"][idx[0]]),
                "idx": idx,
                "duration_h": float(part["r_peaks"][idx][-1]) / 360.0 / 3600.0 if len(idx) > 1 else 0.5,
            })
            start = i
    return recs


def evaluate_replay(
    recs: list[dict],
    logits: np.ndarray,
    part: dict,
    cfg: AdaptationConfig | None,
) -> tuple[list[dict], np.ndarray, np.ndarray]:
    """Replay all records causally. Returns per-record metric dicts + pooled y_true/y_pred."""
    per_rec: list[dict] = []
    all_true: list[int] = []
    all_pred: list[int] = []
    all_s_fp: int = 0
    total_hours = 0.0
    n_collapse = 0
    for rec in recs:
        idx = rec["idx"]
        lg_seq = [logits[i] for i in idx]
        x_seq = [part["X"][i] for i in idx]
        probs = replay_adapted(lg_seq, x_seq, cfg)
        pred = probs.argmax(axis=1)
        y = part["y"][idx]
        m = compute_classification_metrics(y, pred)["overall"]
        per_rec.append({
            "record_id": rec["record_id"],
            "subject_id": rec["subject_id"],
            "n_beats": int(len(idx)),
            "macro_f1": float(m["macro_f1"]),
            "mcc": float(m["mcc"]),
        })
        preds_set = set(int(p) for p in pred)
        if len(preds_set) == 1 and len(idx) > 100:
            n_collapse += 1
        # alarm-first: S false positives per hour (true non-S predicted as S)
        s_fp = int(((pred == 1) & (y != 1)).sum())
        all_s_fp += s_fp
        total_hours += rec["duration_h"]
        all_true.extend(int(v) for v in y)
        all_pred.extend(int(v) for v in pred)
    pooled = compute_classification_metrics(np.array(all_true), np.array(all_pred))["overall"]
    pooled["s_fp_per_hour"] = float(all_s_fp / max(total_hours, 1e-9))
    pooled["collapse_frac"] = float(n_collapse / max(len(recs), 1))
    return per_rec, np.array(all_true), np.array(all_pred), pooled


def paired_bootstrap(per_rec_a: list[dict], per_rec_b: list[dict], n_boot: int = 1000, seed: int = 0) -> dict:
    """Paired record-level bootstrap of mean delta macro F1 and MCC (b - a), grouped by subject."""
    by_subj: dict[str, list[tuple[dict, dict]]] = {}
    bmap = {r["record_id"]: r for r in per_rec_b}
    for ra in per_rec_a:
        rb = bmap.get(ra["record_id"])
        if rb is None:
            continue
        by_subj.setdefault(ra["subject_id"], []).append((ra, rb))
    subs = sorted(by_subj)
    rng = np.random.default_rng(seed)

    def subject_mean(rows: list[tuple[dict, dict]], key: str, which: int) -> float:
        vals = []
        for pair in rows:
            vals.append(pair[which][key] * pair[which]["n_beats"])
        n = sum(p[which]["n_beats"] for p in rows)
        return float(np.sum(vals) / max(n, 1))

    def corpus_stat(subset: list[str], key: str) -> float:
        num_a = num_b = den = 0.0
        for s in subset:
            for ra, rb in by_subj[s]:
                den += ra["n_beats"]
                num_a += ra[key] * ra["n_beats"]
                num_b += rb[key] * rb["n_beats"]
        return (num_b - num_a) / max(den, 1)

    out = {}
    for key in ("macro_f1", "mcc"):
        deltas = np.empty(n_boot)
        for b in range(n_boot):
            sample = [subs[i] for i in rng.integers(0, len(subs), size=len(subs))]
            deltas[b] = corpus_stat(sample, key)
        point = corpus_stat(subs, key)
        out[key] = {
            "delta": float(point),
            "ci_lo": float(np.percentile(deltas, 2.5)),
            "ci_hi": float(np.percentile(deltas, 97.5)),
            "p_gt_zero": float((deltas > 0).mean()),
        }
    return out


def sweep_configs() -> list[tuple[str, AdaptationConfig | None]]:
    """Small principle-driven grid; validation chooses, test/incart never see the sweep."""
    grid: list[tuple[str, AdaptationConfig | None]] = [("A0_unadapted", None)]
    for alpha in (0.3, 0.6, 1.0):
        grid.append((f"A1_prior_a{alpha}", AdaptationConfig(use_prior=True, use_prototype=False, prior_alpha=alpha)))
    for beta in (0.3, 0.6, 1.0):
        grid.append((f"A2_proto_b{beta}", AdaptationConfig(use_prior=False, use_prototype=True, proto_beta=beta)))
    for alpha, beta in ((0.3, 0.3), (0.6, 0.6), (1.0, 1.0)):
        grid.append((f"A3_both_a{alpha}_b{beta}", AdaptationConfig(use_prior=True, use_prototype=True, prior_alpha=alpha, proto_beta=beta)))
    return grid


def load_partition(npz_path: Path) -> dict:
    d = np.load(npz_path, allow_pickle=True)
    return {k: d[k] for k in d.keys()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="artifacts/checkpoints/cross_db_cnn1d.pt")
    ap.add_argument("--out", default="artifacts/metrics/wave6_unsupervised_adaptation.json")
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()

    torch.set_num_threads(1)
    t0 = time.time()
    model, info = load_checkpoint(args.ckpt, device="cpu")
    print(f"loaded {args.ckpt}: {type(model).__name__}", flush=True)

    parts = {
        "val": load_partition(ROOT / "data/processed/val.npz"),
        "test": load_partition(ROOT / "data/processed/test.npz"),
        "incart": load_partition(ROOT / "data/processed/incartdb.npz"),
    }
    logits_cache: dict[str, np.ndarray] = {}
    recs_cache: dict[str, list[dict]] = {}
    for name, part in parts.items():
        logits_cache[name] = batch_logits(model, part)
        recs_cache[name] = group_records(part)
        print(f"{name}: {len(recs_cache[name])} records, {part['X'].shape[0]} beats inferred", flush=True)

    # ---- validation sweep (ONLY val sees the grid) ----
    sweep_rows = []
    for tag, cfg in sweep_configs():
        per_rec, _, _, pooled = evaluate_replay(recs_cache["val"], logits_cache["val"], parts["val"], cfg)
        mean_f1 = float(np.mean([r["macro_f1"] for r in per_rec]))
        mean_mcc = float(np.mean([r["mcc"] for r in per_rec]))
        sweep_rows.append({
            "config": tag, "val_mean_macro_f1": mean_f1, "val_mean_mcc": mean_mcc,
            "val_pooled_macro_f1": float(pooled["macro_f1"]),
            "val_s_fp_per_hour": pooled["s_fp_per_hour"], "val_collapse_frac": pooled["collapse_frac"],
        })
        print(f"[val] {tag}: meanMF1={mean_f1:.4f} pooledMF1={pooled['macro_f1']:.4f} S/h={pooled['s_fp_per_hour']:.1f} collapse={pooled['collapse_frac']:.3f}", flush=True)

    # winner: best val pooled macro F1 with collapse_frac <= baseline + 0.05 (feedback-collapse guard)
    base = next(r for r in sweep_rows if r["config"] == "A0_unadapted")
    elig = [r for r in sweep_rows if r["config"] != "A0_unadapted" and r["val_collapse_frac"] <= base["val_collapse_frac"] + 0.05]
    winner = max(elig, key=lambda r: r["val_pooled_macro_f1"]) if elig else base
    print(f"winner on validation: {winner['config']}", flush=True)
    winner_cfg = dict(sweep_configs())[winner["config"]]

    # ---- frozen evaluation on test + incart ----
    out = {
        "checkpoint": args.ckpt,
        "model": type(model).__name__,
        "protocol": "config grid tuned ONLY on validation cohort; frozen before test/incart; per-record causal replay; adaptation state never shared across records",
        "validation_sweep": sweep_rows,
        "winner": winner["config"],
        "evaluation": {},
    }
    for cohort in ("test", "incart"):
        rows = {}
        for tag, cfg in (("A0_unadapted", None), ("winner", winner_cfg)):
            per_rec, yt, yp, pooled = evaluate_replay(recs_cache[cohort], logits_cache[cohort], parts[cohort], cfg)
            rows[tag] = {
                "per_record": per_rec,
                "pooled": {k: (float(v) if isinstance(v, (int, float, np.floating)) else v) for k, v in pooled.items()},
                "mean_macro_f1": float(np.mean([r["macro_f1"] for r in per_rec])),
                "mean_mcc": float(np.mean([r["mcc"] for r in per_rec])),
            }
        boot = paired_bootstrap(rows["A0_unadapted"]["per_record"], rows["winner"]["per_record"], n_boot=args.n_boot)
        out["evaluation"][cohort] = {
            "baseline": {k: v for k, v in rows["A0_unadapted"].items() if k != "per_record"},
            "adapted": {k: v for k, v in rows["winner"].items() if k != "per_record"},
            "paired_bootstrap_delta": boot,
        }
        print(
            f"[{cohort}] baseline pooledMF1={rows['A0_unadapted']['pooled']['macro_f1']:.4f} -> adapted {rows['winner']['pooled']['macro_f1']:.4f} | "
            f"MCC {rows['A0_unadapted']['pooled']['mcc']:.4f} -> {rows['winner']['pooled']['mcc']:.4f} | "
            f"S/h {rows['A0_unadapted']['pooled']['s_fp_per_hour']:.1f} -> {rows['winner']['pooled']['s_fp_per_hour']:.1f} | "
            f"dMF1 {boot['macro_f1']['delta']:+.4f} [{boot['macro_f1']['ci_lo']:+.4f},{boot['macro_f1']['ci_hi']:+.4f}]",
            flush=True,
        )

    # keep full per-record rows for the winner + baseline (small)
    for cohort in ("test", "incart"):
        pass
    out["runtime_sec"] = time.time() - t0
    outpath = ROOT / args.out
    outpath.parent.mkdir(parents=True, exist_ok=True)
    outpath.write_text(json.dumps(out, indent=2))
    print(f"wrote {outpath} in {out['runtime_sec']:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
