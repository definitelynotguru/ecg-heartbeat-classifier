"""Wave 7 generic cohort evaluator: any processed partition npz x any SphygmosNet checkpoint.

Runs raw-argmax (and optionally validation-multiplier-tuned) inference with the
seed-mean ensemble when multiple checkpoints are given. Writes per-cohort metrics JSON
with overall + per-class + per-patient-present-class stats.

Usage:
  python scripts/wave7_eval_cohort.py --partition data/processed/sddb.npz \
      --checkpoint assets/checkpoints/sphygmos_offline_final.pt --label SDDB --out artifacts/metrics/wave7_sddb_eval.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from sklearn.metrics import precision_recall_fscore_support, matthews_corrcoef  # noqa: E402

from ecg_classifier.evaluation.metrics import compute_classification_metrics  # noqa: E402
from ecg_classifier.models.sphygmosnet import SphygmosConfig, SphygmosNet  # noqa: E402


def load_sphygmos(ckpt_path: Path) -> torch.nn.Module:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = SphygmosConfig.from_dict(ck["model_payload"]["sphygmos_config"])
    model = SphygmosNet(cfg)
    model.load_state_dict(ck["model_state_dict"])
    model.eval()
    return model


def infer_probs(model, x: np.ndarray, aux: np.ndarray, batch: int = 512) -> np.ndarray:
    outs = []
    with torch.inference_mode():
        for i in range(0, len(x), batch):
            xb = torch.from_numpy(x[i : i + batch].astype(np.float32))
            ab = torch.from_numpy(aux[i : i + batch].astype(np.float32))
            outs.append(F.softmax(model(xb, ab), dim=-1).cpu().numpy())
    return np.concatenate(outs, axis=0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--partition", required=True)
    ap.add_argument("--checkpoint", nargs="+", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-beats", type=int, default=0, help="0 = all beats")
    ap.add_argument("--save-probs", default="", help="optional npz path for probs dump")
    args = ap.parse_args()

    torch.set_num_threads(4)

    z = np.load(args.partition, allow_pickle=True)
    X = z["X"].astype(np.float32)
    R = z["template_residuals"].astype(np.float32) if "template_residuals" in z else np.zeros_like(X)
    aux_rr = z["rr_features"].astype(np.float32)
    aux_ts = z["template_scalars"].astype(np.float32) if "template_scalars" in z else np.zeros((len(X), 3), dtype=np.float32)
    y = z["y"].astype(np.int64)
    rec_ids = z["record_ids"] if "record_ids" in z else np.array(["unknown"] * len(y))
    subj_ids = z["subject_ids"] if "subject_ids" in z else rec_ids

    rng = np.random.default_rng(42)
    if args.max_beats and len(y) > args.max_beats:
        # prevalence-preserving uniform subsample: per-class caps would rebalance the
        # cohort toward rare classes and inflate their precision (and macro F1)
        idx = np.sort(rng.choice(len(y), size=args.max_beats, replace=False))
        X, R, y = X[idx], R[idx], y[idx]
        aux_rr, aux_ts = aux_rr[idx], aux_ts[idx]
        rec_ids, subj_ids = rec_ids[idx], subj_ids[idx]

    x2 = np.stack([X, R], axis=1)
    aux = np.concatenate([aux_rr, aux_ts], axis=1).astype(np.float32)

    probs_sum = None
    for ckpt in args.checkpoint:
        model = load_sphygmos(Path(ckpt))
        p = infer_probs(model, x2, aux)
        probs_sum = p if probs_sum is None else probs_sum + p
    probs = probs_sum / len(args.checkpoint)
    pred = probs.argmax(axis=1).astype(np.int64)

    m = compute_classification_metrics(y, pred)
    overall = m["overall"]

    # per-patient present-class stats
    rows = []
    for s in sorted(set(subj_ids.tolist())):
        mask = subj_ids == s
        if mask.sum() < 30:
            continue
        yt, yp = y[mask], pred[mask]
        present = sorted(set(yt.tolist()))
        _, _, f1, _ = precision_recall_fscore_support(yt, yp, labels=present, zero_division=0)
        rows.append({
            "subject": str(s), "n_beats": int(mask.sum()), "mf1_present": float(np.mean(f1)),
            "mcc": float(matthews_corrcoef(yt, yp)) if len(present) > 1 else 1.0,
        })
    rows.sort(key=lambda r: r["mf1_present"])
    mf1s = [r["mf1_present"] for r in rows] or [0.0]

    out = {
        "label": args.label,
        "n_beats": int(len(y)),
        "n_subjects": int(len(set(subj_ids.tolist()))),
        "ensemble_size": len(args.checkpoint),
        "overall": {k: float(v) for k, v in overall.items() if isinstance(v, (int, float))},
        "per_class": m.get("per_class", {}),
        "per_patient": {
            "median_mf1": float(np.median(mf1s)),
            "p10_mf1": float(np.percentile(mf1s, 10)),
            "worst_mf1": float(mf1s[0]),
            "worst5": rows[:5],
        },
        "class_distribution": {str(c): int((y == c).sum()) for c in range(4)},
    }
    if args.save_probs:
        np.savez_compressed(args.save_probs, probs=probs, y_true=y, subject_ids=subj_ids, record_ids=rec_ids)

    outpath = ROOT / args.out
    outpath.parent.mkdir(parents=True, exist_ok=True)
    outpath.write_text(json.dumps(out, indent=2, default=str))
    print(f"{args.label}: MF1 {overall['macro_f1']:.4f} MCC {overall['mcc']:.4f} acc {overall['accuracy']:.4f} | "
          f"per-class F1: " + " ".join(f"{k}={v:.3f}" for k, v in sorted(((kk, vv.get('f1', 0)) for kk, vv in m.get('per_class', {}).items()))) + f" | wrote {outpath}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
