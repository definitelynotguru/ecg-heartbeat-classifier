"""Wave 7: evaluate streaming-contract SphygmosNet checkpoints on any processed cohort.

Rebuilds the cohort through the strict-causal streaming contract (108-sample windows,
4 causal RR + 3 template scalar aux) before inference, so streaming-vs-offline on the
same beats is a paired comparison.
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

from ecg_classifier.data.dataset import BeatPartition  # noqa: E402
from ecg_classifier.data.streaming import build_streaming_partition  # noqa: E402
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
            xb = torch.from_numpy(x[i:i + batch].astype(np.float32))
            ab = torch.from_numpy(aux[i:i + batch].astype(np.float32))
            outs.append(F.softmax(model(xb, ab), dim=-1).cpu().numpy())
    return np.concatenate(outs, axis=0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--partition", required=True)
    ap.add_argument("--checkpoint", nargs="+", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-beats", type=int, default=0)
    args = ap.parse_args()

    torch.set_num_threads(4)

    z = np.load(args.partition, allow_pickle=True)
    n = len(z["y"])
    idx = np.arange(n)
    # NOTE: no subsampling here — streaming features (causal RR, template residuals) depend on
    # the full per-record beat history. Subsampling beats first would fabricate huge RR gaps and
    # corrupt every downstream feature. Build full, subsample rows after.
    part = BeatPartition(
        X=z["X"][idx].astype(np.float32),
        y=z["y"][idx].astype(np.int64),
        record_ids=z["record_ids"][idx].astype(str),
        subject_ids=z["subject_ids"][idx].astype(str) if "subject_ids" in z else z["record_ids"][idx].astype(str),
        r_peaks=z["r_peaks"][idx],
        raw_symbols=z["raw_symbols"][idx] if "raw_symbols" in z else np.array(["?"] * len(idx)),
        rr_features=z["rr_features"][idx].astype(np.float32),
        template_residuals=z["template_residuals"][idx].astype(np.float32),
        template_scalars=z["template_scalars"][idx].astype(np.float32),
    )

    # cache the expensive streaming build: deterministic given partition + contract
    import hashlib
    cache_key = hashlib.sha1((str(args.partition) + str(len(part.y))).encode()).hexdigest()[:12]
    cache_path = Path("artifacts/cache") / f"streaming_{Path(args.partition).stem}_{cache_key}.npz"
    if cache_path.exists():
        zc = np.load(cache_path, allow_pickle=True)
        part = BeatPartition(
            X=zc["X"], y=zc["y"], record_ids=zc["record_ids"], subject_ids=zc["subject_ids"],
            r_peaks=zc["r_peaks"], raw_symbols=zc["raw_symbols"], rr_features=zc["rr_features"],
            template_residuals=zc["template_residuals"], template_scalars=zc["template_scalars"],
        )
        stream = part
    else:
        stream = build_streaming_partition(part)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            cache_path, X=stream.X, y=stream.y, record_ids=stream.record_ids,
            subject_ids=stream.subject_ids, r_peaks=stream.r_peaks, raw_symbols=stream.raw_symbols,
            rr_features=stream.rr_features, template_residuals=stream.template_residuals,
            template_scalars=stream.template_scalars,
        )
    keep = np.arange(len(stream.y))
    rng = np.random.default_rng(42)
    if args.max_beats and len(stream.y) > args.max_beats:
        keep = np.sort(rng.choice(len(stream.y), size=args.max_beats, replace=False))
    x2 = np.stack([stream.X, stream.template_residuals], axis=1)[keep]
    aux = np.concatenate([stream.rr_features, stream.template_scalars], axis=1).astype(np.float32)[keep]
    y = stream.y[keep]
    subj_ids = stream.subject_ids[keep]

    probs_sum = None
    for ckpt in args.checkpoint:
        model = load_sphygmos(Path(ckpt))
        p = infer_probs(model, x2, aux)
        probs_sum = p if probs_sum is None else probs_sum + p
    probs = probs_sum / len(args.checkpoint)
    pred = probs.argmax(axis=1).astype(np.int64)

    m = compute_classification_metrics(y, pred)
    overall = m["overall"]

    rows = []
    for s in sorted(set(subj_ids.tolist())):
        mask = subj_ids == s
        if mask.sum() < 30:
            continue
        yt, yp = y[mask], pred[mask]
        present = sorted(set(yt.tolist()))
        _, _, f1, _ = precision_recall_fscore_support(yt, yp, labels=present, zero_division=0)
        rows.append({"subject": str(s), "n_beats": int(mask.sum()), "mf1_present": float(np.mean(f1)),
                     "mcc": float(matthews_corrcoef(yt, yp)) if len(present) > 1 else 1.0})
    rows.sort(key=lambda r: r["mf1_present"])
    mf1s = [r["mf1_present"] for r in rows] or [0.0]

    out = {
        "label": args.label,
        "contract": "streaming",
        "n_beats": int(len(y)),
        "n_subjects": int(len(set(subj_ids.tolist()))),
        "ensemble_size": len(args.checkpoint),
        "overall": {k: float(v) for k, v in overall.items() if isinstance(v, (int, float))},
        "per_class": m.get("per_class", {}),
        "per_patient": {"median_mf1": float(np.median(mf1s)), "worst_mf1": float(mf1s[0]), "worst5": rows[:5]},
    }
    outpath = ROOT / args.out
    outpath.parent.mkdir(parents=True, exist_ok=True)
    outpath.write_text(json.dumps(out, indent=2, default=str))
    print(f"{args.label} streaming: MF1 {overall['macro_f1']:.4f} MCC {overall['mcc']:.4f} acc {overall['accuracy']:.4f} | wrote {outpath}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
