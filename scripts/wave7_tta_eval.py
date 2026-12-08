"""Wave 7 test-time augmentation (TTA) evaluation.

Question: does averaging probabilities over small temporal shifts of the beat window
improve cross-hospital performance for free (no retraining)? The model is trained with
shift augmentation, so small shifts are in-distribution; TTA is the classic way to cash
that invariance at inference time. Cost is 5x inference compute — relevant because the
C++ engine measures 0.28 ms/beat, so even 5x is cheap.

Method: shift BOTH aligned channels (waveform + template residual) by the same integer
amount with edge padding, aux features unchanged. TTA-5 = mean probs over shifts
{0, +/-4, +/-8} samples at 360 Hz (11/22 ms). Compared against single-shot on identical
prevalence-preserving subsamples, seeds matched.

Usage:
  python scripts/wave7_tta_eval.py --checkpoint <ckpt> --out artifacts/metrics/wave7_tta_eval.json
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

from ecg_classifier.evaluation.metrics import compute_classification_metrics  # noqa: E402
from ecg_classifier.models.sphygmosnet import SphygmosConfig, SphygmosNet  # noqa: E402

SHIFTS = (0, -4, 4, -8, 8)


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


def shift2(x2: np.ndarray, k: int) -> np.ndarray:
    """Shift (n, 2, L) windows by k samples along time with edge padding."""
    if k == 0:
        return x2
    out = np.empty_like(x2)
    if k > 0:
        out[:, :, k:] = x2[:, :, :-k]
        out[:, :, :k] = x2[:, :, :1]
    else:
        out[:, :, :k] = x2[:, :, -k:]
        out[:, :, k:] = x2[:, :, -1:]
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--partitions", nargs="+", default=["data/processed/test.npz", "data/processed/incartdb.npz"])
    ap.add_argument("--labels", nargs="+", default=["DS2_strict", "INCART"])
    ap.add_argument("--max-beats", type=int, default=8000)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    torch.set_num_threads(4)
    model = load_sphygmos(Path(args.checkpoint))

    out: dict = {"protocol": "TTA-5 mean probs over shifts {0,+/-4,+/-8} samples at 360Hz, edge-padded, both channels shifted together",
                 "checkpoint": args.checkpoint, "results": {}}
    for part_path, label in zip(args.partitions, args.labels):
        z = np.load(part_path, allow_pickle=True)
        X = z["X"].astype(np.float32)
        R = z["template_residuals"].astype(np.float32) if "template_residuals" in z else np.zeros_like(X)
        aux_rr = z["rr_features"].astype(np.float32)
        aux_ts = z["template_scalars"].astype(np.float32) if "template_scalars" in z else np.zeros((len(X), 3), dtype=np.float32)
        y = z["y"].astype(np.int64)

        rng = np.random.default_rng(42)
        if args.max_beats and len(y) > args.max_beats:
            idx = np.sort(rng.choice(len(y), size=args.max_beats, replace=False))
            X, R, y = X[idx], R[idx], y[idx]
            aux_rr, aux_ts = aux_rr[idx], aux_ts[idx]

        x2 = np.stack([X, R], axis=1)
        aux = np.concatenate([aux_rr, aux_ts], axis=1).astype(np.float32)

        single = infer_probs(model, x2, aux)
        acc = np.zeros_like(single)
        for k in SHIFTS:
            acc += infer_probs(model, shift2(x2, k), aux)
        tta = acc / len(SHIFTS)

        row = {}
        for name, probs in (("single", single), ("tta5", tta)):
            m = compute_classification_metrics(y, probs.argmax(1))
            row[name] = {
                "macro_f1": round(m["overall"]["macro_f1"], 4),
                "mcc": round(m["overall"]["mcc"], 4),
                "accuracy": round(m["overall"]["accuracy"], 4),
                "per_class": {k2: round(v["f1"], 3) for k2, v in m["per_class"].items()},
            }
        row["delta_mf1"] = round(row["tta5"]["macro_f1"] - row["single"]["macro_f1"], 4)
        row["delta_mcc"] = round(row["tta5"]["mcc"] - row["single"]["mcc"], 4)
        out["results"][label] = row
        print(f"{label}: single MF1 {row['single']['macro_f1']:.4f} -> TTA5 {row['tta5']['macro_f1']:.4f} "
              f"(d {row['delta_mf1']:+.4f}) | MCC d {row['delta_mcc']:+.4f}")

    outpath = ROOT / args.out
    outpath.parent.mkdir(parents=True, exist_ok=True)
    outpath.write_text(json.dumps(out, indent=2))
    print(f"wrote {outpath}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
