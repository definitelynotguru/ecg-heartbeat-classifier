"""Wave 7: does 5-minute labeled patient enrollment rescue SDDB (the hardest cohort)?

Cold-start vs enrolled (head-only fine-tune, L2-SP anchored) on identical post-enrollment
windows, using the wave-5 enrollment harness verbatim, with SphygmosNet offline final s42.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import torch

from ecg_classifier.data.dataset import load_partition
from ecg_classifier.evaluation.metrics import compute_classification_metrics
from ecg_classifier.models.sphygmosnet import SphygmosConfig, SphygmosNet
from ecg_classifier.training.enrollment import enroll_and_predict_partition


def summarize(y_true, y_pred, tag):
    m = compute_classification_metrics(y_true, y_pred)
    ov = m["overall"]
    print(f"{tag}: MF1 {ov['macro_f1']:.4f} MCC {ov['mcc']:.4f} acc {ov['accuracy']:.4f} | per-class F1: "
          + " ".join(f"{k}={v.get('f1', 0):.3f}" for k, v in sorted(m["per_class"].items())), flush=True)
    return {"overall": {k: float(v) for k, v in ov.items() if isinstance(v, (int, float))},
            "per_class": {k: {kk: float(vv) for kk, vv in v.items() if isinstance(vv, (int, float))} for k, v in m["per_class"].items()}}


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--partition", default="data/processed/sddb.npz")
    ap.add_argument("--checkpoint", default="assets/checkpoints/sphygmos_offline_final.pt")
    ap.add_argument("--label", default="SDDB")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    torch.set_num_threads(4)
    print(f"loading {args.partition} with per-record eval caps...", flush=True)
    import numpy as np
    from ecg_classifier.data.dataset import BeatPartition

    z = np.load(ROOT / args.partition, allow_pickle=True)
    rec_ids = z["record_ids"]
    r_peaks = z["r_peaks"]
    rng = np.random.default_rng(42)
    keep_parts = []
    max_eval_per_record = 2000
    enroll_cutoff = int(round(300.0 * 360.0))
    for rec in sorted(set(rec_ids.tolist())):
        idx = np.flatnonzero(rec_ids == rec)
        t0 = int(r_peaks[idx].min())
        enroll_mask = (r_peaks[idx] - t0) <= enroll_cutoff
        enroll_idx = idx[enroll_mask]
        eval_idx = idx[~enroll_mask]
        if len(eval_idx) > max_eval_per_record:
            eval_idx = np.sort(rng.choice(eval_idx, size=max_eval_per_record, replace=False))
        keep_parts.append(np.concatenate([enroll_idx, eval_idx]))
    keep = np.sort(np.concatenate(keep_parts))
    part = BeatPartition(
        X=z["X"][keep], y=z["y"][keep], record_ids=rec_ids[keep], subject_ids=z["subject_ids"][keep],
        r_peaks=r_peaks[keep], raw_symbols=z["raw_symbols"][keep], rr_features=z["rr_features"][keep],
        template_residuals=z["template_residuals"][keep], template_scalars=z["template_scalars"][keep],
    )
    print(f"capped partition: {len(part.y)} beats (enrollment windows intact, eval capped at {max_eval_per_record}/record)", flush=True)

    ck = torch.load(ROOT / args.checkpoint, map_location="cpu", weights_only=False)
    cfg = SphygmosConfig.from_dict(ck["model_payload"]["sphygmos_config"])
    model = SphygmosNet(cfg)
    model.load_state_dict(ck["model_state_dict"])
    model.eval()

    res = enroll_and_predict_partition(model, part, enrollment_seconds=300.0, device="cpu")
    y_true = res["y_true"]
    cold = res["cold_probs"].argmax(1)
    enr = res["enrolled_probs"].argmax(1)
    print(f"enrolled records: {res['num_enrolled_records']}, eval beats: {len(y_true)}", flush=True)

    out = {
        "cold_start": summarize(y_true, cold, f"{args.label} cold-start"),
        "enrolled_5min": summarize(y_true, enr, f"{args.label} enrolled-5min"),
        "num_enrolled_records": res["num_enrolled_records"],
    }
    stem = args.out or "artifacts/metrics/wave7_sddb_enrollment"
    np.savez_compressed(ROOT / (stem + "_probs.npz"),
                        y_true=y_true, cold_probs=res["cold_probs"], enrolled_probs=res["enrolled_probs"],
                        record_ids=res["record_ids"], r_peaks=res["r_peaks"])
    path = ROOT / (stem + ".json")
    path.write_text(json.dumps(out, indent=2))
    print(f"wrote {path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
