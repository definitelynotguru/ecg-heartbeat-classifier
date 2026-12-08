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
    torch.set_num_threads(4)
    print("loading sddb partition (1.7M beats, takes a minute)...", flush=True)
    part = load_partition(ROOT / "data/processed/sddb.npz")
    print(f"loaded: {len(part.y)} beats", flush=True)

    ck = torch.load(ROOT / "assets/checkpoints/sphygmos_offline_final.pt", map_location="cpu", weights_only=False)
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
        "cold_start": summarize(y_true, cold, "SDDB cold-start"),
        "enrolled_5min": summarize(y_true, enr, "SDDB enrolled-5min"),
        "num_enrolled_records": res["num_enrolled_records"],
    }
    np.savez_compressed(ROOT / "artifacts/metrics/wave7_sddb_enrollment_probs.npz",
                        y_true=y_true, cold_probs=res["cold_probs"], enrolled_probs=res["enrolled_probs"],
                        record_ids=res["record_ids"], r_peaks=res["r_peaks"])
    path = ROOT / "artifacts/metrics/wave7_sddb_enrollment.json"
    path.write_text(json.dumps(out, indent=2))
    print(f"wrote {path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
