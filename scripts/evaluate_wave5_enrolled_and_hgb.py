"""Wave 5.2: Evaluate 5-minute labeled patient enrollment mode and permanent handcrafted HGB baseline."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ecg_classifier.config import load_config
from ecg_classifier.data.dataset import BeatPartition, _concat_partitions, load_partition, prepare_datasets
from ecg_classifier.evaluation.alarm_metrics import compute_alarm_rates
from ecg_classifier.evaluation.bootstrap import paired_patient_bootstrap_diff_ci
from ecg_classifier.evaluation.metrics import compute_classification_metrics
from ecg_classifier.inference.predict import ECGPredictor
from ecg_classifier.models.hgb_baseline import fit_hgb_baseline, predict_hgb_baseline
from ecg_classifier.training.checkpoints import load_checkpoint
from ecg_classifier.training.enrollment import enroll_and_predict_partition

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("evaluate_wave5_enrolled_and_hgb")


def _summarize(y_true: np.ndarray, y_pred: np.ndarray, r_peaks: np.ndarray, record_ids: np.ndarray) -> dict[str, Any]:
    m = compute_classification_metrics(y_true, y_pred)
    alarms = compute_alarm_rates(y_true, y_pred, r_peaks, record_ids, fs=360.0)
    return {
        "overall": m["overall"],
        "per_class": m["per_class"],
        "s_fp_per_hour": alarms["pooled_fp_per_hour"]["S"],
        "v_fp_per_hour": alarms["pooled_fp_per_hour"]["V"],
        "total_annotated_hours": alarms["total_annotated_hours"],
    }


def main() -> None:
    torch.set_num_threads(1)
    cfg = load_config("configs/default.yaml")
    partitions, _ = prepare_datasets(cfg, force_reprocess=False, download_if_missing=False)
    mit_train, mit_test = partitions["train"], partitions["test"]
    svdb = load_partition(Path("data/processed/svdb.npz"))
    incart = load_partition(Path("data/processed/incartdb.npz"))

    # 1. Permanent Handcrafted HGB Baseline (trained on MIT-BIH DS1 + SVDB, matching CNN 3.1)
    train_cross = _concat_partitions([mit_train, svdb], window_len=256)
    logger.info("Training permanent handcrafted HGB baseline on %d beats...", len(train_cross.y))
    hgb = fit_hgb_baseline(train_cross, seed=cfg.seed)

    cnn_pred_wrap = ECGPredictor.from_checkpoint(Path("artifacts/checkpoints/cross_db_cnn1d.pt"), device="cpu")
    hgb_results: dict[str, Any] = {}
    for split_name, part in (("ds2_strict", mit_test), ("incart", incart)):
        hgb_pred, _ = predict_hgb_baseline(hgb, part)
        cnn_pred, _ = cnn_pred_wrap.predict_batch(
            part.waveform_tensor_array(use_template_channel=True),
            rr_features=part.aux_feature_array(use_template_scalars=True),
        )
        hgb_sum = _summarize(part.y, hgb_pred, part.r_peaks, part.record_ids)
        paired = paired_patient_bootstrap_diff_ci(part.y, cnn_pred, hgb_pred, part.subject_ids, n_bootstrap=1000, seed=42)
        hgb_results[split_name] = {"metrics": hgb_sum, "paired_vs_cnn_3_1": paired}
        pm = paired["overall"]["mcc"]
        print(
            f"HGB BASELINE ({split_name:10s}) | Acc={hgb_sum['overall']['accuracy']*100:.2f}% "
            f"MF1={hgb_sum['overall']['macro_f1']:.4f} MCC={hgb_sum['overall']['mcc']:.4f} "
            f"S_FP/h={hgb_sum['s_fp_per_hour']:.1f} | "
            f"S={hgb_sum['per_class']['S']['recall']*100:.1f}%/{hgb_sum['per_class']['S']['precision']*100:.1f}% "
            f"V={hgb_sum['per_class']['V']['recall']*100:.1f}%/{hgb_sum['per_class']['V']['precision']*100:.1f}% "
            f"F={hgb_sum['per_class']['F']['recall']*100:.1f}%/{hgb_sum['per_class']['F']['precision']*100:.1f}% | "
            f"dMCC vs CNN={pm['point_diff']:+.4f} [{pm['ci_low']:+.4f},{pm['ci_high']:+.4f}]"
        )

    # 2. Strictly Separated 5-Minute Labeled Patient Enrollment Mode (evaluated strictly on >5 min vs matched cold-start)
    base_cnn, _ = load_checkpoint(Path("artifacts/checkpoints/cross_db_cnn1d.pt"), device="cpu")
    enrolled_results: dict[str, Any] = {}
    for split_name, part in (("ds2_strict", mit_test), ("incart", incart)):
        res = enroll_and_predict_partition(
            base_cnn,
            part,
            enrollment_seconds=300.0,
            fs=360.0,
            steps=30,
            lr=3e-3,
            anchor_l2=2e-2,
            device="cpu",
        )
        cold_pred = np.argmax(res["cold_probs"], axis=1)
        enr_pred = np.argmax(res["enrolled_probs"], axis=1)
        cold_sum = _summarize(res["y_true"], cold_pred, res["r_peaks"], res["record_ids"])
        enr_sum = _summarize(res["y_true"], enr_pred, res["r_peaks"], res["record_ids"])
        paired = paired_patient_bootstrap_diff_ci(
            res["y_true"], cold_pred, enr_pred, res["subject_ids"], n_bootstrap=1000, seed=42
        )
        enrolled_results[split_name] = {
            "num_enrolled_records": res["num_enrolled_records"],
            "eval_beats": int(len(res["y_true"])),
            "cold_start_matched_hours": cold_sum,
            "enrolled_5min": enr_sum,
            "paired_enrolled_minus_cold": paired,
        }
        pm = paired["overall"]["mcc"]
        print(
            f"ENROLLED 5-MIN ({split_name:10s}) | Cold MF1={cold_sum['overall']['macro_f1']:.4f} MCC={cold_sum['overall']['mcc']:.4f} S_FP/h={cold_sum['s_fp_per_hour']:.1f} -> "
            f"Enrolled MF1={enr_sum['overall']['macro_f1']:.4f} MCC={enr_sum['overall']['mcc']:.4f} S_FP/h={enr_sum['s_fp_per_hour']:.1f} | "
            f"S={cold_sum['per_class']['S']['recall']*100:.1f}%/{cold_sum['per_class']['S']['precision']*100:.1f}% -> "
            f"{enr_sum['per_class']['S']['recall']*100:.1f}%/{enr_sum['per_class']['S']['precision']*100:.1f}% | "
            f"dMCC={pm['point_diff']:+.4f} [{pm['ci_low']:+.4f},{pm['ci_high']:+.4f}] (P>0={pm['prob_b_better']:.2f})"
        )

    out_path = Path("artifacts/metrics/wave5_enrolled_and_hgb.json")
    out_path.write_text(
        json.dumps({"hgb_baseline": hgb_results, "enrolled_5min_mode": enrolled_results}, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
