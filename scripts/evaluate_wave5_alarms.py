"""Wave 5.1: Evaluate alarm rates (S/V/F FP/hour) and review-budget abstention across DS2, INCART, and EDB."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ecg_classifier.config import load_config
from ecg_classifier.data.dataset import BeatPartition, load_partition, prepare_datasets
from ecg_classifier.evaluation.alarm_metrics import (
    compute_alarm_rates,
    evaluate_review_budget,
    fit_review_threshold,
)
from ecg_classifier.inference.predict import ECGPredictor
from ecg_classifier.models.sequence_tcn import load_sequence_checkpoint, predict_mean_ensemble
from ecg_classifier.training.checkpoints import load_checkpoint

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def _eval_cohort(
    name: str,
    part: BeatPartition,
    model_probs: dict[str, np.ndarray],
    val_thresholds: dict[str, dict[float, float]],
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for mname, probs in model_probs.items():
        y_pred = np.argmax(probs, axis=1)
        alarms = compute_alarm_rates(part.y, y_pred, part.r_peaks, part.record_ids, fs=360.0)
        review = evaluate_review_budget(
            part.y,
            probs,
            review_fractions=(0.02, 0.05, 0.10),
            frozen_thresholds=val_thresholds[mname],
        )
        out[mname] = {"alarm_rates": alarms, "review_budget": review}
        s_fph = alarms["pooled_fp_per_hour"]["S"]
        v_fph = alarms["pooled_fp_per_hour"]["V"]
        r5 = review["exact_budget"]["5%"]
        f5 = review["frozen_val_threshold"]["5%_val_thr"]
        print(
            f"{name:16s} | {mname:14s} | S_FP/h={s_fph:6.1f} V_FP/h={v_fph:5.1f} | "
            f"exact@5%: S+P={r5['accepted_S_precision']:.3f} MCC={r5['accepted_mcc']:.3f} | "
            f"val_thr@5%: rev={f5['realized_review_fraction']*100:4.1f}% S+P={f5['accepted_S_precision']:.3f}"
        )
    return out


def main() -> None:
    # Empirically measured: 1 CPU thread eliminates OpenMP barrier thrashing on 9.5k-param 1D CNN
    torch.set_num_threads(1)
    cfg = load_config("configs/default.yaml")
    partitions, _ = prepare_datasets(cfg)
    mit_val, mit_test = partitions["val"], partitions["test"]
    incart = load_partition(Path("data/processed/incartdb.npz"))

    encoder, _ = load_checkpoint(Path("artifacts/checkpoints/cross_db_cnn1d.pt"), device="cpu")
    tcn, _ = load_sequence_checkpoint(Path("artifacts/checkpoints/cross_db_seq_tcn.pt"), device="cpu")
    fus = ECGPredictor.from_checkpoint(Path("artifacts/checkpoints/wave4_fusion_cnn1d.pt"), device="cpu")

    def run_all(part: BeatPartition) -> dict[str, np.ndarray]:
        _, ens_probs, cnn_probs, tcn_probs = predict_mean_ensemble(
            encoder, tcn, part, tcn_weight=0.5, device="cpu"
        )
        _, fus_probs = fus.predict_batch(
            part.waveform_tensor_array(use_template_channel=True),
            rr_features=part.aux_feature_array(use_template_scalars=True),
        )
        return {
            "cnn_3_1": cnn_probs,
            "tcn_3_2": tcn_probs,
            "ensemble_4_1": ens_probs,
            "fusion_4_2": fus_probs,
        }

    # Fit frozen review thresholds strictly on MIT-BIH validation
    val_probs = run_all(mit_val)
    val_thresholds = {
        m: {frac: fit_review_threshold(p, target_review_fraction=frac) for frac in (0.02, 0.05, 0.10)}
        for m, p in val_probs.items()
    }

    payload: dict[str, Any] = {
        "ds2_strict": _eval_cohort("DS2_strict", mit_test, run_all(mit_test), val_thresholds),
        "incart": _eval_cohort("INCART", incart, run_all(incart), val_thresholds),
    }

    edb_cache = Path("data/processed/edb.npz")
    if edb_cache.exists():
        edb = load_partition(edb_cache)
        payload["edb_exploratory"] = _eval_cohort("EDB_exploratory", edb, run_all(edb), val_thresholds)

    out_path = Path("artifacts/metrics/wave5_alarm_and_review.json")
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
