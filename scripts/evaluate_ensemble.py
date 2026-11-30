"""Evaluate Wave 4.1 raw-argmax CNN 3.1 + TCN 3.2 Mean Ensemble on DS2_strict and external INCART."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np

from ecg_classifier.config import load_config
from ecg_classifier.data.dataset import BeatPartition, load_partition, prepare_datasets
from ecg_classifier.evaluation.bootstrap import patient_bootstrap_ci
from ecg_classifier.evaluation.evaluate import (
    _ec57_summary,
    compute_ec57_record_average,
    compute_leave_out_sensitivity,
)
from ecg_classifier.evaluation.metrics import compute_classification_metrics
from ecg_classifier.models.sequence_tcn import load_sequence_checkpoint, predict_mean_ensemble
from ecg_classifier.training.checkpoints import load_checkpoint

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("evaluate_ensemble")


def _summarize(y_true: np.ndarray, y_pred: np.ndarray, part: BeatPartition, seed: int, include_leave_out: bool) -> dict[str, Any]:
    m = compute_classification_metrics(y_true, y_pred)
    out: dict[str, Any] = {
        "overall": m["overall"],
        "ec57_gross": _ec57_summary(m),
        "ec57_record_average": compute_ec57_record_average(y_true, y_pred, part.record_ids),
        "patient_bootstrap_ci": patient_bootstrap_ci(
            y_true=y_true,
            y_pred=y_pred,
            subject_ids=part.subject_ids,
            n_bootstrap=1000,
            seed=seed,
        ),
    }
    if include_leave_out:
        out["leave_out_sensitivity"] = compute_leave_out_sensitivity(y_true, y_pred, part.record_ids)
    return out


def _eval_pair(
    encoder_ckpt: Path,
    tcn_ckpt: Path,
    part: BeatPartition,
    seed: int = 42,
    include_leave_out: bool = False,
) -> dict[str, Any]:
    encoder, _ = load_checkpoint(encoder_ckpt, device="cpu")
    tcn, _ = load_sequence_checkpoint(tcn_ckpt, device="cpu")
    ens_pred, _, cnn_probs, tcn_probs = predict_mean_ensemble(encoder, tcn, part, tcn_weight=0.5, device="cpu")
    cnn_pred = np.argmax(cnn_probs, axis=1).astype(np.int64)
    tcn_pred = np.argmax(tcn_probs, axis=1).astype(np.int64)
    return {
        "cnn_3_1_raw": _summarize(part.y, cnn_pred, part, seed, include_leave_out),
        "tcn_3_2_raw": _summarize(part.y, tcn_pred, part, seed, include_leave_out),
        "mean_ensemble_raw": _summarize(part.y, ens_pred, part, seed, include_leave_out),
    }


def main() -> None:
    cfg = load_config("configs/default.yaml")
    mitdb_parts, _ = prepare_datasets(cfg, force_reprocess=False, download_if_missing=False)
    incart_part = load_partition(Path("data/processed/incartdb.npz"))

    report = {
        "mitdb_only_ds2_strict": _eval_pair(
            Path("artifacts/checkpoints/best_cnn1d.pt"),
            Path("artifacts/checkpoints/best_seq_tcn.pt"),
            mitdb_parts["test"],
            seed=cfg.seed,
            include_leave_out=True,
        ),
        "cross_db_ds2_strict": _eval_pair(
            Path("artifacts/checkpoints/cross_db_cnn1d.pt"),
            Path("artifacts/checkpoints/cross_db_seq_tcn.pt"),
            mitdb_parts["test"],
            seed=cfg.seed,
            include_leave_out=True,
        ),
        "cross_db_incart": _eval_pair(
            Path("artifacts/checkpoints/cross_db_cnn1d.pt"),
            Path("artifacts/checkpoints/cross_db_seq_tcn.pt"),
            incart_part,
            seed=cfg.seed,
            include_leave_out=False,
        ),
    }

    out_path = Path("artifacts/metrics/wave4_ensemble_evaluation.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    for split_name, block in report.items():
        print(f"=== {split_name} ===")
        for model_name, res in block.items():
            o = res["overall"]
            e = res["ec57_gross"]
            print(
                f"  {model_name:18s} | Acc={o['accuracy']:.4f} MF1={o['macro_f1']:.4f} "
                f"Bal={o['balanced_accuracy']:.4f} MCC={o['mcc']:.4f} | "
                f"S={e['S']['Se']*100:4.1f}%/{e['S']['+P']*100:4.1f}% "
                f"V={e['V']['Se']*100:4.1f}%/{e['V']['+P']*100:4.1f}%"
            )


if __name__ == "__main__":
    main()
