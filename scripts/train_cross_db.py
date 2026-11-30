"""Wave 2: Train ECGCNN1D on MIT-BIH DS1 + SVDB, evaluate on MIT-BIH DS2_strict and external INCART."""

from __future__ import annotations

import json
import logging
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from ecg_classifier.config import load_config
from ecg_classifier.data.annotations import CLASS_NAMES
from ecg_classifier.data.dataset import _concat_partitions, load_partition, prepare_datasets
from ecg_classifier.evaluation.bootstrap import patient_bootstrap_ci
from ecg_classifier.evaluation.evaluate import (
    _ec57_summary,
    compute_ec57_record_average,
    compute_leave_out_sensitivity,
)
from ecg_classifier.evaluation.metrics import compute_classification_metrics
from ecg_classifier.evaluation.thresholds import tune_class_multipliers_patient_cv
from ecg_classifier.inference.predict import ECGPredictor
from ecg_classifier.training.train import train_model

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("train_cross_db")


def evaluate_partition(
    predictor: ECGPredictor,
    part: Any,
    multipliers: np.ndarray,
    seed: int = 42,
    n_bootstrap: int = 1000,
    include_leave_out: bool = False,
) -> dict[str, Any]:
    use_template = predictor.model.in_channels == 2
    y_pred_raw, probs = predictor.predict_batch(
        part.waveform_tensor_array(use_template_channel=use_template),
        rr_features=part.aux_feature_array(use_template_scalars=use_template),
    )
    y_pred = np.argmax(probs * multipliers[None, :], axis=1).astype(np.int64)
    metrics_tuned = compute_classification_metrics(part.y, y_pred)
    metrics_raw = compute_classification_metrics(part.y, y_pred_raw)
    boot = patient_bootstrap_ci(
        y_true=part.y,
        y_pred=y_pred,
        subject_ids=part.subject_ids,
        n_bootstrap=n_bootstrap,
        seed=seed,
    )
    out: dict[str, Any] = {
        "num_beats": int(part.y.shape[0]),
        "num_subjects": len(set(part.subject_ids.tolist())),
        "metrics_tuned": metrics_tuned,
        "metrics_raw": metrics_raw,
        "ec57_tuned": _ec57_summary(metrics_tuned),
        "ec57_record_average": compute_ec57_record_average(part.y, y_pred, part.record_ids),
        "patient_bootstrap_ci": boot,
    }
    if include_leave_out:
        out["leave_out_sensitivity"] = compute_leave_out_sensitivity(part.y, y_pred, part.record_ids)
    return out


def main() -> None:
    cfg = load_config("configs/default.yaml")
    cross_cfg = replace(
        cfg,
        training=replace(cfg.training, batch_size=512, max_epochs=18, early_stopping_patience=5),
    )
    mitdb_parts, _ = prepare_datasets(cfg, force_reprocess=False, download_if_missing=False)
    svdb_part = load_partition(Path("data/processed/svdb.npz"))
    incart_part = load_partition(Path("data/processed/incartdb.npz"))

    # Combine MIT-BIH train (17 subjects) + SVDB (78 records) for training;
    # keep MIT-BIH val (5 subjects) strictly disjoint for early stopping and threshold tuning.
    combined_train = _concat_partitions([mitdb_parts["train"], svdb_part], window_len=cfg.data.window_length)
    logger.info(
        "Combined training pool (MIT-BIH train + SVDB): %d beats (%d subjects)",
        len(combined_train.y),
        len(set(combined_train.subject_ids.tolist())),
    )

    ckpt_path = Path("artifacts/checkpoints/cross_db_cnn1d.pt")
    hist_path = Path("artifacts/metrics/cross_db_training_history.json")
    res = train_model(
        config=cross_cfg,
        train_part=combined_train,
        val_part=mitdb_parts["val"],
        checkpoint_path=ckpt_path,
        history_path=hist_path,
        device_str="cpu",
    )

    predictor = ECGPredictor.from_checkpoint(ckpt_path, device="cpu")
    use_template = predictor.model.in_channels == 2
    _, val_probs = predictor.predict_batch(
        mitdb_parts["val"].waveform_tensor_array(use_template_channel=use_template),
        rr_features=mitdb_parts["val"].aux_feature_array(use_template_scalars=use_template),
    )
    multipliers, tuned_val_f1, _ = tune_class_multipliers_patient_cv(
        mitdb_parts["val"].y,
        val_probs,
        mitdb_parts["val"].subject_ids,
        n_splits=5,
    )
    logger.info(
        "Cross-DB validation tuning: best_epoch=%d, raw_val_f1=%.4f, tuned_val_f1=%.4f, mult=%s",
        res.best_epoch,
        res.best_val_macro_f1,
        tuned_val_f1,
        [round(float(m), 3) for m in multipliers],
    )

    ds2_eval = evaluate_partition(
        predictor, mitdb_parts["test"], multipliers, seed=cfg.seed, n_bootstrap=1000, include_leave_out=True
    )
    incart_eval = evaluate_partition(
        predictor, incart_part, multipliers, seed=cfg.seed, n_bootstrap=1000, include_leave_out=False
    )

    report = {
        "train_sources": ["MIT-BIH DS1_strict train (17 subjects)", "SVDB (78 records, resampled 128->360 Hz)"],
        "train_total_beats": int(combined_train.y.shape[0]),
        "trainable_parameters": res.trainable_parameters,
        "best_epoch": res.best_epoch,
        "val_macro_f1_raw": round(res.best_val_macro_f1, 6),
        "val_macro_f1_tuned": round(tuned_val_f1, 6),
        "class_multipliers": {CLASS_NAMES[i]: round(float(multipliers[i]), 4) for i in range(len(CLASS_NAMES))},
        "mitdb_ds2_strict": ds2_eval,
        "external_incart": incart_eval,
    }
    out_path = Path("artifacts/metrics/cross_db_evaluation.json")
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    ds2_o = ds2_eval["metrics_tuned"]["overall"]
    inc_o = incart_eval["metrics_tuned"]["overall"]
    print(
        f"CROSS-DB DS2_strict | Acc={ds2_o['accuracy']:.4f} MacroF1={ds2_o['macro_f1']:.4f} "
        f"BalAcc={ds2_o['balanced_accuracy']:.4f} MCC={ds2_o['mcc']:.4f} "
        f"| S_Se={ds2_eval['ec57_tuned']['S']['Se']:.4f} S_+P={ds2_eval['ec57_tuned']['S']['+P']:.4f} "
        f"V_Se={ds2_eval['ec57_tuned']['V']['Se']:.4f} V_+P={ds2_eval['ec57_tuned']['V']['+P']:.4f}"
    )
    print(
        f"CROSS-DB INCART (32 unseen pts) | Acc={inc_o['accuracy']:.4f} MacroF1={inc_o['macro_f1']:.4f} "
        f"BalAcc={inc_o['balanced_accuracy']:.4f} MCC={inc_o['mcc']:.4f} "
        f"| S_Se={incart_eval['ec57_tuned']['S']['Se']:.4f} S_+P={incart_eval['ec57_tuned']['S']['+P']:.4f} "
        f"V_Se={incart_eval['ec57_tuned']['V']['Se']:.4f} V_+P={incart_eval['ec57_tuned']['V']['+P']:.4f}"
    )


if __name__ == "__main__":
    main()
