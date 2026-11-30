"""Train and empirically evaluate Wave 3.2 strictly causal beat-sequence TCN on MIT-BIH and Cross-DB."""

from __future__ import annotations

import json
import logging
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch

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
from ecg_classifier.models.sequence_tcn import (
    extract_partition_beat_features,
    load_sequence_checkpoint,
    predict_partition_sequence,
    train_sequence_tcn,
)
from ecg_classifier.training.checkpoints import load_checkpoint

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("train_wave3_sequence")


def _evaluate_seq(
    tcn: Any,
    feats: np.ndarray,
    part: Any,
    multipliers: np.ndarray,
    seed: int = 42,
    n_bootstrap: int = 1000,
    include_leave_out: bool = False,
) -> tuple[dict[str, Any], np.ndarray]:
    y_pred_raw, probs = predict_partition_sequence(tcn, feats, part.record_ids, device="cpu")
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
    return out, y_pred


def _s_fp_audit(y_true: np.ndarray, y_pred: np.ndarray, record_ids: np.ndarray) -> dict[str, Any]:
    s_pred = y_pred == 1
    s_fp = s_pred & (y_true != 1)
    by_cls = Counter(int(c) for c in y_true[s_fp].tolist())
    top_recs = Counter(str(r) for r in record_ids[s_fp].tolist()).most_common(8)
    return {
        "total_pred_S": int(s_pred.sum()),
        "tp_S": int((s_pred & (y_true == 1)).sum()),
        "fp_S": int(s_fp.sum()),
        "fp_by_true_class": {CLASS_NAMES[k]: int(v) for k, v in by_cls.items()},
        "top_fp_records": [{"record": r, "fp_count": int(c)} for r, c in top_recs],
    }


def _measure_tcn_latency(tcn: Any, feat_dim: int, seq_len: int = 32, n_runs: int = 200) -> dict[str, float]:
    x = torch.randn(1, feat_dim, seq_len)
    with torch.no_grad():
        for _ in range(10):
            _ = tcn(x)
        times = []
        for _ in range(n_runs):
            t0 = time.perf_counter()
            _ = tcn(x)
            times.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(times, dtype=np.float64)
    return {
        "window_beats": seq_len,
        "median_ms": round(float(np.median(arr)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
    }


def main() -> None:
    cfg = load_config("configs/default.yaml")
    mitdb_parts, _ = prepare_datasets(cfg, force_reprocess=False, download_if_missing=False)
    svdb_part = load_partition(Path("data/processed/svdb.npz"))
    incart_part = load_partition(Path("data/processed/incartdb.npz"))

    # --- 1. MIT-BIH-only Wave 3.2 (frozen Wave 3.1 MIT-BIH encoder + CausalBeatTCN) ---
    mit_encoder, _ = load_checkpoint(Path("artifacts/checkpoints/best_cnn1d.pt"), device="cpu")
    mit_train_f = extract_partition_beat_features(mit_encoder, mitdb_parts["train"])
    mit_val_f = extract_partition_beat_features(mit_encoder, mitdb_parts["val"])
    mit_test_f = extract_partition_beat_features(mit_encoder, mitdb_parts["test"])

    mit_tcn_ckpt = Path("artifacts/checkpoints/best_seq_tcn.pt")
    mit_res = train_sequence_tcn(
        train_features=mit_train_f,
        train_labels=mitdb_parts["train"].y,
        train_record_ids=mitdb_parts["train"].record_ids,
        val_features=mit_val_f,
        val_labels=mitdb_parts["val"].y,
        val_record_ids=mitdb_parts["val"].record_ids,
        checkpoint_path=mit_tcn_ckpt,
        seed=cfg.seed,
    )
    mit_tcn, _ = load_sequence_checkpoint(mit_tcn_ckpt, device="cpu")
    _, mit_val_probs = predict_partition_sequence(mit_tcn, mit_val_f, mitdb_parts["val"].record_ids)
    mit_mult, mit_oof_f1, _ = tune_class_multipliers_patient_cv(
        mitdb_parts["val"].y, mit_val_probs, mitdb_parts["val"].subject_ids, n_splits=5
    )
    mit_ds2_eval, mit_ds2_pred = _evaluate_seq(
        mit_tcn, mit_test_f, mitdb_parts["test"], mit_mult, seed=cfg.seed, include_leave_out=True
    )
    mit_s_fp = _s_fp_audit(mitdb_parts["test"].y, mit_ds2_pred, mitdb_parts["test"].record_ids)

    # --- 2. Cross-DB Wave 3.2 (frozen Wave 3.1 Cross-DB encoder + CausalBeatTCN on MIT-BIH + SVDB) ---
    cdb_encoder, _ = load_checkpoint(Path("artifacts/checkpoints/cross_db_cnn1d.pt"), device="cpu")
    combined_train = _concat_partitions([mitdb_parts["train"], svdb_part], window_len=cfg.data.window_length)
    cdb_train_f = extract_partition_beat_features(cdb_encoder, combined_train)
    cdb_val_f = extract_partition_beat_features(cdb_encoder, mitdb_parts["val"])
    cdb_ds2_f = extract_partition_beat_features(cdb_encoder, mitdb_parts["test"])
    cdb_incart_f = extract_partition_beat_features(cdb_encoder, incart_part)

    cdb_tcn_ckpt = Path("artifacts/checkpoints/cross_db_seq_tcn.pt")
    cdb_res = train_sequence_tcn(
        train_features=cdb_train_f,
        train_labels=combined_train.y,
        train_record_ids=combined_train.record_ids,
        val_features=cdb_val_f,
        val_labels=mitdb_parts["val"].y,
        val_record_ids=mitdb_parts["val"].record_ids,
        checkpoint_path=cdb_tcn_ckpt,
        max_epochs=25,
        early_stopping_patience=6,
        seed=cfg.seed,
    )
    cdb_tcn, _ = load_sequence_checkpoint(cdb_tcn_ckpt, device="cpu")
    _, cdb_val_probs = predict_partition_sequence(cdb_tcn, cdb_val_f, mitdb_parts["val"].record_ids)
    cdb_mult, cdb_oof_f1, _ = tune_class_multipliers_patient_cv(
        mitdb_parts["val"].y, cdb_val_probs, mitdb_parts["val"].subject_ids, n_splits=5
    )
    cdb_ds2_eval, cdb_ds2_pred = _evaluate_seq(
        cdb_tcn, cdb_ds2_f, mitdb_parts["test"], cdb_mult, seed=cfg.seed, include_leave_out=True
    )
    cdb_incart_eval, _ = _evaluate_seq(
        cdb_tcn, cdb_incart_f, incart_part, cdb_mult, seed=cfg.seed, include_leave_out=False
    )
    cdb_s_fp = _s_fp_audit(mitdb_parts["test"].y, cdb_ds2_pred, mitdb_parts["test"].record_ids)

    latency = _measure_tcn_latency(cdb_tcn, feat_dim=cdb_train_f.shape[1], seq_len=32)

    report = {
        "encoder_parameters": sum(p.numel() for p in mit_encoder.parameters()),
        "tcn_parameters": mit_res.num_parameters,
        "total_parameters": sum(p.numel() for p in mit_encoder.parameters()) + mit_res.num_parameters,
        "receptive_field_beats": mit_res.receptive_field,
        "tcn_cpu_latency_32beat_window": latency,
        "mitdb_only": {
            "best_epoch": mit_res.best_epoch,
            "best_val_macro_f1": round(mit_res.best_val_macro_f1, 6),
            "tuned_val_oof_macro_f1": round(mit_oof_f1, 6),
            "class_multipliers": {CLASS_NAMES[i]: round(float(mit_mult[i]), 4) for i in range(4)},
            "ds2_strict": mit_ds2_eval,
            "s_fp_audit": mit_s_fp,
        },
        "cross_db": {
            "best_epoch": cdb_res.best_epoch,
            "best_val_macro_f1": round(cdb_res.best_val_macro_f1, 6),
            "tuned_val_oof_macro_f1": round(cdb_oof_f1, 6),
            "class_multipliers": {CLASS_NAMES[i]: round(float(cdb_mult[i]), 4) for i in range(4)},
            "ds2_strict": cdb_ds2_eval,
            "incartdb_external": cdb_incart_eval,
            "s_fp_audit": cdb_s_fp,
        },
    }

    out_path = Path("artifacts/metrics/wave3_sequence_evaluation.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)

    for label, ev in [
        ("WAVE 3.2 MIT-BIH DS2_strict", mit_ds2_eval),
        ("WAVE 3.2 CROSS-DB DS2_strict", cdb_ds2_eval),
        ("WAVE 3.2 CROSS-DB INCART", cdb_incart_eval),
    ]:
        o = ev["metrics_tuned"]["overall"]
        e = ev["ec57_tuned"]
        r = ev["ec57_record_average"]
        print(
            f"{label} | Acc={o['accuracy']:.4f} MacroF1={o['macro_f1']:.4f} BalAcc={o['balanced_accuracy']:.4f} "
            f"MCC={o['mcc']:.4f} | S_Se={e['S']['Se']:.4f} S_+P={e['S']['+P']:.4f} (avg {r['S']['avg_Se']:.3f}/{r['S']['avg_+P']:.3f}) "
            f"| V_Se={e['V']['Se']:.4f} V_+P={e['V']['+P']:.4f}"
        )
    print("MIT-BIH Wave 3.2 S-FP audit:", mit_s_fp)
    print("Cross-DB Wave 3.2 S-FP audit:", cdb_s_fp)
    print("TCN latency:", latency)


if __name__ == "__main__":
    main()
