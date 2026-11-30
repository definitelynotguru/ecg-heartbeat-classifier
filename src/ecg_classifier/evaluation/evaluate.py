"""Held-out test evaluation, baseline benchmarking, bootstrap CIs, and figure generation."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np

from ecg_classifier.config import ExperimentConfig
from ecg_classifier.data.annotations import CLASS_NAMES
from ecg_classifier.data.dataset import BeatPartition
from ecg_classifier.evaluation.baselines import (
    evaluate_logistic_regression_baseline,
    evaluate_majority_baseline,
)
from ecg_classifier.evaluation.bootstrap import patient_bootstrap_ci
from ecg_classifier.evaluation.metrics import compute_classification_metrics
from ecg_classifier.evaluation.thresholds import (
    tune_class_multipliers_patient_cv,
)
from ecg_classifier.evaluation.visualizations import (
    plot_class_distribution,
    plot_confusion_matrix,
    plot_macro_f1_curve,
    plot_per_class_metrics,
    plot_prediction_examples,
    plot_training_loss,
    plot_waveform_gallery,
)
from ecg_classifier.inference.predict import ECGPredictor

logger = logging.getLogger(__name__)


def _ec57_summary(metrics: dict[str, Any]) -> dict[str, dict[str, float | int]]:
    """Return ANSI/AAMI EC57 gross Se (sensitivity) and +P (positive predictivity) per class."""
    out: dict[str, dict[str, float | int]] = {}
    for cls in CLASS_NAMES:
        pc = metrics["per_class"][cls]
        out[cls] = {
            "support": int(pc["support"]),
            "Se": round(float(pc["recall"]), 6),
            "+P": round(float(pc["precision"]), 6),
            "Sp": round(float(pc["specificity"]), 6),
            "F1": round(float(pc["f1"]), 6),
        }
    return out


def compute_ec57_record_average(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    record_ids: np.ndarray,
) -> dict[str, dict[str, float | int]]:
    """Compute ANSI/AAMI EC57 per-record average Se and +P (mean across records with support > 0)."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    rids = np.asarray(record_ids)
    unique_recs = sorted(set(rids.tolist()))

    se_by_cls: dict[int, list[float]] = {c: [] for c in range(len(CLASS_NAMES))}
    pp_by_cls: dict[int, list[float]] = {c: [] for c in range(len(CLASS_NAMES))}

    for rec in unique_recs:
        mask = rids == rec
        yt_r = yt[mask]
        yp_r = yp[mask]
        for c in range(len(CLASS_NAMES)):
            tp = int(np.sum((yt_r == c) & (yp_r == c)))
            fn = int(np.sum((yt_r == c) & (yp_r != c)))
            fp = int(np.sum((yt_r != c) & (yp_r == c)))
            if tp + fn > 0:
                se_by_cls[c].append(tp / (tp + fn))
            if tp + fp > 0:
                pp_by_cls[c].append(tp / (tp + fp))

    out: dict[str, dict[str, float | int]] = {}
    for c, cls in enumerate(CLASS_NAMES):
        se_vals = se_by_cls[c]
        pp_vals = pp_by_cls[c]
        out[cls] = {
            "n_records_with_true": len(se_vals),
            "avg_Se": round(float(np.mean(se_vals)), 6) if se_vals else 0.0,
            "n_records_with_pred": len(pp_vals),
            "avg_+P": round(float(np.mean(pp_vals)), 6) if pp_vals else 0.0,
        }
    return out


def compute_leave_out_sensitivity(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    record_ids: np.ndarray,
) -> dict[str, Any]:
    """Report metrics excluding dominant minority records (232 for S, 213 for F)."""
    subsets = {
        "exclude_232": ("232",),
        "exclude_213": ("213",),
        "exclude_232_and_213": ("232", "213"),
    }
    results: dict[str, Any] = {}
    for key, excluded in subsets.items():
        mask = ~np.isin(record_ids, list(excluded))
        if int(np.sum(mask)) == 0:
            continue
        m = compute_classification_metrics(y_true[mask], y_pred[mask])
        results[key] = {
            "excluded_records": list(excluded),
            "num_beats": int(np.sum(mask)),
            "overall": m["overall"],
            "ec57": _ec57_summary(m),
        }
    return results


def measure_cpu_inference_latency(
    predictor: ECGPredictor,
    sample_segment: np.ndarray,
    sample_rr: np.ndarray | None = None,
    n_runs: int = 200,
) -> dict[str, float]:
    """Measure single-beat CPU inference latency (median and p95 in milliseconds)."""
    for _ in range(10):
        predictor.predict_segment(sample_segment, rr_features=sample_rr)

    latencies = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        predictor.predict_segment(sample_segment, rr_features=sample_rr)
        latencies.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(latencies, dtype=np.float64)
    return {
        "n_runs": n_runs,
        "median_ms": round(float(np.median(arr)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
        "min_ms": round(float(np.min(arr)), 4),
        "max_ms": round(float(np.max(arr)), 4),
    }


def evaluate_held_out_test(
    config: ExperimentConfig,
    partitions: dict[str, BeatPartition],
    audit: dict[str, Any],
    checkpoint_path: str | Path,
    history_path: str | Path | None = None,
    n_bootstrap: int = 1000,
    tune_thresholds: bool = True,
) -> dict[str, Any]:
    """Evaluate the selected checkpoint once on the held-out test set and generate all figures."""
    artifacts_dir = Path(config.paths.artifacts_dir)
    metrics_dir = artifacts_dir / "metrics"
    figures_dir = artifacts_dir / "figures"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    predictor = ECGPredictor.from_checkpoint(checkpoint_path, device="cpu")
    use_template = predictor.model.in_channels == 2
    test_part = partitions["test"]
    val_part = partitions["val"]
    train_part = partitions["train"]

    class_multipliers: np.ndarray | None = None
    val_threshold_info: dict[str, Any] | None = None
    if tune_thresholds:
        _, val_probs = predictor.predict_batch(
            val_part.waveform_tensor_array(use_template_channel=use_template),
            rr_features=val_part.aux_feature_array(use_template_scalars=use_template),
        )
        raw_val_preds = np.argmax(val_probs, axis=1)
        raw_val_f1 = float(compute_classification_metrics(val_part.y, raw_val_preds)["overall"]["macro_f1"])
        class_multipliers, tuned_val_f1, cv_folds = tune_class_multipliers_patient_cv(
            val_part.y,
            val_probs,
            val_part.subject_ids,
            n_splits=5,
        )
        val_threshold_info = {
            "method": "patient_grouped_cv_median",
            "n_val_subjects": int(np.unique(val_part.subject_ids).shape[0]),
            "raw_val_macro_f1": round(raw_val_f1, 6),
            "tuned_val_oof_macro_f1": round(tuned_val_f1, 6),
            "class_multipliers": {CLASS_NAMES[i]: round(float(class_multipliers[i]), 4) for i in range(len(CLASS_NAMES))},
            "cv_folds": cv_folds,
        }
        logger.info(
            "Validation patient-grouped CV threshold tuning: raw=%.4f -> oof=%.4f (multipliers=%s)",
            raw_val_f1,
            tuned_val_f1,
            val_threshold_info["class_multipliers"],
        )

    logger.info("Running single held-out test evaluation on %d beats (%d subjects).", len(test_part.y), len(set(test_part.subject_ids.tolist())))
    y_pred_raw, probs = predictor.predict_batch(
        test_part.waveform_tensor_array(use_template_channel=use_template),
        rr_features=test_part.aux_feature_array(use_template_scalars=use_template),
    )
    cnn_metrics_raw = compute_classification_metrics(test_part.y, y_pred_raw)

    if class_multipliers is not None:
        y_pred = np.argmax(probs * class_multipliers[None, :], axis=1).astype(np.int64)
        cnn_metrics = compute_classification_metrics(test_part.y, y_pred)
    else:
        y_pred = y_pred_raw
        cnn_metrics = cnn_metrics_raw

    logger.info("Computing patient-level cluster bootstrap CIs (%d resamples).", n_bootstrap)
    bootstrap_ci = patient_bootstrap_ci(
        y_true=test_part.y,
        y_pred=y_pred,
        subject_ids=test_part.subject_ids,
        n_bootstrap=n_bootstrap,
        seed=config.seed,
    )

    ec57_per_class = _ec57_summary(cnn_metrics)
    ec57_record_avg = compute_ec57_record_average(test_part.y, y_pred, test_part.record_ids)
    leave_out_sensitivity = compute_leave_out_sensitivity(test_part.y, y_pred, test_part.record_ids)

    logger.info("Evaluating reference baselines (MajorityClass and balanced LogisticRegression).")
    majority_metrics = evaluate_majority_baseline(train_part, test_part)
    logreg_metrics = evaluate_logistic_regression_baseline(train_part, test_part, seed=config.seed)

    sample_seg = test_part.waveform_tensor_array(use_template_channel=use_template)[0]
    sample_aux = test_part.aux_feature_array(use_template_scalars=use_template)
    sample_rr = sample_aux[0] if sample_aux is not None else None
    latency = measure_cpu_inference_latency(predictor, sample_seg, sample_rr=sample_rr, n_runs=200)

    # Save held-out test predictions for the interactive ECG Explorer dashboard.
    np.savez_compressed(
        metrics_dir / "test_predictions.npz",
        y_true=test_part.y,
        y_pred=y_pred,
        probs=probs,
        record_ids=test_part.record_ids,
        subject_ids=test_part.subject_ids,
        r_peaks=test_part.r_peaks,
    )

    # Generate all required scientific visualizations.
    generated_figures: dict[str, str] = {}
    generated_figures["confusion_matrix"] = str(
        plot_confusion_matrix(np.asarray(cnn_metrics["confusion_matrix"]), figures_dir / "confusion_matrix.png")
    )
    generated_figures["class_distribution"] = str(
        plot_class_distribution(audit, figures_dir / "class_distribution.png")
    )
    generated_figures["per_class_metrics"] = str(
        plot_per_class_metrics(cnn_metrics, figures_dir / "per_class_metrics.png")
    )
    generated_figures["waveform_gallery"] = str(
        plot_waveform_gallery(
            test_part,
            figures_dir / "waveform_examples.png",
            fs=config.data.expected_fs,
            pre_samples=config.data.pre_samples,
        )
    )
    generated_figures["correct_examples"] = str(
        plot_prediction_examples(
            model=predictor.model,
            partition=test_part,
            y_pred=y_pred,
            probs=probs,
            correct=True,
            out_path=figures_dir / "correct_examples.png",
            fs=config.data.expected_fs,
            pre_samples=config.data.pre_samples,
        )
    )
    generated_figures["misclassified_examples"] = str(
        plot_prediction_examples(
            model=predictor.model,
            partition=test_part,
            y_pred=y_pred,
            probs=probs,
            correct=False,
            out_path=figures_dir / "misclassified_examples.png",
            fs=config.data.expected_fs,
            pre_samples=config.data.pre_samples,
        )
    )

    if history_path is not None and Path(history_path).exists():
        hist_payload = json.loads(Path(history_path).read_text(encoding="utf-8"))
        history = hist_payload["history"]
        best_epoch = int(hist_payload["best_epoch"])
        generated_figures["training_loss"] = str(
            plot_training_loss(history, best_epoch, figures_dir / "training_loss.png")
        )
        generated_figures["macro_f1_curve"] = str(
            plot_macro_f1_curve(history, best_epoch, figures_dir / "macro_f1_curve.png")
        )

    report: dict[str, Any] = {
        "split_mode": config.data.split_mode,
        "strict_subject_disjoint": audit["strict_subject_disjoint"],
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_epoch": predictor.checkpoint_info["epoch"],
        "checkpoint_val_macro_f1": predictor.checkpoint_info["val_macro_f1"],
        "trainable_parameters": predictor.model.count_trainable_parameters(),
        "use_rr_features": predictor.model.num_rr_features > 0,
        "num_rr_features": predictor.model.num_rr_features,
        "cpu_single_beat_latency": latency,
        "val_threshold_tuning": val_threshold_info,
        "test_metrics_cnn": cnn_metrics,
        "test_metrics_cnn_raw": cnn_metrics_raw,
        "ec57_per_class": ec57_per_class,
        "ec57_record_average": ec57_record_avg,
        "leave_out_sensitivity": leave_out_sensitivity,
        "patient_bootstrap_ci": bootstrap_ci,
        "baselines": {
            "majority": majority_metrics,
            "logistic_regression": logreg_metrics,
        },
        "generated_figures": generated_figures,
    }

    report_path = metrics_dir / "test_evaluation.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("Saved held-out evaluation report to %s", report_path)
    return report
