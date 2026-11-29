"""Held-out test evaluation, baseline benchmarking, bootstrap CIs, and figure generation."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np

from ecg_classifier.config import ExperimentConfig
from ecg_classifier.data.dataset import BeatPartition
from ecg_classifier.evaluation.baselines import (
    evaluate_logistic_regression_baseline,
    evaluate_majority_baseline,
)
from ecg_classifier.evaluation.bootstrap import patient_bootstrap_ci
from ecg_classifier.evaluation.metrics import compute_classification_metrics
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


def measure_cpu_inference_latency(
    predictor: ECGPredictor,
    sample_segment: np.ndarray,
    n_runs: int = 200,
) -> dict[str, float]:
    """Measure single-beat CPU inference latency (median and p95 in milliseconds)."""
    # Warmup
    for _ in range(10):
        predictor.predict_segment(sample_segment)

    latencies = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        predictor.predict_segment(sample_segment)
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
) -> dict[str, Any]:
    """Evaluate the selected checkpoint once on the held-out test set and generate all figures."""
    artifacts_dir = Path(config.paths.artifacts_dir)
    metrics_dir = artifacts_dir / "metrics"
    figures_dir = artifacts_dir / "figures"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    predictor = ECGPredictor.from_checkpoint(checkpoint_path, device="cpu")
    test_part = partitions["test"]
    train_part = partitions["train"]

    logger.info("Running single held-out test evaluation on %d beats (%d subjects).", len(test_part.y), len(set(test_part.subject_ids.tolist())))
    y_pred, probs = predictor.predict_batch(test_part.X)
    cnn_metrics = compute_classification_metrics(test_part.y, y_pred)

    logger.info("Computing patient-level cluster bootstrap CIs (%d resamples).", n_bootstrap)
    bootstrap_ci = patient_bootstrap_ci(
        y_true=test_part.y,
        y_pred=y_pred,
        subject_ids=test_part.subject_ids,
        n_bootstrap=n_bootstrap,
        seed=config.seed,
    )

    logger.info("Evaluating reference baselines (MajorityClass and balanced LogisticRegression).")
    majority_metrics = evaluate_majority_baseline(train_part, test_part)
    logreg_metrics = evaluate_logistic_regression_baseline(train_part, test_part, seed=config.seed)

    latency = measure_cpu_inference_latency(predictor, test_part.X[0], n_runs=200)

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
        "cpu_single_beat_latency": latency,
        "test_metrics_cnn": cnn_metrics,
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
