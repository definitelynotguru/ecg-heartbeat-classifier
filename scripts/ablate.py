#!/usr/bin/env python3
"""Controlled validation-only ablation comparing filtering and class-imbalance strategies.

Never touches the held-out test partition. All selections are made strictly on validation Macro F1.
"""

from __future__ import annotations

import json
import logging
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch

from ecg_classifier.config import load_config
from ecg_classifier.data.dataset import prepare_datasets
from ecg_classifier.training.train import train_model

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("ablate")


def _run_single_experiment(spec: tuple[str, bool, str]) -> dict[str, Any]:
    name, bp_enabled, strategy = spec
    torch.set_num_threads(1)
    base_cfg = load_config("configs/default.yaml")
    out_dir = Path("artifacts/metrics/ablations")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Isolate processed cache directories so bandpass and raw workers never collide.
    cache_suffix = "bandpass" if bp_enabled else "raw"
    cfg = replace(
        base_cfg,
        paths=replace(
            base_cfg.paths,
            processed_dir=f"data/processed_{cache_suffix}" if not bp_enabled else base_cfg.paths.processed_dir,
            metadata_dir=f"data/metadata_{cache_suffix}" if not bp_enabled else base_cfg.paths.metadata_dir,
        ),
        data=replace(
            base_cfg.data,
            bandpass=replace(base_cfg.data.bandpass, enabled=bp_enabled),
        ),
        training=replace(
            base_cfg.training,
            imbalance_strategy=strategy,
            max_epochs=20,
            early_stopping_patience=6,
        ),
    )
    partitions, _ = prepare_datasets(cfg, force_reprocess=False, download_if_missing=False)
    ckpt_path = out_dir / f"{name}.pt"
    hist_path = out_dir / f"{name}_history.json"
    res = train_model(
        config=cfg,
        train_part=partitions["train"],
        val_part=partitions["val"],
        checkpoint_path=ckpt_path,
        history_path=hist_path,
        device_str="cpu",
    )
    best_row = res.history[res.best_epoch - 1]
    return {
        "name": name,
        "bandpass_enabled": bp_enabled,
        "imbalance_strategy": strategy,
        "class_weights": res.class_weights,
        "best_epoch": res.best_epoch,
        "val_macro_f1": round(res.best_val_macro_f1, 4),
        "val_balanced_accuracy": round(float(best_row["val_balanced_accuracy"]), 4),
        "val_mcc": round(float(best_row["val_mcc"]), 4),
        "val_accuracy": round(float(best_row["val_accuracy"]), 4),
        "val_per_class_f1": best_row["val_per_class_f1"],
        "train_seconds": round(res.total_train_seconds, 2),
    }


def run_ablations() -> list[dict[str, Any]]:
    base_cfg = load_config("configs/default.yaml")
    # Pre-warm both bandpass and raw caches once before spawning workers.
    prepare_datasets(base_cfg, force_reprocess=False, download_if_missing=True)
    raw_cfg = replace(
        base_cfg,
        paths=replace(
            base_cfg.paths,
            processed_dir="data/processed_raw",
            metadata_dir="data/metadata_raw",
        ),
        data=replace(
            base_cfg.data,
            bandpass=replace(base_cfg.data.bandpass, enabled=False),
        ),
    )
    prepare_datasets(raw_cfg, force_reprocess=False, download_if_missing=False)

    experiments = [
        ("bandpass_unweighted", True, "unweighted"),
        ("bandpass_sqrt_inverse", True, "sqrt_inverse"),
        ("bandpass_inverse", True, "inverse"),
        ("bandpass_weighted_sampler", True, "weighted_sampler"),
        ("raw_sqrt_inverse", False, "sqrt_inverse"),
    ]

    results_map: dict[str, dict[str, Any]] = {}
    logger.info("Launching %d validation ablations in parallel (1 thread each)...", len(experiments))
    with ProcessPoolExecutor(max_workers=len(experiments)) as pool:
        futures = {pool.submit(_run_single_experiment, spec): spec[0] for spec in experiments}
        for fut in as_completed(futures):
            row = fut.result()
            results_map[row["name"]] = row
            logger.info(
                "Finished %-26s | val_macro_f1=%.4f | bal_acc=%.4f | mcc=%.4f | per_class=%s (%.1fs)",
                row["name"],
                row["val_macro_f1"],
                row["val_balanced_accuracy"],
                row["val_mcc"],
                row["val_per_class_f1"],
                row["train_seconds"],
            )

    results = [results_map[spec[0]] for spec in experiments]
    summary_path = Path("artifacts/metrics/validation_ablations.json")
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    logger.info("Saved validation ablation table to %s", summary_path)
    return results


if __name__ == "__main__":
    run_ablations()
