#!/usr/bin/env python3
"""Evaluate the trained ECGCNN1D checkpoint once on the held-out test set and generate figures."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from ecg_classifier.config import load_config
from ecg_classifier.data.dataset import prepare_datasets
from ecg_classifier.evaluation.evaluate import evaluate_held_out_test

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("evaluate")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate best ECGCNN1D checkpoint on held-out DS2_strict.")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--checkpoint", type=Path, default=Path("artifacts/checkpoints/best_cnn1d.pt"))
    parser.add_argument("--history", type=Path, default=Path("artifacts/metrics/training_history.json"))
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    args = parser.parse_args()

    config = load_config(args.config)
    partitions, audit = prepare_datasets(config, force_reprocess=False, download_if_missing=True)
    report = evaluate_held_out_test(
        config=config,
        partitions=partitions,
        audit=audit,
        checkpoint_path=args.checkpoint,
        history_path=args.history,
        n_bootstrap=args.n_bootstrap,
    )
    logger.info("Held-out CNN overall metrics: %s", json.dumps(report["test_metrics_cnn"]["overall"]))
    logger.info("Held-out CNN per-class metrics: %s", json.dumps(report["test_metrics_cnn"]["per_class"]))


if __name__ == "__main__":
    main()
