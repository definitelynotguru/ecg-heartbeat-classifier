#!/usr/bin/env python3
"""Train the lightweight 1D CNN ECG heartbeat classifier on CPU."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from ecg_classifier.config import load_config
from ecg_classifier.data.dataset import prepare_datasets
from ecg_classifier.training.train import train_model

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("train")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ECGCNN1D on cached MIT-BIH partitions.")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--checkpoint", type=Path, default=Path("artifacts/checkpoints/best_cnn1d.pt"))
    parser.add_argument("--history", type=Path, default=Path("artifacts/metrics/training_history.json"))
    args = parser.parse_args()

    config = load_config(args.config)
    partitions, _ = prepare_datasets(config, force_reprocess=False, download_if_missing=True)
    result = train_model(
        config=config,
        train_part=partitions["train"],
        val_part=partitions["val"],
        checkpoint_path=args.checkpoint,
        history_path=args.history,
        device_str="cpu",
    )
    logger.info(
        "Training finished in %.2fs | best_epoch=%d | best_val_macro_f1=%.4f | ckpt=%s",
        result.total_train_seconds,
        result.best_epoch,
        result.best_val_macro_f1,
        result.best_checkpoint_path,
    )


if __name__ == "__main__":
    main()
