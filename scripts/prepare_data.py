#!/usr/bin/env python3
"""Download, audit, preprocess, segment, and cache the MIT-BIH Arrhythmia Database."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from ecg_classifier.config import load_config
from ecg_classifier.data.dataset import prepare_datasets

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("prepare_data")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare and audit MIT-BIH ECG heartbeat datasets.")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--force", action="store_true", help="Rebuild cache even if valid.")
    args = parser.parse_args()

    config = load_config(args.config)
    _, audit = prepare_datasets(config, force_reprocess=args.force, download_if_missing=True)

    logger.info("Dataset preparation complete (hash=%s).", audit["preprocessing_hash"])
    logger.info("Totals: %s", json.dumps(audit["totals"]))
    logger.info("Partitions: %s", json.dumps(audit["partitions"]))
    logger.info("Subject overlaps: %s", json.dumps(audit["subject_overlaps"]))


if __name__ == "__main__":
    main()
