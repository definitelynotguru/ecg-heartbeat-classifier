"""Download, resample to 360 Hz, and cache SVDB and INCART databases."""

from __future__ import annotations

import logging
from ecg_classifier.data.external_dbs import prepare_external_database

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def main() -> None:
    svdb_part, svdb_audit = prepare_external_database(
        db_name="svdb",
        raw_dir="data/raw/svdb",
        processed_path="data/processed/svdb.npz",
        metadata_path="data/metadata/svdb_audit.json",
    )
    print("SVDB:", svdb_audit["summary"])

    incart_part, incart_audit = prepare_external_database(
        db_name="incartdb",
        raw_dir="data/raw/incartdb",
        processed_path="data/processed/incartdb.npz",
        metadata_path="data/metadata/incartdb_audit.json",
    )
    print("INCART:", incart_audit["summary"])


if __name__ == "__main__":
    main()
