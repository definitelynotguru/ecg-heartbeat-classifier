"""MIT-BIH Arrhythmia Database downloader using WFDB."""

from __future__ import annotations

import logging
from pathlib import Path

import wfdb

from ecg_classifier.data.splits import ALL_MITDB_RECORDS

logger = logging.getLogger(__name__)


def record_files_present(raw_dir: Path, record_id: str) -> bool:
    """Check whether the .hea, .dat, and .atr files exist for a record."""
    return all((raw_dir / f"{record_id}{ext}").exists() for ext in (".hea", ".dat", ".atr"))


def download_mitdb(
    raw_dir: str | Path,
    records: tuple[str, ...] = ALL_MITDB_RECORDS,
    overwrite: bool = False,
) -> dict[str, list[str]]:
    """Download MIT-BIH records from PhysioNet via WFDB, skipping already-present records."""
    target_dir = Path(raw_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    already_present: list[str] = []
    to_download: list[str] = []

    for rec in records:
        if not overwrite and record_files_present(target_dir, rec):
            already_present.append(rec)
        else:
            to_download.append(rec)

    downloaded: list[str] = []
    failed: list[str] = []

    if to_download:
        logger.info("Downloading %d MIT-BIH records from PhysioNet to %s", len(to_download), target_dir)
        files_to_fetch: list[str] = []
        for rec in to_download:
            files_to_fetch.extend([f"{rec}.hea", f"{rec}.dat", f"{rec}.atr"])
        try:
            wfdb.dl_files("mitdb", dl_dir=str(target_dir), files=files_to_fetch)
        except Exception as exc:
            logger.warning("Batch download failed (%s); falling back to per-record download.", exc)
            for rec in to_download:
                try:
                    wfdb.dl_files(
                        "mitdb",
                        dl_dir=str(target_dir),
                        files=[f"{rec}.hea", f"{rec}.dat", f"{rec}.atr"],
                    )
                except Exception as rec_exc:
                    logger.error("Failed to download record %s: %s", rec, rec_exc)

        for rec in to_download:
            if record_files_present(target_dir, rec):
                downloaded.append(rec)
            else:
                failed.append(rec)

    return {
        "already_present": already_present,
        "downloaded": downloaded,
        "failed": failed,
    }
