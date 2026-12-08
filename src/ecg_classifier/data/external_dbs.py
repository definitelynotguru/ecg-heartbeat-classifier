"""Download, 360 Hz resample, and preprocess external PhysioNet ECG databases (SVDB & INCART)."""

from __future__ import annotations

import json
import logging
import math
import re
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import wfdb
from scipy.signal import resample_poly

from ecg_classifier.data.annotations import CLASS_NAMES, audit_annotation_symbols
from ecg_classifier.data.dataset import BeatPartition, _concat_partitions, _partition_summary, load_partition, save_partition
from ecg_classifier.data.preprocessing import bandpass_filter
from ecg_classifier.data.segmentation import segment_record_beats
from ecg_classifier.data.template_features import compute_record_template_features

logger = logging.getLogger(__name__)

EXTERNAL_CHANNEL_PRIORITY: tuple[str, ...] = ("MLII", "II", "ECG1", "MLIII", "V5", "V4", "V3", "V2", "V1")

# Official PhysioNet European ST-T Database (EDB) multi-recording subject groups (90 records -> 79 subjects).
EDB_SUBJECT_ALIASES: dict[str, str] = {
    "e0119": "e0118",
    "e0121": "e0118",
    "e0122": "e0118",
    "e0124": "e0123",
    "e0125": "e0123",
    "e0126": "e0123",
    "e0133": "e0129",
    "e0139": "e0136",
    "e0148": "e0147",
    "e0155": "e0154",
    "e0163": "e0162",
}


def _select_external_channel(sig_names: Sequence[str], priority: Sequence[str] = EXTERNAL_CHANNEL_PRIORITY) -> tuple[int, str]:
    normalized = [s.strip().upper() for s in sig_names]
    for target in priority:
        t = target.upper()
        if t in normalized:
            idx = normalized.index(t)
            return idx, str(sig_names[idx])
    return 0, str(sig_names[0])


def resample_signal_and_peaks(
    signal: np.ndarray,
    ann_samples: np.ndarray,
    orig_fs: int,
    target_fs: int = 360,
) -> tuple[np.ndarray, np.ndarray]:
    """Resample a 1D ECG signal and its integer annotation sample indices to target_fs."""
    sig = np.asarray(signal, dtype=np.float64)
    peaks = np.asarray(ann_samples, dtype=np.int64)
    if int(orig_fs) == int(target_fs):
        return sig, peaks

    g = math.gcd(int(target_fs), int(orig_fs))
    up = int(target_fs) // g
    down = int(orig_fs) // g
    resampled = resample_poly(sig, up=up, down=down).astype(np.float64)
    scale = float(target_fs) / float(orig_fs)
    new_peaks = np.rint(peaks.astype(np.float64) * scale).astype(np.int64)
    new_peaks = np.clip(new_peaks, 0, max(0, resampled.shape[0] - 1))
    return resampled, new_peaks


def _extract_patient_id(db_name: str, rec_id: str, comments: Sequence[str] | None) -> str:
    """Parse patient ID from WFDB header comments (strictly required for INCART)."""
    if comments:
        joined = " ".join(str(c) for c in comments)
        match = re.search(r"patient\s*#?\s*(\d+)", joined, flags=re.IGNORECASE)
        if match:
            return f"{db_name}_p{int(match.group(1)):02d}"
    if db_name.lower() == "incartdb":
        raise ValueError(
            f"INCART record '{rec_id}' is missing a parseable 'patient <id>' header comment "
            f"(comments={comments!r}); refusing silent record-ID fallback."
        )
    if db_name.lower() == "edb":
        canonical = EDB_SUBJECT_ALIASES.get(rec_id, rec_id)
        return f"edb_{canonical}"
    return f"{db_name}_{rec_id}"


def prepare_external_database(
    db_name: str,
    raw_dir: str | Path,
    processed_path: str | Path,
    metadata_path: str | Path,
    allow_ari_fallback: bool = False,
    record_ids: list[str] | None = None,
    target_fs: int = 360,
    pre_samples: int = 90,
    post_samples: int = 166,
    bandpass_low_hz: float = 0.5,
    bandpass_high_hz: float = 40.0,
    bandpass_order: int = 4,
    force_reprocess: bool = False,
) -> tuple[BeatPartition, dict[str, Any]]:
    """Download, resample to 360 Hz, filter, segment, and cache an external PhysioNet DB."""
    proc_p = Path(processed_path)
    meta_p = Path(metadata_path)
    if not force_reprocess and proc_p.exists() and meta_p.exists():
        logger.info("Loaded cached external database %s from %s", db_name, proc_p)
        return load_partition(proc_p), json.loads(meta_p.read_text(encoding="utf-8"))

    raw_p = Path(raw_dir)
    raw_p.mkdir(parents=True, exist_ok=True)
    proc_p.parent.mkdir(parents=True, exist_ok=True)
    meta_p.parent.mkdir(parents=True, exist_ok=True)

    rec_list = record_ids if record_ids is not None else wfdb.get_record_list(db_name)
    logger.info("Preparing external database %s (%d records)...", db_name, len(rec_list))

    # Download any missing records cleanly via wfdb.dl_database.
    def _ann_present(rec: str) -> bool:
        return (raw_p / f"{rec}.atr").exists() or (raw_p / f"{rec}.ari").exists()

    missing = [r for r in rec_list if not ((raw_p / f"{r}.hea").exists() and (raw_p / f"{r}.dat").exists() and _ann_present(r))]
    if missing:
        logger.info("Downloading %d missing records from PhysioNet '%s'...", len(missing), db_name)
        wfdb.dl_database(db_name, dl_dir=str(raw_p), records=missing, keep_subdirs=False, overwrite=False)

    parts: list[BeatPartition] = []
    record_audits: list[dict[str, Any]] = []
    failed_records: list[str] = []

    for rec_id in rec_list:
        rec_base = str(raw_p / rec_id)
        try:
            rec = wfdb.rdrecord(rec_base)
            try:
                ann = wfdb.rdann(rec_base, "atr")
                ann_ext = "atr"
            except Exception:
                if not allow_ari_fallback:
                    raise
                # some databases (e.g. SDDB) distribute a subset of records with only
                # the secondary annotator's labels (.ari). WARNING: for SDDB these are
                # UNAUDITED machine annotations (the audited set is .atr) — suitable for
                # signal exploration, not reference-quality evaluation.
                ann = wfdb.rdann(rec_base, "ari")
                ann_ext = "ari"
        except Exception as exc:
            logger.warning("Failed to load %s/%s: %s", db_name, rec_id, exc)
            failed_records.append(rec_id)
            continue

        orig_fs = int(round(float(rec.fs)))
        ch_idx, ch_name = _select_external_channel(rec.sig_name)
        raw_sig = np.asarray(rec.p_signal[:, ch_idx], dtype=np.float64)
        if np.any(~np.isfinite(raw_sig)):
            finite_mask = np.isfinite(raw_sig)
            fill = float(np.median(raw_sig[finite_mask])) if np.any(finite_mask) else 0.0
            raw_sig = np.where(finite_mask, raw_sig, fill)

        sig_360, peaks_360 = resample_signal_and_peaks(raw_sig, np.asarray(ann.sample, dtype=np.int64), orig_fs=orig_fs, target_fs=target_fs)
        filtered = bandpass_filter(sig_360, fs=target_fs, lowcut_hz=bandpass_low_hz, highcut_hz=bandpass_high_hz, order=bandpass_order)

        symbols = [str(s) for s in ann.symbol]
        ann_audit = audit_annotation_symbols(symbols)
        seg_res = segment_record_beats(
            signal=filtered,
            annotation_samples=peaks_360,
            annotation_symbols=symbols,
            pre_samples=pre_samples,
            post_samples=post_samples,
            boundary_mode="drop",
            normalize=True,
            fs=target_fs,
        )
        n_beats = int(seg_res.labels.shape[0])
        subj_id = _extract_patient_id(db_name, rec_id, getattr(rec, "comments", None))
        rec_tag = f"{db_name}_{rec_id}"

        if n_beats > 0:
            tmpl_resid, tmpl_scalars = compute_record_template_features(seg_res.segments)
            parts.append(
                BeatPartition(
                    X=seg_res.segments,
                    y=seg_res.labels,
                    record_ids=np.full(n_beats, rec_tag, dtype="<U16"),
                    subject_ids=np.full(n_beats, subj_id, dtype="<U16"),
                    r_peaks=seg_res.r_peaks,
                    raw_symbols=seg_res.raw_symbols,
                    rr_features=seg_res.rr_features,
                    template_residuals=tmpl_resid,
                    template_scalars=tmpl_scalars,
                )
            )

        record_audits.append(
            {
                "record_id": rec_tag,
                "subject_id": subj_id,
                "orig_fs": orig_fs,
                "target_fs": target_fs,
                "selected_channel": ch_name,
                "extracted_beats": n_beats,
                "class_counts": ann_audit["target_counts"],
            }
        )

    if failed_records:
        raise RuntimeError(
            f"Failed to load {len(failed_records)} required {db_name} record(s): {sorted(failed_records)}. "
            "Refusing to write incomplete cached dataset."
        )

    merged = _concat_partitions(parts, window_len=pre_samples + post_samples)
    save_partition(proc_p, merged)
    summary = _partition_summary(merged)
    audit = {
        "database": db_name,
        "target_fs": target_fs,
        "loaded_records": len(record_audits),
        "failed_records": failed_records,
        "summary": summary,
        "records": record_audits,
    }
    meta_p.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    logger.info("Prepared %s: %s", db_name, summary)
    return merged, audit
