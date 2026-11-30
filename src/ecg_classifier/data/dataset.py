"""End-to-end dataset builder, disk caching, audit report, and PyTorch Dataset."""

from __future__ import annotations

import json
import logging
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from ecg_classifier.config import ExperimentConfig
from ecg_classifier.data.annotations import CLASS_NAMES, audit_annotation_symbols
from ecg_classifier.data.download import download_mitdb
from ecg_classifier.data.preprocessing import bandpass_filter
from ecg_classifier.data.records import load_mitdb_record
from ecg_classifier.data.rr_features import NUM_RR_FEATURES, compute_record_rr_features
from ecg_classifier.data.segmentation import segment_record_beats
from ecg_classifier.data.template_features import NUM_TEMPLATE_SCALARS, compute_record_template_features
from ecg_classifier.data.splits import (
    ALL_MITDB_RECORDS,
    SplitDefinition,
    get_split_definition,
    record_to_subject,
    verify_no_subject_overlap,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class BeatPartition:
    X: np.ndarray  # float32, shape (N, L)
    y: np.ndarray  # int64, shape (N,)
    record_ids: np.ndarray  # str, shape (N,)
    subject_ids: np.ndarray  # str, shape (N,)
    r_peaks: np.ndarray  # int64, shape (N,)
    raw_symbols: np.ndarray  # str, shape (N,)
    rr_features: np.ndarray | None = None  # float32, shape (N, 6)
    template_residuals: np.ndarray | None = None  # float32, shape (N, L)
    template_scalars: np.ndarray | None = None  # float32, shape (N, 3)

    def waveform_tensor_array(self, use_template_channel: bool = False) -> np.ndarray:
        """Return (N, 1, L) or (N, 2, L) float32 waveform input array."""
        x = self.X.astype(np.float32)
        if not use_template_channel:
            return x[:, None, :]
        if self.template_residuals is None:
            raise ValueError("use_template_channel=True requires partition.template_residuals.")
        return np.stack([x, self.template_residuals.astype(np.float32)], axis=1)

    def aux_feature_array(self, use_template_scalars: bool = False) -> np.ndarray | None:
        """Return (N, 6) RR features or (N, 9) RR + template scalar features."""
        if self.rr_features is None:
            return None
        rr = self.rr_features.astype(np.float32)
        if not use_template_scalars:
            return rr
        if self.template_scalars is None:
            raise ValueError("use_template_scalars=True requires partition.template_scalars.")
        return np.concatenate([rr, self.template_scalars.astype(np.float32)], axis=1)


def _compute_partition_templates(X: np.ndarray, record_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute strictly causal per-record median beat templates across a partition."""
    n, win_len = X.shape
    residuals = np.zeros((n, win_len), dtype=np.float32)
    scalars = np.zeros((n, NUM_TEMPLATE_SCALARS), dtype=np.float32)
    for rec in sorted(set(record_ids.tolist())):
        idx = np.flatnonzero(record_ids == rec)
        res, sc = compute_record_template_features(X[idx])
        residuals[idx] = res
        scalars[idx] = sc
    return residuals, scalars


class ECGBeatDataset(Dataset):
    """Lightweight PyTorch Dataset wrapping a preprocessed BeatPartition."""

    def __init__(
        self,
        partition: BeatPartition,
        use_rr_features: bool = False,
        use_template_channel: bool = False,
    ) -> None:
        self.X = torch.from_numpy(partition.waveform_tensor_array(use_template_channel=use_template_channel))
        self.y = torch.from_numpy(partition.y).long()
        self.use_rr_features = bool(use_rr_features)
        if self.use_rr_features:
            aux = partition.aux_feature_array(use_template_scalars=use_template_channel)
            if aux is None:
                raise ValueError("use_rr_features=True requires partition.rr_features to be populated.")
            self.rr = torch.from_numpy(aux)
        else:
            self.rr = None

    def __len__(self) -> int:
        return int(self.y.shape[0])

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, ...]:
        if self.use_rr_features and self.rr is not None:
            return self.X[idx], self.rr[idx], self.y[idx]
        return self.X[idx], self.y[idx]


def save_partition(path: Path, partition: BeatPartition) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rr = (
        partition.rr_features.astype(np.float32)
        if partition.rr_features is not None
        else np.zeros((partition.y.shape[0], NUM_RR_FEATURES), dtype=np.float32)
    )
    if partition.template_residuals is not None and partition.template_scalars is not None:
        t_res = partition.template_residuals.astype(np.float32)
        t_sc = partition.template_scalars.astype(np.float32)
    else:
        t_res, t_sc = _compute_partition_templates(partition.X, partition.record_ids)
    np.savez_compressed(
        path,
        X=partition.X,
        y=partition.y,
        record_ids=partition.record_ids,
        subject_ids=partition.subject_ids,
        r_peaks=partition.r_peaks,
        raw_symbols=partition.raw_symbols,
        rr_features=rr,
        template_residuals=t_res,
        template_scalars=t_sc,
    )


def load_partition(path: Path) -> BeatPartition:
    with np.load(path, allow_pickle=False) as data:
        X = data["X"].astype(np.float32)
        rec_ids = data["record_ids"]
        if "rr_features" in data.files:
            rr = data["rr_features"].astype(np.float32)
        else:
            r_peaks = data["r_peaks"].astype(np.int64)
            rr = np.zeros((r_peaks.shape[0], NUM_RR_FEATURES), dtype=np.float32)
            for rec in sorted(set(rec_ids.tolist())):
                idx = np.flatnonzero(rec_ids == rec)
                rr[idx] = compute_record_rr_features(r_peaks[idx], fs=360)
        if "template_residuals" in data.files and "template_scalars" in data.files:
            t_res = data["template_residuals"].astype(np.float32)
            t_sc = data["template_scalars"].astype(np.float32)
        else:
            t_res, t_sc = _compute_partition_templates(X, rec_ids)
        return BeatPartition(
            X=X,
            y=data["y"].astype(np.int64),
            record_ids=rec_ids,
            subject_ids=data["subject_ids"],
            r_peaks=data["r_peaks"].astype(np.int64),
            raw_symbols=data["raw_symbols"],
            rr_features=rr,
            template_residuals=t_res,
            template_scalars=t_sc,
        )


def _concat_partitions(items: list[BeatPartition], window_len: int) -> BeatPartition:
    if not items:
        return BeatPartition(
            X=np.empty((0, window_len), dtype=np.float32),
            y=np.empty((0,), dtype=np.int64),
            record_ids=np.empty((0,), dtype="<U8"),
            subject_ids=np.empty((0,), dtype="<U16"),
            r_peaks=np.empty((0,), dtype=np.int64),
            raw_symbols=np.empty((0,), dtype="<U4"),
            rr_features=np.empty((0, NUM_RR_FEATURES), dtype=np.float32),
            template_residuals=np.empty((0, window_len), dtype=np.float32),
            template_scalars=np.empty((0, NUM_TEMPLATE_SCALARS), dtype=np.float32),
        )
    X_cat = np.concatenate([p.X for p in items], axis=0)
    rec_cat = np.concatenate([p.record_ids for p in items], axis=0)
    if all(p.template_residuals is not None and p.template_scalars is not None for p in items):
        t_res = np.concatenate([p.template_residuals for p in items], axis=0)  # type: ignore[arg-type]
        t_sc = np.concatenate([p.template_scalars for p in items], axis=0)  # type: ignore[arg-type]
    else:
        t_res, t_sc = _compute_partition_templates(X_cat, rec_cat)
    return BeatPartition(
        X=X_cat,
        y=np.concatenate([p.y for p in items], axis=0),
        record_ids=rec_cat,
        subject_ids=np.concatenate([p.subject_ids for p in items], axis=0),
        r_peaks=np.concatenate([p.r_peaks for p in items], axis=0),
        raw_symbols=np.concatenate([p.raw_symbols for p in items], axis=0),
        rr_features=np.concatenate(
            [
                p.rr_features
                if p.rr_features is not None
                else np.zeros((p.y.shape[0], NUM_RR_FEATURES), dtype=np.float32)
                for p in items
            ],
            axis=0,
        ),
        template_residuals=t_res,
        template_scalars=t_sc,
    )


def _partition_summary(partition: BeatPartition) -> dict[str, Any]:
    counts = Counter(int(v) for v in partition.y)
    return {
        "num_beats": int(partition.y.shape[0]),
        "num_records": len(set(partition.record_ids.tolist())),
        "num_subjects": len(set(partition.subject_ids.tolist())),
        "class_counts": {CLASS_NAMES[i]: int(counts.get(i, 0)) for i in range(len(CLASS_NAMES))},
    }


def _cache_is_valid(processed_dir: Path, metadata_dir: Path, expected_hash: str) -> bool:
    manifest_path = metadata_dir / "cache_manifest.json"
    if not manifest_path.exists():
        return False
    for name in ("train.npz", "val.npz", "test.npz"):
        if not (processed_dir / name).exists():
            return False
    if not (metadata_dir / "dataset_audit.json").exists():
        return False
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    return manifest.get("preprocessing_hash") == expected_hash


def prepare_datasets(
    config: ExperimentConfig,
    force_reprocess: bool = False,
    download_if_missing: bool = True,
) -> tuple[dict[str, BeatPartition], dict[str, Any]]:
    """Download (if needed), audit, preprocess, split, and cache MIT-BIH partitions."""
    raw_dir = Path(config.paths.raw_dir)
    processed_dir = Path(config.paths.processed_dir)
    metadata_dir = Path(config.paths.metadata_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)
    metadata_dir.mkdir(parents=True, exist_ok=True)

    config_hash = config.preprocessing_hash()
    if not force_reprocess and _cache_is_valid(processed_dir, metadata_dir, config_hash):
        logger.info("Loaded valid cached datasets (hash=%s).", config_hash)
        partitions = {
            name: load_partition(processed_dir / f"{name}.npz")
            for name in ("train", "val", "test")
        }
        audit = json.loads((metadata_dir / "dataset_audit.json").read_text(encoding="utf-8"))
        return partitions, audit

    download_summary: dict[str, list[str]] = {"already_present": [], "downloaded": [], "failed": []}
    if download_if_missing:
        download_summary = download_mitdb(raw_dir, records=ALL_MITDB_RECORDS)

    split: SplitDefinition = get_split_definition(
        mode=config.data.split_mode,
        exclude_paced=config.data.exclude_paced_records,
    )
    if split.strict_subject_disjoint:
        verify_no_subject_overlap(split)

    partition_lookup: dict[str, str] = {}
    for rec in split.train_records:
        partition_lookup[rec] = "train"
    for rec in split.val_records:
        partition_lookup[rec] = "val"
    for rec in split.test_records:
        partition_lookup[rec] = "test"

    buckets: dict[str, list[BeatPartition]] = {"train": [], "val": [], "test": []}
    record_audits: list[dict[str, Any]] = []
    failed_records: list[str] = list(download_summary["failed"])

    total_excluded_q = 0
    total_excluded_non_beat = 0
    total_dropped_boundary = 0
    total_padded_boundary = 0

    for rec_id in ALL_MITDB_RECORDS:
        subject_id = record_to_subject(rec_id)
        if rec_id in split.excluded_records:
            record_audits.append(
                {
                    "record_id": rec_id,
                    "subject_id": subject_id,
                    "partition": "excluded",
                    "status": "excluded_paced",
                    "reason": "Excluded per ANSI/AAMI EC57 paced recording recommendation.",
                }
            )
            continue

        part_name = partition_lookup.get(rec_id)
        if part_name is None:
            continue

        try:
            loaded = load_mitdb_record(
                raw_dir=raw_dir,
                record_id=rec_id,
                expected_fs=config.data.expected_fs,
                channel_priority=config.data.channel_priority,
            )
        except Exception as exc:
            logger.error("Failed to load record %s: %s", rec_id, exc)
            failed_records.append(rec_id)
            record_audits.append(
                {
                    "record_id": rec_id,
                    "subject_id": subject_id,
                    "partition": part_name,
                    "status": "load_failed",
                    "error": str(exc),
                }
            )
            continue

        ann_audit = audit_annotation_symbols(loaded.annotation_symbols)
        total_excluded_q += int(ann_audit["excluded_q_total"])
        total_excluded_non_beat += int(ann_audit["excluded_non_beat_total"])

        signal = loaded.signal
        if config.data.bandpass.enabled:
            signal = bandpass_filter(
                signal,
                fs=loaded.fs,
                lowcut_hz=config.data.bandpass.lowcut_hz,
                highcut_hz=config.data.bandpass.highcut_hz,
                order=config.data.bandpass.order,
            )

        seg_res = segment_record_beats(
            signal=signal,
            annotation_samples=loaded.annotation_samples,
            annotation_symbols=loaded.annotation_symbols,
            pre_samples=config.data.pre_samples,
            post_samples=config.data.post_samples,
            boundary_mode=config.data.boundary_mode,
            normalize=(config.data.normalization == "per_window_zscore"),
            fs=loaded.fs,
        )
        total_dropped_boundary += seg_res.dropped_boundary_count
        total_padded_boundary += seg_res.padded_boundary_count

        n_beats = int(seg_res.labels.shape[0])
        buckets[part_name].append(
            BeatPartition(
                X=seg_res.segments,
                y=seg_res.labels,
                record_ids=np.full(n_beats, rec_id, dtype="<U8"),
                subject_ids=np.full(n_beats, subject_id, dtype="<U16"),
                r_peaks=seg_res.r_peaks,
                raw_symbols=seg_res.raw_symbols,
                rr_features=seg_res.rr_features,
            )
        )

        record_audits.append(
            {
                "record_id": rec_id,
                "subject_id": subject_id,
                "partition": part_name,
                "status": "loaded",
                "fs": loaded.fs,
                "duration_sec": round(loaded.duration_sec, 2),
                "available_channels": list(loaded.available_channels),
                "selected_channel": loaded.selected_channel,
                "selected_channel_idx": loaded.selected_channel_idx,
                "total_annotations": ann_audit["total_annotations"],
                "usable_target_annotations": ann_audit["total_target_beats"],
                "extracted_beats": n_beats,
                "class_counts": ann_audit["target_counts"],
                "excluded_q_total": ann_audit["excluded_q_total"],
                "excluded_q_by_symbol": ann_audit["excluded_q_by_symbol"],
                "excluded_non_beat_total": ann_audit["excluded_non_beat_total"],
                "dropped_boundary_beats": seg_res.dropped_boundary_count,
                "padded_boundary_beats": seg_res.padded_boundary_count,
            }
        )

    if failed_records:
        raise RuntimeError(
            f"Failed to download or load {len(set(failed_records))} required MIT-BIH record(s): "
            f"{sorted(set(failed_records))}. Refusing to write incomplete cached datasets."
        )

    partitions: dict[str, BeatPartition] = {}
    for name in ("train", "val", "test"):
        part = _concat_partitions(buckets[name], window_len=config.data.window_length)
        partitions[name] = part
        save_partition(processed_dir / f"{name}.npz", part)

    overlaps = {k: sorted(v) for k, v in split.subject_overlaps().items()}
    audit: dict[str, Any] = {
        "preprocessing_hash": config_hash,
        "split_mode": split.mode,
        "strict_subject_disjoint": split.strict_subject_disjoint,
        "split_notes": split.notes,
        "subject_overlaps": overlaps,
        "excluded_records": list(split.excluded_records),
        "failed_records": sorted(set(failed_records)),
        "download_summary": download_summary,
        "preprocessing_config": asdict(config.data),
        "partitions": {name: _partition_summary(partitions[name]) for name in ("train", "val", "test")},
        "totals": {
            "loaded_records": sum(1 for r in record_audits if r["status"] == "loaded"),
            "excluded_records": sum(1 for r in record_audits if r["status"] == "excluded_paced"),
            "failed_records": len(set(failed_records)),
            "extracted_beats": sum(int(partitions[n].y.shape[0]) for n in ("train", "val", "test")),
            "excluded_q_annotations": total_excluded_q,
            "excluded_non_beat_annotations": total_excluded_non_beat,
            "dropped_boundary_beats": total_dropped_boundary,
            "padded_boundary_beats": total_padded_boundary,
        },
        "records": record_audits,
    }

    (metadata_dir / "dataset_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    (metadata_dir / "cache_manifest.json").write_text(
        json.dumps(
            {
                "preprocessing_hash": config_hash,
                "config": config.to_dict(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    return partitions, audit
