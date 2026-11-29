"""WFDB record reading, ECG lead selection, and sampling frequency verification."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import wfdb


@dataclass(frozen=True)
class LoadedRecord:
    record_id: str
    fs: int
    duration_sec: float
    available_channels: tuple[str, ...]
    selected_channel: str
    selected_channel_idx: int
    signal: np.ndarray  # float32, shape (n_samples,)
    annotation_samples: np.ndarray  # int64, shape (n_ann,)
    annotation_symbols: list[str]


def select_channel(
    sig_names: Sequence[str],
    priority: Sequence[str] = ("MLII", "V5", "V2", "V1", "V4"),
) -> tuple[int, str]:
    """Select the highest-priority ECG lead available in a recording's channel list."""
    if not sig_names:
        raise ValueError("Recording has no signal channels.")

    normalized_map = {name.strip().upper(): (idx, name.strip()) for idx, name in enumerate(sig_names)}
    for preferred in priority:
        key = preferred.strip().upper()
        if key in normalized_map:
            return normalized_map[key]

    raise ValueError(
        f"None of the configured priority channels {list(priority)} found in recording channels {list(sig_names)}."
    )


def load_mitdb_record(
    raw_dir: str | Path,
    record_id: str,
    expected_fs: int = 360,
    channel_priority: Sequence[str] = ("MLII", "V5", "V2", "V1", "V4"),
) -> LoadedRecord:
    """Read a MIT-BIH record and its .atr annotations from local WFDB files."""
    record_path = str(Path(raw_dir) / str(record_id))
    record = wfdb.rdrecord(record_path)
    ann = wfdb.rdann(record_path, "atr")

    fs = int(record.fs)
    if fs != expected_fs:
        raise ValueError(f"Record {record_id} has sampling frequency {fs} Hz; expected {expected_fs} Hz.")

    sig_names = tuple(str(name).strip() for name in (record.sig_name or []))
    ch_idx, ch_name = select_channel(sig_names, priority=channel_priority)

    p_signal = np.asarray(record.p_signal, dtype=np.float32)
    if p_signal.ndim != 2 or ch_idx >= p_signal.shape[1]:
        raise ValueError(f"Unexpected signal shape {p_signal.shape} for record {record_id}.")

    lead_signal = p_signal[:, ch_idx].copy()
    if np.isnan(lead_signal).any():
        nan_mask = np.isnan(lead_signal)
        valid_idx = np.flatnonzero(~nan_mask)
        if valid_idx.size == 0:
            raise ValueError(f"Record {record_id} channel {ch_name} contains only NaN values.")
        lead_signal[nan_mask] = np.interp(np.flatnonzero(nan_mask), valid_idx, lead_signal[valid_idx])

    duration_sec = float(lead_signal.shape[0] / fs)
    return LoadedRecord(
        record_id=str(record_id),
        fs=fs,
        duration_sec=duration_sec,
        available_channels=sig_names,
        selected_channel=ch_name,
        selected_channel_idx=ch_idx,
        signal=lead_signal,
        annotation_samples=np.asarray(ann.sample, dtype=np.int64),
        annotation_symbols=[str(sym) for sym in ann.symbol],
    )
