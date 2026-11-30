"""Typed configuration dataclasses and YAML loader."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class PathsConfig:
    raw_dir: str = "data/raw/mitdb"
    processed_dir: str = "data/processed"
    metadata_dir: str = "data/metadata"
    artifacts_dir: str = "artifacts"


@dataclass(frozen=True)
class BandpassConfig:
    enabled: bool = True
    lowcut_hz: float = 0.5
    highcut_hz: float = 40.0
    order: int = 4


@dataclass(frozen=True)
class DataConfig:
    expected_fs: int = 360
    exclude_paced_records: bool = True
    paced_records: tuple[str, ...] = ("102", "104", "107", "217")
    channel_priority: tuple[str, ...] = ("MLII", "V5", "V2", "V1", "V4")
    pre_samples: int = 90
    post_samples: int = 166
    boundary_mode: str = "drop"
    bandpass: BandpassConfig = field(default_factory=BandpassConfig)
    normalization: str = "per_window_zscore"
    split_mode: str = "strict_inter_patient"

    @property
    def window_length(self) -> int:
        return self.pre_samples + self.post_samples


@dataclass(frozen=True)
class ModelConfig:
    num_classes: int = 4
    channels: tuple[int, ...] = (16, 32, 64)
    kernel_sizes: tuple[int, ...] = (7, 5, 3)
    dropout: float = 0.3
    use_rr_features: bool = True
    num_rr_features: int = 9
    use_template_channel: bool = True


@dataclass(frozen=True)
class TrainingConfig:
    batch_size: int = 256
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    max_epochs: int = 30
    early_stopping_patience: int = 7
    lr_scheduler_patience: int = 3
    lr_scheduler_factor: float = 0.5
    imbalance_strategy: str = "sqrt_inverse"
    num_workers: int = 0


@dataclass(frozen=True)
class ExperimentConfig:
    seed: int = 42
    paths: PathsConfig = field(default_factory=PathsConfig)
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def preprocessing_hash(self) -> str:
        """Return a deterministic SHA-256 hash of data and split settings for cache validation."""
        payload = {
            "seed": self.seed,
            "data": asdict(self.data),
            "rr_features_version": 1,
            "template_features_version": 1,
        }
        canonical = json.dumps(payload, sort_keys=True)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def load_config(config_path: str | Path) -> ExperimentConfig:
    """Load an ExperimentConfig from a YAML file."""
    path = Path(config_path)
    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}

    paths_raw = raw.get("paths", {})
    data_raw = raw.get("data", {})
    bandpass_raw = data_raw.get("bandpass", {})
    model_raw = raw.get("model", {})
    training_raw = raw.get("training", {})

    return ExperimentConfig(
        seed=int(raw.get("seed", 42)),
        paths=PathsConfig(
            raw_dir=str(paths_raw.get("raw_dir", "data/raw/mitdb")),
            processed_dir=str(paths_raw.get("processed_dir", "data/processed")),
            metadata_dir=str(paths_raw.get("metadata_dir", "data/metadata")),
            artifacts_dir=str(paths_raw.get("artifacts_dir", "artifacts")),
        ),
        data=DataConfig(
            expected_fs=int(data_raw.get("expected_fs", 360)),
            exclude_paced_records=bool(data_raw.get("exclude_paced_records", True)),
            paced_records=tuple(str(r) for r in data_raw.get("paced_records", ("102", "104", "107", "217"))),
            channel_priority=tuple(str(c) for c in data_raw.get("channel_priority", ("MLII", "V5", "V2", "V1", "V4"))),
            pre_samples=int(data_raw.get("pre_samples", 90)),
            post_samples=int(data_raw.get("post_samples", 166)),
            boundary_mode=str(data_raw.get("boundary_mode", "drop")),
            bandpass=BandpassConfig(
                enabled=bool(bandpass_raw.get("enabled", True)),
                lowcut_hz=float(bandpass_raw.get("lowcut_hz", 0.5)),
                highcut_hz=float(bandpass_raw.get("highcut_hz", 40.0)),
                order=int(bandpass_raw.get("order", 4)),
            ),
            normalization=str(data_raw.get("normalization", "per_window_zscore")),
            split_mode=str(data_raw.get("split_mode", "strict_inter_patient")),
        ),
        model=ModelConfig(
            num_classes=int(model_raw.get("num_classes", 4)),
            channels=tuple(int(c) for c in model_raw.get("channels", (16, 32, 64))),
            kernel_sizes=tuple(int(k) for k in model_raw.get("kernel_sizes", (7, 5, 3))),
            dropout=float(model_raw.get("dropout", 0.3)),
            use_rr_features=bool(model_raw.get("use_rr_features", True)),
            num_rr_features=int(model_raw.get("num_rr_features", 9)),
            use_template_channel=bool(model_raw.get("use_template_channel", True)),
        ),
        training=TrainingConfig(
            batch_size=int(training_raw.get("batch_size", 256)),
            learning_rate=float(training_raw.get("learning_rate", 1e-3)),
            weight_decay=float(training_raw.get("weight_decay", 1e-4)),
            max_epochs=int(training_raw.get("max_epochs", 30)),
            early_stopping_patience=int(training_raw.get("early_stopping_patience", 7)),
            lr_scheduler_patience=int(training_raw.get("lr_scheduler_patience", 3)),
            lr_scheduler_factor=float(training_raw.get("lr_scheduler_factor", 0.5)),
            imbalance_strategy=str(training_raw.get("imbalance_strategy", "sqrt_inverse")),
            num_workers=int(training_raw.get("num_workers", 0)),
        ),
    )
