"""Checkpoint serialization and deserialization for ECGCNN1D."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from ecg_classifier.models.cnn1d import ECGCNN1D


def save_checkpoint(
    path: str | Path,
    model: ECGCNN1D,
    epoch: int,
    val_macro_f1: float,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Save model state dict, architecture config, and training metadata."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state_dict": model.state_dict(),
        "model_config": model.model_config(),
        "epoch": int(epoch),
        "val_macro_f1": float(val_macro_f1),
        "metadata": metadata or {},
    }
    torch.save(payload, out_path)
    return out_path


def load_checkpoint(
    path: str | Path,
    device: torch.device | str = "cpu",
) -> tuple[ECGCNN1D, dict[str, Any]]:
    """Load an ECGCNN1D model and its metadata from a checkpoint file on CPU."""
    ckpt_path = Path(path)
    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    model_cfg = payload["model_config"]
    model = ECGCNN1D(
        num_classes=int(model_cfg["num_classes"]),
        channels=tuple(int(c) for c in model_cfg["channels"]),
        kernel_sizes=tuple(int(k) for k in model_cfg["kernel_sizes"]),
        dropout=float(model_cfg["dropout"]),
        num_rr_features=int(model_cfg.get("num_rr_features", 0)),
        in_channels=int(model_cfg.get("in_channels", 1)),
    )
    model.load_state_dict(payload["model_state_dict"])
    model.to(device)
    model.eval()
    return model, {
        "epoch": int(payload.get("epoch", -1)),
        "val_macro_f1": float(payload.get("val_macro_f1", 0.0)),
        "model_config": model_cfg,
        "metadata": payload.get("metadata", {}),
    }
