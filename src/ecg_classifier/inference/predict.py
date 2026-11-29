"""Single-beat and batch CPU inference API."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ecg_classifier.data.annotations import CLASS_NAMES
from ecg_classifier.data.preprocessing import bandpass_filter, normalize_window_zscore
from ecg_classifier.models.cnn1d import ECGCNN1D
from ecg_classifier.training.checkpoints import load_checkpoint


@dataclass(frozen=True)
class BeatPrediction:
    predicted_class: str
    predicted_idx: int
    confidence: float
    probabilities: dict[str, float]
    latency_ms: float


class ECGPredictor:
    """CPU inference wrapper around a saved ECGCNN1D checkpoint."""

    def __init__(
        self,
        model: ECGCNN1D,
        checkpoint_info: dict[str, object],
        device: str = "cpu",
    ) -> None:
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.model.eval()
        self.checkpoint_info = checkpoint_info

    @classmethod
    def from_checkpoint(cls, path: str | Path, device: str = "cpu") -> "ECGPredictor":
        model, info = load_checkpoint(path, device=device)
        return cls(model=model, checkpoint_info=info, device=device)

    @torch.no_grad()
    def predict_segment(
        self,
        segment: np.ndarray,
        apply_zscore: bool = False,
        apply_bandpass: bool = False,
        fs: int = 360,
    ) -> BeatPrediction:
        """Predict heartbeat class for a single pre-segmented 1D ECG window."""
        t0 = time.perf_counter()
        arr = np.asarray(segment, dtype=np.float32).reshape(-1)
        if apply_bandpass:
            arr = bandpass_filter(arr, fs=fs)
        if apply_zscore:
            arr = normalize_window_zscore(arr)

        x = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0).to(self.device)
        logits = self.model(x)
        probs = F.softmax(logits, dim=1).cpu().numpy()[0]
        pred_idx = int(np.argmax(probs))
        latency_ms = (time.perf_counter() - t0) * 1000.0

        return BeatPrediction(
            predicted_class=CLASS_NAMES[pred_idx],
            predicted_idx=pred_idx,
            confidence=float(probs[pred_idx]),
            probabilities={CLASS_NAMES[i]: float(probs[i]) for i in range(len(CLASS_NAMES))},
            latency_ms=latency_ms,
        )

    @torch.no_grad()
    def predict_batch(
        self,
        segments: np.ndarray,
        batch_size: int = 512,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Predict class indices and probability matrix for an array of shape (N, L)."""
        arr = np.asarray(segments, dtype=np.float32)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D array (N, L), got shape {arr.shape}.")

        probs_chunks: list[np.ndarray] = []
        n = arr.shape[0]
        for start in range(0, n, batch_size):
            batch = torch.from_numpy(arr[start : start + batch_size]).unsqueeze(1).to(self.device)
            logits = self.model(batch)
            probs = F.softmax(logits, dim=1).cpu().numpy()
            probs_chunks.append(probs)

        all_probs = np.concatenate(probs_chunks, axis=0) if probs_chunks else np.empty((0, len(CLASS_NAMES)), dtype=np.float32)
        preds = np.argmax(all_probs, axis=1).astype(np.int64) if all_probs.shape[0] else np.empty((0,), dtype=np.int64)
        return preds, all_probs
