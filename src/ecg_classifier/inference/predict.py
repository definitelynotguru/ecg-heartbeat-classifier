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
from ecg_classifier.data.rr_features import DEFAULT_RR_FEATURES
from ecg_classifier.data.template_features import DEFAULT_TEMPLATE_SCALARS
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
        class_multipliers: np.ndarray | None = None,
    ) -> None:
        self.device = torch.device(device)
        if self.device.type == "cpu":
            # Empirically measured: 1 thread avoids OpenMP barrier thrashing on 9.5k-param 1D CNN (12.2x faster bs=1)
            torch.set_num_threads(1)
        self.model = model.to(self.device)
        self.model.eval()
        self.checkpoint_info = checkpoint_info
        if class_multipliers is not None:
            self.class_multipliers: np.ndarray | None = np.asarray(class_multipliers, dtype=np.float32)
        else:
            meta = checkpoint_info.get("metadata", {}) if isinstance(checkpoint_info, dict) else {}
            saved_mult = meta.get("class_multipliers") if isinstance(meta, dict) else None
            self.class_multipliers = np.asarray(saved_mult, dtype=np.float32) if saved_mult is not None else None

    @classmethod
    def from_checkpoint(
        cls,
        path: str | Path,
        device: str = "cpu",
        class_multipliers: np.ndarray | None = None,
    ) -> "ECGPredictor":
        model, info = load_checkpoint(path, device=device)
        return cls(model=model, checkpoint_info=info, device=device, class_multipliers=class_multipliers)

    def _default_aux_vector(self) -> np.ndarray:
        if self.model.num_rr_features == DEFAULT_RR_FEATURES.shape[0] + DEFAULT_TEMPLATE_SCALARS.shape[0]:
            return np.concatenate([DEFAULT_RR_FEATURES, DEFAULT_TEMPLATE_SCALARS], axis=0).astype(np.float32)
        if self.model.num_rr_features == DEFAULT_RR_FEATURES.shape[0]:
            return DEFAULT_RR_FEATURES.copy()
        return np.zeros((self.model.num_rr_features,), dtype=np.float32)

    @torch.no_grad()
    def predict_segment(
        self,
        segment: np.ndarray,
        apply_zscore: bool = False,
        apply_bandpass: bool = False,
        fs: int = 360,
        rr_features: np.ndarray | None = None,
        template_residual: np.ndarray | None = None,
    ) -> BeatPrediction:
        """Predict heartbeat class for a single pre-segmented 1D ECG window."""
        t0 = time.perf_counter()
        raw = np.asarray(segment, dtype=np.float32)
        if raw.ndim == 2 and raw.shape[0] == self.model.in_channels:
            x_np = raw
        else:
            arr = raw.reshape(-1)
            if apply_bandpass:
                arr = bandpass_filter(arr, fs=fs)
            if apply_zscore:
                arr = normalize_window_zscore(arr)
            if self.model.in_channels == 2:
                res = np.zeros_like(arr) if template_residual is None else np.asarray(template_residual, dtype=np.float32).reshape(-1)
                x_np = np.stack([arr, res], axis=0)
            else:
                x_np = arr[None, :]

        x = torch.from_numpy(x_np).unsqueeze(0).to(self.device)
        if self.model.num_rr_features > 0:
            if rr_features is None:
                rr_arr = self._default_aux_vector()
            else:
                rr_arr = np.asarray(rr_features, dtype=np.float32).reshape(-1)
                if rr_arr.shape[0] == DEFAULT_RR_FEATURES.shape[0] and self.model.num_rr_features == DEFAULT_RR_FEATURES.shape[0] + DEFAULT_TEMPLATE_SCALARS.shape[0]:
                    rr_arr = np.concatenate([rr_arr, DEFAULT_TEMPLATE_SCALARS], axis=0)
            rr_t = torch.from_numpy(rr_arr).unsqueeze(0).to(self.device)
            logits = self.model(x, rr_t)
        else:
            logits = self.model(x)
        probs = F.softmax(logits, dim=1).cpu().numpy()[0]
        if self.class_multipliers is not None:
            pred_idx = int(np.argmax(probs * self.class_multipliers))
        else:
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
        rr_features: np.ndarray | None = None,
        class_multipliers: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Predict class indices and probability matrix for (N, L) or (N, C, L) array."""
        arr = np.asarray(segments, dtype=np.float32)
        if arr.ndim == 2:
            if self.model.in_channels == 1:
                arr = arr[:, None, :]
            elif self.model.in_channels == 2:
                arr = np.stack([arr, np.zeros_like(arr)], axis=1)
        elif arr.ndim != 3 or arr.shape[1] != self.model.in_channels:
            raise ValueError(f"Expected (N, L) or (N, {self.model.in_channels}, L), got shape {arr.shape}.")

        rr_arr: np.ndarray | None = None
        if self.model.num_rr_features > 0:
            if rr_features is None:
                rr_arr = np.tile(self._default_aux_vector(), (arr.shape[0], 1))
            else:
                rr_arr = np.asarray(rr_features, dtype=np.float32)

        probs_chunks: list[np.ndarray] = []
        n = arr.shape[0]
        for start in range(0, n, batch_size):
            batch = torch.from_numpy(arr[start : start + batch_size]).to(self.device)
            if rr_arr is not None:
                rr_b = torch.from_numpy(rr_arr[start : start + batch_size]).to(self.device)
                logits = self.model(batch, rr_b)
            else:
                logits = self.model(batch)
            probs = F.softmax(logits, dim=1).cpu().numpy()
            probs_chunks.append(probs)

        all_probs = np.concatenate(probs_chunks, axis=0) if probs_chunks else np.empty((0, len(CLASS_NAMES)), dtype=np.float32)
        mult = self.class_multipliers if class_multipliers is None else np.asarray(class_multipliers, dtype=np.float32)
        if all_probs.shape[0]:
            scores = all_probs * mult[None, :] if mult is not None else all_probs
            preds = np.argmax(scores, axis=1).astype(np.int64)
        else:
            preds = np.empty((0,), dtype=np.int64)
        return preds, all_probs
