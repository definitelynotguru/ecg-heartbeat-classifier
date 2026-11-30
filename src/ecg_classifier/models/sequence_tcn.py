"""Strictly causal lightweight dilated Temporal Convolutional Network over beat embeddings."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ecg_classifier.data.dataset import BeatPartition
from ecg_classifier.evaluation.metrics import compute_classification_metrics
from ecg_classifier.models.cnn1d import ECGCNN1D
from ecg_classifier.training.losses import compute_class_weights

logger = logging.getLogger(__name__)


class CausalDepthwiseSeparableBlock(nn.Module):
    """Strictly causal dilated depthwise-separable residual 1D conv block."""

    def __init__(
        self,
        channels: int,
        kernel_size: int = 3,
        dilation: int = 1,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.pad = dilation * (kernel_size - 1)
        self.dw = nn.Conv1d(
            channels,
            channels,
            kernel_size=kernel_size,
            dilation=dilation,
            groups=channels,
            padding=0,
        )
        self.pw = nn.Conv1d(channels, channels, kernel_size=1)
        self.bn = nn.BatchNorm1d(channels)
        self.act = nn.ReLU(inplace=True)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.pad(x, (self.pad, 0))
        h = self.dw(h)
        h = self.pw(h)
        h = self.bn(h)
        h = self.act(h)
        h = self.drop(h)
        return x + h


class CausalBeatTCN(nn.Module):
    """Lightweight strictly causal TCN over chronological per-record beat embeddings.

    Input shape:  (B, in_dim, T) where T is the number of beats in a recording.
    Output shape: (B, num_classes, T) raw logits per beat.
    """

    def __init__(
        self,
        in_dim: int = 77,
        hidden_dim: int = 32,
        num_classes: int = 4,
        dilations: tuple[int, ...] = (1, 2, 4, 8),
        kernel_size: int = 3,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_classes = int(num_classes)
        self.dilations = tuple(int(d) for d in dilations)
        self.kernel_size = int(kernel_size)
        self.dropout_rate = float(dropout)

        self.in_proj = nn.Sequential(
            nn.Conv1d(self.in_dim, self.hidden_dim, kernel_size=1),
            nn.BatchNorm1d(self.hidden_dim),
            nn.ReLU(inplace=True),
        )
        self.blocks = nn.ModuleList(
            [
                CausalDepthwiseSeparableBlock(
                    channels=self.hidden_dim,
                    kernel_size=self.kernel_size,
                    dilation=d,
                    dropout=self.dropout_rate,
                )
                for d in self.dilations
            ]
        )
        self.head = nn.Conv1d(self.hidden_dim, self.num_classes, kernel_size=1)

    @property
    def receptive_field(self) -> int:
        return 1 + sum(d * (self.kernel_size - 1) for d in self.dilations)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.shape[1] != self.in_dim:
            raise ValueError(f"Expected (B, {self.in_dim}, T), got shape {tuple(x.shape)}.")
        h = self.in_proj(x)
        for blk in self.blocks:
            h = blk(h)
        return self.head(h)

    def model_config(self) -> dict[str, Any]:
        return {
            "in_dim": self.in_dim,
            "hidden_dim": self.hidden_dim,
            "num_classes": self.num_classes,
            "dilations": list(self.dilations),
            "kernel_size": self.kernel_size,
            "dropout": self.dropout_rate,
        }


def save_sequence_checkpoint(
    path: str | Path,
    model: CausalBeatTCN,
    epoch: int,
    val_macro_f1: float,
    extra: dict[str, Any] | None = None,
) -> Path:
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "model_state_dict": model.state_dict(),
        "model_config": model.model_config(),
        "epoch": int(epoch),
        "val_macro_f1": float(val_macro_f1),
    }
    if extra:
        payload["extra"] = extra
    torch.save(payload, dest)
    return dest


def load_sequence_checkpoint(
    path: str | Path,
    device: torch.device | str = "cpu",
) -> tuple[CausalBeatTCN, dict[str, Any]]:
    payload = torch.load(Path(path), map_location=device, weights_only=False)
    cfg = payload["model_config"]
    model = CausalBeatTCN(
        in_dim=int(cfg["in_dim"]),
        hidden_dim=int(cfg["hidden_dim"]),
        num_classes=int(cfg["num_classes"]),
        dilations=tuple(int(d) for d in cfg["dilations"]),
        kernel_size=int(cfg["kernel_size"]),
        dropout=float(cfg["dropout"]),
    )
    model.load_state_dict(payload["model_state_dict"])
    model.to(device)
    model.eval()
    return model, payload


@torch.no_grad()
def extract_partition_beat_features(
    encoder: ECGCNN1D,
    partition: BeatPartition,
    batch_size: int = 512,
    device: torch.device | str = "cpu",
) -> np.ndarray:
    """Extract (N, emb_dim + num_classes) float32 beat representations from frozen Wave 3.1 encoder."""
    encoder.eval()
    use_tmpl = encoder.in_channels == 2
    x_arr = partition.waveform_tensor_array(use_template_channel=use_tmpl)
    aux_arr = partition.aux_feature_array(use_template_scalars=use_tmpl)

    chunks: list[np.ndarray] = []
    n = x_arr.shape[0]
    for start in range(0, n, batch_size):
        xb = torch.from_numpy(x_arr[start : start + batch_size]).to(device)
        if aux_arr is not None and encoder.num_rr_features > 0:
            ab = torch.from_numpy(aux_arr[start : start + batch_size]).to(device)
            emb = encoder.extract_embedding(xb, ab)
        else:
            emb = encoder.extract_embedding(xb, None)
        logits = encoder.classifier(emb)
        feat = torch.cat([emb, logits], dim=1)
        chunks.append(feat.cpu().numpy())
    return np.concatenate(chunks, axis=0).astype(np.float32)


def group_record_sequences(
    features: np.ndarray,
    labels: np.ndarray,
    record_ids: np.ndarray,
) -> list[tuple[str, np.ndarray, np.ndarray, np.ndarray]]:
    """Split flat beat arrays into per-record chronological sequences without cross-record bleed.

    Returns list of (record_id, indices, seq_features (D, T), seq_labels (T,)).
    """
    rids = np.asarray(record_ids)
    # Preserve order of first appearance of each record
    seen: dict[str, list[int]] = {}
    for idx, rid in enumerate(rids.tolist()):
        seen.setdefault(str(rid), []).append(idx)

    sequences: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]] = []
    for rid, idxs in seen.items():
        idx_arr = np.asarray(idxs, dtype=np.int64)
        seq_x = features[idx_arr].T.astype(np.float32)  # (D, T)
        seq_y = labels[idx_arr].astype(np.int64)  # (T,)
        sequences.append((rid, idx_arr, seq_x, seq_y))
    return sequences


@torch.no_grad()
def predict_partition_sequence(
    tcn: CausalBeatTCN,
    features: np.ndarray,
    record_ids: np.ndarray,
    device: torch.device | str = "cpu",
) -> tuple[np.ndarray, np.ndarray]:
    """Run strictly causal per-record TCN inference returning (y_pred, probs) aligned to partition order."""
    tcn.eval()
    n = features.shape[0]
    probs_out = np.zeros((n, tcn.num_classes), dtype=np.float32)
    dummy_y = np.zeros((n,), dtype=np.int64)
    for _, idx_arr, seq_x, _ in group_record_sequences(features, dummy_y, record_ids):
        xt = torch.from_numpy(seq_x).unsqueeze(0).to(device)  # (1, D, T)
        logits = tcn(xt)[0].transpose(0, 1)  # (T, C)
        probs = F.softmax(logits, dim=1).cpu().numpy()
        probs_out[idx_arr] = probs
    y_pred = np.argmax(probs_out, axis=1).astype(np.int64)
    return y_pred, probs_out


@torch.no_grad()
def predict_mean_ensemble(
    encoder: ECGCNN1D,
    tcn: CausalBeatTCN,
    partition: BeatPartition,
    tcn_weight: float = 0.5,
    batch_size: int = 512,
    device: torch.device | str = "cpu",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Combine Wave 3.1 CNN and Wave 3.2 CausalBeatTCN probabilities by weighted mean (raw argmax).

    Returns (ens_pred, ens_probs, cnn_probs, tcn_probs), each probs array of shape (N, num_classes).
    """
    if not (0.0 <= tcn_weight <= 1.0):
        raise ValueError(f"tcn_weight must be in [0, 1], got {tcn_weight}.")
    feats = extract_partition_beat_features(encoder, partition, batch_size=batch_size, device=device)
    cnn_logits = torch.from_numpy(feats[:, -tcn.num_classes :])
    cnn_probs = F.softmax(cnn_logits, dim=1).numpy().astype(np.float32)
    _, tcn_probs = predict_partition_sequence(tcn, feats, partition.record_ids, device=device)
    ens_probs = ((1.0 - tcn_weight) * cnn_probs + tcn_weight * tcn_probs).astype(np.float32)
    ens_pred = np.argmax(ens_probs, axis=1).astype(np.int64)
    return ens_pred, ens_probs, cnn_probs, tcn_probs


@dataclass
class SequenceTrainResult:
    best_epoch: int
    best_val_macro_f1: float
    num_parameters: int
    receptive_field: int
    checkpoint_path: str


def train_sequence_tcn(
    train_features: np.ndarray,
    train_labels: np.ndarray,
    train_record_ids: np.ndarray,
    val_features: np.ndarray,
    val_labels: np.ndarray,
    val_record_ids: np.ndarray,
    checkpoint_path: str | Path,
    hidden_dim: int = 32,
    dilations: tuple[int, ...] = (1, 2, 4, 8),
    dropout: float = 0.2,
    learning_rate: float = 2e-3,
    weight_decay: float = 1e-4,
    max_epochs: int = 35,
    early_stopping_patience: int = 8,
    imbalance_strategy: str = "sqrt_inverse",
    seed: int = 42,
    device_str: str = "cpu",
) -> SequenceTrainResult:
    """Train CausalBeatTCN over per-record beat embedding sequences with strict record isolation."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    device = torch.device(device_str)

    in_dim = int(train_features.shape[1])
    model = CausalBeatTCN(
        in_dim=in_dim,
        hidden_dim=hidden_dim,
        num_classes=4,
        dilations=dilations,
        kernel_size=3,
        dropout=dropout,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())

    weights = compute_class_weights(
        train_labels=train_labels,
        num_classes=4,
        strategy=imbalance_strategy,
    )
    if weights is not None:
        weights = weights.to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=3
    )

    train_seqs = group_record_sequences(train_features, train_labels, train_record_ids)
    val_seqs = group_record_sequences(val_features, val_labels, val_record_ids)
    logger.info(
        "Training CausalBeatTCN (%d params, RF=%d beats, %d train records, %d val records, weights=%s)",
        n_params,
        model.receptive_field,
        len(train_seqs),
        len(val_seqs),
        [round(float(w), 4) for w in weights.cpu().tolist()],
    )

    best_f1 = -1.0
    best_epoch = 0
    stale = 0

    for epoch in range(1, max_epochs + 1):
        model.train()
        order = rng.permutation(len(train_seqs))
        total_loss = 0.0
        total_beats = 0

        for pos in order:
            _, _, seq_x, seq_y = train_seqs[int(pos)]
            xt = torch.from_numpy(seq_x).unsqueeze(0).to(device)  # (1, D, T)
            yt = torch.from_numpy(seq_y).to(device)  # (T,)
            optimizer.zero_grad()
            logits = model(xt)[0].transpose(0, 1)  # (T, C)
            loss = criterion(logits, yt)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            total_loss += float(loss.item()) * len(seq_y)
            total_beats += len(seq_y)

        _, val_probs = predict_partition_sequence(model, val_features, val_record_ids, device=device)
        val_pred = np.argmax(val_probs, axis=1).astype(np.int64)
        val_m = compute_classification_metrics(val_labels, val_pred)
        val_f1 = float(val_m["overall"]["macro_f1"])
        scheduler.step(val_f1)

        if val_f1 > best_f1:
            best_f1 = val_f1
            best_epoch = epoch
            stale = 0
            save_sequence_checkpoint(checkpoint_path, model, epoch=epoch, val_macro_f1=val_f1)
            tag = " [BEST]"
        else:
            stale += 1
            tag = ""

        if epoch == 1 or epoch % 5 == 0 or tag:
            pc = val_m["per_class"]
            logger.info(
                "TCN Epoch %02d/%02d | train_loss=%.4f | val_f1=%.4f (N=%.3f S=%.3f V=%.3f F=%.3f)%s",
                epoch,
                max_epochs,
                total_loss / max(total_beats, 1),
                val_f1,
                pc["N"]["f1"],
                pc["S"]["f1"],
                pc["V"]["f1"],
                pc["F"]["f1"],
                tag,
            )

        if stale >= early_stopping_patience:
            logger.info("TCN early stopping at epoch %d (best epoch=%d, val_f1=%.4f)", epoch, best_epoch, best_f1)
            break

    return SequenceTrainResult(
        best_epoch=best_epoch,
        best_val_macro_f1=best_f1,
        num_parameters=n_params,
        receptive_field=model.receptive_field,
        checkpoint_path=str(checkpoint_path),
    )
