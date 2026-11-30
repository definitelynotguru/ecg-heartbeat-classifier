"""Reproducible CPU-first training pipeline with early stopping and validation tracking."""

from __future__ import annotations

import json
import logging
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from ecg_classifier.config import ExperimentConfig
from ecg_classifier.data.annotations import CLASS_NAMES
from ecg_classifier.data.dataset import BeatPartition, ECGBeatDataset
from ecg_classifier.evaluation.metrics import compute_classification_metrics
from ecg_classifier.models.cnn1d import ECGCNN1D
from ecg_classifier.training.checkpoints import save_checkpoint
from ecg_classifier.training.losses import build_criterion, build_weighted_sampler

logger = logging.getLogger(__name__)


def set_global_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch for reproducible CPU runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(False)


@dataclass(frozen=True)
class TrainingResult:
    best_checkpoint_path: Path
    best_epoch: int
    best_val_macro_f1: float
    class_weights: list[float] | None
    trainable_parameters: int
    total_train_seconds: float
    history: list[dict[str, Any]]


@torch.no_grad()
def evaluate_loader(
    model: ECGCNN1D,
    loader: DataLoader,
    criterion: torch.nn.Module,
    device: torch.device,
) -> tuple[float, dict[str, Any]]:
    """Run evaluation over a DataLoader and return (mean_loss, metrics_dict)."""
    model.eval()
    total_loss = 0.0
    total_samples = 0
    all_preds: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []

    for batch in loader:
        if len(batch) == 3:
            x_batch, rr_batch, y_batch = batch
            x_batch = x_batch.to(device)
            rr_batch = rr_batch.to(device)
            y_batch = y_batch.to(device)
            logits = model(x_batch, rr_batch)
        else:
            x_batch, y_batch = batch
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)
            logits = model(x_batch)
        loss = criterion(logits, y_batch)
        batch_size = int(y_batch.shape[0])
        total_loss += float(loss.item()) * batch_size
        total_samples += batch_size
        preds = torch.argmax(logits, dim=1).cpu().numpy()
        all_preds.append(preds)
        all_targets.append(y_batch.cpu().numpy())

    mean_loss = total_loss / max(1, total_samples)
    y_true = np.concatenate(all_targets, axis=0)
    y_pred = np.concatenate(all_preds, axis=0)
    metrics = compute_classification_metrics(y_true, y_pred)
    return mean_loss, metrics


def train_model(
    config: ExperimentConfig,
    train_part: BeatPartition,
    val_part: BeatPartition,
    checkpoint_path: str | Path,
    history_path: str | Path | None = None,
    device_str: str = "cpu",
) -> TrainingResult:
    """Train ECGCNN1D on train_part, select best checkpoint by validation macro F1."""
    set_global_seed(config.seed)
    device = torch.device(device_str)
    if device.type == "cpu":
        # Small 1D CNN batches are faster without multi-thread synchronization overhead.
        torch.set_num_threads(min(2, torch.get_num_threads()))

    use_rr = bool(config.model.use_rr_features and config.model.num_rr_features > 0)
    use_template = bool(config.model.use_template_channel)
    in_channels = 2 if use_template else 1
    train_ds = ECGBeatDataset(train_part, use_rr_features=use_rr, use_template_channel=use_template)
    val_ds = ECGBeatDataset(val_part, use_rr_features=use_rr, use_template_channel=use_template)

    use_sampler = config.training.imbalance_strategy == "weighted_sampler"
    if use_sampler:
        sampler = build_weighted_sampler(
            train_part.y,
            num_classes=config.model.num_classes,
            seed=config.seed,
        )
        train_loader = DataLoader(
            train_ds,
            batch_size=config.training.batch_size,
            sampler=sampler,
            num_workers=config.training.num_workers,
        )
    else:
        gen = torch.Generator()
        gen.manual_seed(config.seed)
        train_loader = DataLoader(
            train_ds,
            batch_size=config.training.batch_size,
            shuffle=True,
            generator=gen,
            num_workers=config.training.num_workers,
        )

    val_loader = DataLoader(
        val_ds,
        batch_size=config.training.batch_size,
        shuffle=False,
        num_workers=config.training.num_workers,
    )

    aux_dim = int(train_ds.rr.shape[1]) if (use_rr and train_ds.rr is not None) else 0
    model = ECGCNN1D(
        num_classes=config.model.num_classes,
        channels=config.model.channels,
        kernel_sizes=config.model.kernel_sizes,
        dropout=config.model.dropout,
        num_rr_features=aux_dim,
        in_channels=in_channels,
    ).to(device)
    n_params = model.count_trainable_parameters()

    criterion, class_weights = build_criterion(
        train_labels=train_part.y,
        num_classes=config.model.num_classes,
        strategy=config.training.imbalance_strategy,
        device=device,
    )
    # Use unweighted loss on validation so validation loss is directly comparable across strategies.
    val_criterion = torch.nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.training.learning_rate,
        weight_decay=config.training.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=config.training.lr_scheduler_factor,
        patience=config.training.lr_scheduler_patience,
    )

    logger.info(
        "Training ECGCNN1D (%d trainable params, strategy=%s, weights=%s, device=%s)",
        n_params,
        config.training.imbalance_strategy,
        class_weights,
        device,
    )

    best_val_macro_f1 = -1.0
    best_epoch = 0
    epochs_without_improvement = 0
    history: list[dict[str, Any]] = []
    ckpt_path = Path(checkpoint_path)

    start_time = time.perf_counter()
    for epoch in range(1, config.training.max_epochs + 1):
        epoch_start = time.perf_counter()
        model.train()
        running_loss = 0.0
        seen = 0
        train_preds: list[np.ndarray] = []
        train_targets: list[np.ndarray] = []

        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            if len(batch) == 3:
                x_batch, rr_batch, y_batch = batch
                x_batch = x_batch.to(device)
                rr_batch = rr_batch.to(device)
                y_batch = y_batch.to(device)
                logits = model(x_batch, rr_batch)
            else:
                x_batch, y_batch = batch
                x_batch = x_batch.to(device)
                y_batch = y_batch.to(device)
                logits = model(x_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            optimizer.step()

            bs = int(y_batch.shape[0])
            running_loss += float(loss.item()) * bs
            seen += bs
            train_preds.append(torch.argmax(logits.detach(), dim=1).cpu().numpy())
            train_targets.append(y_batch.cpu().numpy())

        train_loss = running_loss / max(1, seen)
        train_metrics = compute_classification_metrics(
            np.concatenate(train_targets, axis=0),
            np.concatenate(train_preds, axis=0),
        )
        val_loss, val_metrics = evaluate_loader(model, val_loader, val_criterion, device)
        val_macro_f1 = float(val_metrics["overall"]["macro_f1"])
        val_bal_acc = float(val_metrics["overall"]["balanced_accuracy"])
        current_lr = float(optimizer.param_groups[0]["lr"])
        epoch_sec = time.perf_counter() - epoch_start

        scheduler.step(val_macro_f1)

        epoch_record: dict[str, Any] = {
            "epoch": epoch,
            "lr": current_lr,
            "epoch_seconds": round(epoch_sec, 3),
            "train_loss": round(train_loss, 6),
            "val_loss": round(val_loss, 6),
            "train_accuracy": round(float(train_metrics["overall"]["accuracy"]), 6),
            "train_macro_f1": round(float(train_metrics["overall"]["macro_f1"]), 6),
            "val_accuracy": round(float(val_metrics["overall"]["accuracy"]), 6),
            "val_macro_f1": round(val_macro_f1, 6),
            "val_balanced_accuracy": round(val_bal_acc, 6),
            "val_mcc": round(float(val_metrics["overall"]["mcc"]), 6),
            "val_per_class_f1": {
                c: round(float(val_metrics["per_class"][c]["f1"]), 6) for c in CLASS_NAMES
            },
            "val_per_class_recall": {
                c: round(float(val_metrics["per_class"][c]["recall"]), 6) for c in CLASS_NAMES
            },
        }
        history.append(epoch_record)

        improved = val_macro_f1 > best_val_macro_f1 + 1e-6
        if improved:
            best_val_macro_f1 = val_macro_f1
            best_epoch = epoch
            epochs_without_improvement = 0
            save_checkpoint(
                path=ckpt_path,
                model=model,
                epoch=epoch,
                val_macro_f1=val_macro_f1,
                metadata={
                    "config": config.to_dict(),
                    "preprocessing_hash": config.preprocessing_hash(),
                    "class_weights": class_weights,
                    "trainable_parameters": n_params,
                    "val_metrics": val_metrics,
                },
            )
        else:
            epochs_without_improvement += 1

        logger.info(
            "Epoch %02d/%02d (%.2fs) | train_loss=%.4f val_loss=%.4f | "
            "train_f1=%.4f val_f1=%.4f (N=%.3f S=%.3f V=%.3f F=%.3f) | lr=%.1e%s",
            epoch,
            config.training.max_epochs,
            epoch_sec,
            train_loss,
            val_loss,
            train_metrics["overall"]["macro_f1"],
            val_macro_f1,
            val_metrics["per_class"]["N"]["f1"],
            val_metrics["per_class"]["S"]["f1"],
            val_metrics["per_class"]["V"]["f1"],
            val_metrics["per_class"]["F"]["f1"],
            current_lr,
            " [BEST]" if improved else "",
        )

        if epochs_without_improvement >= config.training.early_stopping_patience:
            logger.info(
                "Early stopping triggered at epoch %d (best epoch=%d, val_macro_f1=%.4f).",
                epoch,
                best_epoch,
                best_val_macro_f1,
            )
            break

    total_seconds = time.perf_counter() - start_time

    if history_path is not None:
        hp = Path(history_path)
        hp.parent.mkdir(parents=True, exist_ok=True)
        hp.write_text(
            json.dumps(
                {
                    "best_epoch": best_epoch,
                    "best_val_macro_f1": round(best_val_macro_f1, 6),
                    "class_weights": class_weights,
                    "trainable_parameters": n_params,
                    "total_train_seconds": round(total_seconds, 3),
                    "config": config.to_dict(),
                    "history": history,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    return TrainingResult(
        best_checkpoint_path=ckpt_path,
        best_epoch=best_epoch,
        best_val_macro_f1=best_val_macro_f1,
        class_weights=class_weights,
        trainable_parameters=n_params,
        total_train_seconds=total_seconds,
        history=history,
    )
