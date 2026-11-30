"""Publication-grade scientific visualizations for ECG heartbeat classification."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection

from ecg_classifier.data.annotations import CLASS_NAMES
from ecg_classifier.data.dataset import BeatPartition
from ecg_classifier.inference.gradcam import compute_gradcam_1d
from ecg_classifier.models.cnn1d import ECGCNN1D

# Restrained dark obsidian / alabaster editorial palette (matching the dithercn dashboard)
BG_FIG = "#0D0E0D"
BG_AX = "#141615"
GRID_COL = "#292D2A"
TEXT_MAIN = "#EAE6DF"
TEXT_MUTED = "#9C978E"
ACCENT_N = "#5EA896"  # mineral sage
ACCENT_S = "#D49A4A"  # warm ochre
ACCENT_V = "#D45B4B"  # vermilion
ACCENT_F = "#9B85B0"  # muted slate-plum
CLASS_COLORS = {"N": ACCENT_N, "S": ACCENT_S, "V": ACCENT_V, "F": ACCENT_F}


def _apply_dark_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": BG_FIG,
            "axes.facecolor": BG_AX,
            "axes.edgecolor": GRID_COL,
            "axes.labelcolor": TEXT_MAIN,
            "xtick.color": TEXT_MUTED,
            "ytick.color": TEXT_MUTED,
            "text.color": TEXT_MAIN,
            "grid.color": GRID_COL,
            "grid.linestyle": "--",
            "grid.alpha": 0.45,
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "legend.facecolor": BG_AX,
            "legend.edgecolor": GRID_COL,
        }
    )


def plot_confusion_matrix(
    cm: np.ndarray,
    out_path: str | Path,
    title: str = "Held-Out Test Confusion Matrix (DS2_strict)",
) -> Path:
    """Plot a dual-annotated confusion matrix (raw beat count and row-normalized recall %)."""
    _apply_dark_style()
    cm_arr = np.asarray(cm, dtype=np.int64)
    row_sums = np.maximum(cm_arr.sum(axis=1, keepdims=True), 1)
    cm_norm = cm_arr / row_sums

    fig, ax = plt.subplots(figsize=(6.8, 5.8), dpi=180)
    im = ax.imshow(cm_norm, interpolation="nearest", cmap="bone", vmin=0.0, vmax=1.0)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Row-Normalized Recall", color=TEXT_MAIN)
    cbar.ax.yaxis.set_tick_params(color=TEXT_MUTED)
    plt.setp(cbar.ax.get_yticklabels(), color=TEXT_MUTED)

    ticks = np.arange(len(CLASS_NAMES))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(CLASS_NAMES, fontsize=11, fontweight="bold")
    ax.set_yticklabels(CLASS_NAMES, fontsize=11, fontweight="bold")
    ax.set_xlabel("Predicted AAMI Class", fontsize=11, labelpad=8)
    ax.set_ylabel("Reference AAMI Class", fontsize=11, labelpad=8)
    ax.set_title(title, pad=12)

    for i in range(len(CLASS_NAMES)):
        for j in range(len(CLASS_NAMES)):
            pct = 100.0 * cm_norm[i, j]
            cnt = int(cm_arr[i, j])
            txt_color = "#0B111A" if cm_norm[i, j] > 0.55 else TEXT_MAIN
            ax.text(
                j,
                i,
                f"{cnt:,}\n({pct:.1f}%)",
                ha="center",
                va="center",
                color=txt_color,
                fontsize=9.5,
                fontweight="bold" if i == j else "normal",
            )

    fig.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor=BG_FIG)
    plt.close(fig)
    return out


def plot_class_distribution(
    audit: dict[str, Any],
    out_path: str | Path,
) -> Path:
    """Plot log-scaled beat counts across train, validation, and held-out test partitions."""
    _apply_dark_style()
    parts = ("train", "val", "test")
    labels = ("Train (17 subj)", "Val (5 subj)", "Test DS2_strict (21 subj)")
    colors = ("#5EA896", "#D49A4A", "#C8C2B8")

    x = np.arange(len(CLASS_NAMES))
    width = 0.25

    fig, ax = plt.subplots(figsize=(8.4, 4.8), dpi=180)
    for idx, (part_key, label, color) in enumerate(zip(parts, labels, colors)):
        counts = [int(audit["partitions"][part_key]["class_counts"][c]) for c in CLASS_NAMES]
        bars = ax.bar(x + (idx - 1) * width, counts, width=width, label=label, color=color, alpha=0.9)
        for bar, cnt in zip(bars, counts):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                cnt * 1.12,
                f"{cnt:,}",
                ha="center",
                va="bottom",
                fontsize=8,
                color=TEXT_MAIN,
                rotation=0,
            )

    ax.set_yscale("log")
    ax.set_ylim(1, 120000)
    ax.set_xticks(x)
    ax.set_xticklabels([f"Class {c}" for c in CLASS_NAMES], fontsize=11, fontweight="bold")
    ax.set_ylabel("Beat Count (log scale)", fontsize=11)
    ax.set_title("MIT-BIH 4-Class Beat Distribution Across Subject-Disjoint Partitions", pad=12)
    ax.grid(True, axis="y")
    ax.legend(frameon=True, loc="upper right")

    fig.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor=BG_FIG)
    plt.close(fig)
    return out


def plot_per_class_metrics(
    metrics: dict[str, Any],
    out_path: str | Path,
    title: str = "Held-Out Test Per-Class Performance (DS2_strict)",
) -> Path:
    """Plot grouped Precision, Recall, Specificity, and F1 bars for N, S, V, F."""
    _apply_dark_style()
    metric_keys = ("precision", "recall", "specificity", "f1")
    metric_labels = ("Precision", "Recall (Sens.)", "Specificity", "F1-Score")
    colors = ("#5EA896", "#D45B4B", "#C8C2B8", "#D49A4A")

    x = np.arange(len(CLASS_NAMES))
    width = 0.19

    fig, ax = plt.subplots(figsize=(8.8, 5.0), dpi=180)
    for idx, (m_key, m_label, color) in enumerate(zip(metric_keys, metric_labels, colors)):
        vals = [float(metrics["per_class"][c][m_key]) for c in CLASS_NAMES]
        offset = (idx - 1.5) * width
        bars = ax.bar(x + offset, vals, width=width, label=m_label, color=color, alpha=0.92)
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 0.018,
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.8,
                color=TEXT_MAIN,
            )

    ax.set_ylim(0.0, 1.12)
    ax.set_xticks(x)
    ax.set_xticklabels(
        [f"{c}\n(n={metrics['per_class'][c]['support']:,})" for c in CLASS_NAMES],
        fontsize=10.5,
        fontweight="bold",
    )
    ax.set_ylabel("Score", fontsize=11)
    ax.set_title(title, pad=12)
    ax.grid(True, axis="y")
    ax.legend(frameon=True, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.01))

    fig.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor=BG_FIG)
    plt.close(fig)
    return out


def plot_training_loss(
    history: list[dict[str, Any]],
    best_epoch: int,
    out_path: str | Path,
) -> Path:
    """Plot training and validation cross-entropy loss curves."""
    _apply_dark_style()
    epochs = [int(h["epoch"]) for h in history]
    train_loss = [float(h["train_loss"]) for h in history]
    val_loss = [float(h["val_loss"]) for h in history]

    fig, ax = plt.subplots(figsize=(7.6, 4.4), dpi=180)
    ax.plot(epochs, train_loss, marker="o", markersize=4, linewidth=2.0, color="#5EA896", label="Train Loss (weighted)")
    ax.plot(epochs, val_loss, marker="s", markersize=4, linewidth=2.0, color="#D45B4B", label="Validation Loss (unweighted)")
    ax.axvline(best_epoch, color="#D49A4A", linestyle=":", linewidth=1.6, label=f"Best Checkpoint (Epoch {best_epoch})")

    ax.set_xlabel("Epoch", fontsize=11)
    ax.set_ylabel("Cross-Entropy Loss", fontsize=11)
    ax.set_title("Training and Validation Loss Progression", pad=12)
    ax.grid(True)
    ax.legend(frameon=True)

    fig.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor=BG_FIG)
    plt.close(fig)
    return out


def plot_macro_f1_curve(
    history: list[dict[str, Any]],
    best_epoch: int,
    out_path: str | Path,
) -> Path:
    """Plot training and validation Macro F1 plus per-class validation F1 curves."""
    _apply_dark_style()
    epochs = [int(h["epoch"]) for h in history]
    train_f1 = [float(h["train_macro_f1"]) for h in history]
    val_f1 = [float(h["val_macro_f1"]) for h in history]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.4), dpi=180)

    ax1.plot(epochs, train_f1, marker="o", markersize=4, linewidth=2.0, color="#C8C2B8", label="Train Macro F1")
    ax1.plot(epochs, val_f1, marker="s", markersize=4, linewidth=2.0, color="#5EA896", label="Validation Macro F1")
    ax1.axvline(best_epoch, color="#D49A4A", linestyle=":", linewidth=1.5, label=f"Best Epoch ({best_epoch})")
    ax1.set_ylim(0.0, 1.02)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Macro F1")
    ax1.set_title("Macro F1 Progression")
    ax1.grid(True)
    ax1.legend(frameon=True, fontsize=9)

    for c in CLASS_NAMES:
        vals = [float(h["val_per_class_f1"][c]) for h in history]
        ax2.plot(epochs, vals, marker="o", markersize=3.5, linewidth=1.8, color=CLASS_COLORS[c], label=f"Val {c} F1")
    ax2.axvline(best_epoch, color="#D49A4A", linestyle=":", linewidth=1.5)
    ax2.set_ylim(0.0, 1.02)
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Per-Class F1")
    ax2.set_title("Validation Per-Class F1")
    ax2.grid(True)
    ax2.legend(frameon=True, fontsize=9, ncol=2)

    fig.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor=BG_FIG)
    plt.close(fig)
    return out


def plot_waveform_gallery(
    partition: BeatPartition,
    out_path: str | Path,
    fs: int = 360,
    pre_samples: int = 90,
) -> Path:
    """Plot mean +/- 1 SD morphology templates and sample beats for each AAMI class."""
    _apply_dark_style()
    n_samples = partition.X.shape[1]
    t_ms = (np.arange(n_samples) - pre_samples) * (1000.0 / fs)

    fig, axes = plt.subplots(2, 2, figsize=(10.6, 6.4), dpi=180, sharex=True, sharey=True)
    rng = np.random.default_rng(42)

    for idx, (ax, cname) in enumerate(zip(axes.flat, CLASS_NAMES)):
        cls_indices = np.flatnonzero(partition.y == idx)
        segs = partition.X[cls_indices]
        color = CLASS_COLORS[cname]

        if segs.shape[0] > 0:
            sample_n = min(20, segs.shape[0])
            chosen = rng.choice(segs.shape[0], size=sample_n, replace=False)
            for s_idx in chosen:
                ax.plot(t_ms, segs[s_idx], color=color, alpha=0.14, linewidth=0.8)
            mean_w = segs.mean(axis=0)
            std_w = segs.std(axis=0)
            ax.fill_between(t_ms, mean_w - std_w, mean_w + std_w, color=color, alpha=0.22, label="Mean +/- 1 SD")
            ax.plot(t_ms, mean_w, color=color, linewidth=2.2, label="Class Mean")

        ax.axvline(0.0, color=TEXT_MUTED, linestyle="--", linewidth=1.0, alpha=0.7)
        ax.set_title(f"Class {cname} (n={segs.shape[0]:,})", color=color)
        ax.grid(True)
        ax.legend(loc="upper right", fontsize=8.5, frameon=True)

    axes[1, 0].set_xlabel("Time Relative to Annotated R-Peak (ms)")
    axes[1, 1].set_xlabel("Time Relative to Annotated R-Peak (ms)")
    axes[0, 0].set_ylabel("Normalized Amplitude (z-score)")
    axes[1, 0].set_ylabel("Normalized Amplitude (z-score)")
    fig.suptitle("Held-Out Test Set (DS2_strict) Heartbeat Morphology Templates", fontsize=13, fontweight="bold", y=0.98)
    fig.tight_layout(rect=(0, 0, 1, 0.95))

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor=BG_FIG)
    plt.close(fig)
    return out


def _plot_gradcam_waveform(
    ax: plt.Axes,
    t_ms: np.ndarray,
    segment: np.ndarray,
    cam: np.ndarray,
) -> None:
    """Render a 1D ECG waveform colored by Grad-CAM intensity."""
    points = np.array([t_ms, segment]).T.reshape(-1, 1, 2)
    segments = np.concatenate([points[:-1], points[1:]], axis=1)
    norm = plt.Normalize(0.0, 1.0)
    lc = LineCollection(segments, cmap="inferno", norm=norm, linewidth=2.2)
    lc.set_array(cam[:-1])
    ax.add_collection(lc)
    ax.set_xlim(float(t_ms[0]), float(t_ms[-1]))
    y_pad = 0.2 * max(1.0, float(segment.max() - segment.min()))
    ax.set_ylim(float(segment.min()) - y_pad, float(segment.max()) + y_pad)
    ax.axvline(0.0, color=TEXT_MUTED, linestyle="--", linewidth=0.9, alpha=0.6)
    ax.grid(True)


def plot_prediction_examples(
    model: ECGCNN1D,
    partition: BeatPartition,
    y_pred: np.ndarray,
    probs: np.ndarray,
    correct: bool,
    out_path: str | Path,
    fs: int = 360,
    pre_samples: int = 90,
) -> Path:
    """Plot 4 correctly or incorrectly classified held-out beats with 1D Grad-CAM saliency."""
    _apply_dark_style()
    n_samples = partition.X.shape[1]
    t_ms = (np.arange(n_samples) - pre_samples) * (1000.0 / fs)

    selected_indices: list[int] = []
    for cls_idx in range(len(CLASS_NAMES)):
        if correct:
            cand = np.flatnonzero((partition.y == cls_idx) & (y_pred == cls_idx))
        else:
            cand = np.flatnonzero((partition.y == cls_idx) & (y_pred != cls_idx))
        if cand.size > 0:
            # Pick the highest-confidence example for interpretability clarity.
            best_local = cand[int(np.argmax(probs[cand, y_pred[cand]]))]
            selected_indices.append(int(best_local))

    if not selected_indices:
        # Fallback if a condition has zero candidates.
        selected_indices = [0]

    n_plots = len(selected_indices)
    rows = 2 if n_plots > 2 else 1
    cols = 2 if n_plots > 1 else 1
    fig, axes = plt.subplots(rows, cols, figsize=(11.0, 3.3 * rows), dpi=180)
    axes_flat = np.atleast_1d(axes).ravel()

    for ax, idx in zip(axes_flat, selected_indices):
        seg = partition.X[idx]
        true_cls = CLASS_NAMES[int(partition.y[idx])]
        pred_cls = CLASS_NAMES[int(y_pred[idx])]
        conf = float(probs[idx, int(y_pred[idx])])
        rec_id = str(partition.record_ids[idx])
        use_tmpl = model.in_channels == 2
        aux_all = partition.aux_feature_array(use_template_scalars=use_tmpl)
        rr_vec = aux_all[idx] if aux_all is not None else None
        tmpl_res = partition.template_residuals[idx] if (use_tmpl and partition.template_residuals is not None) else None
        cam, _, _ = compute_gradcam_1d(
            model,
            seg,
            target_class=int(y_pred[idx]),
            rr_features=rr_vec,
            template_residual=tmpl_res,
        )

        _plot_gradcam_waveform(ax, t_ms, seg, cam)
        status_color = "#5EA896" if correct else "#D45B4B"
        ax.set_title(
            f"Rec {rec_id} | True: {true_cls} | Pred: {pred_cls} ({conf*100:.1f}%)",
            color=status_color,
            fontsize=10.5,
        )
        ax.set_xlabel("Time vs R-Peak (ms)")
        ax.set_ylabel("z-score")

    for ax in axes_flat[n_plots:]:
        ax.axis("off")

    title_prefix = "Correctly Classified" if correct else "Misclassified"
    fig.suptitle(
        f"{title_prefix} Held-Out Beats with 1D Grad-CAM Attribution (Brighter = Higher Saliency)",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor=BG_FIG)
    plt.close(fig)
    return out
