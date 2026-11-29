"""Generate Bayer 4x4 ordered-dither editorial diagrams and charts for README.md."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

BG = "#0D0E0D"
SURFACE = "#141615"
BORDER = "#292D2A"
INK = "#EAE6DF"
MUTED = "#9C978E"
SAGE = "#5EA896"
SAGE_DIM = "#29463E"
OCHRE = "#D49A4A"
VERMILION = "#D45B4B"
PLUM = "#9B85B0"

BAYER4 = (
    np.array(
        [
            [0, 8, 2, 10],
            [12, 4, 14, 6],
            [3, 11, 1, 9],
            [15, 7, 13, 5],
        ],
        dtype=np.float32,
    )
    / 16.0
)


def _hex_to_rgb(h: str) -> np.ndarray:
    h = h.lstrip("#")
    return np.array([int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4)], dtype=np.float32)


def _ecg_wave(u: np.ndarray) -> np.ndarray:
    p = u - np.floor(u)
    y = np.zeros_like(p)
    y += 0.13 * np.exp(-((p - 0.18) / 0.035) ** 2)
    y -= 0.14 * np.exp(-((p - 0.30) / 0.012) ** 2)
    y += 0.96 * np.exp(-((p - 0.34) / 0.014) ** 2)
    y -= 0.28 * np.exp(-((p - 0.38) / 0.015) ** 2)
    y += 0.24 * np.exp(-((p - 0.56) / 0.055) ** 2)
    return y


def make_dither_hero(out_path: Path) -> None:
    w, h = 700, 170
    cell = 2
    gw, gh = w // cell, h // cell
    xs = np.linspace(0.0, 1.0, gw)[None, :]
    ys = np.linspace(1.0, 0.0, gh)[:, None]

    wave_y = 0.42 + 0.38 * _ecg_wave(xs * 2.85 - 0.12)
    dist = np.abs(ys - wave_y)
    glow = np.exp(-dist * 10.5)
    # Stronger dither field on the right half so left typography stays crisp
    field = glow * (0.28 + 0.82 * (xs ** 1.15))

    bayer_tiled = np.tile(BAYER4, (gh // 4 + 1, gw // 4 + 1))[:gh, :gw]
    lit = field > bayer_tiled
    core = lit & (dist < 0.048)

    img = np.zeros((gh, gw, 3), dtype=np.float32)
    img[:, :] = _hex_to_rgb(BG)
    img[lit] = _hex_to_rgb(SAGE_DIM)
    img[core] = _hex_to_rgb(SAGE)

    # Subtle top/bottom dither vignette dots
    edge_field = 0.22 * np.exp(-((1.0 - xs) * 2.2)) * (ys < 0.18)
    img[edge_field > bayer_tiled] = _hex_to_rgb("#1E2421")

    fig = plt.figure(figsize=(14.0, 3.4), dpi=160, facecolor=BG)
    ax = fig.add_axes([0, 0, 1, 1], facecolor=BG)
    ax.imshow(img, aspect="auto", interpolation="nearest", extent=[0, 1, 0, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Subtle outer frame
    ax.add_patch(
        patches.FancyBboxPatch(
            (0.008, 0.03),
            0.984,
            0.94,
            boxstyle="round,pad=0.0,rounding_size=0.02",
            fill=False,
            edgecolor=BORDER,
            linewidth=1.6,
        )
    )

    ax.text(
        0.042,
        0.74,
        "MIT-BIH ARRHYTHMIA DATABASE  //  STRICT INTER-PATIENT 1D CNN",
        color=SAGE,
        fontsize=10.5,
        fontfamily="monospace",
        fontweight="bold",
        va="center",
    )
    ax.text(
        0.042,
        0.50,
        "ECG Heartbeat Classifier",
        color=INK,
        fontsize=30,
        fontweight="bold",
        va="center",
    )
    ax.text(
        0.042,
        0.26,
        "A lightweight PyTorch 1D CNN that classifies single-lead heartbeats on unseen patients — on CPU.",
        color="#CFCAC0",
        fontsize=12.5,
        va="center",
    )

    # Compact spec pills along bottom-left
    pills = [
        ("9,300 params", SAGE),
        ("0.99 ms / beat (CPU)", OCHRE),
        ("0 subject overlap", PLUM),
        ("1D Grad-CAM", VERMILION),
    ]
    px = 0.042
    for label, col in pills:
        pw = 0.012 * len(label) + 0.025
        ax.add_patch(
            patches.FancyBboxPatch(
                (px, 0.085),
                pw,
                0.10,
                boxstyle="round,pad=0.0,rounding_size=0.015",
                facecolor=SURFACE,
                edgecolor=col,
                linewidth=1.0,
            )
        )
        ax.text(
            px + pw / 2,
            0.135,
            label,
            color=INK,
            fontsize=9.2,
            fontfamily="monospace",
            ha="center",
            va="center",
        )
        px += pw + 0.014

    fig.savefig(out_path, dpi=160, facecolor=BG)
    plt.close(fig)


def make_dither_architecture(out_path: Path) -> None:
    fig = plt.figure(figsize=(14.0, 6.2), dpi=160, facecolor=BG)
    ax = fig.add_axes([0, 0, 1, 1], facecolor=BG)
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 6.2)
    ax.axis("off")

    # Subtle Bayer 4x4 dotted background grid
    gx, gy = np.meshgrid(np.linspace(0.25, 13.75, 110), np.linspace(0.25, 5.95, 48))
    bayer_mask = ((np.arange(gx.shape[0])[:, None] + np.arange(gx.shape[1])[None, :]) % 2) == 0
    ax.scatter(gx[bayer_mask], gy[bayer_mask], s=1.4, color="#191D1B", marker="s", linewidths=0)

    ax.text(0.45, 5.75, "HOW IT WORKS — FROM RAW ECG TO BEAT CLASS", color=SAGE, fontsize=11, fontfamily="monospace", fontweight="bold")
    ax.text(0.45, 5.40, "Two clean stages: leak-free signal prep on top, a tiny 9,300-parameter 1D CNN below.", color=MUTED, fontsize=11.5)

    def draw_box(x: float, y: float, w: float, h: float, title: str, sub: str, accent: str) -> None:
        ax.add_patch(
            patches.FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0.02,rounding_size=0.10",
                facecolor=SURFACE,
                edgecolor=BORDER,
                linewidth=1.3,
            )
        )
        # Left accent bar
        ax.add_patch(patches.Rectangle((x + 0.04, y + 0.10), 0.08, h - 0.20, facecolor=accent, edgecolor="none"))
        ax.text(x + 0.24, y + h * 0.65, title, color=INK, fontsize=10.2, fontweight="bold", va="center")
        ax.text(x + 0.24, y + h * 0.29, sub, color=MUTED, fontsize=8.8, fontfamily="monospace", va="center")

    def draw_arrow(x1: float, y1: float, x2: float, y2: float, color: str = MUTED) -> None:
        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>", color=color, lw=1.6, mutation_scale=13),
        )

    # Row 1: Signal Pipeline
    ax.text(0.45, 4.78, "STAGE 1 // SIGNAL PREPROCESSING & STRICT PATIENT SPLIT", color=OCHRE, fontsize=9.5, fontfamily="monospace", fontweight="bold")
    row1 = [
        ("1. Raw MIT-BIH", "44 non-paced\n360 Hz MLII", SAGE),
        ("2. Bandpass", "0.5 - 40 Hz\nzero-phase", SAGE),
        ("3. Cut Beats", "256 samples\n90 pre + 166 post", OCHRE),
        ("4. Z-Score", "per-beat norm\nzero leakage", OCHRE),
        ("5. Split by Person", "17 train / 5 val\n21 unseen test", PLUM),
    ]
    bw, bh, gap = 2.35, 1.12, 0.34
    start_x, y1 = 0.45, 3.45
    for i, (t, s, acc) in enumerate(row1):
        bx = start_x + i * (bw + gap)
        draw_box(bx, y1, bw, bh, t, s, acc)
        if i < len(row1) - 1:
            draw_arrow(bx + bw + 0.04, y1 + bh / 2, bx + bw + gap - 0.04, y1 + bh / 2)

    # Connector from Stage 1 to Stage 2
    ax.plot([12.4, 12.4, 0.24, 0.24], [3.43, 2.98, 2.98, 1.76], color=BORDER, lw=1.6, linestyle="--")
    draw_arrow(0.24, 1.76, 0.43, 1.76, color=SAGE)

    # Row 2: 1D CNN Architecture
    ax.text(0.45, 2.55, "STAGE 2 // LIGHTWEIGHT 1D CNN (9,300 TRAINABLE PARAMETERS · 0.99 ms CPU)", color=SAGE, fontsize=9.5, fontfamily="monospace", fontweight="bold")
    row2 = [
        ("Input Beat", "(1 x 256)\n711 ms window", INK),
        ("Conv Block 1", "1 -> 16, k=7\nBN + ReLU + Pool2", SAGE),
        ("Conv Block 2", "16 -> 32, k=5\nBN + ReLU + Pool2", SAGE),
        ("Conv Block 3", "32 -> 64, k=3\nBN + ReLU + GAP", OCHRE),
        ("Classifier", "Dropout(0.3)\nLinear 64 -> 4", VERMILION),
    ]
    y2 = 1.20
    for i, (t, s, acc) in enumerate(row2):
        bx = start_x + i * (bw + gap)
        draw_box(bx, y2, bw, bh, t, s, acc)
        if i < len(row2) - 1:
            draw_arrow(bx + bw + 0.04, y2 + bh / 2, bx + bw + gap - 0.04, y2 + bh / 2)

    # Bottom footer notes
    ax.text(
        0.45,
        0.52,
        "Classes:  N (Normal)   ·   S (Supraventricular)   ·   V (Ventricular)   ·   F (Fusion)     |     Outputs raw logits -> weighted Cross-Entropy + 1D Grad-CAM",
        color=MUTED,
        fontsize=9.5,
        fontfamily="monospace",
    )

    fig.savefig(out_path, dpi=160, facecolor=BG)
    plt.close(fig)


def _draw_dither_bar(ax: plt.Axes, x: float, y: float, w: float, h: float, color_hex: str, density: float = 0.85) -> None:
    """Draw a bar filled with an ordered Bayer 4x4 halftone dither texture."""
    ax.add_patch(patches.Rectangle((x, y), w, h, facecolor=SURFACE, edgecolor=color_hex, linewidth=1.2, zorder=2))
    if h <= 0.005:
        return
    cols, rows = 20, max(4, int(h * 70))
    bayer = np.tile(BAYER4, (rows // 4 + 1, cols // 4 + 1))[:rows, :cols]
    # Vertical gradient inside bar so top is solid and bottom fades into dither dots
    grad = np.linspace(density * 0.45, min(1.0, density + 0.2), rows)[:, None]
    mask = grad > bayer
    img = np.zeros((rows, cols, 4), dtype=np.float32)
    rgb = _hex_to_rgb(color_hex)
    img[mask, :3] = rgb
    img[mask, 3] = 0.92
    ax.imshow(img, aspect="auto", interpolation="nearest", extent=[x, x + w, y, y + h], origin="lower", zorder=3)


def make_dither_results_chart(eval_path: Path, out_path: Path) -> None:
    report = json.loads(eval_path.read_text(encoding="utf-8"))
    cnn_o = report["test_metrics_cnn"]["overall"]
    lr_o = report["baselines"]["logistic_regression"]["overall"]
    maj_o = report["baselines"]["majority"]["overall"]
    per_cls = report["test_metrics_cnn"]["per_class"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 4.9), dpi=160, facecolor=BG)
    fig.subplots_adjust(left=0.055, right=0.975, top=0.80, bottom=0.16, wspace=0.20)

    fig.text(0.055, 0.93, "HELD-OUT RESULTS ON 21 UNSEEN PATIENTS (47,550 BEATS)", color=SAGE, fontsize=10.5, fontfamily="monospace", fontweight="bold")
    fig.text(0.055, 0.875, "Honest inter-patient scores: why accuracy lies, and where morphology-only CNNs win or struggle.", color=MUTED, fontsize=11)

    # Panel 1: Model comparison (Accuracy vs Macro F1 vs Balanced Acc)
    ax1.set_facecolor(SURFACE)
    models = ["Majority\n(Always N)", "LogReg\n(Balanced)", "ECGCNN1D\n(Ours)"]
    acc_vals = [maj_o["accuracy"], lr_o["accuracy"], cnn_o["accuracy"]]
    f1_vals = [maj_o["macro_f1"], lr_o["macro_f1"], cnn_o["macro_f1"]]
    bal_vals = [maj_o["balanced_accuracy"], lr_o["balanced_accuracy"], cnn_o["balanced_accuracy"]]

    x = np.arange(len(models))
    bw = 0.24
    for i in range(len(models)):
        _draw_dither_bar(ax1, x[i] - bw * 1.5, 0, bw * 0.9, acc_vals[i], MUTED, density=0.65)
        _draw_dither_bar(ax1, x[i] - bw * 0.45, 0, bw * 0.9, f1_vals[i], SAGE, density=0.90)
        _draw_dither_bar(ax1, x[i] + bw * 0.6, 0, bw * 0.9, bal_vals[i], OCHRE, density=0.85)
        ax1.text(x[i] - bw * 1.05, acc_vals[i] + 0.02, f"{acc_vals[i]:.2f}", color=MUTED, fontsize=8.5, ha="center", fontfamily="monospace")
        ax1.text(x[i], f1_vals[i] + 0.02, f"{f1_vals[i]:.2f}", color=SAGE, fontsize=8.8, ha="center", fontfamily="monospace", fontweight="bold")
        ax1.text(x[i] + bw * 1.05, bal_vals[i] + 0.02, f"{bal_vals[i]:.2f}", color=OCHRE, fontsize=8.5, ha="center", fontfamily="monospace")

    ax1.set_xticks(x)
    ax1.set_xticklabels(models, color=INK, fontsize=9.8)
    ax1.set_xlim(-0.6, 2.6)
    ax1.set_ylim(0, 1.08)
    ax1.set_ylabel("Score", color=MUTED, fontsize=9.5)
    ax1.set_title("Model Comparison (Accuracy vs Macro F1 vs Bal Acc)", color=INK, fontsize=11, fontweight="bold", pad=10)
    ax1.tick_params(colors=MUTED)
    ax1.grid(True, axis="y", color=BORDER, linestyle="--", alpha=0.55)
    for sp in ax1.spines.values():
        sp.set_color(BORDER)

    # Manual legend
    leg1 = [
        patches.Patch(facecolor=MUTED, label="Accuracy (misleading)"),
        patches.Patch(facecolor=SAGE, label="Macro F1 (primary)"),
        patches.Patch(facecolor=OCHRE, label="Balanced Acc"),
    ]
    ax1.legend(handles=leg1, facecolor=BG, edgecolor=BORDER, labelcolor=INK, fontsize=8.5, loc="upper right")

    # Panel 2: Per-class Recall and F1 for ECGCNN1D
    ax2.set_facecolor(SURFACE)
    classes = ["N\n(42,180)", "S\n(1,782)", "V\n(3,201)", "F\n(387)"]
    cls_keys = ["N", "S", "V", "F"]
    cls_cols = [SAGE, OCHRE, VERMILION, PLUM]
    x2 = np.arange(len(cls_keys))
    bw2 = 0.30
    for i, (ck, col) in enumerate(zip(cls_keys, cls_cols)):
        rec = per_cls[ck]["recall"]
        f1 = per_cls[ck]["f1"]
        _draw_dither_bar(ax2, x2[i] - bw2 - 0.03, 0, bw2, rec, col, density=0.92)
        _draw_dither_bar(ax2, x2[i] + 0.03, 0, bw2, f1, INK, density=0.65)
        ax2.text(x2[i] - bw2 / 2 - 0.03, rec + 0.025, f"{rec*100:.1f}%", color=col, fontsize=8.5, ha="center", fontfamily="monospace", fontweight="bold")
        ax2.text(x2[i] + bw2 / 2 + 0.03, f1 + 0.025, f"{f1:.2f}", color=INK, fontsize=8.5, ha="center", fontfamily="monospace")

    ax2.set_xticks(x2)
    ax2.set_xticklabels(classes, color=INK, fontsize=9.8)
    ax2.set_xlim(-0.6, 3.6)
    ax2.set_ylim(0, 1.08)
    ax2.set_ylabel("Score", color=MUTED, fontsize=9.5)
    ax2.set_title("ECGCNN1D Per-Class Recall (Color) & F1 (Alabaster)", color=INK, fontsize=11, fontweight="bold", pad=10)
    ax2.tick_params(colors=MUTED)
    ax2.grid(True, axis="y", color=BORDER, linestyle="--", alpha=0.55)
    for sp in ax2.spines.values():
        sp.set_color(BORDER)

    fig.savefig(out_path, dpi=160, facecolor=BG)
    plt.close(fig)


def main() -> None:
    out_dir = Path("docs/figures")
    out_dir.mkdir(parents=True, exist_ok=True)
    make_dither_hero(out_dir / "hero_banner.png")
    make_dither_architecture(out_dir / "pipeline_architecture.png")
    make_dither_results_chart(Path("artifacts/metrics/test_evaluation.json"), out_dir / "split_and_results_dither.png")
    print("Generated dithered README visuals in docs/figures/")


if __name__ == "__main__":
    main()
