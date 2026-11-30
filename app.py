"""Interactive scientific research dashboard for the ECG Heartbeat Classifier.

Design system inspired by dithercn.dev: ordered Bayer 4x4 WebGL dither shader header,
warm obsidian paper (#0D0E0D), alabaster ink (#EAE6DF), and restrained clinical-instrument
accents (mineral sage #5EA896, warm ochre #D49A4A, vermilion #D45B4B, slate-plum #9B85B0).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from matplotlib.collections import LineCollection

from ecg_classifier.config import load_config
from ecg_classifier.data.annotations import CLASS_DESCRIPTIONS, CLASS_NAMES
from ecg_classifier.data.dataset import BeatPartition, load_partition
from ecg_classifier.evaluation.visualizations import (
    BG_AX,
    BG_FIG,
    CLASS_COLORS,
    GRID_COL,
    TEXT_MAIN,
    TEXT_MUTED,
)
from ecg_classifier.inference.gradcam import compute_gradcam_1d
from ecg_classifier.inference.predict import ECGPredictor

st.set_page_config(
    page_title="ECG Heartbeat Classifier | MIT-BIH 1D CNN",
    layout="wide",
    initial_sidebar_state="collapsed",
)

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=Space+Grotesk:wght@400;500;600;700&display=swap');

:root {
  --dither-paper: #0D0E0D;
  --dither-surface: #141615;
  --dither-elevated: #1B1E1C;
  --dither-border: #292D2A;
  --dither-ink: #EAE6DF;
  --dither-muted: #9C978E;
  --accent-n: #5EA896;
  --accent-s: #D49A4A;
  --accent-v: #D45B4B;
  --accent-f: #9B85B0;
}

html, body, [class*="css"] {
  font-family: 'Space Grotesk', -apple-system, BlinkMacSystemFont, sans-serif;
  background-color: var(--dither-paper);
  color: var(--dither-ink);
  overflow-x: hidden;
}

.block-container {
  padding-top: 1.4rem;
  padding-bottom: 2.5rem;
  max-width: 1240px;
}

code, pre, .stMetricValue, .mono {
  font-family: 'IBM Plex Mono', monospace !important;
  font-variant-numeric: tabular-nums;
}

section[data-testid="stSidebar"] {
  background-color: #101211;
  border-right: 1px solid var(--dither-border);
}

div[data-testid="stMetric"] {
  background-color: var(--dither-surface);
  border: 1px solid var(--dither-border);
  border-radius: 6px;
  padding: 14px 16px;
  min-width: 0;
}

div[data-testid="stMetricLabel"] {
  color: var(--dither-muted);
  font-size: 0.76rem;
  letter-spacing: 0.04em;
  text-transform: uppercase;
  white-space: normal;
  line-height: 1.25;
}

div[data-testid="stMetricValue"] {
  color: var(--dither-ink);
  font-size: clamp(1.2rem, 2.2vw, 1.55rem);
  overflow-wrap: anywhere;
}

div[data-testid="stMetricDelta"] {
  font-size: 0.78rem;
  white-space: normal;
}

.research-banner {
  background-color: #161412;
  border: 1px solid #3D2E27;
  border-left: 3px solid #D45B4B;
  border-radius: 4px;
  padding: 10px 14px;
  margin-bottom: 14px;
  font-size: 0.85rem;
  line-height: 1.45;
  color: #D8CFC4;
}

.dither-divider {
  height: 4px;
  margin: 16px 0;
  background-image: radial-gradient(var(--dither-border) 1px, transparent 1px);
  background-size: 4px 4px;
}

.class-pill {
  display: inline-block;
  padding: 2px 9px;
  border-radius: 3px;
  font-family: 'IBM Plex Mono', monospace;
  font-size: 0.82rem;
  font-weight: 600;
  letter-spacing: 0.03em;
}

/* Touch-friendly controls for phones and tablets */
.stButton > button,
div[data-baseweb="select"] > div,
div[data-testid="stSegmentedControl"] button {
  min-height: 44px;
}

div[data-testid="stHorizontalBlock"] {
  gap: 0.75rem;
}

@media (max-width: 768px) {
  .block-container {
    padding-top: 0.75rem !important;
    padding-left: 0.75rem !important;
    padding-right: 0.75rem !important;
    padding-bottom: 2rem !important;
  }

  div[data-testid="stMetric"] {
    padding: 11px 12px;
  }

  div[data-testid="stMetricValue"] {
    font-size: 1.25rem !important;
  }

  .research-banner {
    font-size: 0.80rem;
    padding: 9px 11px;
  }

  /* Keep dataframes scrollable horizontally without breaking page width */
  div[data-testid="stDataFrame"] {
    max-width: 100%;
    overflow-x: auto;
  }

  /* Make segmented nav wrap cleanly on narrow screens */
  div[data-testid="stSegmentedControl"] [role="radiogroup"] {
    flex-wrap: wrap !important;
    gap: 6px !important;
  }

  h2, h3 {
    font-size: 1.15rem !important;
    line-height: 1.3 !important;
  }
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def render_dither_hero() -> None:
    """Render a responsive dithercn.dev-style Bayer 4x4 dithered ECG pulse banner."""
    html = """
    <style>
      body { margin: 0; padding: 0; background: transparent; }
      .hero-wrap {
        position: relative;
        width: 100%;
        height: 122px;
        border: 1px solid #292D2A;
        border-radius: 6px;
        overflow: hidden;
        background: #0D0E0D;
        box-sizing: border-box;
      }
      .hero-overlay {
        position: relative;
        z-index: 2;
        height: 100%;
        display: flex;
        flex-direction: column;
        justify-content: center;
        padding: 0 22px;
        background: linear-gradient(90deg, rgba(13,14,13,0.94) 0%, rgba(13,14,13,0.72) 60%, rgba(13,14,13,0.24) 100%);
      }
      .hero-eyebrow {
        font-family: 'IBM Plex Mono', monospace;
        font-size: clamp(9px, 1.8vw, 11px);
        letter-spacing: 0.11em;
        color: #5EA896;
        text-transform: uppercase;
        margin-bottom: 4px;
      }
      .hero-title {
        font-family: 'Space Grotesk', -apple-system, sans-serif;
        font-size: clamp(17px, 4.2vw, 24px);
        font-weight: 600;
        color: #EAE6DF;
        letter-spacing: -0.01em;
        line-height: 1.18;
      }
      .hero-meta {
        font-family: 'IBM Plex Mono', monospace;
        font-size: clamp(10px, 2vw, 12px);
        color: #9C978E;
        margin-top: 5px;
        line-height: 1.35;
      }
      @media (max-width: 560px) {
        .hero-wrap { height: 118px; }
        .hero-overlay {
          padding: 0 14px;
          background: linear-gradient(180deg, rgba(13,14,13,0.92) 0%, rgba(13,14,13,0.76) 100%);
        }
      }
    </style>
    <div class="hero-wrap">
      <canvas id="dither-ecg" style="position:absolute;inset:0;width:100%;height:100%;display:block;"></canvas>
      <div class="hero-overlay">
        <div class="hero-eyebrow">MIT-BIH ARRHYTHMIA // STRICT INTER-PATIENT 1D CNN</div>
        <div class="hero-title">ECG Heartbeat Morphology Classifier</div>
        <div class="hero-meta">360 Hz MLII &bull; 256-sample beat &bull; AAMI (N, S, V, F) &bull; 9,300 params</div>
      </div>
    </div>
    <script>
    (function() {
      const canvas = document.getElementById('dither-ecg');
      const ctx = canvas.getContext('2d');
      const reduced = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
      const bayer4 = [
        [ 0/16,  8/16,  2/16, 10/16],
        [12/16,  4/16, 14/16,  6/16],
        [ 3/16, 11/16,  1/16,  9/16],
        [15/16,  7/16, 13/16,  5/16]
      ];
      function ecgShape(u) {
        const p = u - Math.floor(u);
        let y = 0.0;
        y += 0.12 * Math.exp(-Math.pow((p - 0.18) / 0.035, 2));
        y -= 0.14 * Math.exp(-Math.pow((p - 0.30) / 0.012, 2));
        y += 0.95 * Math.exp(-Math.pow((p - 0.34) / 0.014, 2));
        y -= 0.28 * Math.exp(-Math.pow((p - 0.38) / 0.015, 2));
        y += 0.24 * Math.exp(-Math.pow((p - 0.56) / 0.055, 2));
        return y;
      }
      function draw(t) {
        const dpr = Math.min(window.devicePixelRatio || 1, 2);
        const w = Math.max(240, Math.floor(canvas.clientWidth));
        const h = Math.max(96, Math.floor(canvas.clientHeight));
        if (canvas.width !== w * dpr || canvas.height !== h * dpr) {
          canvas.width = w * dpr;
          canvas.height = h * dpr;
        }
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        ctx.fillStyle = '#0D0E0D';
        ctx.fillRect(0, 0, w, h);

        const cell = w < 480 ? 4 : 3;
        const cycles = w < 480 ? 1.8 : 2.8;
        const phase = reduced ? 0.15 : (t * 0.00018);
        for (let gy = 0; gy < h; gy += cell) {
          const ny = 1.0 - (gy / h);
          for (let gx = 0; gx < w; gx += cell) {
            const nx = gx / w;
            const waveY = 0.44 + 0.36 * ecgShape(nx * cycles - phase);
            const dist = Math.abs(ny - waveY);
            const glow = Math.exp(-dist * 11.0);
            const field = glow * (0.35 + 0.65 * nx);
            const threshold = bayer4[(gy / cell) & 3][(gx / cell) & 3];
            if (field > threshold) {
              ctx.fillStyle = dist < 0.045 ? '#5EA896' : '#2E4942';
              ctx.fillRect(gx, gy, cell - 1, cell - 1);
            }
          }
        }
        if (!reduced) requestAnimationFrame(draw);
      }
      if (window.ResizeObserver) {
        new ResizeObserver(() => { if (reduced) draw(0); }).observe(canvas);
      }
      requestAnimationFrame(draw);
    })();
    </script>
    """
    components.html(html, height=130)


def render_disclaimer() -> None:
    st.markdown(
        '<div class="research-banner">'
        "<strong>Experimental Research Output Only.</strong> "
        "This model classifies pre-segmented MIT-BIH beats around annotated R-peaks. "
        "It is not a clinically validated diagnostic tool and cannot diagnose patients or detect heart conditions."
        "</div>",
        unsafe_allow_html=True,
    )


@st.cache_resource
def load_assets() -> dict[str, Any]:
    cfg = load_config("configs/default.yaml")
    audit = json.loads(Path("data/metadata/dataset_audit.json").read_text(encoding="utf-8"))
    eval_report = json.loads(Path("artifacts/metrics/test_evaluation.json").read_text(encoding="utf-8"))
    history = json.loads(Path("artifacts/metrics/training_history.json").read_text(encoding="utf-8"))
    ablations_path = Path("artifacts/metrics/validation_ablations.json")
    ablations = json.loads(ablations_path.read_text(encoding="utf-8")) if ablations_path.exists() else []
    cross_db_path = Path("artifacts/metrics/cross_db_evaluation.json")
    cross_db = json.loads(cross_db_path.read_text(encoding="utf-8")) if cross_db_path.exists() else None
    test_part = load_partition(Path("data/processed/test.npz"))
    preds_npz = np.load("artifacts/metrics/test_predictions.npz", allow_pickle=False)
    mult_dict = (eval_report.get("val_threshold_tuning") or {}).get("class_multipliers")
    class_multipliers = (
        np.array([float(mult_dict[c]) for c in CLASS_NAMES], dtype=np.float32)
        if mult_dict is not None
        else None
    )
    predictor = ECGPredictor.from_checkpoint(
        "artifacts/checkpoints/best_cnn1d.pt",
        device="cpu",
        class_multipliers=class_multipliers,
    )
    return {
        "config": cfg,
        "audit": audit,
        "eval_report": eval_report,
        "history": history,
        "ablations": ablations,
        "cross_db": cross_db,
        "test_part": test_part,
        "test_y_pred": preds_npz["y_pred"],
        "test_probs": preds_npz["probs"],
        "predictor": predictor,
    }


def plot_interactive_beat(
    segment: np.ndarray,
    cam: np.ndarray | None,
    fs: int,
    pre_samples: int,
    title: str,
    accent: str,
) -> plt.Figure:
    t_ms = (np.arange(segment.shape[0]) - pre_samples) * (1000.0 / fs)
    fig, ax = plt.subplots(figsize=(9.2, 3.6), dpi=160)
    fig.patch.set_facecolor(BG_FIG)
    ax.set_facecolor(BG_AX)

    if cam is not None:
        points = np.array([t_ms, segment]).T.reshape(-1, 1, 2)
        segs = np.concatenate([points[:-1], points[1:]], axis=1)
        lc = LineCollection(segs, cmap="inferno", norm=plt.Normalize(0.0, 1.0), linewidth=2.3)
        lc.set_array(cam[:-1])
        ax.add_collection(lc)
        ax.set_xlim(float(t_ms[0]), float(t_ms[-1]))
        pad = 0.2 * max(1.0, float(segment.max() - segment.min()))
        ax.set_ylim(float(segment.min()) - pad, float(segment.max()) + pad)
    else:
        ax.plot(t_ms, segment, color=accent, linewidth=2.1)

    ax.axvline(0.0, color=TEXT_MUTED, linestyle="--", linewidth=1.0, alpha=0.75)
    ax.text(6.0, float(segment.max()), "R-peak (0 ms)", color=TEXT_MUTED, fontsize=8.5, va="top")
    ax.set_title(title, color=TEXT_MAIN, fontsize=11, fontweight="bold", pad=10)
    ax.set_xlabel("Time Relative to Annotated R-Peak (ms)", color=TEXT_MUTED, fontsize=9.5)
    ax.set_ylabel("Normalized Amplitude (z-score)", color=TEXT_MUTED, fontsize=9.5)
    ax.tick_params(colors=TEXT_MUTED)
    for spine in ax.spines.values():
        spine.set_color(GRID_COL)
    ax.grid(True, color=GRID_COL, linestyle="--", alpha=0.45)
    fig.tight_layout()
    return fig


def main() -> None:
    assets = load_assets()
    cfg = assets["config"]
    audit = assets["audit"]
    report = assets["eval_report"]
    history = assets["history"]
    ablations = assets["ablations"]
    cross_db = assets["cross_db"]
    test_part: BeatPartition = assets["test_part"]
    test_y_pred: np.ndarray = assets["test_y_pred"]
    test_probs: np.ndarray = assets["test_probs"]
    predictor: ECGPredictor = assets["predictor"]

    render_dither_hero()
    render_disclaimer()

    nav_options = ["Overview", "ECG Explorer", "Model Performance", "Prediction Demo"]
    page = st.segmented_control(
        "Section",
        options=nav_options,
        default="Overview",
        label_visibility="collapsed",
        selection_mode="single",
    )
    if page is None:
        page = "Overview"

    with st.sidebar:
        st.markdown("### Run Provenance")
        st.caption(f"Split: `{report['split_mode']}`")
        st.caption("Subject overlap: `0` (201+202 isolated in train)")
        st.caption(f"Parameters: `{report['trainable_parameters']:,}`")
        st.caption(f"CPU latency: `{report['cpu_single_beat_latency']['median_ms']:.2f} ms/beat`")
        st.caption(f"Best val epoch: `{report['checkpoint_epoch']}`")

    if page == "Overview":
        overall = report["test_metrics_cnn"]["overall"]
        ci = report["patient_bootstrap_ci"]["overall"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Held-Out Macro F1", f"{overall['macro_f1']:.3f}", f"95% CI [{ci['macro_f1']['ci_low']:.2f}, {ci['macro_f1']['ci_high']:.2f}]")
        c2.metric("Balanced Accuracy", f"{overall['balanced_accuracy']:.3f}", f"95% CI [{ci['balanced_accuracy']['ci_low']:.2f}, {ci['balanced_accuracy']['ci_high']:.2f}]")
        c3.metric("Matthews Corr (MCC)", f"{overall['mcc']:.3f}", f"95% CI [{ci['mcc']['ci_low']:.2f}, {ci['mcc']['ci_high']:.2f}]")
        c4.metric("Extracted Beats", f"{audit['totals']['extracted_beats']:,}", "44 records / 43 subjects")

        st.markdown('<div class="dither-divider"></div>', unsafe_allow_html=True)

        col_l, col_r = st.columns([1.2, 1.0])
        with col_l:
            st.subheader("Subject-Disjoint Partition Summary")
            rows = []
            for p_name, label in (("train", "Train (18 rec, 17 subj)"), ("val", "Validation (5 rec, 5 subj)"), ("test", "Held-Out Test DS2_strict (21 rec, 21 subj)")):
                p = audit["partitions"][p_name]
                rows.append(
                    {
                        "Partition": label,
                        "Total Beats": p["num_beats"],
                        "N": p["class_counts"]["N"],
                        "S": p["class_counts"]["S"],
                        "V": p["class_counts"]["V"],
                        "F": p["class_counts"]["F"],
                    }
                )
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

            st.subheader("AAMI 4-Class Mapping")
            map_rows = [
                {"Class": "N", "MIT-BIH Symbols": "N, L, R, e, j", "Meaning": CLASS_DESCRIPTIONS["N"]},
                {"Class": "S", "MIT-BIH Symbols": "A, a, J, S", "Meaning": CLASS_DESCRIPTIONS["S"]},
                {"Class": "V", "MIT-BIH Symbols": "V, E", "Meaning": CLASS_DESCRIPTIONS["V"]},
                {"Class": "F", "MIT-BIH Symbols": "F", "Meaning": CLASS_DESCRIPTIONS["F"]},
                {"Class": "Q (Excluded)", "MIT-BIH Symbols": "/, f, Q", "Meaning": f"Audited and excluded ({audit['totals']['excluded_q_annotations']} beats across 44 records)"},
            ]
            st.dataframe(pd.DataFrame(map_rows), use_container_width=True, hide_index=True)

        with col_r:
            st.subheader("Model Architecture & Training Config")
            st.json(
                {
                    "architecture": "ECGCNN1D (3-block Conv1D + BN + ReLU + MaxPool + GAP + Dropout + Linear)",
                    "input_shape": [1, cfg.data.window_length],
                    "channels": list(cfg.model.channels),
                    "kernel_sizes": list(cfg.model.kernel_sizes),
                    "dropout": cfg.model.dropout,
                    "trainable_parameters": report["trainable_parameters"],
                    "bandpass_filter": f"{cfg.data.bandpass.lowcut_hz}-{cfg.data.bandpass.highcut_hz} Hz (order {cfg.data.bandpass.order}, enabled={cfg.data.bandpass.enabled})",
                    "normalization": cfg.data.normalization,
                    "imbalance_strategy": cfg.training.imbalance_strategy,
                    "class_weights_train_only": history["class_weights"],
                    "best_epoch": history["best_epoch"],
                    "train_time_sec": history["total_train_seconds"],
                }
            )

        if Path("artifacts/figures/class_distribution.png").exists():
            st.image("artifacts/figures/class_distribution.png", use_container_width=True)

    elif page == "ECG Explorer":
        st.subheader("Held-Out Test Set (DS2_strict) Beat Explorer")
        f1, f2, f3, f4 = st.columns([1.0, 1.0, 1.0, 1.2])
        ref_filter = f1.selectbox("Reference Class", ["All", *CLASS_NAMES])
        status_filter = f2.selectbox("Prediction Status", ["All", "Correct", "Misclassified"])
        rec_options = ["All", *sorted(set(test_part.record_ids.tolist()))]
        rec_filter = f3.selectbox("Recording ID", rec_options)
        show_gradcam = f4.checkbox("Overlay 1D Grad-CAM Saliency", value=True)

        mask = np.ones(len(test_part.y), dtype=bool)
        if ref_filter != "All":
            mask &= test_part.y == CLASS_NAMES.index(ref_filter)
        if status_filter == "Correct":
            mask &= test_y_pred == test_part.y
        elif status_filter == "Misclassified":
            mask &= test_y_pred != test_part.y
        if rec_filter != "All":
            mask &= test_part.record_ids == rec_filter

        matching_indices = np.flatnonzero(mask)
        if matching_indices.size == 0:
            st.warning("No held-out beats match the current filter combination.")
        else:
            pos = st.slider(
                f"Select Beat Example (1 to {matching_indices.size:,} matching beats)",
                min_value=0,
                max_value=int(matching_indices.size - 1),
                value=0,
            )
            idx = int(matching_indices[pos])
            seg = test_part.X[idx]
            true_cls = CLASS_NAMES[int(test_part.y[idx])]
            pred_cls = CLASS_NAMES[int(test_y_pred[idx])]
            rec_id = str(test_part.record_ids[idx])
            r_peak = int(test_part.r_peaks[idx])
            raw_sym = str(test_part.raw_symbols[idx])
            probs = test_probs[idx]
            is_correct = true_cls == pred_cls

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Recording / R-Peak", f"Rec {rec_id}", f"sample {r_peak:,} ({r_peak/360.0:.1f}s)")
            m2.metric("Reference Class", f"{true_cls} (raw '{raw_sym}')")
            m3.metric("Model Prediction", pred_cls, f"{probs[int(test_y_pred[idx])]*100:.1f}% confidence")
            m4.metric("Status", "Correct" if is_correct else "Misclassified")

            cam = None
            if show_gradcam:
                use_tmpl = predictor.model.in_channels == 2
                aux_all = test_part.aux_feature_array(use_template_scalars=use_tmpl)
                rr_vec = aux_all[idx] if aux_all is not None else None
                tmpl_res = test_part.template_residuals[idx] if (use_tmpl and test_part.template_residuals is not None) else None
                cam, _, _ = compute_gradcam_1d(
                    predictor.model,
                    seg,
                    target_class=int(test_y_pred[idx]),
                    rr_features=rr_vec,
                    template_residual=tmpl_res,
                )

            fig = plot_interactive_beat(
                segment=seg,
                cam=cam,
                fs=cfg.data.expected_fs,
                pre_samples=cfg.data.pre_samples,
                title=f"Record {rec_id} | Reference: {true_cls} | Predicted: {pred_cls}" + (" | 1D Grad-CAM Overlay" if show_gradcam else ""),
                accent=CLASS_COLORS[true_cls],
            )
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

            prob_df = pd.DataFrame(
                {
                    "Class": list(CLASS_NAMES),
                    "Description": [CLASS_DESCRIPTIONS[c] for c in CLASS_NAMES],
                    "Probability": [float(probs[i]) for i in range(len(CLASS_NAMES))],
                }
            )
            st.bar_chart(prob_df.set_index("Class")["Probability"], color="#5EA896", height=180)

    elif page == "Model Performance":
        st.subheader("Held-Out Test Results vs Reference Baselines (DS2_strict)")
        cnn_o = report["test_metrics_cnn"]["overall"]
        maj_o = report["baselines"]["majority"]["overall"]
        lr_o = report["baselines"]["logistic_regression"]["overall"]

        comp_df = pd.DataFrame(
            [
                {
                    "Model": f"ECGCNN1D ({report['trainable_parameters']:,} params)",
                    "Accuracy": round(cnn_o["accuracy"], 4),
                    "Macro F1": round(cnn_o["macro_f1"], 4),
                    "Balanced Acc": round(cnn_o["balanced_accuracy"], 4),
                    "MCC": round(cnn_o["mcc"], 4),
                    "Macro Precision": round(cnn_o["macro_precision"], 4),
                    "Macro Recall": round(cnn_o["macro_recall"], 4),
                },
                {
                    "Model": "LogisticRegression (balanced)",
                    "Accuracy": round(lr_o["accuracy"], 4),
                    "Macro F1": round(lr_o["macro_f1"], 4),
                    "Balanced Acc": round(lr_o["balanced_accuracy"], 4),
                    "MCC": round(lr_o["mcc"], 4),
                    "Macro Precision": round(lr_o["macro_precision"], 4),
                    "Macro Recall": round(lr_o["macro_recall"], 4),
                },
                {
                    "Model": "Majority-Class Baseline (N)",
                    "Accuracy": round(maj_o["accuracy"], 4),
                    "Macro F1": round(maj_o["macro_f1"], 4),
                    "Balanced Acc": round(maj_o["balanced_accuracy"], 4),
                    "MCC": round(maj_o["mcc"], 4),
                    "Macro Precision": round(maj_o["macro_precision"], 4),
                    "Macro Recall": round(maj_o["macro_recall"], 4),
                },
            ]
        )
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

        st.subheader("Per-Class Held-Out Metrics (with 21-Subject Bootstrap 95% F1 CI)")
        per_cls_rows = []
        ci_cls = report["patient_bootstrap_ci"]["per_class_f1"]
        for c in CLASS_NAMES:
            pc = report["test_metrics_cnn"]["per_class"][c]
            per_cls_rows.append(
                {
                    "Class": c,
                    "Support": pc["support"],
                    "Precision": round(pc["precision"], 4),
                    "Recall (Sensitivity)": round(pc["recall"], 4),
                    "Specificity": round(pc["specificity"], 4),
                    "F1-Score": round(pc["f1"], 4),
                    "F1 95% Subject CI": f"[{ci_cls[c]['ci_low']:.3f}, {ci_cls[c]['ci_high']:.3f}]",
                }
            )
        st.dataframe(pd.DataFrame(per_cls_rows), use_container_width=True, hide_index=True)

        if report.get("leave_out_sensitivity"):
            st.subheader("Single-Patient Sensitivity Audit (Leave-Out Records 232 & 213)")
            lo_rows = []
            for key, info in report["leave_out_sensitivity"].items():
                lo_rows.append(
                    {
                        "Subset": key,
                        "Beats": info["num_beats"],
                        "Accuracy": round(info["overall"]["accuracy"], 4),
                        "Macro F1": round(info["overall"]["macro_f1"], 4),
                        "MCC": round(info["overall"]["mcc"], 4),
                        "S Se": round(info["ec57"]["S"]["Se"], 4),
                        "S +P": round(info["ec57"]["S"]["+P"], 4),
                        "V Se": round(info["ec57"]["V"]["Se"], 4),
                        "V +P": round(info["ec57"]["V"]["+P"], 4),
                    }
                )
            st.dataframe(pd.DataFrame(lo_rows), use_container_width=True, hide_index=True)

        if cross_db is not None:
            st.subheader("Wave 2 Cross-Database Evaluation (Train: MIT-BIH DS1 + SVDB)")
            cdb_rows = []
            for label, block in (
                ("MIT-BIH DS2_strict (21 unseen pts)", cross_db["mitdb_ds2_strict"]),
                ("External INCART (32 unseen pts, 257->360 Hz)", cross_db["external_incart"]),
            ):
                ov = block["metrics_tuned"]["overall"]
                ec = block["ec57_tuned"]
                cdb_rows.append(
                    {
                        "Test Set": label,
                        "Beats": block["num_beats"],
                        "Accuracy": round(ov["accuracy"], 4),
                        "Macro F1": round(ov["macro_f1"], 4),
                        "Bal Acc": round(ov["balanced_accuracy"], 4),
                        "MCC": round(ov["mcc"], 4),
                        "S Se / +P": f"{ec['S']['Se']*100:.1f}% / {ec['S']['+P']*100:.1f}%",
                        "V Se / +P": f"{ec['V']['Se']*100:.1f}% / {ec['V']['+P']*100:.1f}%",
                    }
                )
            st.dataframe(pd.DataFrame(cdb_rows), use_container_width=True, hide_index=True)

        wave3_seq_path = Path("artifacts/metrics/wave3_sequence_evaluation.json")
        if wave3_seq_path.exists():
            w3 = json.loads(wave3_seq_path.read_text(encoding="utf-8"))
            st.subheader(f"Wave 3.2 Causal Beat-Sequence TCN ({w3['total_parameters']:,} total params, RF={w3['receptive_field_beats']} beats)")
            w3_rows = []
            for label, block, mode in (
                ("MIT-BIH Only -> DS2_strict (tuned)", w3["mitdb_only"]["ds2_strict"], "metrics_tuned"),
                ("Cross-DB -> DS2_strict (raw argmax)", w3["cross_db"]["ds2_strict"], "metrics_raw"),
                ("Cross-DB -> External INCART (raw argmax)", w3["cross_db"]["incartdb_external"], "metrics_raw"),
            ):
                ov = block[mode]["overall"]
                pc = block[mode]["per_class"]
                w3_rows.append(
                    {
                        "Evaluation": label,
                        "Accuracy": round(ov["accuracy"], 4),
                        "Macro F1": round(ov["macro_f1"], 4),
                        "Bal Acc": round(ov["balanced_accuracy"], 4),
                        "MCC": round(ov["mcc"], 4),
                        "S Se / +P": f"{pc['S']['recall']*100:.1f}% / {pc['S']['precision']*100:.1f}%",
                        "V Se / +P": f"{pc['V']['recall']*100:.1f}% / {pc['V']['precision']*100:.1f}%",
                    }
                )
            st.dataframe(pd.DataFrame(w3_rows), use_container_width=True, hide_index=True)

        edb_path = Path("artifacts/metrics/wave4_edb_evaluation.json")
        if edb_path.exists():
            edb = json.loads(edb_path.read_text(encoding="utf-8"))
            st.subheader(
                f"Wave 4 Exploratory External EDB Validation "
                f"({edb['num_records']} records, {edb['num_subjects']} subjects, {edb['num_beats']:,} beats)"
            )
            st.caption("Zero training or threshold tuning was performed on EDB; treated as exploratory external evaluation and excluded from architecture selection.")
            edb_rows = []
            for label, key in (
                ("CNN 3.1 (raw, 9.5k params)", "cnn_3_1_raw"),
                ("TCN 3.2 (raw, 17.2k params)", "tcn_3_2_raw"),
                ("Wave 4.1 Mean Ensemble (0.5/0.5)", "mean_ensemble_raw"),
                ("Wave 4.2 Fusion Synth CNN", "fusion_4_2_raw"),
                ("Wave 4.3 Streaming CNN (50ms, no post-RR)", "streaming_4_3_raw"),
            ):
                m = edb["models"][key]
                o, e = m["overall"], m["ec57_gross"]
                edb_rows.append(
                    {
                        "Model": label,
                        "Accuracy": f"{o['accuracy']*100:.2f}%",
                        "Macro F1": f"{o['macro_f1']:.4f}",
                        "MCC": f"{o['mcc']:.4f}",
                        "S Se / +P": f"{e['S']['Se']*100:.1f}% / {e['S']['+P']*100:.1f}%",
                        "V Se / +P": f"{e['V']['Se']*100:.1f}% / {e['V']['+P']*100:.1f}%",
                        "F Se / +P": f"{e['F']['Se']*100:.1f}% / {e['F']['+P']*100:.1f}%",
                    }
                )
            st.dataframe(pd.DataFrame(edb_rows), use_container_width=True, hide_index=True)

        w5_enr_path = Path("artifacts/metrics/wave5_enrolled_and_hgb.json")
        w5_qrs_path = Path("artifacts/metrics/wave5_causal_qrs_end_to_end.json")
        if w5_enr_path.exists() or w5_qrs_path.exists():
            st.subheader("Wave 5 Operating Modes (HGB Baseline, 5-Min Enrolled Mode, End-to-End Causal QRS)")
            w5_rows = []
            if w5_enr_path.exists():
                w5_enr = json.loads(w5_enr_path.read_text(encoding="utf-8"))
                for split_label, split_key in (("DS2_strict", "ds2_strict"), ("INCART", "incart")):
                    hm = w5_enr["hgb_baseline"][split_key]["metrics"]
                    w5_rows.append(
                        {
                            "Mode / Model": "Handcrafted HGB (cold-start)",
                            "Cohort": split_label,
                            "Macro F1": f"{hm['overall']['macro_f1']:.4f}",
                            "MCC": f"{hm['overall']['mcc']:.4f}",
                            "S Se / +P": f"{hm['per_class']['S']['recall']*100:.1f}% / {hm['per_class']['S']['precision']*100:.1f}%",
                            "S FP/h": f"{hm['s_fp_per_hour']:.1f}",
                        }
                    )
                    em = w5_enr["enrolled_5min_mode"][split_key]["enrolled_5min"]
                    w5_rows.append(
                        {
                            "Mode / Model": "Enrolled Mode (5-min labeled -> >5 min)",
                            "Cohort": split_label,
                            "Macro F1": f"{em['overall']['macro_f1']:.4f}",
                            "MCC": f"{em['overall']['mcc']:.4f}",
                            "S Se / +P": f"{em['per_class']['S']['recall']*100:.1f}% / {em['per_class']['S']['precision']*100:.1f}%",
                            "S FP/h": f"{em['s_fp_per_hour']:.1f}",
                        }
                    )
            if w5_qrs_path.exists():
                w5_qrs = json.loads(w5_qrs_path.read_text(encoding="utf-8"))
                for split_label, split_key in (("DS2_strict", "ds2_strict"), ("INCART", "incart")):
                    qm = w5_qrs[split_key]["matched_classification"]
                    qd = w5_qrs[split_key]["detector"]
                    w5_rows.append(
                        {
                            "Mode / Model": f"Causal QRS + Stream CNN (p95 {qd['total_p95_sample_to_decision_ms']:.1f}ms)",
                            "Cohort": split_label,
                            "Macro F1": f"{qm['overall']['macro_f1']:.4f}",
                            "MCC": f"{qm['overall']['mcc']:.4f}",
                            "S Se / +P": f"{qm['per_class']['S']['recall']*100:.1f}% / {qm['per_class']['S']['precision']*100:.1f}%",
                            "S FP/h": f"{qm['total_s_fp_per_hour_incl_spurious']:.1f}",
                        }
                    )
            if w5_rows:
                st.dataframe(pd.DataFrame(w5_rows), use_container_width=True, hide_index=True)

        if ablations:
            st.subheader("Validation-Only Ablation Study (Used for Model Selection)")
            ab_df = pd.DataFrame(
                [
                    {
                        "Experiment": a["name"],
                        "Bandpass 0.5-40 Hz": a["bandpass_enabled"],
                        "Imbalance Strategy": a["imbalance_strategy"],
                        "Best Epoch": a["best_epoch"],
                        "Val Macro F1": a["val_macro_f1"],
                        "Val Bal Acc": a["val_balanced_accuracy"],
                        "Val MCC": a["val_mcc"],
                        "Val F1 (N/S/V/F)": f"{a['val_per_class_f1']['N']:.2f} / {a['val_per_class_f1']['S']:.2f} / {a['val_per_class_f1']['V']:.2f} / {a['val_per_class_f1']['F']:.2f}",
                    }
                    for a in ablations
                ]
            )
            st.dataframe(ab_df, use_container_width=True, hide_index=True)

        c1, c2 = st.columns(2)
        if Path("artifacts/figures/confusion_matrix.png").exists():
            c1.image("artifacts/figures/confusion_matrix.png", use_container_width=True)
        if Path("artifacts/figures/per_class_metrics.png").exists():
            c2.image("artifacts/figures/per_class_metrics.png", use_container_width=True)

        c3, c4 = st.columns(2)
        if Path("artifacts/figures/training_loss.png").exists():
            c3.image("artifacts/figures/training_loss.png", use_container_width=True)
        if Path("artifacts/figures/macro_f1_curve.png").exists():
            c4.image("artifacts/figures/macro_f1_curve.png", use_container_width=True)

        c5, c6 = st.columns(2)
        if Path("artifacts/figures/correct_examples.png").exists():
            c5.image("artifacts/figures/correct_examples.png", use_container_width=True)
        if Path("artifacts/figures/misclassified_examples.png").exists():
            c6.image("artifacts/figures/misclassified_examples.png", use_container_width=True)

    elif page == "Prediction Demo":
        st.subheader("Single-Beat CPU Inference Demo")
        st.markdown(
            """
            **Input contract:**
            - Expects a **single pre-segmented heartbeat** of length **256 samples** at **360 Hz** (`90` samples pre-R, `166` samples post-R, MLII lead) plus **RR timing context** (`pre-RR`, `post-RR`, `local mean RR`, and `patient median RR`).
            - This tool does **not** run automatic R-peak detection on arbitrary raw multi-beat ECG recordings.
            - Load a held-out beat below (which auto-fills its real patient RR timing) or edit the RR sliders to see how rhythm timing shifts the prediction.
            """
        )

        col_btn1, col_btn2, col_btn3, col_btn4 = st.columns(4)
        for col, cname in zip((col_btn1, col_btn2, col_btn3, col_btn4), CLASS_NAMES):
            if col.button(f"Load Held-Out {cname} Beat", use_container_width=True):
                candidates = np.flatnonzero(test_part.y == CLASS_NAMES.index(cname))
                if candidates.size > 0:
                    chosen = int(candidates[0])
                    st.session_state["demo_segment"] = test_part.X[chosen].tolist()
                    if test_part.rr_features is not None:
                        rr = test_part.rr_features[chosen]
                        st.session_state["demo_pre_rr"] = float(rr[0])
                        st.session_state["demo_post_rr"] = float(rr[1])
                        st.session_state["demo_local_rr"] = float(rr[2])
                        med = float(rr[0] / max(rr[3], 1e-4))
                        st.session_state["demo_med_rr"] = float(np.clip(med, 0.25, 2.5))
                    if test_part.template_residuals is not None:
                        st.session_state["demo_template_residual"] = test_part.template_residuals[chosen].tolist()
                    if test_part.template_scalars is not None:
                        st.session_state["demo_template_scalars"] = test_part.template_scalars[chosen].tolist()
                    st.session_state["demo_note"] = (
                        f"Loaded held-out {cname} beat from Record {test_part.record_ids[chosen]} "
                        "(bandpass-filtered, z-scored, with real patient RR timing and causal template residual)."
                    )
                    st.session_state["demo_needs_norm"] = False

        uploaded = st.file_uploader("Or upload a 256-sample CSV/TXT beat file", type=["csv", "txt"])
        if uploaded is not None:
            raw_text = uploaded.read().decode("utf-8")
            vals = [float(tok) for tok in raw_text.replace("\n", ",").split(",") if tok.strip()]
            st.session_state["demo_segment"] = vals
            st.session_state["demo_template_residual"] = None
            st.session_state["demo_template_scalars"] = None
            st.session_state["demo_note"] = f"Uploaded {len(vals)} samples from {uploaded.name}. Adjust RR timing below if known."
            st.session_state["demo_needs_norm"] = True

        apply_zscore = st.checkbox(
            "Apply per-window z-score normalization before inference",
            value=bool(st.session_state.get("demo_needs_norm", False)),
        )

        default_rr = test_part.rr_features[0] if test_part.rr_features is not None else np.array([0.8, 0.8, 0.8, 1.0, 1.0, 1.0], dtype=np.float32)
        default_med = float(np.clip(default_rr[0] / max(float(default_rr[3]), 1e-4), 0.25, 2.5))
        rr_c1, rr_c2, rr_c3, rr_c4 = st.columns(4)
        pre_rr = rr_c1.number_input("Pre-RR (sec)", min_value=0.15, max_value=3.0, value=float(st.session_state.get("demo_pre_rr", float(default_rr[0]))), step=0.05)
        post_rr = rr_c2.number_input("Post-RR (sec)", min_value=0.15, max_value=3.0, value=float(st.session_state.get("demo_post_rr", float(default_rr[1]))), step=0.05)
        local_rr = rr_c3.number_input("Local Mean RR (sec)", min_value=0.15, max_value=3.0, value=float(st.session_state.get("demo_local_rr", float(default_rr[2]))), step=0.05)
        med_rr = rr_c4.number_input("Patient Median RR (sec)", min_value=0.25, max_value=2.5, value=float(st.session_state.get("demo_med_rr", default_med)), step=0.05)
        rr_vec = np.array(
            [pre_rr, post_rr, local_rr, pre_rr / med_rr, post_rr / med_rr, local_rr / med_rr],
            dtype=np.float32,
        )

        default_vals = st.session_state.get("demo_segment", test_part.X[0].tolist())
        text_val = st.text_area(
            "256-sample beat vector (comma-separated floats)",
            value=", ".join(f"{v:.5f}" for v in default_vals),
            height=110,
        )

        if st.session_state.get("demo_note"):
            st.caption(st.session_state["demo_note"])

        if st.button("Run CPU Inference", type="primary"):
            try:
                parsed = np.array(
                    [float(tok) for tok in text_val.replace("\n", ",").split(",") if tok.strip()],
                    dtype=np.float32,
                )
            except ValueError as exc:
                st.error(f"Could not parse numeric samples: {exc}")
                return

            if parsed.shape[0] != cfg.data.window_length:
                st.error(
                    f"Expected exactly {cfg.data.window_length} samples (360 Hz, 90 pre-R + 166 post-R), "
                    f"received {parsed.shape[0]}."
                )
                return

            tmpl_res_list = st.session_state.get("demo_template_residual")
            tmpl_sc_list = st.session_state.get("demo_template_scalars")
            tmpl_res = np.asarray(tmpl_res_list, dtype=np.float32) if tmpl_res_list is not None else None
            aux_vec = (
                np.concatenate([rr_vec, np.asarray(tmpl_sc_list, dtype=np.float32)], axis=0)
                if (tmpl_sc_list is not None and predictor.model.num_rr_features == 9)
                else rr_vec
            )
            pred = predictor.predict_segment(
                parsed,
                rr_features=aux_vec,
                template_residual=tmpl_res,
                apply_zscore=apply_zscore,
                apply_bandpass=False,
            )
            normed_for_cam = (parsed - parsed.mean()) / (parsed.std() + 1e-8) if apply_zscore else parsed
            cam, _, _ = compute_gradcam_1d(
                predictor.model,
                normed_for_cam,
                target_class=pred.predicted_idx,
                rr_features=aux_vec,
                template_residual=tmpl_res,
            )

            r1, r2, r3 = st.columns(3)
            r1.metric("Predicted Class", f"{pred.predicted_class}", CLASS_DESCRIPTIONS[pred.predicted_class])
            r2.metric("Confidence", f"{pred.confidence*100:.2f}%")
            r3.metric("CPU Latency", f"{pred.latency_ms:.2f} ms")

            fig = plot_interactive_beat(
                segment=normed_for_cam,
                cam=cam,
                fs=cfg.data.expected_fs,
                pre_samples=cfg.data.pre_samples,
                title=f"Predicted Class {pred.predicted_class} ({pred.confidence*100:.1f}%) with 1D Grad-CAM Attribution",
                accent=CLASS_COLORS[pred.predicted_class],
            )
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

            prob_df = pd.DataFrame(
                {"Class": list(CLASS_NAMES), "Probability": [pred.probabilities[c] for c in CLASS_NAMES]}
            )
            st.bar_chart(prob_df.set_index("Class")["Probability"], color="#5EA896", height=180)


if __name__ == "__main__":
    main()
