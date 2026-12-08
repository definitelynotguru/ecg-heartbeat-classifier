"""Fast, mobile-ready, dithercn-inspired interactive ECG Heartbeat Classifier dashboard.

Powered by the deep DemoEngine module (assets/demo_bundle.npz, 32 KB -> <50 ms load)
and zero-matplotlib HTML5 Canvas Bayer 8x8 dithered waveform visualizers.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from ecg_classifier.inference.demo_engine import (
    BeatDiagnosis,
    DemoEngine,
    QRSStripDiagnosis,
    StreamingEngineRun,
    run_cpp_streaming_engine,
)

st.set_page_config(
    page_title="ECG Heartbeat Classifier · v5",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="collapsed",
)

DITHERCN_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=Instrument+Serif:ital@0;1&display=swap');

:root {
  --bg: #0B0D0F;
  --panel: #111417;
  --panel-2: #15191E;
  --border: #242A31;
  --ink: #EAE7DF;
  --muted: #8D939A;
  --sage: #6BA68E;
  --amber: #D49A4A;
  --slate: #7B9EC4;
  --rose: #C76B6B;
}

html, body, [data-testid="stAppViewContainer"], .stApp {
  background-color: var(--bg) !important;
  color: var(--ink) !important;
  font-family: 'IBM Plex Mono', monospace !important;
}

[data-testid="stHeader"] { background: rgba(11,13,15,0.85) !important; }
.block-container { padding-top: 1.4rem !important; padding-bottom: 2.5rem !important; max-width: 1240px !important; }

h1, h2, h3, .serif-title {
  font-family: 'Instrument Serif', Georgia, serif !important;
  font-weight: 400 !important;
  letter-spacing: -0.01em !important;
  color: var(--ink) !important;
}

/* dithercn Bayer-inspired surface accents */
.dither-bar {
  height: 6px;
  width: 100%;
  background-image:
    radial-gradient(rgba(107,166,142,0.85) 1px, transparent 0),
    radial-gradient(rgba(212,154,74,0.45) 1px, transparent 0);
  background-size: 4px 4px;
  background-position: 0 0, 2px 2px;
  border-bottom: 1px solid var(--border);
}

.hero-card {
  background: var(--panel);
  border: 1px solid var(--border);
  border-radius: 6px;
  overflow: hidden;
  margin-bottom: 1rem;
}

.hero-inner {
  padding: 1.25rem 1.5rem;
}

.kicker {
  font-size: 0.72rem;
  letter-spacing: 0.12em;
  text-transform: uppercase;
  color: var(--sage);
  margin-bottom: 0.25rem;
}

.kpi-grid {
  display: grid;
  grid-template-columns: repeat(5, minmax(0, 1fr));
  gap: 0.65rem;
  margin-top: 0.9rem;
}

@media (max-width: 768px) {
  .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}

.kpi-box {
  background: var(--panel-2);
  border: 1px solid var(--border);
  border-radius: 4px;
  padding: 0.65rem 0.8rem;
}

.kpi-val {
  font-size: 1.15rem;
  font-weight: 600;
  color: var(--ink);
}

.kpi-lbl {
  font-size: 0.68rem;
  color: var(--muted);
  text-transform: uppercase;
  letter-spacing: 0.05em;
  margin-top: 0.15rem;
}

.badge {
  display: inline-block;
  padding: 0.2rem 0.55rem;
  border-radius: 3px;
  font-size: 0.74rem;
  font-weight: 600;
  letter-spacing: 0.04em;
  border: 1px solid var(--border);
}
.badge-sage { background: rgba(107,166,142,0.16); color: #8AC7AE; border-color: rgba(107,166,142,0.45); }
.badge-amber { background: rgba(212,154,74,0.16); color: #E8B872; border-color: rgba(212,154,74,0.45); }
.badge-rose { background: rgba(199,107,107,0.16); color: #E28E8E; border-color: rgba(199,107,107,0.45); }
.badge-slate { background: rgba(123,158,196,0.16); color: #9DBEE0; border-color: rgba(123,158,196,0.45); }

.disclaimer-strip {
  font-size: 0.74rem;
  color: var(--muted);
  border-left: 3px solid var(--amber);
  background: #121518;
  padding: 0.55rem 0.85rem;
  margin-bottom: 1rem;
  border-radius: 0 4px 4px 0;
}

/* Tab styling */
.stTabs [data-baseweb="tab-list"] {
  gap: 0.4rem;
  border-bottom: 1px solid var(--border);
}
.stTabs [data-baseweb="tab"] {
  background: var(--panel) !important;
  border: 1px solid var(--border) !important;
  border-bottom: none !important;
  border-radius: 4px 4px 0 0 !important;
  color: var(--muted) !important;
  font-family: 'IBM Plex Mono', monospace !important;
  font-size: 0.78rem !important;
  padding: 0.5rem 0.9rem !important;
}
.stTabs [aria-selected="true"] {
  color: var(--ink) !important;
  background: var(--panel-2) !important;
  border-top: 2px solid var(--sage) !important;
}
</style>
"""


@st.cache_resource(show_spinner=False)
def get_engine() -> DemoEngine:
    return DemoEngine.from_default_paths()


def render_beat_canvas(diag: BeatDiagnosis, show_residual: bool = True) -> None:
    """Instant 60fps HTML5 Canvas Bayer 8x8 dithered ECG + 1D Grad-CAM + residual chart."""
    payload = json.dumps(
        {
            "wf": [round(float(v), 4) for v in diag.waveform_perturbed],
            "res": [round(float(v), 4) for v in diag.sample.template_residual],
            "cam": [round(float(v), 4) for v in diag.gradcam],
            "showResidual": show_residual,
            "title": f"{diag.sample.title} · Rec {diag.sample.record_id}",
            "pred": diag.predicted_class,
            "trueCls": diag.sample.true_class,
            "conf": round(diag.confidence * 100.0, 1),
        }
    )
    html = f"""
    <div style="background:#111417;border:1px solid #242A31;border-radius:6px;padding:10px;">
      <canvas id="beatCanvas" style="width:100%;height:290px;display:block;"></canvas>
    </div>
    <script>
    (function() {{
      const D = {payload};
      const canvas = document.getElementById('beatCanvas');
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const rect = canvas.getBoundingClientRect();
      const W = Math.max(rect.width, 640), H = 290;
      canvas.width = W * dpr; canvas.height = H * dpr;
      const ctx = canvas.getContext('2d');
      ctx.scale(dpr, dpr);

      const B8 = [
        [0,32,8,40,2,34,10,42],[48,16,56,24,50,18,58,26],
        [12,44,4,36,14,46,6,38],[60,28,52,20,62,30,54,22],
        [3,35,11,43,1,33,9,41],[51,19,59,27,49,17,57,25],
        [15,47,7,39,13,45,5,37],[63,31,55,23,61,29,53,21]
      ];

      ctx.fillStyle = '#0B0D0F';
      ctx.fillRect(0, 0, W, H);

      const padL = 42, padR = 16, padT = 30, padB = 28;
      const cw = W - padL - padR, ch = H - padT - padB;

      // Grid
      ctx.strokeStyle = 'rgba(255,255,255,0.05)';
      ctx.lineWidth = 1;
      for (let i = 0; i <= 8; i++) {{
        const x = padL + (i / 8) * cw;
        ctx.beginPath(); ctx.moveTo(x, padT); ctx.lineTo(x, padT + ch); ctx.stroke();
      }}
      for (let j = 0; j <= 4; j++) {{
        const y = padT + (j / 4) * ch;
        ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(padL + cw, y); ctx.stroke();
      }}

      // Bayer 8x8 dithered 1D Grad-CAM vertical saliency bands
      const n = D.wf.length;
      const cell = 3;
      ctx.fillStyle = 'rgba(212,154,74,0.85)';
      for (let px = 0; px < cw; px += cell) {{
        const idx = Math.min(n - 1, Math.floor((px / cw) * n));
        const s = D.cam[idx];
        if (s < 0.12) continue;
        const dens = s * 0.42;
        for (let py = 0; py < ch; py += cell) {{
          const bx = Math.floor(px / cell) & 7;
          const by = Math.floor(py / cell) & 7;
          if (dens > (B8[by][bx] + 0.5) / 64.0) {{
            ctx.fillRect(padL + px, padT + py, cell, cell);
          }}
        }}
      }}

      // R-peak vertical marker (sample 90 of 256)
      const rx = padL + (90 / (n - 1)) * cw;
      ctx.strokeStyle = 'rgba(123,158,196,0.55)';
      ctx.setLineDash([4, 4]);
      ctx.beginPath(); ctx.moveTo(rx, padT); ctx.lineTo(rx, padT + ch); ctx.stroke();
      ctx.setLineDash([]);

      const allVals = D.showResidual ? D.wf.concat(D.res) : D.wf;
      const mn = Math.min(...allVals, -1.5), mx = Math.max(...allVals, 1.5);
      const mapY = (v) => padT + ch - 10 - ((v - mn) / Math.max(mx - mn, 1e-6)) * (ch - 20);

      // Template residual waveform (slate)
      if (D.showResidual) {{
        ctx.beginPath();
        for (let i = 0; i < n; i++) {{
          const x = padL + (i / (n - 1)) * cw;
          const y = mapY(D.res[i]);
          if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
        }}
        ctx.strokeStyle = 'rgba(123,158,196,0.72)';
        ctx.lineWidth = 1.4;
        ctx.stroke();
      }}

      // Main ECG beat waveform (sage)
      ctx.beginPath();
      for (let i = 0; i < n; i++) {{
        const x = padL + (i / (n - 1)) * cw;
        const y = mapY(D.wf[i]);
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      }}
      ctx.strokeStyle = '#6BA68E';
      ctx.lineWidth = 2.2;
      ctx.stroke();

      // Header & legend
      ctx.font = '500 11px "IBM Plex Mono", monospace';
      ctx.fillStyle = '#EAE7DF';
      ctx.fillText(D.title, padL, 19);
      ctx.textAlign = 'right';
      ctx.fillStyle = '#D49A4A';
      ctx.fillText('AMBER DITHER = 1D GRAD-CAM   |   GREEN = BEAT   |   BLUE = TEMPLATE RESIDUAL', W - padR, 19);
      ctx.textAlign = 'left';

      // Bottom time axis
      ctx.fillStyle = '#737A82';
      ctx.font = '400 10px "IBM Plex Mono", monospace';
      ctx.fillText('-250 ms', padL, H - 9);
      ctx.fillText('R-PEAK (0 ms)', rx - 34, H - 9);
      ctx.textAlign = 'right';
      ctx.fillText('+461 ms (256 samples @ 360 Hz)', W - padR, H - 9);
    }})();
    </script>
    """
    components.html(html, height=318, scrolling=False)


def render_qrs_strip_canvas(qrs: QRSStripDiagnosis) -> None:
    """Instant HTML5 Canvas 10-second raw ECG strip with causal QRS detections vs reference."""
    # Downsample 3600 -> 900 pts (4x) for ultra-crisp 60fps Canvas drawing
    sig = qrs.strip.signal[::4]
    payload = json.dumps(
        {
            "sig": [round(float(v), 4) for v in sig],
            "origLen": int(len(qrs.strip.signal)),
            "ref": [int(p) for p in qrs.strip.ref_peaks],
            "det": [int(p) for p in qrs.detected_peaks],
            "title": qrs.strip.title,
        }
    )
    html = f"""
    <div style="background:#111417;border:1px solid #242A31;border-radius:6px;padding:10px;">
      <canvas id="qrsCanvas" style="width:100%;height:260px;display:block;"></canvas>
    </div>
    <script>
    (function() {{
      const D = {payload};
      const canvas = document.getElementById('qrsCanvas');
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const rect = canvas.getBoundingClientRect();
      const W = Math.max(rect.width, 640), H = 260;
      canvas.width = W * dpr; canvas.height = H * dpr;
      const ctx = canvas.getContext('2d');
      ctx.scale(dpr, dpr);

      ctx.fillStyle = '#0B0D0F';
      ctx.fillRect(0, 0, W, H);
      const padL = 36, padR = 14, padT = 30, padB = 26;
      const cw = W - padL - padR, ch = H - padT - padB;

      // 1-second grid lines
      ctx.strokeStyle = 'rgba(255,255,255,0.05)';
      for (let s = 0; s <= 10; s++) {{
        const x = padL + (s / 10) * cw;
        ctx.beginPath(); ctx.moveTo(x, padT); ctx.lineTo(x, padT + ch); ctx.stroke();
        ctx.fillStyle = '#6A7178';
        ctx.font = '400 9.5px "IBM Plex Mono", monospace';
        ctx.fillText(s + 's', x - 4, H - 8);
      }}

      const mn = Math.min(...D.sig), mx = Math.max(...D.sig);
      const mapY = (v) => padT + ch - 12 - ((v - mn) / Math.max(mx - mn, 1e-6)) * (ch - 24);

      // Reference R-peaks (vertical subtle slate ticks)
      ctx.strokeStyle = 'rgba(123,158,196,0.45)';
      ctx.lineWidth = 1;
      D.ref.forEach((p) => {{
        const x = padL + (p / D.origLen) * cw;
        ctx.beginPath(); ctx.moveTo(x, padT); ctx.lineTo(x, padT + 14); ctx.stroke();
      }});

      // Detected causal QRS peaks (amber markers)
      D.det.forEach((p) => {{
        const x = padL + (p / D.origLen) * cw;
        ctx.fillStyle = '#D49A4A';
        ctx.fillRect(x - 1.5, padT + ch - 12, 3, 12);
      }});

      // Raw ECG waveform
      ctx.beginPath();
      for (let i = 0; i < D.sig.length; i++) {{
        const x = padL + (i / (D.sig.length - 1)) * cw;
        const y = mapY(D.sig[i]);
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      }}
      ctx.strokeStyle = '#6BA68E';
      ctx.lineWidth = 1.6;
      ctx.stroke();

      ctx.font = '500 11px "IBM Plex Mono", monospace';
      ctx.fillStyle = '#EAE7DF';
      ctx.fillText(D.title, padL, 19);
      ctx.textAlign = 'right';
      ctx.fillStyle = '#D49A4A';
      ctx.fillText('TOP BLUE TICKS = REFERENCE  |  BOTTOM AMBER TICKS = CAUSAL DETECTOR', W - padR, 19);
    }})();
    </script>
    """
    components.html(html, height=286, scrolling=False)


CLASS_COLORS = {0: "#6BA68E", 1: "#D49A4A", 2: "#C4574E", 3: "#9A7BC4"}
CLASS_LETTERS = ["N", "S", "V", "F"]


@st.cache_resource(show_spinner=False)
def get_streaming_run(weights_path: str) -> StreamingEngineRun | None:
    wp = Path(weights_path)
    if not (wp.parent / (wp.name + ".bin")).exists():
        return None
    # prefer the 3-seed streaming ensemble when all exports exist: measured +0.03-0.05
    # macro F1 on DS2/INCART over any single seed, at 3x a sub-millisecond inference cost
    seeds = [wp.parent / f"sphygmos_stream_s{seed}" for seed in (42, 43, 44)]
    if all((cand.parent / (cand.name + ".bin")).exists() for cand in seeds):
        weights_arg = ",".join(str(cand) for cand in seeds)
    else:
        weights_arg = str(wp)
    return run_cpp_streaming_engine(
        Path("assets/demo_bundle.npz"),
        weights_arg,
        Path("."),
    )


def render_streaming_engine_canvas(run: StreamingEngineRun, center_sec: float, window_sec: float = 20.0) -> None:
    """Full-resolution canvas window of the C++ engine output: class-colored detections vs reference."""
    fs = run.fs
    c0 = max(0, int(center_sec * fs - window_sec * fs / 2))
    c1 = min(len(run.signal_mv), c0 + int(window_sec * fs))
    sig = run.signal_mv[c0:c1, 0]  # lead MLII view
    step = max(1, len(sig) // 1800)
    sig_ds = sig[::step]

    in_win_det = [(int(p) - c0, int(run.pred_classes[i])) for i, p in enumerate(run.r_peaks) if c0 <= int(p) < c1]
    in_win_ref = [(int(p) - c0, int(run.ref_labels[i])) for i, p in enumerate(run.ref_peaks) if c0 <= int(p) < c1]

    payload = json.dumps(
        {
            "sig": [round(float(v), 4) for v in sig_ds],
            "step": step,
            "winLen": int(c1 - c0),
            "det": in_win_det,
            "ref": in_win_ref,
            "colors": [CLASS_COLORS[i] for i in range(4)],
            "letters": CLASS_LETTERS,
        }
    )
    html = f"""
    <div style="background:#111417;border:1px solid #242A31;border-radius:6px;padding:10px;">
      <canvas id="streamCanvas" style="width:100%;height:300px;display:block;"></canvas>
    </div>
    <script>
    (function() {{
      const D = {payload};
      const canvas = document.getElementById('streamCanvas');
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const rect = canvas.getBoundingClientRect();
      const W = Math.max(rect.width, 640), H = 300;
      canvas.width = W * dpr; canvas.height = H * dpr;
      const ctx = canvas.getContext('2d');
      ctx.scale(dpr, dpr);
      ctx.fillStyle = '#0B0D0F';
      ctx.fillRect(0, 0, W, H);
      const padL = 36, padR = 14, padT = 30, padB = 24;
      const cw = W - padL - padR, ch = H - padT - padB;

      ctx.strokeStyle = 'rgba(255,255,255,0.05)';
      for (let s2 = 0; s2 <= 20; s2 += 2) {{
        const x = padL + (s2 / 20) * cw;
        ctx.beginPath(); ctx.moveTo(x, padT); ctx.lineTo(x, padT + ch); ctx.stroke();
        ctx.fillStyle = '#6A7178';
        ctx.font = '400 9.5px "IBM Plex Mono", monospace';
        ctx.fillText('+' + s2 + 's', x - 8, H - 6);
      }}

      const mn = Math.min(...D.sig), mx = Math.max(...D.sig);
      const mapY = (v) => padT + ch - 14 - ((v - mn) / Math.max(mx - mn, 1e-6)) * (ch - 28);
      const mapX = (sampleInWin) => padL + (sampleInWin / D.winLen) * cw;

      ctx.beginPath();
      for (let i = 0; i < D.sig.length; i++) {{
        const x = mapX(i * D.step);
        const y = mapY(D.sig[i]);
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      }}
      ctx.strokeStyle = '#5B7C99';
      ctx.lineWidth = 1.4;
      ctx.stroke();

      // reference beats: top ticks in slate
      D.ref.forEach(([p, cls]) => {{
        const x = mapX(p);
        ctx.strokeStyle = 'rgba(123,158,196,0.5)';
        ctx.lineWidth = 1;
        ctx.beginPath(); ctx.moveTo(x, padT); ctx.lineTo(x, padT + 10); ctx.stroke();
      }});

      // C++ engine detections: class-colored markers + letter
      ctx.textAlign = 'center';
      D.det.forEach(([p, cls]) => {{
        const x = mapX(p);
        const col = D.colors[cls];
        ctx.fillStyle = col;
        ctx.fillRect(x - 1.5, padT + ch - 22, 3, 22);
        ctx.font = '600 9px "IBM Plex Mono", monospace';
        ctx.fillText(D.letters[cls], x, padT + ch - 26);
      }});

      ctx.textAlign = 'left';
      ctx.font = '500 11px "IBM Plex Mono", monospace';
      ctx.fillStyle = '#EAE7DF';
      ctx.fillText('DEPENDENCY-FREE C++ CAUSAL STREAMING ENGINE — CLASS-COLORED DETECTIONS', padL, 18);
      ctx.textAlign = 'right';
      ctx.fillStyle = '#6BA68E'; ctx.fillText('N', W - padR - 96, 18);
      ctx.fillStyle = '#D49A4A'; ctx.fillText('S', W - padR - 72, 18);
      ctx.fillStyle = '#C4574E'; ctx.fillText('V', W - padR - 48, 18);
      ctx.fillStyle = '#9A7BC4'; ctx.fillText('F', W - padR - 24, 18);
      ctx.fillStyle = '#6A7178'; ctx.fillText('·', W - padR - 10, 18);
    }})();
    </script>
    """
    components.html(html, height=326, scrolling=False)


def main() -> None:
    st.markdown(DITHERCN_CSS, unsafe_allow_html=True)
    engine = get_engine()

    # Hero card
    st.markdown(
        """
        <div class="hero-card">
          <div class="dither-bar"></div>
          <div class="hero-inner">
            <div class="kicker">SPHYGMOSNET · 1M-PARAM PATIENT-DISJOINT ECG RESEARCH · DEPENDENCY-FREE C++ ENGINE</div>
            <h1 style="margin:0;font-size:2.6rem;line-height:1.08;">ECG Heartbeat Classifier</h1>
            <div style="color:#8D939A;font-size:0.84rem;margin-top:0.3rem;">
              Interactive research lab backed by SphygmosNet — a 1,043,506-param dilated residual 1D CNN, statistically proven against its 9.5k control arm — plus a dependency-free C++ streaming engine, causal multi-lead QRS detection, and 5-min patient enrollment.
            </div>
            <div class="kpi-grid">
              <div class="kpi-box"><div class="kpi-val">1,013,838</div><div class="kpi-lbl">Unseen Beats (132 pts)</div></div>
              <div class="kpi-box"><div class="kpi-val">1,043,506</div><div class="kpi-lbl">SphygmosNet Params</div></div>
              <div class="kpi-box"><div class="kpi-val" style="color:#6BA68E;">+0.104</div><div class="kpi-lbl">MF1 vs Control (P=0.998)</div></div>
              <div class="kpi-box"><div class="kpi-val" style="color:#6BA68E;">0.909 / 0.924</div><div class="kpi-lbl">5-Min Enrolled MCC</div></div>
              <div class="kpi-box"><div class="kpi-val" style="color:#D49A4A;">2,090×</div><div class="kpi-lbl">Realtime C++ Engine</div></div>
            </div>
          </div>
        </div>
        <div class="disclaimer-strip">
          <strong>Research Disclaimer:</strong> Beat-level machine learning research project evaluated on PhysioNet recordings. Not a clinically validated medical device.
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_lab, tab_qrs, tab_cpp, tab_modes, tab_plates = st.tabs(
        [
            "01 · Live Beat Lab (Real Samples)",
            "02 · Live Causal QRS Strip",
            "03 · C++ Streaming Engine",
            "04 · Operating Modes & 5% Review",
            "05 · Benchmarks & Dither Plates",
        ]
    )

    # ---- TAB 1: LIVE BEAT LAB ----
    with tab_lab:
        left, right = st.columns([1.05, 2.25], gap="medium")
        with left:
            st.markdown("#### Select Held-Out Patient Beat")
            sample_labels = [f"{s.idx + 1}. {s.title} (Rec {s.record_id})" for s in engine.samples]
            sel_label = st.selectbox("Curated MIT-BIH DS2_strict sample", sample_labels, index=4)
            sel_idx = sample_labels.index(sel_label)

            st.markdown("#### Live Stress & Ablation Controls")
            use_template = st.toggle(
                "Causal 32-beat template residual",
                value=True,
                help="Try toggling this OFF on sample 2 (LBBB Rec 111) to see why template subtraction matters.",
            )
            rr_scale = st.slider("Pre-RR timing scale (early < 1.0 < late)", 0.55, 1.45, 1.00, 0.05)
            noise_std = st.slider("Additive Gaussian noise (σ)", 0.00, 0.40, 0.00, 0.02)
            rev_thr = st.slider("Human review entropy threshold", 0.15, 1.20, 0.52, 0.03)

        diag = engine.diagnose_beat(
            sel_idx,
            rr_scale=rr_scale,
            noise_std=noise_std,
            use_template=use_template,
            review_threshold=rev_thr,
        )

        with right:
            match_ok = diag.predicted_class == diag.sample.true_class
            status_badge = (
                f'<span class="badge badge-sage">MATCH · PRED {diag.predicted_class} (TRUE {diag.sample.true_class})</span>'
                if match_ok
                else f'<span class="badge badge-rose">MISMATCH · PRED {diag.predicted_class} (TRUE {diag.sample.true_class})</span>'
            )
            review_badge = (
                '<span class="badge badge-amber">ROUTED TO HUMAN REVIEW</span>'
                if diag.routed_to_review
                else '<span class="badge badge-slate">AUTO-ACCEPTED</span>'
            )
            st.markdown(
                f"""
                <div style="display:flex;flex-wrap:wrap;gap:0.5rem;align-items:center;margin-bottom:0.55rem;">
                  {status_badge} {review_badge}
                  <span class="badge" style="color:#EAE7DF;">CONF {diag.confidence*100:.1f}%</span>
                  <span class="badge" style="color:#7B9EC4;">{diag.model_name}</span>
                  <span class="badge" style="color:#8D939A;">ENTROPY {diag.entropy:.2f}</span>
                  <span class="badge" style="color:#6BA68E;">CPU {diag.latency_ms:.2f} ms</span>
                </div>
                <div style="font-size:0.78rem;color:#8D939A;margin-bottom:0.6rem;">{diag.sample.note} · Template corr: <strong>{diag.template_corr:.3f}</strong> · Pre-RR ratio: <strong>{diag.pre_rr_ratio:.2f}</strong></div>
                """,
                unsafe_allow_html=True,
            )

            render_beat_canvas(diag, show_residual=use_template)

            # Probability readout strip
            prob_cols = st.columns(4)
            for col, cls_name in zip(prob_cols, ("N", "S", "V", "F")):
                p = diag.probabilities[cls_name]
                col.metric(f"Class {cls_name}", f"{p * 100:.1f}%")

            # Empirical-thesis strip: tuned operating point + 9.5k control arm, live on this beat
            cmp_bits = []
            if diag.tuned_predicted_class is not None:
                cmp_bits.append(
                    f"validation-tuned operating point (multipliers [1, 3, 3, 0.2]) predicts "
                    f"<strong>{diag.tuned_predicted_class}</strong>"
                )
            if diag.control_predicted_class is not None:
                cmp_bits.append(
                    f"the 9,466-param control arm predicts <strong>{diag.control_predicted_class}</strong>"
                )
            if cmp_bits:
                st.markdown(
                    '<div style="font-size:0.76rem;color:#8D939A;border-left:2px solid #2A2F35;padding-left:0.7rem;margin-top:0.4rem;">'
                    + " · ".join(cmp_bits)
                    + ". The capacity gap and the tuning lever are not abstractions — they are visible on every beat in this lab.</div>",
                    unsafe_allow_html=True,
                )

    # ---- TAB 2: LIVE CAUSAL QRS STRIP ----
    with tab_qrs:
        st.markdown("#### Real-Time Causal Pan-Tompkins QRS Detection on Raw 360 Hz ECG")
        strip_labels = [s.title for s in engine.strips]
        strip_choice = st.selectbox("Held-out MIT-BIH DS2_strict 10-second strip", strip_labels, index=0)
        strip_idx = strip_labels.index(strip_choice)

        qrs_diag = engine.run_qrs_strip(strip_idx)

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("QRS Recall", f"{qrs_diag.recall * 100:.1f}%")
        c2.metric("QRS Precision", f"{qrs_diag.precision * 100:.1f}%")
        c3.metric("TP / FP / FN", f"{qrs_diag.tp} / {qrs_diag.fp} / {qrs_diag.fn}")
        c4.metric("p95 Delay", f"{qrs_diag.p95_delay_ms:.1f} ms")
        c5.metric("10s Runtime", f"{qrs_diag.runtime_ms:.1f} ms")

        render_qrs_strip_canvas(qrs_diag)
        st.caption(
            "Runs live on raw 360 Hz WFDB signal using strictly causal one-pass sosfilt bandpass + derivative/squaring/MWI + adaptive thresholds."
        )

    # ---- TAB 3: C++ STREAMING ENGINE ----
    with tab_cpp:
        st.markdown("#### Dependency-Free C++ Causal Streaming Engine — Full System, Live In-Browser")
        run = get_streaming_run("assets/exported/sphygmos_stream")
        if run is None:
            st.info(
                "Exported streaming weights not found at `assets/exported/sphygmos_stream.bin` yet. "
                "The export step runs automatically when Wave 6 GPU training artifacts land."
            )
        else:
            k1, k2, k3, k4, k5, k6 = st.columns(6)
            k1.metric("Realtime Factor", f"{run.realtime_factor:,.0f}×")
            k2.metric("5-min Wall Time", f"{run.wall_ms:.0f} ms")
            k3.metric("Infer p50 / beat", f"{float(np.percentile(run.infer_ms, 50)):.3f} ms")
            k4.metric("Beats Classified", f"{run.n_beats}")
            # detection recall/precision vs reference annotations on the strip
            det_set = np.asarray(run.r_peaks, dtype=np.int64)
            ref_set = np.asarray(run.ref_peaks, dtype=np.int64)
            matched = 0
            used = np.zeros(len(det_set), dtype=bool)
            for rp in ref_set:
                d = np.abs(det_set - rp)
                j = int(np.argmin(d)) if len(d) else -1
                if j >= 0 and d[j] <= 54 and not used[j]:
                    matched += 1
                    used[j] = True
            fp = len(det_set) - matched
            fn = len(ref_set) - matched
            k5.metric("Detect R / P", f"{matched/max(matched+fn,1)*100:.1f} / {matched/max(matched+fp,1)*100:.1f}%")
            k6.metric("Stack", "zero deps")

            st.caption(
                f"MIT-BIH record {run.record_id}, leads {'/'.join(run.lead_names)} — the exact deployed causal chain: "
                "resample → causal filters → multi-lead QRS → causal features → 3-seed noise-trained SphygmosNet ensemble inference in C++. "
                "Navigate the 5-minute strip with the slider; marker colors are the engine's own classifications, blue top ticks are reference annotations."
            )
            center = st.slider("Strip position (seconds)", 10, int(run.duration_sec) - 10, 60, 1)
            render_streaming_engine_canvas(run, float(center))

    # ---- TAB 4: OPERATING MODES & 5% REVIEW BUDGET ----
    with tab_modes:
        st.markdown("#### Interactive Human Review-Budget Simulator (Wave 5.1)")
        m_left, m_right = st.columns([1, 2], gap="medium")
        with m_left:
            cohort = st.selectbox(
                "Evaluation cohort",
                ("DS2_strict (21 pts)", "INCART (32 pts)", "Exploratory EDB (79 pts)"),
                index=1,
            )
            budget = st.slider("Top-entropy beats routed to human review (%)", 0, 10, 5, 1)
        sim = engine.simulate_review_budget(cohort, budget)
        with m_right:
            r1, r2, r3 = st.columns(3)
            r1.metric("Accepted MCC", f"{sim['mcc']:.3f}")
            r2.metric("Accepted S +P", f"{sim['s_pp']:.1f}%")
            r3.metric("Apparent S FP/h", f"{sim['s_fph']:.1f}")

        st.markdown("#### Separated Operating Regimes (Measured Across Unseen Patients)")
        modes_df = pd.DataFrame(
            [
                {"Mode": "Cold-Start · Mean Ensemble 4.1", "Cohort": "DS2_strict", "MCC": 0.716, "Macro F1": 0.562, "S FP/h": "57.7", "Notes": "Best DL cold-start MCC (+0 params)"},
                {"Mode": "Cold-Start · Handcrafted HGB", "Cohort": "INCART", "MCC": 0.889, "Macro F1": 0.659, "S FP/h": "57.8", "Notes": "Paired ΔMCC vs CNN = +0.110 [+0.031, +0.178]"},
                {"Mode": "5-Min Enrolled (eval >5 min)", "Cohort": "DS2_strict", "MCC": 0.909, "Macro F1": 0.839, "S FP/h": "15.7 (-73%)", "Notes": "Paired ΔMCC = +0.211 [+0.056, +0.408]"},
                {"Mode": "5-Min Enrolled (eval >5 min)", "Cohort": "INCART", "MCC": 0.924, "Macro F1": 0.720, "S FP/h": "12.0 (-80%)", "Notes": "Paired ΔMCC = +0.146 [+0.084, +0.198]"},
                {"Mode": "Causal QRS + Stream CNN", "Cohort": "DS2_strict", "MCC": 0.617, "Macro F1": 0.567, "S FP/h": "62.6*", "Notes": "Zero ref peaks · p95 delay 72.3 ms"},
                {"Mode": "Causal QRS + Stream CNN", "Cohort": "INCART", "MCC": 0.677, "Macro F1": 0.528, "S FP/h": "207.9*", "Notes": "Zero ref peaks · QRS recall 84.1%"},
            ]
        )
        st.dataframe(modes_df, width="stretch", hide_index=True)

    # ---- TAB 4: BENCHMARKS & DITHER PLATES ----
    with tab_plates:
        st.markdown("#### Swiss-Editorial Bayer 8×8 Dithered Reference Plates")
        plate_specs = [
            ("Plate I · Architecture & Three Operating Modes", Path("docs/figures/v5_architecture_modes_dither.png")),
            ("Plate II · Cold-Start Models vs. Permanent HGB Baseline", Path("docs/figures/v5_coldstart_benchmark_dither.png")),
            ("Plate III · 5-Min Enrollment, 5% Review Budget & Causal QRS", Path("docs/figures/v5_operating_modes_dither.png")),
            ("Plate IV · 12.2× CPU Thread Speedup & Fusion Morphology Audit", Path("docs/figures/v5_engineering_audit_dither.png")),
        ]
        for title, path in plate_specs:
            if path.exists():
                st.markdown(f"**{title}**")
                st.image(str(path), width="stretch")


if __name__ == "__main__":
    main()
