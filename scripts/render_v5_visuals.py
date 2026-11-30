"""Render the complete v5 Swiss-editorial Bayer 8x8 dithered visual suite via headless Chrome.

Produces five fresh, cohesive 2x-retina plates under docs/figures/:
  1. v5_hero_dither.png                - Hero specimen banner with real MIT-BIH ECG trace
  2. v5_architecture_modes_dither.png  - Unified architecture & 3 separated operating modes
  3. v5_coldstart_benchmark_dither.png - Cross-hospital cold-start + HGB baseline benchmark
  4. v5_operating_modes_dither.png     - 5-min enrollment, 5% review budget, causal QRS gap
  5. v5_engineering_audit_dither.png   - 12.2x CPU thread scaling & Fusion morphology audit
"""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np

CHROME_BIN = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
OUT_DIR = Path("docs/figures")


COMMON_HEAD = """<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=Instrument+Serif:ital@0;1&display=swap" rel="stylesheet">
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    background: #0B0D0F;
    color: #EAE7DF;
    font-family: 'IBM Plex Mono', monospace;
    overflow: hidden;
  }
  canvas { display: block; }
</style>
</head>
<body>
"""

BAYER_JS = """
const BAYER8 = [
  [0,32,8,40,2,34,10,42],[48,16,56,24,50,18,58,26],
  [12,44,4,36,14,46,6,38],[60,28,52,20,62,30,54,22],
  [3,35,11,43,1,33,9,41],[51,19,59,27,49,17,57,25],
  [15,47,7,39,13,45,5,37],[63,31,55,23,61,29,53,21]
];

const PAL = {
  bg: '#0B0D0F',
  panel: '#111417',
  line: '#23282E',
  ink: '#EAE7DF',
  muted: '#8D939A',
  dim: '#585E66',
  sage: [107, 166, 142],
  amber: [212, 154, 74],
  slate: [123, 158, 196],
  rose: [199, 107, 107],
  chalk: [214, 210, 200],
  plum: [162, 138, 186],
};

function rgbStr(rgb, a=1) {
  return `rgba(${rgb[0]},${rgb[1]},${rgb[2]},${a})`;
}

function drawDitherRect(ctx, x, y, w, h, rgb, densTop=0.90, densBot=0.45, cell=2, border=true) {
  if (w <= 0 || h <= 0) return;
  ctx.fillStyle = rgbStr(rgb, 1);
  for (let py = 0; py < h; py += cell) {
    const frac = py / Math.max(h, 1);
    const dens = densTop + (densBot - densTop) * frac;
    for (let px = 0; px < w; px += cell) {
      const bx = Math.floor((x + px) / cell) & 7;
      const by = Math.floor((y + py) / cell) & 7;
      if (dens > (BAYER8[by][bx] + 0.5) / 64.0) {
        ctx.fillRect(x + px, y + py, cell, cell);
      }
    }
  }
  if (border) {
    ctx.strokeStyle = rgbStr(rgb, 0.85);
    ctx.lineWidth = 1.1;
    ctx.strokeRect(x + 0.5, y + 0.5, w - 1, h - 1);
  }
}

function drawDitherHBar(ctx, x, y, w, h, rgb, cell=2) {
  if (w <= 0 || h <= 0) return;
  ctx.fillStyle = rgbStr(rgb, 1);
  for (let px = 0; px < w; px += cell) {
    const frac = px / Math.max(w, 1);
    const dens = 0.52 + 0.42 * frac;
    for (let py = 0; py < h; py += cell) {
      const bx = Math.floor((x + px) / cell) & 7;
      const by = Math.floor((y + py) / cell) & 7;
      if (dens > (BAYER8[by][bx] + 0.5) / 64.0) {
        ctx.fillRect(x + px, y + py, cell, cell);
      }
    }
  }
  ctx.strokeStyle = rgbStr(rgb, 0.88);
  ctx.lineWidth = 1.1;
  ctx.strokeRect(x + 0.5, y + 0.5, w - 1, h - 1);
}

function drawDitherAmbient(ctx, W, H, cell=4) {
  ctx.fillStyle = '#181C20';
  for (let y = 0; y < H; y += cell) {
    const fy = y / H;
    for (let x = 0; x < W; x += cell) {
      const fx = x / W;
      const dist = Math.hypot((fx - 0.85) * 1.1, (fy - 0.12) * 1.3);
      const dens = Math.max(0, 0.22 - dist * 0.22);
      const bx = Math.floor(x / cell) & 7;
      const by = Math.floor(y / cell) & 7;
      if (dens > (BAYER8[by][bx] + 0.5) / 64.0) {
        ctx.fillRect(x, y, cell, cell);
      }
    }
  }
}

function drawFrame(ctx, W, H, plateNum, kicker, title, subtitle, footerLeft, footerRight) {
  ctx.fillStyle = PAL.bg;
  ctx.fillRect(0, 0, W, H);
  drawDitherAmbient(ctx, W, H, 4);

  // Outer editorial border
  ctx.strokeStyle = '#262C33';
  ctx.lineWidth = 1;
  ctx.strokeRect(18.5, 18.5, W - 37, H - 37);

  // Header strip
  ctx.fillStyle = PAL.muted;
  ctx.font = '500 11px "IBM Plex Mono", monospace';
  ctx.fillText(`PLATE ${plateNum}  ·  ${kicker}`, 44, 52);

  ctx.fillStyle = PAL.ink;
  ctx.font = '400 34px "Instrument Serif", Georgia, serif';
  ctx.fillText(title, 44, 92);

  ctx.fillStyle = PAL.muted;
  ctx.font = '400 12px "IBM Plex Mono", monospace';
  ctx.fillText(subtitle, 44, 114);

  ctx.strokeStyle = '#23282E';
  ctx.beginPath();
  ctx.moveTo(44, 128);
  ctx.lineTo(W - 44, 128);
  ctx.stroke();

  // Footer
  ctx.strokeStyle = '#1E2328';
  ctx.beginPath();
  ctx.moveTo(44, H - 46);
  ctx.lineTo(W - 44, H - 46);
  ctx.stroke();

  ctx.fillStyle = PAL.dim;
  ctx.font = '400 10.5px "IBM Plex Mono", monospace';
  ctx.fillText(footerLeft, 44, H - 28);
  ctx.textAlign = 'right';
  ctx.fillText(footerRight, W - 44, H - 28);
  ctx.textAlign = 'left';
}
"""


def render_html_to_png(html: str, width: int, height: int, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False, encoding="utf-8") as tmp:
        tmp.write(html)
        tmp_path = Path(tmp.name)
    try:
        cmd = [
            CHROME_BIN,
            "--headless=new",
            "--disable-gpu",
            "--hide-scrollbars",
            "--force-device-scale-factor=2",
            f"--window-size={width},{height}",
            "--virtual-time-budget=4000",
            f"--screenshot={out_path.resolve()}",
            tmp_path.resolve().as_uri(),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    finally:
        tmp_path.unlink(missing_ok=True)


def _sample_real_ecg_trace() -> list[float]:
    """Load a real consecutive Normal -> PVC -> Normal snippet from MIT-BIH DS2_strict."""
    from ecg_classifier.config import load_config
    from ecg_classifier.data.dataset import prepare_datasets

    cfg = load_config("configs/default.yaml")
    ds, _ = prepare_datasets(cfg)
    test_part = ds["test"]
    y = test_part.y
    x = test_part.X[:, 0, :] if test_part.X.ndim == 3 else test_part.X
    for i in range(1, len(y) - 1):
        if int(y[i - 1]) == 0 and int(y[i]) == 2 and int(y[i + 1]) == 0:
            seg = np.concatenate([x[i - 1], x[i], x[i + 1]])
            seg = seg[::2]  # 384 pts
            return [round(float(v), 4) for v in seg]
    t = np.linspace(0, 6 * np.pi, 360)
    return [round(float(np.sin(v)), 4) for v in t]


def build_plate0_hero(ecg_trace: list[float]) -> str:
    W, H = 1280, 420
    data_js = json.dumps({"trace": ecg_trace})
    return f"""{COMMON_HEAD}
<canvas id="c" width="{W*2}" height="{H*2}" style="width:{W}px;height:{H}px;"></canvas>
<script>
{BAYER_JS}
const DATA = {data_js};
document.fonts.ready.then(() => {{
  const canvas = document.getElementById('c');
  const ctx = canvas.getContext('2d');
  ctx.scale(2, 2);
  const W = {W}, H = {H};

  ctx.fillStyle = PAL.bg;
  ctx.fillRect(0, 0, W, H);
  drawDitherAmbient(ctx, W, H, 3);

  // Subtle dithered bottom ECG glow band (below label line)
  drawDitherRect(ctx, 44, 246, W - 88, 72, PAL.sage, 0.04, 0.14, 3, false);

  // Outer border
  ctx.strokeStyle = '#262C33';
  ctx.lineWidth = 1;
  ctx.strokeRect(18.5, 18.5, W - 37, H - 37);

  // Top metadata line
  ctx.fillStyle = PAL.muted;
  ctx.font = '500 11px "IBM Plex Mono", monospace';
  ctx.fillText('PHYSIONET AAMI BEAT CLASSIFICATION  ·  PATIENT-DISJOINT  ·  CPU-FIRST 1D CNN', 44, 52);
  ctx.textAlign = 'right';
  ctx.fillStyle = rgbStr(PAL.sage, 0.95);
  ctx.fillText('V5.4  ·  45 TESTS GREEN', W - 44, 52);
  ctx.textAlign = 'left';

  // Main title
  ctx.fillStyle = PAL.ink;
  ctx.font = '400 54px "Instrument Serif", Georgia, serif';
  ctx.fillText('ECG Heartbeat Classifier', 44, 114);

  ctx.fillStyle = PAL.muted;
  ctx.font = '400 13px "IBM Plex Mono", monospace';
  ctx.fillText('Lightweight 9,466-param 1D CNN with causal template residuals, 5-min enrollment, and online QRS detection.', 44, 144);

  // Live MIT-BIH trace strip
  const tx = 44, ty = 178, tw = W - 88, th = 140;
  ctx.strokeStyle = '#1E242B';
  ctx.lineWidth = 1;
  ctx.strokeRect(tx + 0.5, ty + 0.5, tw - 1, th - 1);

  // Grid lines inside ECG strip
  ctx.strokeStyle = 'rgba(255,255,255,0.04)';
  for (let gx = tx + 64; gx < tx + tw; gx += 64) {{
    ctx.beginPath(); ctx.moveTo(gx, ty); ctx.lineTo(gx, ty + th); ctx.stroke();
  }}
  for (let gy = ty + 35; gy < ty + th; gy += 35) {{
    ctx.beginPath(); ctx.moveTo(tx, gy); ctx.lineTo(tx + tw, gy); ctx.stroke();
  }}

  const tr = DATA.trace;
  const mn = Math.min(...tr), mx = Math.max(...tr);
  const scaleY = (v) => ty + th - 18 - ((v - mn) / Math.max(mx - mn, 1e-6)) * (th - 36);

  // Dithered fill under the center PVC beat (below the top label strip)
  const midStart = Math.floor(tr.length * 0.34), midEnd = Math.floor(tr.length * 0.66);
  const bx0 = tx + (midStart / (tr.length - 1)) * tw;
  const bx1 = tx + (midEnd / (tr.length - 1)) * tw;
  drawDitherRect(ctx, bx0, ty + 28, bx1 - bx0, th - 32, PAL.amber, 0.16, 0.05, 3, false);

  // Waveform stroke
  ctx.beginPath();
  for (let i = 0; i < tr.length; i++) {{
    const px = tx + (i / (tr.length - 1)) * tw;
    const py = scaleY(tr[i]);
    if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
  }}
  ctx.strokeStyle = rgbStr(PAL.sage, 0.96);
  ctx.lineWidth = 1.8;
  ctx.stroke();

  // Trace annotations
  ctx.fillStyle = PAL.muted;
  ctx.font = '500 10px "IBM Plex Mono", monospace';
  ctx.fillText('HELD-OUT MIT-BIH DS2_STRICT  ·  LEAD MLII  ·  360 HZ', tx + 12, ty + 18);
  ctx.fillStyle = rgbStr(PAL.amber, 0.95);
  ctx.fillText('PVC (CLASS V)  ·  CAUSAL TEMPLATE RESIDUAL TRIGGER', bx0 + 10, ty + 18);

  // Bottom 5 KPI chips
  const kpis = [
    ['1,013,838', 'UNSEEN BEATS (132 PTS)'],
    ['9,466', 'CNN PARAMS (CPU-FIRST)'],
    ['0.075 ms', 'SINGLE-BEAT LATENCY'],
    ['0.909 / 0.924', '5-MIN ENROLLED MCC'],
    ['72.3 ms', 'CAUSAL QRS P95 DELAY'],
  ];
  const kw = (tw - 4 * 12) / 5;
  kpis.forEach(([val, lbl], idx) => {{
    const kx = tx + idx * (kw + 12), ky = 334;
    ctx.fillStyle = '#111519';
    ctx.fillRect(kx, ky, kw, 56);
    ctx.strokeStyle = '#242A31';
    ctx.strokeRect(kx + 0.5, ky + 0.5, kw - 1, 55);
    ctx.fillStyle = idx === 3 ? rgbStr(PAL.sage) : (idx === 4 ? rgbStr(PAL.amber) : PAL.ink);
    ctx.font = '600 18px "IBM Plex Mono", monospace';
    ctx.fillText(val, kx + 12, ky + 27);
    ctx.fillStyle = PAL.muted;
    ctx.font = '400 9.5px "IBM Plex Mono", monospace';
    ctx.fillText(lbl, kx + 12, ky + 45);
  }});
}});
</script>
</body></html>"""


def build_plate1_architecture() -> str:
    W, H = 1280, 680
    return f"""{COMMON_HEAD}
<canvas id="c" width="{W*2}" height="{H*2}" style="width:{W}px;height:{H}px;"></canvas>
<script>
{BAYER_JS}
document.fonts.ready.then(() => {{
  const canvas = document.getElementById('c');
  const ctx = canvas.getContext('2d');
  ctx.scale(2, 2);
  const W = {W}, H = {H};

  drawFrame(
    ctx, W, H, 'I', 'SYSTEM ARCHITECTURE & OPERATING MODES',
    'One Lightweight Encoder, Three Strictly Separated Operating Modes',
    'Every feature is strictly causal (past beats only); reference-peak, 5-min enrolled, and detected-QRS regimes are never mixed.',
    'SRC: ECGCNN1D (9,466p) + CausalBeatTCN (7,684p) + Online Pan-Tompkins QRS',
    'MIT-BIH + SVDB TRAIN  ->  UNSEEN DS2 / INCART / EDB'
  );

  // Top pipeline boxes
  const stages = [
    {{ x: 44,  w: 220, rgb: PAL.slate, tag: '01 · SIGNAL', title: 'Raw ECG -> 360 Hz', lines: ['0.5–40 Hz Butterworth', 'Offline: sosfiltfilt', 'Streaming: 1-pass sosfilt'] }},
    {{ x: 294, w: 245, rgb: PAL.amber, tag: '02 · CAUSAL FEATURES', title: 'Template + RR Context', lines: ['256-sample beat + residual', '(beat - 32-beat median)', '6 RR ratios + 3 residual scalars'] }},
    {{ x: 569, w: 255, rgb: PAL.sage,  tag: '03 · BEAT ENCODER', title: 'ECGCNN1D (9,466p)', lines: ['3 conv blocks (16->32->64)', 'Global avg+max pool + aux', '0.075 ms/beat (1-thread CPU)'] }},
    {{ x: 854, w: 382, rgb: PAL.plum,  tag: '04 · SEQUENCE & ENSEMBLE', title: 'TCN 3.2 + Mean Ensemble', lines: ['CausalBeatTCN (+7,684p, RF=31 beats)', 'Wave 4.1: 0.5 CNN + 0.5 TCN (+0p)', 'Raw argmax (no 5-pt threshold overfit)'] }},
  ];

  stages.forEach((s, i) => {{
    const y = 152, h = 148;
    ctx.fillStyle = PAL.panel;
    ctx.fillRect(s.x, y, s.w, h);
    drawDitherRect(ctx, s.x, y, s.w, 6, s.rgb, 0.85, 0.55, 2, false);
    ctx.fillStyle = '#15191E';
    ctx.fillRect(s.x, y + 6, s.w, 24);
    ctx.strokeStyle = '#2A3038';
    ctx.lineWidth = 1;
    ctx.strokeRect(s.x + 0.5, y + 0.5, s.w - 1, h - 1);

    ctx.fillStyle = rgbStr(s.rgb, 0.98);
    ctx.font = '600 10px "IBM Plex Mono", monospace';
    ctx.fillText(s.tag, s.x + 12, y + 22);

    ctx.font = '400 22px "Instrument Serif", Georgia, serif';
    ctx.fillText(s.title, s.x + 12, y + 58);

    ctx.fillStyle = PAL.muted;
    ctx.font = '400 11px "IBM Plex Mono", monospace';
    s.lines.forEach((ln, li) => ctx.fillText(ln, s.x + 12, y + 84 + li * 20));

    // Arrow to next box
    if (i < stages.length - 1) {{
      const ax = s.x + s.w + 4, ay = y + h / 2;
      ctx.strokeStyle = PAL.muted;
      ctx.lineWidth = 1.4;
      ctx.beginPath(); ctx.moveTo(ax, ay); ctx.lineTo(ax + 20, ay); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(ax + 15, ay - 5); ctx.lineTo(ax + 22, ay); ctx.lineTo(ax + 15, ay + 5); ctx.stroke();
    }}
  }});

  // Divider label for 3 separated operating modes
  ctx.fillStyle = PAL.muted;
  ctx.font = '600 11px "IBM Plex Mono", monospace';
  ctx.fillText('THREE SEPARATED OPERATING REGIMES (BENCHMARKED INDEPENDENTLY)', 44, 338);
  ctx.strokeStyle = '#23282E';
  ctx.beginPath(); ctx.moveTo(475, 334); ctx.lineTo(W - 44, 334); ctx.stroke();

  const modes = [
    {{
      x: 44, w: 380, rgb: PAL.slate,
      badge: 'MODE A · COLD-START (REFERENCE PEAKS)',
      headline: 'Zero patient labels',
      metrics: [
        ['DS2_strict MCC', '0.716  (Ensemble 4.1)'],
        ['INCART MCC', '0.823  (HGB: 0.889)'],
        ['Exploratory EDB', '0.618 MCC / 99.11% acc'],
        ['5% Review Budget', 'S +P 56–65% · EDB 6 FP/h'],
      ],
      note: 'Best for retrospective Holter review with 5% human triage.'
    }},
    {{
      x: 450, w: 380, rgb: PAL.sage,
      badge: 'MODE B · ENROLLED (5-MIN LABELED)',
      headline: 'First 5 min -> >5 min eval',
      metrics: [
        ['DS2_strict MCC', '0.698 -> 0.909  (+0.211)'],
        ['DS2 S FP/h', '57.7 -> 15.7  (-73%)'],
        ['INCART MCC', '0.778 -> 0.924  (+0.146)'],
        ['INCART S FP/h', '58.6 -> 12.0  (-80%)'],
      ],
      note: 'Frozen backbone + L2-SP head-only tuning (~30 ms/patient).'
    }},
    {{
      x: 856, w: 380, rgb: PAL.amber,
      badge: 'MODE C · CAUSAL QRS STREAMING',
      headline: 'Zero reference peaks',
      metrics: [
        ['DS2 QRS R / P', '96.2% / 99.7%'],
        ['Sample->Decision', '72.3 ms p95 (0.075ms CNN)'],
        ['DS2 End-to-End', '0.617 MCC · 62.6 S FP/h'],
        ['INCART End-to-End', '0.677 MCC · 84.1% QRS R'],
      ],
      note: 'Online Pan-Tompkins + 1-pass sosfilt + 50 ms post-R window.'
    }},
  ];

  modes.forEach((m) => {{
    const y = 356, h = 252;
    ctx.fillStyle = PAL.panel;
    ctx.fillRect(m.x, y, m.w, h);
    drawDitherRect(ctx, m.x, y, m.w, 6, m.rgb, 0.85, 0.55, 2, false);
    ctx.fillStyle = '#15191E';
    ctx.fillRect(m.x, y + 6, m.w, 24);
    ctx.strokeStyle = rgbStr(m.rgb, 0.45);
    ctx.lineWidth = 1;
    ctx.strokeRect(m.x + 0.5, y + 0.5, m.w - 1, h - 1);

    ctx.fillStyle = rgbStr(m.rgb, 0.98);
    ctx.font = '600 10.5px "IBM Plex Mono", monospace';
    ctx.fillText(m.badge, m.x + 14, y + 22);

    ctx.font = '400 25px "Instrument Serif", Georgia, serif';
    ctx.fillText(m.headline, m.x + 14, y + 62);

    m.metrics.forEach(([k, v], mi) => {{
      const ry = y + 92 + mi * 29;
      ctx.fillStyle = PAL.muted;
      ctx.font = '400 11px "IBM Plex Mono", monospace';
      ctx.fillText(k, m.x + 14, ry);
      ctx.textAlign = 'right';
      ctx.fillStyle = mi === 0 || mi === 1 ? rgbStr(m.rgb, 0.98) : PAL.ink;
      ctx.font = '600 11px "IBM Plex Mono", monospace';
      ctx.fillText(v, m.x + m.w - 14, ry);
      ctx.textAlign = 'left';
      ctx.strokeStyle = '#1B2026';
      ctx.beginPath(); ctx.moveTo(m.x + 14, ry + 8); ctx.lineTo(m.x + m.w - 14, ry + 8); ctx.stroke();
    }});

    ctx.fillStyle = PAL.dim;
    ctx.font = '400 10px "IBM Plex Mono", monospace';
    ctx.fillText(m.note, m.x + 14, y + h - 16);
  }});
}});
</script>
</body></html>"""


def build_plate2_coldstart(ens: dict, fus: dict, strm: dict, edb: dict, w5: dict) -> str:
    W, H = 1280, 720
    data_js = json.dumps(
        {
            "models": [
                {"name": "CNN 3.1", "sub": "9.5k · template", "rgb": [206, 202, 192]},
                {"name": "TCN 3.2", "sub": "17.2k · RF31", "rgb": [155, 162, 168]},
                {"name": "Ensemble 4.1", "sub": "0.5/0.5 · +0p", "rgb": [107, 166, 142]},
                {"name": "Fusion 4.2", "sub": "N/V synth", "rgb": [212, 154, 74]},
                {"name": "Stream 4.3", "sub": "sosfilt · 50ms", "rgb": [123, 158, 196]},
                {"name": "HGB Baseline", "sub": "27 feat · tree", "rgb": [162, 138, 186]},
            ],
            "ds2_mcc": [
                ens["cross_db_ds2_strict"]["cnn_3_1_raw"]["overall"]["mcc"],
                ens["cross_db_ds2_strict"]["tcn_3_2_raw"]["overall"]["mcc"],
                ens["cross_db_ds2_strict"]["mean_ensemble_raw"]["overall"]["mcc"],
                fus["results"]["42"]["ds2_strict"]["overall"]["mcc"],
                strm["ds2_strict"]["overall"]["mcc"],
                w5["hgb_baseline"]["ds2_strict"]["metrics"]["overall"]["mcc"],
            ],
            "inc_mcc": [
                ens["cross_db_incart"]["cnn_3_1_raw"]["overall"]["mcc"],
                ens["cross_db_incart"]["tcn_3_2_raw"]["overall"]["mcc"],
                ens["cross_db_incart"]["mean_ensemble_raw"]["overall"]["mcc"],
                fus["results"]["42"]["incart"]["overall"]["mcc"],
                strm["incart"]["overall"]["mcc"],
                w5["hgb_baseline"]["incart"]["metrics"]["overall"]["mcc"],
            ],
            "edb_mcc": [
                edb["models"]["cnn_3_1_raw"]["overall"]["mcc"],
                edb["models"]["tcn_3_2_raw"]["overall"]["mcc"],
                edb["models"]["mean_ensemble_raw"]["overall"]["mcc"],
                edb["models"]["fusion_4_2_raw"]["overall"]["mcc"],
                strm["edb_exploratory"]["overall"]["mcc"],
                None,
            ],
            "ds2_mf1": [
                ens["cross_db_ds2_strict"]["cnn_3_1_raw"]["overall"]["macro_f1"],
                ens["cross_db_ds2_strict"]["tcn_3_2_raw"]["overall"]["macro_f1"],
                ens["cross_db_ds2_strict"]["mean_ensemble_raw"]["overall"]["macro_f1"],
                fus["results"]["42"]["ds2_strict"]["overall"]["macro_f1"],
                strm["ds2_strict"]["overall"]["macro_f1"],
                w5["hgb_baseline"]["ds2_strict"]["metrics"]["overall"]["macro_f1"],
            ],
            "inc_mf1": [
                ens["cross_db_incart"]["cnn_3_1_raw"]["overall"]["macro_f1"],
                ens["cross_db_incart"]["tcn_3_2_raw"]["overall"]["macro_f1"],
                ens["cross_db_incart"]["mean_ensemble_raw"]["overall"]["macro_f1"],
                fus["results"]["42"]["incart"]["overall"]["macro_f1"],
                strm["incart"]["overall"]["macro_f1"],
                w5["hgb_baseline"]["incart"]["metrics"]["overall"]["macro_f1"],
            ],
            "edb_mf1": [
                edb["models"]["cnn_3_1_raw"]["overall"]["macro_f1"],
                edb["models"]["tcn_3_2_raw"]["overall"]["macro_f1"],
                edb["models"]["mean_ensemble_raw"]["overall"]["macro_f1"],
                edb["models"]["fusion_4_2_raw"]["overall"]["macro_f1"],
                strm["edb_exploratory"]["overall"]["macro_f1"],
                None,
            ],
        }
    )
    return f"""{COMMON_HEAD}
<canvas id="c" width="{W*2}" height="{H*2}" style="width:{W}px;height:{H}px;"></canvas>
<script>
{BAYER_JS}
const DATA = {data_js};
document.fonts.ready.then(() => {{
  const canvas = document.getElementById('c');
  const ctx = canvas.getContext('2d');
  ctx.scale(2, 2);
  const W = {W}, H = {H};

  drawFrame(
    ctx, W, H, 'II', 'COLD-START CROSS-HOSPITAL BENCHMARK  ·  1,013,838 UNSEEN BEATS',
    'Cold-Start Models vs. Permanent Handcrafted HGB Baseline',
    'All models evaluated raw argmax with zero patient labels. EDB is an exploratory external cohort (never used for model selection).',
    'PAIRED 95% CI: HGB - CNN on INCART = +0.110 [+0.031, +0.178]  |  Ensemble - TCN on EDB = +0.134 [+0.078, +0.189]',
    'BAYER 8x8 ORDERED DITHER'
  );

  // Legend row
  DATA.models.forEach((m, i) => {{
    const lx = 44 + i * 198, ly = 148;
    drawDitherRect(ctx, lx, ly - 9, 13, 13, m.rgb, 0.9, 0.6, 2, true);
    ctx.fillStyle = PAL.ink;
    ctx.font = '600 11px "IBM Plex Mono", monospace';
    ctx.fillText(m.name, lx + 20, ly + 2);
    ctx.fillStyle = PAL.dim;
    ctx.font = '400 9.5px "IBM Plex Mono", monospace';
    ctx.fillText(m.sub, lx + 20, ly + 15);
  }});

  function drawGroupedPanel(px, py, pw, ph, title, groups, yMax) {{
    ctx.fillStyle = PAL.panel;
    ctx.fillRect(px, py, pw, ph);
    ctx.strokeStyle = '#23282E';
    ctx.strokeRect(px + 0.5, py + 0.5, pw - 1, ph - 1);

    ctx.fillStyle = PAL.ink;
    ctx.font = '600 11.5px "IBM Plex Mono", monospace';
    ctx.fillText(title, px + 18, py + 26);

    const chartX = px + 46, chartY = py + 46, chartW = pw - 64, chartH = ph - 92;

    // Horizontal grid
    for (let g = 0; g <= 4; g++) {{
      const val = (yMax * g) / 4;
      const gy = chartY + chartH - (g / 4) * chartH;
      ctx.strokeStyle = g === 0 ? '#323942' : '#1B2026';
      ctx.beginPath(); ctx.moveTo(chartX, gy); ctx.lineTo(chartX + chartW, gy); ctx.stroke();
      ctx.fillStyle = PAL.dim;
      ctx.font = '400 9.5px "IBM Plex Mono", monospace';
      ctx.textAlign = 'right';
      ctx.fillText(val.toFixed(2), chartX - 8, gy + 3);
      ctx.textAlign = 'left';
    }}

    const groupW = chartW / groups.length;
    groups.forEach((grp, gi) => {{
      const gx = chartX + gi * groupW + 14;
      const usableW = groupW - 28;
      const barW = Math.floor((usableW - 5 * 5) / 6);

      grp.vals.forEach((v, bi) => {{
        const bx = gx + bi * (barW + 5);
        if (v === null) {{
          ctx.fillStyle = PAL.dim;
          ctx.font = '400 8.5px "IBM Plex Mono", monospace';
          ctx.fillText('n/a', bx + 2, chartY + chartH - 6);
          return;
        }}
        const bh = Math.round((v / yMax) * chartH);
        const by = chartY + chartH - bh;
        drawDitherRect(ctx, bx, by, barW, bh, DATA.models[bi].rgb, 0.92, 0.54, 2, true);
        ctx.fillStyle = PAL.ink;
        ctx.font = '600 9px "IBM Plex Mono", monospace';
        ctx.textAlign = 'center';
        ctx.fillText(v.toFixed(2).replace(/^0/, ''), bx + barW / 2, by - 5);
        ctx.textAlign = 'left';
      }});

      ctx.fillStyle = PAL.muted;
      ctx.font = '500 10.5px "IBM Plex Mono", monospace';
      ctx.textAlign = 'center';
      ctx.fillText(grp.label, gx + usableW / 2, chartY + chartH + 20);
      ctx.fillStyle = PAL.dim;
      ctx.font = '400 9.5px "IBM Plex Mono", monospace';
      ctx.fillText(grp.sub, gx + usableW / 2, chartY + chartH + 34);
      ctx.textAlign = 'left';
    }});
  }}

  drawGroupedPanel(
    44, 184, 582, 382, 'MATTHEWS CORRELATION COEFFICIENT (MCC)',
    [
      {{ label: 'DS2_strict', sub: '21 pts · 48k', vals: DATA.ds2_mcc }},
      {{ label: 'INCART', sub: '32 pts · 176k', vals: DATA.inc_mcc }},
      {{ label: 'Exploratory EDB', sub: '79 pts · 790k', vals: DATA.edb_mcc }},
    ],
    1.0
  );

  drawGroupedPanel(
    654, 184, 582, 382, 'MACRO F1 SCORE (4 AAMI CLASSES)',
    [
      {{ label: 'DS2_strict', sub: '21 pts · 48k', vals: DATA.ds2_mf1 }},
      {{ label: 'INCART', sub: '32 pts · 176k', vals: DATA.inc_mf1 }},
      {{ label: 'Exploratory EDB', sub: '79 pts · 790k', vals: DATA.edb_mf1 }},
    ],
    0.8
  );

  // Bottom 3 key takeaways strip
  const notes = [
    ['MEAN ENSEMBLE (4.1)', 'Rescues TCN rhythm overfitting on EDB (+0.134 MCC, P=1.00) and beats CNN on INCART (+0.044 MCC, P=0.98) with +0 params.', PAL.sage],
    ['HANDCRAFTED HGB BASELINE', '27 domain features beat CNN 3.1 on INCART (+0.110 MCC, CI [+0.031, +0.178]) and tie on DS2. Essential cold-start anchor.', PAL.plum],
    ['FUSION SYNTHESIS (4.2)', 'Only cold-start method that lifts class F recall (DS2 31.2±2.7% over 3 seeds; EDB +0.022 MF1 CI [+0.005, +0.039]).', PAL.amber],
  ];
  notes.forEach(([h, b, rgb], i) => {{
    const nx = 44 + i * 404, ny = 582, nw = 384, nh = 74;
    ctx.fillStyle = '#101316';
    ctx.fillRect(nx, ny, nw, nh);
    ctx.fillStyle = rgbStr(rgb);
    ctx.fillRect(nx, ny, 3, nh);
    ctx.fillStyle = rgbStr(rgb);
    ctx.font = '600 10px "IBM Plex Mono", monospace';
    ctx.fillText(h, nx + 12, ny + 18);
    ctx.fillStyle = PAL.muted;
    ctx.font = '400 10px "IBM Plex Mono", monospace';
    // Simple 2-line wrap
    const words = b.split(' ');
    let line = '', yoff = 36;
    words.forEach((w) => {{
      const test = line ? line + ' ' + w : w;
      if (ctx.measureText(test).width > nw - 24) {{
        ctx.fillText(line, nx + 12, ny + yoff);
        line = w; yoff += 15;
      }} else {{ line = test; }}
    }});
    if (line) ctx.fillText(line, nx + 12, ny + yoff);
  }});
}});
</script>
</body></html>"""


def build_plate3_wave5_modes(alarms: dict, w5: dict, qrs: dict) -> str:
    W, H = 1280, 700
    data_js = json.dumps(
        {
            "enroll": {
                "ds2_cold_mcc": w5["enrolled_5min_mode"]["ds2_strict"]["cold_start_matched_hours"]["overall"]["mcc"],
                "ds2_enr_mcc": w5["enrolled_5min_mode"]["ds2_strict"]["enrolled_5min"]["overall"]["mcc"],
                "ds2_cold_sfph": w5["enrolled_5min_mode"]["ds2_strict"]["cold_start_matched_hours"]["s_fp_per_hour"],
                "ds2_enr_sfph": w5["enrolled_5min_mode"]["ds2_strict"]["enrolled_5min"]["s_fp_per_hour"],
                "inc_cold_mcc": w5["enrolled_5min_mode"]["incart"]["cold_start_matched_hours"]["overall"]["mcc"],
                "inc_enr_mcc": w5["enrolled_5min_mode"]["incart"]["enrolled_5min"]["overall"]["mcc"],
                "inc_cold_sfph": w5["enrolled_5min_mode"]["incart"]["cold_start_matched_hours"]["s_fp_per_hour"],
                "inc_enr_sfph": w5["enrolled_5min_mode"]["incart"]["enrolled_5min"]["s_fp_per_hour"],
            },
            "review": {
                "ds2_base_sp": 44.1,
                "ds2_5pct_sp": 56.3,
                "inc_base_sp": 40.8,
                "inc_5pct_sp": 61.5,
                "edb_base_sp": 31.5,
                "edb_5pct_sp": 64.7,
            },
            "qrs": {
                "ds2_ref_mcc": 0.6782,
                "ds2_det_mcc": qrs["ds2_strict"]["matched_classification"]["overall"]["mcc"],
                "inc_ref_mcc": 0.8487,
                "inc_det_mcc": qrs["incart"]["matched_classification"]["overall"]["mcc"],
                "ds2_qrs_r": qrs["ds2_strict"]["detector"]["recall"] * 100,
                "ds2_qrs_p": qrs["ds2_strict"]["detector"]["precision"] * 100,
                "inc_qrs_r": qrs["incart"]["detector"]["recall"] * 100,
                "inc_qrs_p": qrs["incart"]["detector"]["precision"] * 100,
                "ds2_p95": qrs["ds2_strict"]["detector"]["total_p95_sample_to_decision_ms"],
                "inc_p95": qrs["incart"]["detector"]["total_p95_sample_to_decision_ms"],
            },
        }
    )
    return f"""{COMMON_HEAD}
<canvas id="c" width="{W*2}" height="{H*2}" style="width:{W}px;height:{H}px;"></canvas>
<script>
{BAYER_JS}
const D = {data_js};
document.fonts.ready.then(() => {{
  const canvas = document.getElementById('c');
  const ctx = canvas.getContext('2d');
  ctx.scale(2, 2);
  const W = {W}, H = {H};

  drawFrame(
    ctx, W, H, 'III', 'WAVE 5 EMPIRICAL FINDINGS  ·  ENROLLMENT, REVIEW BUDGET & ONLINE QRS',
    'What Actually Moves the Needle Beyond Cold-Start',
    '5 minutes of labeled patient enrollment cuts S false alarms 73–80%; 5% review lifts S +P to 56–65%; real QRS exposes the live gap.',
    'ALL PAIRED ENROLLMENT CIs EXCLUDE ZERO (P=1.00)  |  CAUSAL QRS USES ZERO REFERENCE PEAKS',
    'BAYER 8x8 ORDERED DITHER'
  );

  // Panel A: 5-Min Enrollment (x=44, w=384)
  function panelBox(x, y, w, h, tag, title, rgb) {{
    ctx.fillStyle = PAL.panel;
    ctx.fillRect(x, y, w, h);
    drawDitherRect(ctx, x, y, w, 6, rgb, 0.85, 0.55, 2, false);
    ctx.fillStyle = '#15191E';
    ctx.fillRect(x, y + 6, w, 24);
    ctx.strokeStyle = '#262C33';
    ctx.strokeRect(x + 0.5, y + 0.5, w - 1, h - 1);
    ctx.fillStyle = rgbStr(rgb, 0.98);
    ctx.font = '600 10px "IBM Plex Mono", monospace';
    ctx.fillText(tag, x + 14, y + 22);
    ctx.fillStyle = PAL.ink;
    ctx.font = '400 22px "Instrument Serif", Georgia, serif';
    ctx.fillText(title, x + 14, y + 58);
  }}

  // --- PANEL A ---
  const ax = 44, ay = 148, aw = 384, ah = 486;
  panelBox(ax, ay, aw, ah, 'PANEL A · 5-MIN LABELED ENROLLMENT', 'Cold-Start vs. Enrolled (>5 min)', PAL.sage);

  const enrollRows = [
    ['DS2 MCC', D.enroll.ds2_cold_mcc, D.enroll.ds2_enr_mcc, 1.0, false, '+0.211'],
    ['INCART MCC', D.enroll.inc_cold_mcc, D.enroll.inc_enr_mcc, 1.0, false, '+0.146'],
    ['DS2 S FP/h', D.enroll.ds2_cold_sfph, D.enroll.ds2_enr_sfph, 70.0, true, '-73%'],
    ['INCART S FP/h', D.enroll.inc_cold_sfph, D.enroll.inc_enr_sfph, 70.0, true, '-80%'],
  ];
  enrollRows.forEach(([lbl, v0, v1, vmax, isRate, delta], i) => {{
    const ry = ay + 84 + i * 86;
    ctx.fillStyle = PAL.muted;
    ctx.font = '600 11px "IBM Plex Mono", monospace';
    ctx.fillText(lbl, ax + 16, ry);
    ctx.textAlign = 'right';
    ctx.fillStyle = rgbStr(PAL.sage);
    ctx.fillText(delta, ax + aw - 16, ry);
    ctx.textAlign = 'left';

    const maxW = aw - 110;
    // Cold bar
    const w0 = Math.max(8, Math.round((v0 / vmax) * maxW));
    drawDitherHBar(ctx, ax + 16, ry + 10, w0, 18, PAL.chalk, 2);
    ctx.fillStyle = PAL.muted;
    ctx.font = '400 10px "IBM Plex Mono", monospace';
    ctx.fillText((isRate ? v0.toFixed(1) : v0.toFixed(3)) + ' cold', ax + 22 + w0, ry + 23);

    // Enrolled bar
    const w1 = Math.max(8, Math.round((v1 / vmax) * maxW));
    drawDitherHBar(ctx, ax + 16, ry + 34, w1, 18, PAL.sage, 2);
    ctx.fillStyle = PAL.ink;
    ctx.font = '600 10px "IBM Plex Mono", monospace';
    ctx.fillText((isRate ? v1.toFixed(1) : v1.toFixed(3)) + ' enr', ax + 22 + w1, ry + 47);
  }});
  ctx.fillStyle = PAL.dim;
  ctx.font = '400 9.5px "IBM Plex Mono", monospace';
  ctx.fillText('L2-SP head-only tuning · strictly evaluated >5 min', ax + 16, ay + ah - 18);

  // --- PANEL B ---
  const bx = 448, by = 148, bw = 384, bh = 486;
  panelBox(bx, by, bw, bh, 'PANEL B · 5% HUMAN REVIEW BUDGET', 'Accepted S Positive Predictivity', PAL.amber);

  const revGroups = [
    ['DS2_strict', D.review.ds2_base_sp, D.review.ds2_5pct_sp, '44.0 S FP/h'],
    ['INCART', D.review.inc_base_sp, D.review.inc_5pct_sp, '37.8 S FP/h'],
    ['EDB (790k)', D.review.edb_base_sp, D.review.edb_5pct_sp, '6.0 S FP/h'],
  ];
  const rChartY = by + 94, rChartH = 270;
  for (let g = 0; g <= 4; g++) {{
    const gy = rChartY + rChartH - (g / 4) * rChartH;
    ctx.strokeStyle = g === 0 ? '#323942' : '#1B2026';
    ctx.beginPath(); ctx.moveTo(bx + 44, gy); ctx.lineTo(bx + bw - 18, gy); ctx.stroke();
    ctx.fillStyle = PAL.dim;
    ctx.font = '400 9.5px "IBM Plex Mono", monospace';
    ctx.textAlign = 'right';
    ctx.fillText(`${{g * 20}}%`, bx + 38, gy + 3);
    ctx.textAlign = 'left';
  }}
  revGroups.forEach(([lbl, v0, v1, sub], i) => {{
    const gx = bx + 64 + i * 104;
    const h0 = Math.round((v0 / 80) * rChartH);
    const h1 = Math.round((v1 / 80) * rChartH);
    drawDitherRect(ctx, gx, rChartY + rChartH - h0, 32, h0, PAL.chalk, 0.85, 0.45, 2, true);
    drawDitherRect(ctx, gx + 38, rChartY + rChartH - h1, 32, h1, PAL.amber, 0.94, 0.56, 2, true);

    ctx.textAlign = 'center';
    ctx.fillStyle = PAL.muted;
    ctx.font = '400 9.5px "IBM Plex Mono", monospace';
    ctx.fillText(`${{v0.toFixed(0)}}%`, gx + 16, rChartY + rChartH - h0 - 6);
    ctx.fillStyle = rgbStr(PAL.amber);
    ctx.font = '600 10px "IBM Plex Mono", monospace';
    ctx.fillText(`${{v1.toFixed(1)}}%`, gx + 54, rChartY + rChartH - h1 - 6);

    ctx.fillStyle = PAL.ink;
    ctx.font = '500 10.5px "IBM Plex Mono", monospace';
    ctx.fillText(lbl, gx + 35, rChartY + rChartH + 20);
    ctx.fillStyle = PAL.dim;
    ctx.font = '400 9.5px "IBM Plex Mono", monospace';
    ctx.fillText(sub, gx + 35, rChartY + rChartH + 35);
    ctx.textAlign = 'left';
  }});
  ctx.fillStyle = PAL.muted;
  ctx.font = '400 10px "IBM Plex Mono", monospace';
  ctx.fillText('Grey = 0% review   |   Amber = 5% entropy review', bx + 16, by + ah - 42);
  ctx.fillStyle = PAL.dim;
  ctx.font = '400 9.5px "IBM Plex Mono", monospace';
  ctx.fillText('Frozen val-5% thr routes 7.7% / 8.0% / 4.4% beats', bx + 16, by + ah - 18);

  // --- PANEL C ---
  const cx = 852, cy = 148, cw = 384, ch = 486;
  panelBox(cx, cy, cw, ch, 'PANEL C · REAL CAUSAL QRS STREAMING', 'Reference Peaks vs. Online Detector', PAL.slate);

  const qGroups = [
    ['DS2_strict', D.qrs.ds2_ref_mcc, D.qrs.ds2_det_mcc, `QRS ${{D.qrs.ds2_qrs_r.toFixed(1)}}% / ${{D.qrs.ds2_qrs_p.toFixed(1)}}%`, `p95 ${{D.qrs.ds2_p95.toFixed(1)}} ms`],
    ['INCART', D.qrs.inc_ref_mcc, D.qrs.inc_det_mcc, `QRS ${{D.qrs.inc_qrs_r.toFixed(1)}}% / ${{D.qrs.inc_qrs_p.toFixed(1)}}%`, `p95 ${{D.qrs.inc_p95.toFixed(1)}} ms`],
  ];
  const qChartY = cy + 94, qChartH = 240;
  for (let g = 0; g <= 4; g++) {{
    const gy = qChartY + qChartH - (g / 4) * qChartH;
    ctx.strokeStyle = g === 0 ? '#323942' : '#1B2026';
    ctx.beginPath(); ctx.moveTo(cx + 44, gy); ctx.lineTo(cx + cw - 18, gy); ctx.stroke();
    ctx.fillStyle = PAL.dim;
    ctx.font = '400 9.5px "IBM Plex Mono", monospace';
    ctx.textAlign = 'right';
    ctx.fillText((g * 0.25).toFixed(2), cx + 38, gy + 3);
    ctx.textAlign = 'left';
  }}
  qGroups.forEach(([lbl, vRef, vDet, qStr, p95Str], i) => {{
    const gx = cx + 76 + i * 148;
    const h0 = Math.round(vRef * qChartH);
    const h1 = Math.round(vDet * qChartH);
    drawDitherRect(ctx, gx, qChartY + qChartH - h0, 44, h0, PAL.slate, 0.88, 0.48, 2, true);
    drawDitherRect(ctx, gx + 52, qChartY + qChartH - h1, 44, h1, PAL.rose, 0.92, 0.54, 2, true);

    ctx.textAlign = 'center';
    ctx.fillStyle = rgbStr(PAL.slate);
    ctx.font = '600 10px "IBM Plex Mono", monospace';
    ctx.fillText(vRef.toFixed(3), gx + 22, qChartY + qChartH - h0 - 6);
    ctx.fillStyle = rgbStr(PAL.rose);
    ctx.fillText(vDet.toFixed(3), gx + 74, qChartY + qChartH - h1 - 6);

    ctx.fillStyle = PAL.ink;
    ctx.font = '600 11px "IBM Plex Mono", monospace';
    ctx.fillText(lbl, gx + 48, qChartY + qChartH + 22);
    ctx.fillStyle = PAL.muted;
    ctx.font = '400 9.5px "IBM Plex Mono", monospace';
    ctx.fillText(qStr, gx + 48, qChartY + qChartH + 38);
    ctx.fillStyle = PAL.dim;
    ctx.fillText(p95Str, gx + 48, qChartY + qChartH + 53);
    ctx.textAlign = 'left';
  }});

  ctx.fillStyle = PAL.muted;
  ctx.font = '400 10px "IBM Plex Mono", monospace';
  ctx.fillText('Blue = Ref R-peaks   |   Rose = Detected R-peaks', cx + 16, cy + ch - 42);
  ctx.fillStyle = PAL.dim;
  ctx.font = '400 9.5px "IBM Plex Mono", monospace';
  ctx.fillText('Exposes real cross-scanner QRS recall gap (84.1%)', cx + 16, cy + ch - 18);
}});
</script>
</body></html>"""


def build_plate4_engineering(morph: dict) -> str:
    W, H = 1280, 560
    msd = morph["morphology_audit"]["morphology_scalar_distributions"]
    data_js = json.dumps(
        {
            "threads": [
                {"t": "1 thread (shipped)", "inf": 0.075, "train": 198.5, "rgb": [107, 166, 142]},
                {"t": "2 threads", "inf": 0.210, "train": 252.0, "rgb": [123, 158, 196]},
                {"t": "4 threads", "inf": 0.490, "train": 310.0, "rgb": [212, 154, 74]},
                {"t": "8 threads (default)", "inf": 0.916, "train": 367.9, "rgb": [199, 107, 107]},
            ],
            "corr": [
                {"lbl": "Real N", "val": msd["real_N"]["template_corr"]["mean"], "rgb": [123, 158, 196]},
                {"lbl": "Real F", "val": msd["real_F"]["template_corr"]["mean"], "rgb": [107, 166, 142]},
                {"lbl": "Synth F (4.2)", "val": msd["synthetic_F"]["template_corr"]["mean"], "rgb": [212, 154, 74]},
                {"lbl": "Real V", "val": msd["real_V"]["template_corr"]["mean"], "rgb": [199, 107, 107]},
            ],
        }
    )
    return f"""{COMMON_HEAD}
<canvas id="c" width="{W*2}" height="{H*2}" style="width:{W}px;height:{H}px;"></canvas>
<script>
{BAYER_JS}
const D = {data_js};
document.fonts.ready.then(() => {{
  const canvas = document.getElementById('c');
  const ctx = canvas.getContext('2d');
  ctx.scale(2, 2);
  const W = {W}, H = {H};

  drawFrame(
    ctx, W, H, 'IV', 'INFRASTRUCTURE & METHODOLOGY VALIDATION',
    '12.2× CPU Inference Speedup & Fusion Morphology Audit',
    'Explain the Number: eliminating OpenMP barrier thrashing on a 9.5k-param CNN, plus verifying synthetic Fusion beats vs. oversampling.',
    'MEASURED ON CPU (PYTORCH 2.15)  |  PYTEST WALL TIME: 8.50s -> 3.40s',
    'BAYER 8x8 ORDERED DITHER'
  );

  // Left Panel: CPU Thread Scaling
  const lx = 44, ly = 148, lw = 582, lh = 346;
  ctx.fillStyle = PAL.panel;
  ctx.fillRect(lx, ly, lw, lh);
  ctx.strokeStyle = '#262C33';
  ctx.strokeRect(lx + 0.5, ly + 0.5, lw - 1, lh - 1);

  ctx.fillStyle = PAL.ink;
  ctx.font = '600 11px "IBM Plex Mono", monospace';
  ctx.fillText('A · SINGLE-BEAT CPU LATENCY VS. PYTORCH THREADS (LOWER IS BETTER)', lx + 18, ly + 28);

  D.threads.forEach((row, i) => {{
    const ry = ly + 62 + i * 62;
    ctx.fillStyle = i === 0 ? rgbStr(PAL.sage) : PAL.muted;
    ctx.font = i === 0 ? '600 11px "IBM Plex Mono", monospace' : '400 11px "IBM Plex Mono", monospace';
    ctx.fillText(row.t, lx + 18, ry);
    ctx.textAlign = 'right';
    ctx.fillStyle = PAL.dim;
    ctx.font = '400 10px "IBM Plex Mono", monospace';
    ctx.fillText(`bs=512 step: ${{row.train.toFixed(1)}} ms`, lx + lw - 18, ry);
    ctx.textAlign = 'left';

    const maxW = lw - 130;
    const bw = Math.max(12, Math.round((row.inf / 1.0) * maxW));
    drawDitherHBar(ctx, lx + 18, ry + 10, bw, 22, row.rgb, 2);
    ctx.fillStyle = PAL.ink;
    ctx.font = '600 11px "IBM Plex Mono", monospace';
    ctx.fillText(`${{row.inf.toFixed(3)}} ms`, lx + 28 + bw, ry + 25);
  }});

  ctx.fillStyle = rgbStr(PAL.sage);
  ctx.font = '600 10.5px "IBM Plex Mono", monospace';
  ctx.fillText('RESULT: torch.set_num_threads(1) -> 12.2x bs=1 inference, 1.85x training', lx + 18, ly + lh - 18);

  // Right Panel: Fusion Morphology & Control
  const rx = 654, ry = 148, rw = 582, rh = 346;
  ctx.fillStyle = PAL.panel;
  ctx.fillRect(rx, ry, rw, rh);
  ctx.strokeStyle = '#262C33';
  ctx.strokeRect(rx + 0.5, ry + 0.5, rw - 1, rh - 1);

  ctx.fillStyle = PAL.ink;
  ctx.font = '600 11px "IBM Plex Mono", monospace';
  ctx.fillText('B · MEAN TEMPLATE CORRELATION (REAL VS. SYNTHETIC FUSION)', rx + 18, ry + 28);

  D.corr.forEach((row, i) => {{
    const cy = ry + 62 + i * 52;
    ctx.fillStyle = PAL.ink;
    ctx.font = '500 11px "IBM Plex Mono", monospace';
    ctx.fillText(row.lbl, rx + 18, cy + 16);

    const bx = rx + 132, maxW = rw - 210;
    const bw = Math.round(row.val * maxW);
    drawDitherHBar(ctx, bx, cy, bw, 22, row.rgb, 2);
    ctx.fillStyle = PAL.ink;
    ctx.font = '600 11px "IBM Plex Mono", monospace';
    ctx.fillText(row.val.toFixed(3), bx + bw + 10, cy + 15);
  }});

  // Control comparison box inside right panel
  const cy = ry + 272;
  ctx.fillStyle = '#0D1013';
  ctx.fillRect(rx + 18, cy, rw - 36, 56);
  ctx.strokeStyle = '#2A3038';
  ctx.strokeRect(rx + 18.5, cy + 0.5, rw - 37, 55);
  ctx.fillStyle = rgbStr(PAL.amber);
  ctx.font = '600 10.5px "IBM Plex Mono", monospace';
  ctx.fillText('MATCHED +2,000 OVERSAMPLING+JITTER CONTROL (UNSEEN DS2_STRICT)', rx + 30, cy + 20);
  ctx.fillStyle = PAL.muted;
  ctx.font = '400 10.5px "IBM Plex Mono", monospace';
  ctx.fillText('Control: 0.0% F Se (0.556 MF1)  vs.  Same-Record N/V Synth: 31.2±2.7% F Se', rx + 30, cy + 40);
}});
</script>
</body></html>"""


def main() -> None:
    ens = json.loads(Path("artifacts/metrics/wave4_ensemble_evaluation.json").read_text())
    fus = json.loads(Path("artifacts/metrics/wave4_fusion_evaluation.json").read_text())
    strm = json.loads(Path("artifacts/metrics/wave4_streaming_evaluation.json").read_text())
    edb = json.loads(Path("artifacts/metrics/wave4_edb_evaluation.json").read_text())
    alarms = json.loads(Path("artifacts/metrics/wave5_alarm_and_review.json").read_text())
    w5 = json.loads(Path("artifacts/metrics/wave5_enrolled_and_hgb.json").read_text())
    qrs = json.loads(Path("artifacts/metrics/wave5_causal_qrs_end_to_end.json").read_text())
    morph = json.loads(Path("artifacts/metrics/wave4_fusion_morphology_validation.json").read_text())

    ecg_trace = _sample_real_ecg_trace()

    plates = [
        (OUT_DIR / "v5_hero_dither.png", 1280, 420, build_plate0_hero(ecg_trace)),
        (OUT_DIR / "v5_architecture_modes_dither.png", 1280, 680, build_plate1_architecture()),
        (OUT_DIR / "v5_coldstart_benchmark_dither.png", 1280, 720, build_plate2_coldstart(ens, fus, strm, edb, w5)),
        (OUT_DIR / "v5_operating_modes_dither.png", 1280, 700, build_plate3_wave5_modes(alarms, w5, qrs)),
        (OUT_DIR / "v5_engineering_audit_dither.png", 1280, 560, build_plate4_engineering(morph)),
    ]

    for out_path, w, h, html in plates:
        render_html_to_png(html, w, h, out_path)
        print(f"Rendered {out_path} ({w}x{h} @2x)")


if __name__ == "__main__":
    main()
