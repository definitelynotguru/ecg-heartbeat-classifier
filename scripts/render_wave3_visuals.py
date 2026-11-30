"""Render Swiss-editorial + Bayer 8x8 dithered Wave 3 charts and diagrams using headless Chrome."""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from ecg_classifier.data.dataset import load_partition

CHROME_BIN = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

BAYER_JS = """
const BAYER8 = [
  [ 0,32, 8,40, 2,34,10,42],
  [48,16,56,24,50,18,58,26],
  [12,44, 4,36,14,46, 6,38],
  [60,28,52,20,62,30,54,22],
  [ 3,35,11,43, 1,33, 9,41],
  [51,19,59,27,49,17,57,25],
  [15,47, 7,39,13,45, 5,37],
  [63,31,55,23,61,29,53,21]
];

function drawDitherRect(ctx, x, y, w, h, rgb, densityStart, densityEnd, vertical=false, cell=2) {
  const x0 = Math.round(x), y0 = Math.round(y);
  const x1 = Math.round(x + w), y1 = Math.round(y + h);
  for (let py = y0; py < y1; py += cell) {
    for (let px = x0; px < x1; px += cell) {
      const t = vertical
        ? (py - y0) / Math.max(1, y1 - y0)
        : (px - x0) / Math.max(1, x1 - x0);
      const dens = densityStart + (densityEnd - densityStart) * t;
      const bx = (Math.floor(px / cell) & 7);
      const by = (Math.floor(py / cell) & 7);
      const thr = (BAYER8[by][bx] + 0.5) / 64.0;
      if (dens > thr) {
        ctx.fillStyle = rgb;
        ctx.fillRect(px, py, cell, cell);
      }
    }
  }
}

function drawDitherWave(ctx, pts, x0, y0, w, h, rgb, glowRgb, cell=2) {
  // Subtle Bayer halftone halo beneath waveform
  const n = pts.length;
  const xs = [], ys = [];
  for (let i = 0; i < n; i++) {
    xs.push(x0 + (i / (n - 1)) * w);
    ys.push(y0 + (1.0 - pts[i]) * h);
  }
  for (let px = Math.round(x0); px < Math.round(x0 + w); px += cell) {
    const idx = Math.min(n - 1, Math.max(0, Math.round(((px - x0) / w) * (n - 1))));
    const wy = ys[idx];
    for (let py = Math.round(y0); py < Math.round(y0 + h); py += cell) {
      const dist = Math.abs(py - wy);
      if (dist > 28) continue;
      const dens = Math.max(0, 1.0 - dist / 28.0) * 0.55;
      const thr = (BAYER8[(Math.floor(py / cell) & 7)][(Math.floor(px / cell) & 7)] + 0.5) / 64.0;
      if (dens > thr) {
        ctx.fillStyle = glowRgb;
        ctx.fillRect(px, py, cell, cell);
      }
    }
  }
  ctx.beginPath();
  for (let i = 0; i < n; i++) {
    if (i === 0) ctx.moveTo(xs[i], ys[i]);
    else ctx.lineTo(xs[i], ys[i]);
  }
  ctx.strokeStyle = rgb;
  ctx.lineWidth = 2.0;
  ctx.stroke();
}
"""


def render_html_to_png(html: str, out_path: Path, width: int, height: int) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False, encoding="utf-8") as fh:
        fh.write(html)
        html_path = Path(fh.name)
    try:
        cmd = [
            CHROME_BIN,
            "--headless=new",
            "--disable-gpu",
            "--hide-scrollbars",
            f"--window-size={width},{height}",
            "--force-device-scale-factor=2",
            "--virtual-time-budget=4000",
            f"--screenshot={out_path.resolve()}",
            f"file://{html_path.resolve()}",
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    finally:
        html_path.unlink(missing_ok=True)


def extract_specimen_waveforms() -> dict[str, list[float]]:
    test_part = load_partition(Path("data/processed/test.npz"))

    # Record 111 LBBB beat (true N, raw 'L') where causal template cancels the wide QRS
    c111 = np.flatnonzero((test_part.record_ids == "111") & (test_part.y == 0))
    idx111 = int(c111[80]) if c111.size > 80 else int(c111[0])
    beat111 = test_part.X[idx111].astype(np.float64)
    res111 = test_part.template_residuals[idx111].astype(np.float64)
    tmpl111 = beat111 - res111

    # Record 228 PVC beat (true V) where causal template residual spikes sharply
    c228 = np.flatnonzero((test_part.record_ids == "228") & (test_part.y == 2))
    idx228 = int(c228[25]) if c228.size > 25 else int(c228[0])
    beat228 = test_part.X[idx228].astype(np.float64)
    res228 = test_part.template_residuals[idx228].astype(np.float64)

    def _norm(arr: np.ndarray, lo: float = -3.5, hi: float = 4.5) -> list[float]:
        return [round(float(np.clip((v - lo) / (hi - lo), 0.02, 0.98)), 4) for v in arr]

    return {
        "beat111": _norm(beat111),
        "tmpl111": _norm(tmpl111),
        "res111": _norm(res111, -3.5, 3.5),
        "beat228": _norm(beat228),
        "res228": _norm(res228, -3.5, 3.5),
        "corr111": round(float(test_part.template_scalars[idx111, 0]), 3),
        "qrs111": round(float(test_part.template_scalars[idx111, 1]), 3),
        "corr228": round(float(test_part.template_scalars[idx228, 0]), 3),
        "qrs228": round(float(test_part.template_scalars[idx228, 1]), 3),
    }


def build_architecture_html(spec: dict[str, object]) -> str:
    spec_json = json.dumps(spec)
    return f"""<!doctype html>
<html><head><meta charset="utf-8"/>
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=Instrument+Serif:ital@0;1&family=Inter:wght@400;500&display=swap" rel="stylesheet"/>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{ width: 1400px; height: 560px; overflow: hidden; background: #0A0B0A; color: #ECE8DF; -webkit-font-smoothing: antialiased; }}
  .plate {{ width: 1400px; height: 560px; padding: 36px 46px 30px; display: flex; flex-direction: column; justify-content: space-between; border: 1px solid #222623; position: relative; }}
  .top {{ display: flex; justify-content: space-between; align-items: baseline; border-bottom: 1px solid #222623; padding-bottom: 16px; }}
  .kicker {{ font-family: 'IBM Plex Mono', monospace; font-size: 11px; letter-spacing: 0.16em; text-transform: uppercase; color: #8E948D; }}
  .title {{ font-family: 'Instrument Serif', Georgia, serif; font-size: 38px; font-weight: 400; color: #F2EEE6; letter-spacing: -0.01em; margin-top: 4px; }}
  .title em {{ font-style: italic; color: #9BC7BA; }}
  .meta {{ font-family: 'IBM Plex Mono', monospace; font-size: 11px; color: #7C827B; text-align: right; line-height: 1.6; }}
  .canvas-wrap {{ position: relative; width: 1308px; height: 366px; }}
  canvas {{ display: block; width: 1308px; height: 366px; }}
  .foot {{ display: flex; justify-content: space-between; font-family: 'IBM Plex Mono', monospace; font-size: 11px; color: #7C827B; border-top: 1px solid #1C201D; padding-top: 12px; }}
  .foot span b {{ color: #ECE8DF; font-weight: 500; }}
</style></head>
<body>
<div class="plate">
  <div class="top">
    <div>
      <div class="kicker">FIG. 01 &nbsp;·&nbsp; WAVE 3.1 + WAVE 3.2 CAUSAL PIPELINE</div>
      <div class="title">Patient-Template Residual <em>+</em> 31-Beat Causal TCN</div>
    </div>
    <div class="meta">TOTAL PARAMS: 9,466 (CNN) + 7,684 (TCN) = 17,150<br/>ZERO FUTURE LEAKAGE &nbsp;·&nbsp; ZERO PATIENT OVERLAP &nbsp;·&nbsp; CPU-FIRST</div>
  </div>
  <div class="canvas-wrap"><canvas id="c" width="1308" height="366"></canvas></div>
  <div class="foot">
    <span><b>CH 0</b> Z-SCORED BEAT (256 @ 360 HZ) &nbsp;·&nbsp; <b>CH 1</b> BEAT − CAUSAL 32-BEAT MEDIAN TEMPLATE</span>
    <span><b>AUX 9-D</b> 6 CAUSAL RR + 3 TEMPLATE SCALARS (CORR, QRS RMS, P RMS)</span>
    <span><b>TCN RF</b> 31 BEATS (~25 SEC RHYTHM CONTEXT)</span>
  </div>
</div>
<script>
const SPEC = {spec_json};
{BAYER_JS}
const canvas = document.getElementById('c');
const ctx = canvas.getContext('2d');

// Subtle dithered background grid
ctx.fillStyle = '#0D0F0E';
ctx.fillRect(0, 0, 1308, 366);
ctx.strokeStyle = '#171B18';
ctx.lineWidth = 1;
for (let x = 0; x <= 1308; x += 36) {{ ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, 366); ctx.stroke(); }}
for (let y = 0; y <= 366; y += 36) {{ ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(1308, y); ctx.stroke(); }}

function drawCard(x, y, w, h, tag, heading, lines, accent) {{
  drawDitherRect(ctx, x, y, w, 14, accent, 0.65, 0.08, false, 2);
  ctx.fillStyle = '#111412';
  ctx.fillRect(x, y + 14, w, h - 14);
  ctx.strokeStyle = '#262B27';
  ctx.lineWidth = 1;
  ctx.strokeRect(x + 0.5, y + 0.5, w - 1, h - 1);

  ctx.fillStyle = accent;
  ctx.font = '500 10.5px "IBM Plex Mono", monospace';
  ctx.fillText(tag, x + 16, y + 36);

  ctx.fillStyle = '#F2EEE6';
  ctx.font = '400 19px "Instrument Serif", Georgia, serif';
  ctx.fillText(heading, x + 16, y + 63);

  ctx.fillStyle = '#A8AEA6';
  ctx.font = '400 11.5px "IBM Plex Mono", monospace';
  lines.forEach((ln, idx) => {{
    ctx.fillText(ln, x + 16, y + 92 + idx * 20);
  }});
}}

function drawArrow(x1, y1, x2, y2, color='#5EA896') {{
  ctx.strokeStyle = color;
  ctx.lineWidth = 1.5;
  ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
  ctx.fillStyle = color;
  ctx.beginPath();
  ctx.moveTo(x2, y2);
  ctx.lineTo(x2 - 8, y2 - 4);
  ctx.lineTo(x2 - 8, y2 + 4);
  ctx.closePath();
  ctx.fill();
}}

// Left live trace card: Real Record 111 LBBB beat vs causal template residual
ctx.fillStyle = '#111412';
ctx.fillRect(14, 18, 336, 330);
ctx.strokeStyle = '#262B27';
ctx.strokeRect(14.5, 18.5, 335, 329);
drawDitherRect(ctx, 14, 18, 336, 14, '#5EA896', 0.7, 0.1, false, 2);

ctx.fillStyle = '#5EA896';
ctx.font = '500 10.5px "IBM Plex Mono", monospace';
ctx.fillText('01 / INPUT SPECIMEN (MIT-BIH REC 111 LBBB)', 28, 52);
ctx.fillStyle = '#F2EEE6';
ctx.font = '400 21px "Instrument Serif", Georgia, serif';
ctx.fillText('Beat + Causal Template Residual', 28, 78);

// Waveform 1: Beat
ctx.fillStyle = '#8E948D';
ctx.font = '400 10px "IBM Plex Mono", monospace';
ctx.fillText('CH 0: Z-SCORED BEAT (WIDE LBBB)', 28, 102);
drawDitherWave(ctx, SPEC.beat111, 28, 108, 308, 92, '#ECE8DF', 'rgba(236,232,223,0.45)', 2);

// Waveform 2: Residual
ctx.fillStyle = '#5EA896';
ctx.fillText('CH 1: BEAT - 32-BEAT MEDIAN = NEAR ZERO (N)', 28, 224);
drawDitherWave(ctx, SPEC.res111, 28, 232, 308, 84, '#5EA896', 'rgba(94,168,150,0.55)', 2);

ctx.fillStyle = '#A8AEA6';
ctx.fillText(`CORR=${{SPEC.corr111}}  QRS_RMS=${{SPEC.qrs111}}  ->  CANCELS LBBB FP`, 28, 334);

// Arrow 1 -> 2
drawArrow(352, 183, 386, 183, '#5EA896');

// Stage 2: Wave 3.1 Beat Encoder
drawCard(388, 30, 290, 306, '02 / WAVE 3.1 BEAT ENCODER', 'ECGCNN1D (9,466 params)', [
  'Input:  (B, 2, 256) waveform',
  '        (B, 9) RR + tmpl scalars',
  '',
  'Conv1D  2 -> 16 (k=7) + BN + Pool',
  'Conv1D 16 -> 32 (k=5) + BN + Pool',
  'Conv1D 32 -> 64 (k=3) + AvgPool',
  '',
  'Concat  64-d CNN + 9-d Aux BN',
  'Output  73-d emb + 4-d logits',
  'Speed   ~0.84 ms / beat (CPU)'
], '#5EA896');

// Arrow 2 -> 3
drawArrow(680, 183, 714, 183, '#D49A4A');

// Stage 3: Wave 3.2 Causal TCN
drawCard(716, 30, 314, 306, '03 / WAVE 3.2 RHYTHM HEAD', 'CausalBeatTCN (+7,684 params)', [
  'Input:  (1, 77, T_rec) per record',
  '        (73-d emb + 4-d logits)',
  '',
  'Proj    Conv1d 77 -> 32 (k=1)',
  'Block 1 Causal DW-Sep (d=1, k=3)',
  'Block 2 Causal DW-Sep (d=2, k=3)',
  'Block 3 Causal DW-Sep (d=4, k=3)',
  'Block 4 Causal DW-Sep (d=8, k=3)',
  '',
  'RF = 31 causal beats (~25 sec)'
], '#D49A4A');

// Arrow 3 -> 4
drawArrow(1032, 183, 1066, 183, '#9B85B0');

// Stage 4: Output Classes
drawCard(1068, 30, 224, 306, '04 / AAMI OUTPUT', '4-Class Logits', [
  'N  Normal / BBB',
  '   (N, L, R, e, j)',
  '',
  'S  Supraventricular',
  '   (A, a, J, S)',
  '',
  'V  Ventricular (PVC)',
  '   (V, E)',
  '',
  'F  Fusion (F)'
], '#9B85B0');
</script>
</body></html>"""


def build_progression_html() -> str:
    return f"""<!doctype html>
<html><head><meta charset="utf-8"/>
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=Instrument+Serif:ital@0;1&family=Inter:wght@400;500&display=swap" rel="stylesheet"/>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{ width: 1400px; height: 610px; overflow: hidden; background: #0A0B0A; color: #ECE8DF; -webkit-font-smoothing: antialiased; }}
  .plate {{ width: 1400px; height: 610px; padding: 36px 46px 28px; display: flex; flex-direction: column; justify-content: space-between; border: 1px solid #222623; }}
  .top {{ display: flex; justify-content: space-between; align-items: baseline; border-bottom: 1px solid #222623; padding-bottom: 14px; }}
  .kicker {{ font-family: 'IBM Plex Mono', monospace; font-size: 11px; letter-spacing: 0.16em; text-transform: uppercase; color: #8E948D; }}
  .title {{ font-family: 'Instrument Serif', Georgia, serif; font-size: 38px; font-weight: 400; color: #F2EEE6; margin-top: 4px; }}
  .title em {{ font-style: italic; color: #9BC7BA; }}
  .meta {{ font-family: 'IBM Plex Mono', monospace; font-size: 11px; color: #7C827B; text-align: right; line-height: 1.6; }}
  canvas {{ display: block; width: 1308px; height: 422px; }}
  .foot {{ display: flex; justify-content: space-between; font-family: 'IBM Plex Mono', monospace; font-size: 11px; color: #7C827B; border-top: 1px solid #1C201D; padding-top: 12px; }}
  .foot b {{ color: #ECE8DF; font-weight: 500; }}
</style></head>
<body>
<div class="plate">
  <div class="top">
    <div>
      <div class="kicker">FIG. 02 &nbsp;·&nbsp; EMPIRICAL PROGRESSION ON UNSEEN PATIENTS</div>
      <div class="title">From Morphology Baseline to <em>Wave 3.2</em></div>
    </div>
    <div class="meta">LEFT: MIT-BIH DS2_STRICT (21 UNSEEN PTS, 47,550 BEATS)<br/>RIGHT: EXTERNAL INCART (32 UNSEEN PTS, 175,806 BEATS, 257→360 HZ)</div>
  </div>
  <canvas id="c" width="1308" height="422"></canvas>
  <div class="foot">
    <span><b>LEFT</b> SAGE MCC &nbsp;·&nbsp; OCHRE S +P &nbsp;&nbsp;|&nbsp;&nbsp; <b>RIGHT</b> SLATE WAVE 2 &nbsp;·&nbsp; SAGE WAVE 3.1 &nbsp;·&nbsp; OCHRE WAVE 3.2 (RAW)</span>
    <span>ALL NUMBERS MEASURED ON STRICTLY PATIENT-DISJOINT HELD-OUT SETS</span>
  </div>
</div>
<script>
{BAYER_JS}
const canvas = document.getElementById('c');
const ctx = canvas.getContext('2d');
ctx.fillStyle = '#0C0E0D';
ctx.fillRect(0, 0, 1308, 422);

// Divider
ctx.strokeStyle = '#222623';
ctx.lineWidth = 1;
ctx.beginPath(); ctx.moveTo(682, 16); ctx.lineTo(682, 406); ctx.stroke();

// --- LEFT PANEL: MIT-BIH DS2_strict (MCC & S +P) ---
ctx.fillStyle = '#9BC7BA';
ctx.font = '500 11px "IBM Plex Mono", monospace';
ctx.fillText('A / MIT-BIH DS2_STRICT (21 UNSEEN PATIENTS)', 18, 30);

const leftData = [
  {{ label: 'v1 CNN',       sub: 'Morph only',     mcc: 0.290, sp: 0.008 }},
  {{ label: 'Wave 1',       sub: '+6 causal RR',   mcc: 0.591, sp: 0.156 }},
  {{ label: 'Wave 2',       sub: '+SVDB cross-db', mcc: 0.580, sp: 0.193 }},
  {{ label: 'Wave 3.1',     sub: '+Template ch',   mcc: 0.643, sp: 0.294 }},
  {{ label: 'Wave 3.2',     sub: '+31-beat TCN',   mcc: 0.689, sp: 0.410 }},
];

const lx0 = 148, lw = 490, ly0 = 58, rowH = 68;
// Vertical gridlines
[0.0, 0.2, 0.4, 0.6, 0.8].forEach(v => {{
  const gx = lx0 + (v / 0.8) * lw;
  ctx.strokeStyle = '#191D1A';
  ctx.beginPath(); ctx.moveTo(gx, 46); ctx.lineTo(gx, 392); ctx.stroke();
  ctx.fillStyle = '#6C726B';
  ctx.font = '400 10px "IBM Plex Mono", monospace';
  ctx.fillText(v.toFixed(1), gx - 8, 408);
}});

leftData.forEach((d, i) => {{
  const y = ly0 + i * rowH;
  ctx.fillStyle = '#F2EEE6';
  ctx.font = '500 12.5px "IBM Plex Mono", monospace';
  ctx.fillText(d.label, 18, y + 18);
  ctx.fillStyle = '#7C827B';
  ctx.font = '400 10.5px "IBM Plex Mono", monospace';
  ctx.fillText(d.sub, 18, y + 36);

  // MCC bar (Sage dither)
  const wMcc = (d.mcc / 0.8) * lw;
  drawDitherRect(ctx, lx0, y + 4, wMcc, 18, '#5EA896', 0.35, 0.95, false, 2);
  ctx.strokeStyle = '#5EA896';
  ctx.strokeRect(lx0 + 0.5, y + 4.5, Math.max(1, wMcc - 1), 17);
  ctx.fillStyle = '#D7EFE8';
  ctx.font = '500 11px "IBM Plex Mono", monospace';
  ctx.fillText(`MCC ${{d.mcc.toFixed(3)}}`, lx0 + wMcc + 8, y + 17);

  // S +P bar (Ochre dither)
  const wSp = (d.sp / 0.8) * lw;
  drawDitherRect(ctx, lx0, y + 27, Math.max(4, wSp), 18, '#D49A4A', 0.35, 0.95, false, 2);
  ctx.strokeStyle = '#D49A4A';
  ctx.strokeRect(lx0 + 0.5, y + 27.5, Math.max(4, wSp - 1), 17);
  ctx.fillStyle = '#F2D6A7';
  ctx.fillText(`S +P ${{(d.sp * 100).toFixed(1)}}%`, lx0 + Math.max(4, wSp) + 8, y + 40);
}});

// --- RIGHT PANEL: External INCART (32 unseen patients) ---
ctx.fillStyle = '#D49A4A';
ctx.font = '500 11px "IBM Plex Mono", monospace';
ctx.fillText('B / EXTERNAL INCART (32 UNSEEN PATIENTS, 175,806 BEATS)', 708, 30);

const metrics = [
  {{ name: 'Accuracy',   w2: 0.874, w31: 0.922, w32: 0.941, fmt: v => (v*100).toFixed(1)+'%' }},
  {{ name: 'MCC',        w2: 0.637, w31: 0.732, w32: 0.785, fmt: v => v.toFixed(3) }},
  {{ name: 'V +P',       w2: 0.636, w31: 0.900, w32: 0.878, fmt: v => (v*100).toFixed(1)+'%' }},
  {{ name: 'S +P',       w2: 0.160, w31: 0.246, w32: 0.220, fmt: v => (v*100).toFixed(1)+'%' }},
];

const rx0 = 730, rw = 540, ry0 = 66, rbase = 356, rH = rbase - ry0;
// Horizontal gridlines
[0.0, 0.25, 0.50, 0.75, 1.0].forEach(v => {{
  const gy = rbase - v * rH;
  ctx.strokeStyle = '#191D1A';
  ctx.beginPath(); ctx.moveTo(rx0, gy); ctx.lineTo(rx0 + rw, gy); ctx.stroke();
  ctx.fillStyle = '#6C726B';
  ctx.font = '400 10px "IBM Plex Mono", monospace';
  ctx.fillText(Math.round(v*100) + '%', 698, gy + 3);
}});

// Legend
const leg = [
  {{ label: 'Wave 2',   col: '#6C726B' }},
  {{ label: 'Wave 3.1', col: '#5EA896' }},
  {{ label: 'Wave 3.2 (raw)', col: '#D49A4A' }},
];
leg.forEach((l, i) => {{
  const lx = 730 + i * 150;
  drawDitherRect(ctx, lx, 44, 14, 10, l.col, 0.85, 0.85, false, 2);
  ctx.fillStyle = '#C6CCC4';
  ctx.font = '400 10.5px "IBM Plex Mono", monospace';
  ctx.fillText(l.label, lx + 20, 53);
}});

const groupW = rw / metrics.length;
const barW = 30, gap = 8;
metrics.forEach((m, gi) => {{
  const gx = rx0 + gi * groupW + 18;
  const vals = [
    {{ v: m.w2,  col: '#6C726B', txt: '#9BA19A' }},
    {{ v: m.w31, col: '#5EA896', txt: '#BBE2D6' }},
    {{ v: m.w32, col: '#D49A4A', txt: '#F2D6A7' }},
  ];
  vals.forEach((b, bi) => {{
    const bx = gx + bi * (barW + gap);
    const bh = b.v * rH;
    const by = rbase - bh;
    drawDitherRect(ctx, bx, by, barW, bh, b.col, 0.95, 0.30, true, 2);
    ctx.strokeStyle = b.col;
    ctx.strokeRect(bx + 0.5, by + 0.5, barW - 1, bh - 1);
    ctx.fillStyle = b.txt;
    ctx.font = '500 9.5px "IBM Plex Mono", monospace';
    ctx.fillText(m.fmt(b.v), bx - 2, by - 7);
  }});
  ctx.fillStyle = '#F2EEE6';
  ctx.font = '500 12px "IBM Plex Mono", monospace';
  ctx.fillText(m.name, gx + 14, rbase + 24);
}});
</script>
</body></html>"""


def build_sfp_audit_html(spec: dict[str, object]) -> str:
    spec_json = json.dumps(spec)
    return f"""<!doctype html>
<html><head><meta charset="utf-8"/>
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=Instrument+Serif:ital@0;1&family=Inter:wght@400;500&display=swap" rel="stylesheet"/>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{ width: 1400px; height: 540px; overflow: hidden; background: #0A0B0A; color: #ECE8DF; -webkit-font-smoothing: antialiased; }}
  .plate {{ width: 1400px; height: 540px; padding: 34px 46px 26px; display: flex; flex-direction: column; justify-content: space-between; border: 1px solid #222623; }}
  .top {{ display: flex; justify-content: space-between; align-items: baseline; border-bottom: 1px solid #222623; padding-bottom: 14px; }}
  .kicker {{ font-family: 'IBM Plex Mono', monospace; font-size: 11px; letter-spacing: 0.16em; text-transform: uppercase; color: #8E948D; }}
  .title {{ font-family: 'Instrument Serif', Georgia, serif; font-size: 38px; font-weight: 400; color: #F2EEE6; margin-top: 4px; }}
  .title em {{ font-style: italic; color: #E28779; }}
  .meta {{ font-family: 'IBM Plex Mono', monospace; font-size: 11px; color: #7C827B; text-align: right; line-height: 1.6; }}
  canvas {{ display: block; width: 1308px; height: 356px; }}
  .foot {{ display: flex; justify-content: space-between; font-family: 'IBM Plex Mono', monospace; font-size: 11px; color: #7C827B; border-top: 1px solid #1C201D; padding-top: 12px; }}
  .foot b {{ color: #ECE8DF; font-weight: 500; }}
</style></head>
<body>
<div class="plate">
  <div class="top">
    <div>
      <div class="kicker">FIG. 03 &nbsp;·&nbsp; EXPLAIN THE NUMBER: CAUSAL S FALSE-POSITIVE AUDIT</div>
      <div class="title">How Wave 3.1 <em>&amp;</em> Wave 3.2 Cut S False Alarms</div>
    </div>
    <div class="meta">MIT-BIH DS2_STRICT TOTAL S FALSE POSITIVES:<br/>WAVE 1: 1,494 &nbsp;→&nbsp; WAVE 3.1: 1,345 &nbsp;→&nbsp; WAVE 3.2: 947 (-36.6%)</div>
  </div>
  <canvas id="c" width="1308" height="356"></canvas>
  <div class="foot">
    <span><b>WAVE 3.1 TEMPLATE</b> WIPED LBBB REC 111 &amp; RBBB REC 212 OFF TOP-8 FP LIST AND CUT V→S 72%</span>
    <span><b>WAVE 3.2 TCN</b> CUT REC 113 SINUS ARRHYTHMIA FPs 93.6% (249→16)</span>
  </div>
</div>
<script>
const SPEC = {spec_json};
{BAYER_JS}
const canvas = document.getElementById('c');
const ctx = canvas.getContext('2d');
ctx.fillStyle = '#0C0E0D';
ctx.fillRect(0, 0, 1308, 356);

ctx.strokeStyle = '#222623';
ctx.beginPath(); ctx.moveTo(760, 14); ctx.lineTo(760, 342); ctx.stroke();

// LEFT: Horizontal grouped dither bars for top S FP error sources
ctx.fillStyle = '#E28779';
ctx.font = '500 11px "IBM Plex Mono", monospace';
ctx.fillText('A / S FALSE POSITIVES BY MEASURED FAILURE MODE (MIT-BIH DS2_STRICT)', 18, 28);

const leg = [
  {{ label: 'Wave 1 (RR only)', col: '#D45B4B' }},
  {{ label: 'Wave 3.1 (+Template)', col: '#5EA896' }},
  {{ label: 'Wave 3.2 (+31-beat TCN)', col: '#D49A4A' }},
];
leg.forEach((l, i) => {{
  const lx = 18 + i * 215;
  drawDitherRect(ctx, lx, 40, 14, 10, l.col, 0.85, 0.85, false, 2);
  ctx.fillStyle = '#C6CCC4';
  ctx.font = '400 10.5px "IBM Plex Mono", monospace';
  ctx.fillText(l.label, lx + 20, 49);
}});

const rows = [
  {{ name: 'Rec 111 (LBBB N)',  w1: 486, w31: 12,  w32: 8,   note: 'Wiped out by 3.1' }},
  {{ name: 'True V -> S',       w1: 358, w31: 100, w32: 157, note: '-72% in 3.1' }},
  {{ name: 'Rec 212 (RBBB N)',  w1: 182, w31: 10,  w32: 6,   note: 'Wiped out by 3.1' }},
  {{ name: 'Rec 113 (Sinus)',   w1: 103, w31: 249, w32: 16,  note: '-93.6% in 3.2 TCN' }},
];

const x0 = 178, maxW = 470, maxV = 500, yStart = 74, step = 68;
rows.forEach((r, idx) => {{
  const y = yStart + idx * step;
  ctx.fillStyle = '#F2EEE6';
  ctx.font = '500 12px "IBM Plex Mono", monospace';
  ctx.fillText(r.name, 18, y + 22);
  ctx.fillStyle = '#7C827B';
  ctx.font = '400 10px "IBM Plex Mono", monospace';
  ctx.fillText(r.note, 18, y + 40);

  const items = [
    {{ v: r.w1,  col: '#D45B4B', txt: '#F0A499', lbl: String(r.w1) }},
    {{ v: r.w31, col: '#5EA896', txt: '#BBE2D6', lbl: r.w31 <= 15 ? '<16' : String(r.w31) }},
    {{ v: r.w32, col: '#D49A4A', txt: '#F2D6A7', lbl: r.w32 <= 15 ? '<16' : String(r.w32) }},
  ];
  items.forEach((it, bi) => {{
    const by = y + bi * 16;
    const bw = Math.max(4, (it.v / maxV) * maxW);
    drawDitherRect(ctx, x0, by, bw, 12, it.col, 0.4, 0.95, false, 2);
    ctx.strokeStyle = it.col;
    ctx.strokeRect(x0 + 0.5, by + 0.5, bw - 1, 11);
    ctx.fillStyle = it.txt;
    ctx.font = '500 10px "IBM Plex Mono", monospace';
    ctx.fillText(it.lbl, x0 + bw + 8, by + 10);
  }});
}});

// RIGHT: Real Rec 111 LBBB vs Rec 228 PVC causal residuals
ctx.fillStyle = '#5EA896';
ctx.font = '500 11px "IBM Plex Mono", monospace';
ctx.fillText('B / WHY TEMPLATE SUBTRACTION WORKS (REAL HELD-OUT BEATS)', 784, 28);

// Box 1: Rec 111 LBBB residual
ctx.fillStyle = '#111412';
ctx.fillRect(784, 46, 504, 136);
ctx.strokeStyle = '#262B27';
ctx.strokeRect(784.5, 46.5, 503, 135);
ctx.fillStyle = '#5EA896';
ctx.font = '500 10.5px "IBM Plex Mono", monospace';
ctx.fillText(`REC 111 LBBB (TRUE N)  ·  CORR=${{SPEC.corr111}}  QRS_RMS=${{SPEC.qrs111}}`, 800, 68);
drawDitherWave(ctx, SPEC.res111, 800, 80, 472, 86, '#5EA896', 'rgba(94,168,150,0.55)', 2);

// Box 2: Rec 228 PVC residual
ctx.fillStyle = '#111412';
ctx.fillRect(784, 200, 504, 136);
ctx.strokeStyle = '#262B27';
ctx.strokeRect(784.5, 200.5, 503, 135);
ctx.fillStyle = '#D45B4B';
ctx.font = '500 10.5px "IBM Plex Mono", monospace';
ctx.fillText(`REC 228 PVC (TRUE V)  ·  CORR=${{SPEC.corr228}}  QRS_RMS=${{SPEC.qrs228}}`, 800, 222);
drawDitherWave(ctx, SPEC.res228, 800, 234, 472, 86, '#D45B4B', 'rgba(212,91,75,0.55)', 2);
</script>
</body></html>"""


def main() -> None:
    spec = extract_specimen_waveforms()
    out_dir = Path("docs/figures")
    render_html_to_png(build_architecture_html(spec), out_dir / "wave3_architecture_dither.png", 1400, 560)
    render_html_to_png(build_progression_html(), out_dir / "wave3_progression_dither.png", 1400, 610)
    render_html_to_png(build_sfp_audit_html(spec), out_dir / "wave3_sfp_audit_dither.png", 1400, 540)
    print("Rendered 3 Wave 3 Bayer 8x8 dithered plates to docs/figures/")


if __name__ == "__main__":
    main()
