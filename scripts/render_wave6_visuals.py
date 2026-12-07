"""Render the Wave 6 Swiss-editorial Bayer 8x8 dithered plates via headless Chrome.

Plates under docs/figures/:
  1. w6_detection_dither.png   - The Axis Problem: causal multi-lead detection reformation
  2. w6_engine_dither.png      - The dependency-free C++ streaming engine
  3. w6_sphygmosnet_dither.png - SphygmosNet architecture & empirical screen (data-driven)
"""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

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
  body { background: #0B0D0F; color: #EAE7DF; font-family: 'IBM Plex Mono', monospace; overflow: hidden; }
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
  bg: '#0B0D0F', panel: '#111417', line: '#23282E', ink: '#EAE7DF',
  muted: '#8D939A', dim: '#585E66',
  sage: [107, 166, 142], amber: [212, 154, 74], slate: [123, 158, 196],
  rose: [199, 107, 107], chalk: [214, 210, 200], plum: [162, 138, 186],
};

function rgbStr(rgb, a=1) { return `rgba(${rgb[0]},${rgb[1]},${rgb[2]},${a})`; }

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
  ctx.strokeStyle = '#262C33';
  ctx.lineWidth = 1;
  ctx.strokeRect(18.5, 18.5, W - 37, H - 37);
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


# --------------------------------------------------------------------------------------
# PLATE I — The Axis Problem: causal multi-lead detection reformation
# --------------------------------------------------------------------------------------

def build_plate_detection() -> str:
    W, H = 1280, 760

    # measured numbers (artifacts/qrs_failure_analysis.json + multilead_qrs_benchmark.json)
    fail_records = [
        # rec, leadII recall, best-lead recall
        ("I05", 29, 100), ("I10", 33, 100), ("I17", 31, 100), ("I57", 34, 100), ("I40", 55, 100),
    ]
    before_after = [
        # db, v1 recall, v1 prec, v2 recall, v2 prec, note
        ("INCART (75 rec)", 93.2, 98.5, 98.6, 98.8, "257 Hz · 12 leads"),
        ("MIT-BIH excl. paced", 93.1, 96.5, 95.4, 99.6, "EC57 AAMI basis"),
        ("EDB (2h records)", None, None, 99.7, 99.8, "250 Hz · exploratory"),
    ]
    union_gains = [
        ("201", 74, 93), ("114", 84, 99), ("I14", 69, 100), ("I02", 92, 100),
    ]

    data_js = json.dumps({"fail": fail_records, "ba": before_after, "union": union_gains})
    return f"""{COMMON_HEAD}
<canvas id="c" width="{W*2}" height="{H*2}" style="width:{W}px;height:{H}px;"></canvas>
<script>
{BAYER_JS}
const DATA = {data_js};
document.fonts.ready.then(() => {{
  const ctx = document.getElementById('c').getContext('2d');
  ctx.scale(2, 2);
  const W = {W}, H = {H};
  drawFrame(ctx, W, H, 'W6-I', 'STRICTLY CAUSAL MULTI-LEAD QRS DETECTION', 'The Axis Problem',
    'Lead II is axis-dependent: on the patients who need detection most, it sees almost nothing.',
    'measured on 123+90 full-length records · failure analysis + rejection of noise guards documented', 'WAVE 6.4 · EMPIRICAL');

  // ---------- LEFT: the failure evidence ----------
  const lx = 54, ly = 158, lw = 380, lh = 300;
  ctx.fillStyle = PAL.panel;
  ctx.fillRect(lx, ly, lw, lh);
  ctx.strokeStyle = PAL.line; ctx.strokeRect(lx + 0.5, ly + 0.5, lw - 1, lh - 1);
  ctx.fillStyle = PAL.muted;
  ctx.font = '500 11px "IBM Plex Mono", monospace';
  ctx.fillText('01 · THE EVIDENCE — INCART WORST RECORDS', lx + 16, ly + 26);
  ctx.fillStyle = PAL.dim;
  ctx.font = '400 10px "IBM Plex Mono", monospace';
  ctx.fillText('recall on lead II (v1 pipeline) vs best precordial lead', lx + 16, ly + 42);

  const rowH = 44;
  DATA.fail.forEach((r, i) => {{
    const y = ly + 62 + i * rowH;
    ctx.fillStyle = PAL.ink;
    ctx.font = '500 11px "IBM Plex Mono", monospace';
    ctx.fillText(r[0], lx + 16, y + 14);
    // lead II bar (rose)
    const w1 = (r[1] / 100) * 200;
    drawDitherHBar(ctx, lx + 64, y, Math.max(w1, 2), 12, PAL.rose);
    // best lead bar (sage)
    const w2 = (r[2] / 100) * 200;
    drawDitherHBar(ctx, lx + 64, y + 16, Math.max(w2, 2), 12, PAL.sage);
    ctx.fillStyle = PAL.muted;
    ctx.font = '400 9.5px "IBM Plex Mono", monospace';
    ctx.fillText(r[1] + '%', lx + 64 + 206, y + 10);
    ctx.fillText(r[2] + '%', lx + 64 + 206, y + 26);
  }});
  ctx.fillStyle = rgbStr(PAL.rose, 0.9);
  ctx.fillText('LEAD II', lx + 16, ly + 62 + 5 * rowH + 8);
  ctx.fillStyle = rgbStr(PAL.sage, 0.9);
  ctx.fillText('BEST V-LEAD', lx + 90, ly + 62 + 5 * rowH + 8);

  // ---------- MIDDLE: the causal mechanism ----------
  const mx = 458, my = 158, mw = 420, mh = 300;
  ctx.fillStyle = PAL.panel;
  ctx.fillRect(mx, my, mw, mh);
  ctx.strokeStyle = PAL.line; ctx.strokeRect(mx + 0.5, my + 0.5, mw - 1, mh - 1);
  ctx.fillStyle = PAL.muted;
  ctx.font = '500 11px "IBM Plex Mono", monospace';
  ctx.fillText('02 · THE MECHANISM — ZERO DEAD TIME', mx + 16, my + 26);

  // warmup window diagram
  const wx = mx + 24, wy = my + 52, ww = mw - 48, wh = 54;
  drawDitherRect(ctx, wx, wy, 100, wh, PAL.amber, 0.55, 0.3, 2);
  drawDitherRect(ctx, wx + 100, wy, ww - 100, wh, PAL.slate, 0.28, 0.12, 2);
  ctx.fillStyle = '#0B0D0F';
  ctx.font = '600 10px "IBM Plex Mono", monospace';
  ctx.fillText('3 s warm-up', wx + 8, wy + 20);
  ctx.font = '500 8.5px "IBM Plex Mono", monospace';
  ctx.fillText('lead scoring reads ONLY this window', wx + 8, wy + 38);
  ctx.fillStyle = PAL.muted;
  ctx.font = '400 10px "IBM Plex Mono", monospace';
  ctx.fillText('detections emitted (prefix-invariant)', wx + 116, wy + 22);
  // timeline arrow
  ctx.strokeStyle = PAL.dim;
  ctx.beginPath(); ctx.moveTo(wx, wy + wh + 10); ctx.lineTo(wx + ww, wy + wh + 10); ctx.stroke();
  ctx.fillStyle = PAL.dim;
  ctx.fillText('t = 0', wx, wy + wh + 24);
  ctx.fillText('t = 3 s', wx + 92, wy + wh + 24);
  ctx.fillText('t →', wx + ww - 24, wy + wh + 24);

  // regpeaks scoring + search-back notes
  const notes = [
    ['REGPEAKS LEAD SCORE', 'count of above-p90 MWI peaks x interval regularity (cv<1).', 'noise spikes are peaky but aperiodic — rejects noisy leads'],
    ['SEARCH-BACK', 'effective threshold halves after 1.66x median RR with no detection.', '228: recall 29->81% · catches amplitude-modulated beats'],
    ['REJECTED: noise guards', 'npki-ratio guards destroy recall before helping precision,', 'artifact FPs are LARGE-amplitude — discrimination is the classifiers job'],
  ];
  notes.forEach((n, i) => {{
    const y = my + 158 + i * 46;
    ctx.fillStyle = rgbStr(PAL.sage, 0.95);
    ctx.font = '600 10px "IBM Plex Mono", monospace';
    ctx.fillText(n[0], mx + 24, y);
    ctx.fillStyle = PAL.chalk;
    ctx.font = '400 10px "IBM Plex Mono", monospace';
    ctx.fillText(n[1], mx + 24, y + 15);
    ctx.fillStyle = PAL.dim;
    ctx.fillText(n[2], mx + 24, y + 29);
  }});

  // ---------- RIGHT: measured outcomes ----------
  const rx = 902, ry = 158, rw = 330, rh = 300;
  ctx.fillStyle = PAL.panel;
  ctx.fillRect(rx, ry, rw, rh);
  ctx.strokeStyle = PAL.line; ctx.strokeRect(rx + 0.5, ry + 0.5, rw - 1, rh - 1);
  ctx.fillStyle = PAL.muted;
  ctx.font = '500 11px "IBM Plex Mono", monospace';
  ctx.fillText('03 · MEASURED — FULL DATABASES', rx + 16, ry + 26);

  DATA.ba.forEach((row, i) => {{
    const y = ry + 52 + i * 74;
    ctx.fillStyle = PAL.ink;
    ctx.font = '500 11px "IBM Plex Mono", monospace';
    ctx.fillText(row[0], rx + 16, y);
    ctx.fillStyle = PAL.dim;
    ctx.font = '400 9.5px "IBM Plex Mono", monospace';
    ctx.fillText(row[5], rx + 16, y + 13);
    if (row[1] !== null) {{
      ctx.fillStyle = rgbStr(PAL.rose, 0.85);
      ctx.fillText('v1  R ' + row[1].toFixed(1) + '  P ' + row[2].toFixed(1), rx + 16, y + 32);
    }} else {{
      ctx.fillStyle = PAL.dim;
      ctx.fillText('v1  — not previously evaluated end-to-end', rx + 16, y + 32);
    }}
    ctx.fillStyle = rgbStr(PAL.sage, 0.95);
    ctx.font = '600 11px "IBM Plex Mono", monospace';
    ctx.fillText('v2  R ' + row[3].toFixed(1) + '  P ' + row[4].toFixed(1), rx + 16, y + 48);
  }});

  // ---------- BOTTOM BAND: union detection ----------
  const bx = 54, by = 486, bw = W - 108, bh = 200;
  ctx.fillStyle = PAL.panel;
  ctx.fillRect(bx, by, bw, bh);
  ctx.strokeStyle = PAL.line; ctx.strokeRect(bx + 0.5, by + 0.5, bw - 1, bh - 1);
  ctx.fillStyle = PAL.muted;
  ctx.font = '500 11px "IBM Plex Mono", monospace';
  ctx.fillText('04 · UNION DETECTION — FIRST-WINS CAUSAL MERGE OF TOP-2 LEADS', bx + 16, by + 26);
  ctx.fillStyle = PAL.dim;
  ctx.font = '400 10px "IBM Plex Mono", monospace';
  ctx.fillText('single-lead precision is 99-100% on most records, so the union imports little noise while recovering amplitude-modulated misses.', bx + 16, by + 42);
  ctx.fillText('precision cost concentrates on noise-spike records — end-to-end tradeoff arbitrated by joint evaluation, not detector-side rules.', bx + 16, by + 56);

  DATA.union.forEach((u, i) => {{
    const x = bx + 40 + i * 280;
    const y = by + 84;
    ctx.fillStyle = PAL.ink;
    ctx.font = '500 12px "IBM Plex Mono", monospace';
    ctx.fillText('rec ' + u[0], x, y);
    ctx.fillStyle = rgbStr(PAL.rose, 0.9);
    ctx.font = '400 22px "Instrument Serif", serif';
    ctx.fillText(u[1] + '%', x, y + 36);
    ctx.fillStyle = PAL.dim;
    ctx.font = '400 11px "IBM Plex Mono", monospace';
    ctx.fillText('→', x + 62, y + 32);
    ctx.fillStyle = rgbStr(PAL.sage, 0.95);
    ctx.font = '400 30px "Instrument Serif", serif';
    ctx.fillText(u[2] + '%', x + 88, y + 38);
    ctx.fillStyle = PAL.dim;
    ctx.font = '400 9.5px "IBM Plex Mono", monospace';
    ctx.fillText('recall: single → union', x, y + 60);
  }});

  // exact parity box
  ctx.fillStyle = rgbStr(PAL.plum, 0.95);
  ctx.font = '500 10.5px "IBM Plex Mono", monospace';
  ctx.fillText('C++ PORT EXACT: 2592/2592 peaks on rec 200 · 1891/1891 on rec 201 · identical lead scores', bx + 16, by + 174);
}});
</script>
</body></html>"""


# --------------------------------------------------------------------------------------
# PLATE II — The dependency-free C++ streaming engine
# --------------------------------------------------------------------------------------

def build_plate_engine() -> str:
    W, H = 1280, 720
    pipeline = [
        {"tag": "WFDB", "sub": "fmt 212/16", "rgb": "slate"},
        {"tag": "RESAMPLE", "sub": "causal linear", "rgb": "slate"},
        {"tag": "SOSFILT", "sub": "exact scipy zi", "rgb": "slate"},
        {"tag": "QRS v2", "sub": "multi-lead causal", "rgb": "amber"},
        {"tag": "FEATURES", "sub": "108-win + 7 aux", "rgb": "amber"},
        {"tag": "OP-TAPE", "sub": "im2col+sgemm", "rgb": "sage"},
        {"tag": "CLASS", "sub": "N·S·V·F / beat", "rgb": "sage"},
    ]
    latency = [
        ("QRS decision p95", 75.0, "rose"),
        ("resample buffer (257Hz)", 3.9, "amber"),
        ("inference p95", 0.3, "sage"),
    ]
    data_js = json.dumps({"pipeline": pipeline, "latency": latency})
    return f"""{COMMON_HEAD}
<canvas id="c" width="{W*2}" height="{H*2}" style="width:{W}px;height:{H}px;"></canvas>
<script>
{BAYER_JS}
const DATA = {data_js};
document.fonts.ready.then(() => {{
  const ctx = document.getElementById('c').getContext('2d');
  ctx.scale(2, 2);
  const W = {W}, H = {H};
  drawFrame(ctx, W, H, 'W6-II', 'DEPENDENCY-FREE C++20 · ZERO DEPLOYMENT DEPS', 'The Engine',
    'The entire causal chain — signal in, per-beat diagnoses out — in portable C++, numerically exact vs the Python reference.',
    'no pytorch · no numpy · no scipy · op-tape interpreter + Accelerate/OpenBLAS-free fallback', 'WAVE 6.2 · MEASURED');

  // ---------- pipeline diagram ----------
  const px = 54, py = 162, pw = W - 108, ph = 128;
  ctx.fillStyle = PAL.panel;
  ctx.fillRect(px, py, pw, ph);
  ctx.strokeStyle = PAL.line; ctx.strokeRect(px + 0.5, py + 0.5, pw - 1, ph - 1);
  const n = DATA.pipeline.length;
  const bw = (pw - 60) / n - 12;
  DATA.pipeline.forEach((stage, i) => {{
    const x = px + 30 + i * ((pw - 60) / n);
    const rgb = PAL[stage.rgb];
    drawDitherRect(ctx, x, py + 26, bw, 56, rgb, 0.42, 0.22, 2);
    ctx.fillStyle = 'rgba(11,13,15,0.72)';
    ctx.fillRect(x + 4, py + 34, bw - 8, 40);
    ctx.fillStyle = rgbStr(rgb, 1.0);
    ctx.font = '600 10.5px "IBM Plex Mono", monospace';
    ctx.fillText(stage.tag, x + 8, py + 50);
    ctx.fillStyle = PAL.chalk;
    ctx.font = '400 9px "IBM Plex Mono", monospace';
    ctx.fillText(stage.sub, x + 8, py + 66);
    if (i < n - 1) {{
      ctx.fillStyle = PAL.dim;
      ctx.font = '400 13px monospace';
      ctx.fillText('→', x + bw + 3, py + 58);
    }}
  }});
  ctx.fillStyle = PAL.muted;
  ctx.font = '400 10px "IBM Plex Mono", monospace';
  ctx.fillText('every stage strictly causal — each decision at time t reads only samples x[0..t], prefix-invariance tested at 7 cutoffs', px + 30, py + 108);

  // ---------- LEFT: throughput numbers ----------
  const lx = 54, ly = 318, lw = 560, lh = 330;
  ctx.fillStyle = PAL.panel;
  ctx.fillRect(lx, ly, lw, lh);
  ctx.strokeStyle = PAL.line; ctx.strokeRect(lx + 0.5, ly + 0.5, lw - 1, lh - 1);
  ctx.fillStyle = PAL.muted;
  ctx.font = '500 11px "IBM Plex Mono", monospace';
  ctx.fillText('THROUGHPUT — MEASURED, SINGLE THREAD, APPLE M4', lx + 16, ly + 26);

  const kpis = [
    ['2,090×', 'realtime — full 30-min MIT-BIH record in 861 ms'],
    ['1,794×', 'realtime — 12-lead 30-min INCART record in 1.0 s'],
    ['0.282 ms', 'mean per-beat SphygmosNet-1M inference (p95 0.296)'],
    ['2.25×', 'faster than PyTorch CPU single-thread (0.855 ms → 0.38 ms)'],
  ];
  kpis.forEach((k, i) => {{
    const y = ly + 60 + i * 62;
    ctx.fillStyle = rgbStr(PAL.sage, 0.95);
    ctx.font = '400 30px "Instrument Serif", serif';
    ctx.fillText(k[0], lx + 20, y + 24);
    ctx.fillStyle = PAL.muted;
    ctx.font = '400 10.5px "IBM Plex Mono", monospace';
    ctx.fillText(k[1], lx + 20 + 150, y + 22);
  }});

  ctx.fillStyle = rgbStr(PAL.plum, 0.95);
  ctx.font = '500 10.5px "IBM Plex Mono", monospace';
  ctx.fillText('NUMERIC PARITY: end-to-end probs match python 5.24e-07 · inference-only diff 3e-8', lx + 16, ly + lh - 18);

  // ---------- RIGHT: latency budget ----------
  const rx = 640, ry = 318, rw = 586, rh = 330;
  ctx.fillStyle = PAL.panel;
  ctx.fillRect(rx, ry, rw, rh);
  ctx.strokeStyle = PAL.line; ctx.strokeRect(rx + 0.5, ry + 0.5, rw - 1, rh - 1);
  ctx.fillStyle = PAL.muted;
  ctx.font = '500 11px "IBM Plex Mono", monospace';
  ctx.fillText('END-TO-END DECISION LATENCY BUDGET (p95)', rx + 16, ry + 26);
  ctx.fillStyle = PAL.dim;
  ctx.font = '400 10px "IBM Plex Mono", monospace';
  ctx.fillText('raw sample → detection decision → classification, worst-case 257 Hz input', rx + 16, ry + 42);

  // stacked horizontal bar
  const barX = rx + 24, barY = ry + 72, barW = rw - 48, barH = 44;
  let acc = 0;
  const total = 79.0;
  DATA.latency.forEach(seg => {{
    const w = (seg[1] / total) * barW;
    drawDitherRect(ctx, barX + acc, barY, Math.max(w, 3), barH, PAL[seg[2]], 0.85, 0.55, 2);
    acc += w;
  }});
  ctx.fillStyle = PAL.ink;
  ctx.font = '400 9.5px "IBM Plex Mono", monospace';
  ctx.fillText(DATA.latency[0][0] + '  ' + DATA.latency[0][1] + ' ms', barX + 4, barY + barH + 16);
  ctx.fillStyle = rgbStr(PAL.amber, 0.95);
  ctx.fillText(DATA.latency[1][0] + '  ' + DATA.latency[1][1] + ' ms', barX + 200, barY + barH + 16);
  ctx.fillStyle = rgbStr(PAL.sage, 0.95);
  ctx.fillText(DATA.latency[2][0] + '  ' + DATA.latency[2][1] + ' ms', barX + 420, barY + barH + 16);
  ctx.fillStyle = rgbStr(PAL.sage, 0.95);
  ctx.font = '400 34px "Instrument Serif", serif';
  ctx.fillText('79 ms', barX, barY + barH + 72);
  ctx.fillStyle = PAL.muted;
  ctx.font = '400 10.5px "IBM Plex Mono", monospace';
  ctx.fillText('end-to-end p95 from raw input sample to classified beat —', barX + 108, barY + barH + 62);
  ctx.fillText('inside one normal RR interval by an order of magnitude', barX + 108, barY + barH + 77);

  // engines comparison mini-table
  const cmp = [
    ['PyTorch CPU (4 threads)', '2.26 ms', 'rose'],
    ['PyTorch CPU (1 thread)', '0.855 ms', 'amber'],
    ['C++ op-tape (scalar erf)', '0.50 ms', 'slate'],
    ['C++ op-tape (vec erf + sgemm)', '0.282 ms', 'sage'],
  ];
  ctx.fillStyle = PAL.muted;
  ctx.font = '500 10px "IBM Plex Mono", monospace';
  ctx.fillText('INFERENCE EVOLUTION — SAME MODEL, SAME MACHINE', rx + 24, ry + 240);
  cmp.forEach((row, i) => {{
    const y = ry + 258 + i * 17;
    ctx.fillStyle = PAL.chalk;
    ctx.font = '400 10px "IBM Plex Mono", monospace';
    ctx.fillText(row[0], rx + 24, y);
    ctx.fillStyle = rgbStr(PAL[row[2]], 0.95);
    ctx.fillText(row[1], rx + 300, y);
  }});
}});
</script>
</body></html>"""


# --------------------------------------------------------------------------------------
# PLATE III — SphygmosNet architecture & empirical screen
# --------------------------------------------------------------------------------------

def build_plate_sphygmosnet(screen_results: list[dict] | None = None) -> str:
    W, H = 1280, 720
    if screen_results is None:
        screen_results = [
            {"name": "canonical", "f1": 0.7508, "params": "1,043,506", "winner": True},
            {"name": "widek5", "f1": 0.7371, "params": "1,153,444", "winner": False},
            {"name": "deepnarrow", "f1": 0.7095, "params": "818,427", "winner": False},
            {"name": "control_cnn (9.5k)", "f1": 0.6551, "params": "9,466", "winner": False},
        ]
    stages = [
        {"w": 64, "depth": 2, "dil": "1·2", "len": 256},
        {"w": 96, "depth": 3, "dil": "1·2·4", "len": 128},
        {"w": 128, "depth": 3, "dil": "1·2·4", "len": 64},
        {"w": 160, "depth": 2, "dil": "1·2", "len": 32},
    ]
    data_js = json.dumps({"screen": screen_results, "stages": stages})
    return f"""{COMMON_HEAD}
<canvas id="c" width="{W*2}" height="{H*2}" style="width:{W}px;height:{H}px;"></canvas>
<script>
{BAYER_JS}
const DATA = {data_js};
document.fonts.ready.then(() => {{
  const ctx = document.getElementById('c').getContext('2d');
  ctx.scale(2, 2);
  const W = {W}, H = {H};
  drawFrame(ctx, W, H, 'W6-III', 'SPHYGMOSNET · ΣΦΥΓΜΟΣ · 1,043,506 PARAMETERS', 'The Model',
    'Multi-scale dilated residual 1D CNN with squeeze-excite and dual-pool readout — designed for the strict-causal streaming contract from day one.',
    'canonical config: stem k=13 → stages (64,96,128,160) × depth (2,3,3,2), dilations up to x4 → receptive field covers full beat context', 'WAVE 6.1 · EMPIRICAL SCREEN');

  // ---------- architecture diagram ----------
  const ax = 54, ay = 162, aw = W - 108, ah = 240;
  ctx.fillStyle = PAL.panel;
  ctx.fillRect(ax, ay, aw, ah);
  ctx.strokeStyle = PAL.line; ctx.strokeRect(ax + 0.5, ay + 0.5, aw - 1, ah - 1);
  ctx.fillStyle = PAL.muted;
  ctx.font = '500 11px "IBM Plex Mono", monospace';
  ctx.fillText('01 · ARCHITECTURE — SAME BACKBONE FOR OFFLINE (256/9) AND STREAMING (108/7) CONTRACTS', ax + 16, ay + 24);

  // input
  drawDitherRect(ctx, ax + 24, ay + 56, 108, 100, PAL.slate, 0.4, 0.2, 2);
  ctx.fillStyle = 'rgba(11,13,15,0.72)';
  ctx.fillRect(ax + 28, ay + 74, 100, 64);
  ctx.fillStyle = rgbStr(PAL.slate, 1);
  ctx.font = '600 9.5px "IBM Plex Mono", monospace';
  ctx.fillText('INPUT 2ch', ax + 32, ay + 88);
  ctx.fillStyle = PAL.chalk;
  ctx.fillText('beat+resid', ax + 32, ay + 102);
  ctx.fillText('+ aux vec', ax + 32, ay + 130);

  // stem
  drawDitherRect(ctx, ax + 152, ay + 56, 88, 100, PAL.slate, 0.42, 0.22, 2);
  ctx.fillStyle = 'rgba(11,13,15,0.72)';
  ctx.fillRect(ax + 156, ay + 74, 80, 40);
  ctx.fillStyle = rgbStr(PAL.slate, 1);
  ctx.fillText('STEM', ax + 160, ay + 88);
  ctx.fillStyle = PAL.chalk;
  ctx.fillText('k=13 c=64', ax + 160, ay + 102);

  // stages
  DATA.stages.forEach((st, i) => {{
    const x = ax + 268 + i * 128;
    const rgb = [PAL.amber, PAL.amber, PAL.rose, PAL.rose][i];
    const hh = 100 - i * 8;
    drawDitherRect(ctx, x, ay + 56 + (100 - hh) / 2, 104, hh, rgb, 0.42, 0.22, 2);
    ctx.fillStyle = 'rgba(11,13,15,0.72)';
    ctx.fillRect(x + 4, ay + 56 + (100 - hh) / 2 + 8, 96, hh - 16);
    ctx.fillStyle = rgbStr(rgb, 1);
    ctx.font = '600 9.5px "IBM Plex Mono", monospace';
    ctx.fillText('STAGE ' + (i + 1), x + 8, ay + 56 + (100 - hh) / 2 + 20);
    ctx.fillStyle = PAL.chalk;
    ctx.font = '400 8.5px "IBM Plex Mono", monospace';
    ctx.fillText('w=' + st.w + ' d=' + st.depth, x + 8, ay + 56 + (100 - hh) / 2 + 36);
    ctx.fillText('dil ' + st.dil, x + 8, ay + 56 + (100 - hh) / 2 + 50);
    ctx.fillText('len ' + st.len, x + 8, ay + 56 + (100 - hh) / 2 + 64);
  }});

  // head
  drawDitherRect(ctx, ax + 268 + 4 * 128 + 8, ay + 56, 120, 100, PAL.sage, 0.42, 0.22, 2);
  ctx.fillStyle = 'rgba(11,13,15,0.72)';
  ctx.fillRect(ax + 268 + 4 * 128 + 12, ay + 68, 112, 76);
  ctx.fillStyle = rgbStr(PAL.sage, 1);
  ctx.font = '600 9.5px "IBM Plex Mono", monospace';
  ctx.fillText('DUAL-POOL', ax + 268 + 4 * 128 + 16, ay + 82);
  ctx.fillStyle = PAL.chalk;
  ctx.fillText('avg+max', ax + 268 + 4 * 128 + 16, ay + 96);
  ctx.fillText('+aux emb 24', ax + 268 + 4 * 128 + 16, ay + 116);
  ctx.fillText('MLP → 4', ax + 268 + 4 * 128 + 16, ay + 132);

  ctx.fillStyle = PAL.muted;
  ctx.font = '400 10px "IBM Plex Mono", monospace';
  ctx.fillText('residual blocks: conv1-BN-GELU-conv2-BN-SE + skip → GELU · dilation grows inside each stage for multi-scale context without pooling cost', ax + 24, ay + 186);
  ctx.fillText('BN folded into convs at export — the deployed op-tape has no normalization state at all', ax + 24, ay + 204);
  ctx.fillText('aux pathway: affine+GELU embedding of RR/template scalars fused at the readout — morphology and rhythm never share a channel', ax + 24, ay + 222);

  // ---------- empirical screen table ----------
  const sx = 54, sy = 430, sw = 680, sh = 230;
  ctx.fillStyle = PAL.panel;
  ctx.fillRect(sx, sy, sw, sh);
  ctx.strokeStyle = PAL.line; ctx.strokeRect(sx + 0.5, sy + 0.5, sw - 1, sh - 1);
  ctx.fillStyle = PAL.muted;
  ctx.font = '500 11px "IBM Plex Mono", monospace';
  ctx.fillText('02 · PHASE-1 ARCHITECTURE SCREEN — VALIDATION MACRO F1 (40 EPOCHS, T4)', sx + 16, sy + 26);

  const maxF1 = 0.80;
  DATA.screen.forEach((row, i) => {{
    const y = sy + 56 + i * 42;
    ctx.fillStyle = row.winner ? rgbStr(PAL.sage, 0.95) : PAL.chalk;
    ctx.font = (row.winner ? '600' : '400') + ' 11px "IBM Plex Mono", monospace';
    ctx.fillText(row.name, sx + 16, y + 12);
    const w = (row.f1 / maxF1) * 380;
    drawDitherHBar(ctx, sx + 170, y, w, 16, row.winner ? PAL.sage : PAL.slate);
    ctx.fillStyle = PAL.ink;
    ctx.font = '400 11px "IBM Plex Mono", monospace';
    ctx.fillText(row.f1.toFixed(4), sx + 170 + w + 10, y + 12);
    ctx.fillStyle = PAL.dim;
    ctx.font = '400 9.5px "IBM Plex Mono", monospace';
    ctx.fillText(row.params + ' params', sx + 170 + w + 80, y + 12);
  }});
  ctx.fillStyle = rgbStr(PAL.amber, 0.95);
  ctx.font = '500 10.5px "IBM Plex Mono", monospace';
  ctx.fillText('canonical beats the 9.5k-param control by +0.096 macro F1 — capacity was the binding constraint', sx + 16, sy + 232 - 16);

  // ---------- right: why these design choices ----------
  const rx = 758, ry = 430, rw = 468, rh = 230;
  ctx.fillStyle = PAL.panel;
  ctx.fillRect(rx, ry, rw, rh);
  ctx.strokeStyle = PAL.line; ctx.strokeRect(rx + 0.5, ry + 0.5, rw - 1, rh - 1);
  ctx.fillStyle = PAL.muted;
  ctx.font = '500 11px "IBM Plex Mono", monospace';
  ctx.fillText('03 · DESIGN RATIONALE — EVERY CHOICE EMPIRICAL', rx + 16, ry + 26);
  const lines = [
    ['dilated residual stages', 'full beat context without losing sample resolution'],
    ['squeeze-excite per block', 'channel reweighting at ~1% param cost'],
    ['post-activation + BN fold', 'exact fold at export: zero runtime state, zero drift'],
    ['dual-pool readout', 'avg carries rhythm texture, max carries the QRS spike'],
    ['aux embedding, not concat', 'rhythm scalars never share a channel with morphology'],
    ['two contracts, one family', 'streaming 108/7 and offline 256/9 share the backbone'],
  ];
  lines.forEach((l, i) => {{
    const y = ry + 52 + i * 28;
    ctx.fillStyle = rgbStr(PAL.slate, 0.95);
    ctx.font = '600 10px "IBM Plex Mono", monospace';
    ctx.fillText(l[0], rx + 16, y);
    ctx.fillStyle = PAL.muted;
    ctx.font = '400 9.5px "IBM Plex Mono", monospace';
    ctx.fillText(l[1], rx + 16, y + 13);
  }});
}});
</script>
</body></html>"""


# --------------------------------------------------------------------------------------
# HERO — wave 6 banner
# --------------------------------------------------------------------------------------

def build_hero(ecg_trace: list[float]) -> str:
    W, H = 1280, 420
    data_js = json.dumps({"trace": ecg_trace})
    return f"""{COMMON_HEAD}
<canvas id="c" width="{W*2}" height="{H*2}" style="width:{W}px;height:{H}px;"></canvas>
<script>
{BAYER_JS}
const DATA = {data_js};
document.fonts.ready.then(() => {{
  const ctx = document.getElementById('c').getContext('2d');
  ctx.scale(2, 2);
  const W = {W}, H = {H};

  ctx.fillStyle = PAL.bg;
  ctx.fillRect(0, 0, W, H);
  drawDitherAmbient(ctx, W, H, 3);

  drawDitherRect(ctx, 44, 246, W - 88, 72, PAL.sage, 0.04, 0.14, 3, false);

  ctx.strokeStyle = '#262C33';
  ctx.lineWidth = 1;
  ctx.strokeRect(18.5, 18.5, W - 37, H - 37);

  ctx.fillStyle = PAL.muted;
  ctx.font = '500 11px "IBM Plex Mono", monospace';
  ctx.fillText('SPHYGMOSNET  ·  PATIENT-DISJOINT  ·  STRICT-CAUSAL  ·  DEPENDENCY-FREE C++', 44, 52);
  ctx.textAlign = 'right';
  ctx.fillStyle = rgbStr(PAL.sage, 0.95);
  ctx.fillText('WAVE 6 · EMPIRICAL', W - 44, 52);
  ctx.textAlign = 'left';

  ctx.fillStyle = PAL.ink;
  ctx.font = '400 54px "Instrument Serif", Georgia, serif';
  ctx.fillText('ECG Heartbeat Classifier', 44, 114);

  ctx.fillStyle = PAL.muted;
  ctx.font = '400 13px "IBM Plex Mono", monospace';
  ctx.fillText('A 1,043,506-param dilated residual CNN and a dependency-free C++ engine — every number measured on unseen patients, in unseen hospitals, end-to-end.', 44, 144);

  // Live MIT-BIH trace strip
  const tx = 44, ty = 178, tw = W - 88, th = 140;
  const tr = DATA.trace;
  const n = tr.length;
  let mn = Math.min(...tr), mx = Math.max(...tr);
  const span = Math.max(mx - mn, 1e-6);
  ctx.strokeStyle = 'rgba(234,231,223,0.92)';
  ctx.lineWidth = 1.4;
  ctx.beginPath();
  for (let i = 0; i < n; i++) {{
    const x = tx + (i / (n - 1)) * tw;
    const y = ty + th - ((tr[i] - mn) / span) * th;
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  }}
  ctx.stroke();
  // r-peak tick markers at thirds (visual rhythm)
  ctx.fillStyle = rgbStr(PAL.rose, 0.9);
  for (const frac of [0.335, 0.5, 0.665]) {{
    const x = tx + frac * tw;
    ctx.fillRect(x, ty - 6, 1.5, 8);
  }}

  // KPI strip
  const kpis = [
    ['1,043,506', 'params — dilated residual CNN'],
    ['2,090x', 'realtime — 30 min in 861 ms'],
    ['5.2e-07', 'numeric parity vs python'],
    ['0.282 ms', 'per-beat inference, 1 thread'],
    ['79 ms', 'end-to-end p95 decision latency'],
    ['98.6/98.8', 'INCART causal detection R/P'],
  ];
  const kw = (W - 88) / kpis.length;
  kpis.forEach((k, i) => {{
    const x = 44 + i * kw;
    ctx.fillStyle = rgbStr(PAL.sage, 0.95);
    ctx.font = '400 21px "Instrument Serif", serif';
    ctx.fillText(k[0], x, 386);
    ctx.fillStyle = PAL.dim;
    ctx.font = '400 9px "IBM Plex Mono", monospace';
    ctx.fillText(k[1], x, 402);
  }});
}});
</script>
</body></html>"""


def _sample_real_ecg_trace() -> list[float]:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    try:
        from render_v5_visuals import _sample_real_ecg_trace as sampler
        return sampler()
    except Exception:
        import math
        return [round(math.sin(v / 8.0), 4) for v in range(360)]


def main() -> None:
    plates = [
        (OUT_DIR / "w6_hero_dither.png", 1280, 420, build_hero(_sample_real_ecg_trace())),
        (OUT_DIR / "w6_detection_dither.png", 1280, 760, build_plate_detection()),
        (OUT_DIR / "w6_engine_dither.png", 1280, 720, build_plate_engine()),
        (OUT_DIR / "w6_sphygmosnet_dither.png", 1280, 720, build_plate_sphygmosnet()),
    ]
    for path, w, h, html in plates:
        render_html_to_png(html, w, h, path)
        print(f"rendered {path} ({path.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
