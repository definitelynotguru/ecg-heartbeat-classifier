"""Render Wave 4 Cross-Hospital Generalization plate in Swiss-editorial Bayer 8x8 dither via headless Chrome."""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

CHROME_BIN = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
OUT_PATH = Path("docs/figures/wave4_cross_hospital_dither.png")


def build_html(ens: dict, fus: dict, strm: dict, edb: dict) -> str:
    # Extract measured numbers directly from artifacts/metrics/wave4_*.json
    ds2_cnn = ens["cross_db_ds2_strict"]["cnn_3_1_raw"]["overall"]
    ds2_tcn = ens["cross_db_ds2_strict"]["tcn_3_2_raw"]["overall"]
    ds2_ens = ens["cross_db_ds2_strict"]["mean_ensemble_raw"]["overall"]
    ds2_fus = fus["results"]["42"]["ds2_strict"]["overall"]
    ds2_str = strm["ds2_strict"]["overall"]

    inc_cnn = ens["cross_db_incart"]["cnn_3_1_raw"]["overall"]
    inc_tcn = ens["cross_db_incart"]["tcn_3_2_raw"]["overall"]
    inc_ens = ens["cross_db_incart"]["mean_ensemble_raw"]["overall"]
    inc_fus = fus["results"]["42"]["incart"]["overall"]
    inc_str = strm["incart"]["overall"]

    edb_m = edb["models"]
    edb_str_overall = strm["edb_exploratory"]["overall"] if strm.get("edb_exploratory") else edb_m["streaming_4_3_raw"]["overall"]

    data_js = json.dumps(
        {
            "models": [
                {"name": "CNN 3.1", "sub": "9.5k · raw", "color": [196, 196, 190]},
                {"name": "TCN 3.2", "sub": "17.2k · RF31", "color": [155, 162, 168]},
                {"name": "Ensemble 4.1", "sub": "0.5/0.5 · +0p", "color": [126, 179, 146]},
                {"name": "Fusion 4.2", "sub": "N/V synth", "color": [212, 168, 92]},
                {"name": "Stream 4.3", "sub": "sosfilt · 50ms", "color": [126, 164, 196]},
            ],
            "mcc": {
                "DS2_strict (21 pts · 48k)": [ds2_cnn["mcc"], ds2_tcn["mcc"], ds2_ens["mcc"], ds2_fus["mcc"], ds2_str["mcc"]],
                "INCART (32 pts · 176k)": [inc_cnn["mcc"], inc_tcn["mcc"], inc_ens["mcc"], inc_fus["mcc"], inc_str["mcc"]],
                "Exploratory EDB (79 pts · 790k)": [
                    edb_m["cnn_3_1_raw"]["overall"]["mcc"],
                    edb_m["tcn_3_2_raw"]["overall"]["mcc"],
                    edb_m["mean_ensemble_raw"]["overall"]["mcc"],
                    edb_m["fusion_4_2_raw"]["overall"]["mcc"],
                    edb_str_overall["mcc"],
                ],
            },
            "mf1": {
                "DS2_strict (21 pts · 48k)": [ds2_cnn["macro_f1"], ds2_tcn["macro_f1"], ds2_ens["macro_f1"], ds2_fus["macro_f1"], ds2_str["macro_f1"]],
                "INCART (32 pts · 176k)": [inc_cnn["macro_f1"], inc_tcn["macro_f1"], inc_ens["macro_f1"], inc_fus["macro_f1"], inc_str["macro_f1"]],
                "Exploratory EDB (79 pts · 790k)": [
                    edb_m["cnn_3_1_raw"]["overall"]["macro_f1"],
                    edb_m["tcn_3_2_raw"]["overall"]["macro_f1"],
                    edb_m["mean_ensemble_raw"]["overall"]["macro_f1"],
                    edb_m["fusion_4_2_raw"]["overall"]["macro_f1"],
                    edb_str_overall["macro_f1"],
                ],
            },
            "fusion_f_se": [
                round(ens["cross_db_ds2_strict"]["cnn_3_1_raw"]["ec57_gross"]["F"]["Se"] * 100, 1),
                round(fus["results"]["42"]["ds2_strict"]["ec57_gross"]["F"]["Se"] * 100, 1),
                round(fus["results"]["42"]["incart"]["ec57_gross"]["F"]["Se"] * 100, 1),
                round(edb_m["fusion_4_2_raw"]["ec57_gross"]["F"]["Se"] * 100, 1),
            ],
        }
    )

    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=Instrument+Serif:ital@0;1&display=swap" rel="stylesheet">
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    width: 1280px;
    height: 700px;
    background: #0B0D0F;
    color: #EAE7DF;
    font-family: 'IBM Plex Mono', monospace;
    overflow: hidden;
  }}
  canvas {{ display: block; width: 1280px; height: 700px; }}
</style>
</head>
<body>
<canvas id="c" width="2560" height="1400"></canvas>
<script>
const DATA = {data_js};
const BAYER8 = [
  [0,32,8,40,2,34,10,42],[48,16,56,24,50,18,58,26],
  [12,44,4,36,14,46,6,38],[60,28,52,20,62,30,54,22],
  [3,35,11,43,1,33,9,41],[51,19,59,27,49,17,57,25],
  [15,47,7,39,13,45,5,37],[63,31,55,23,61,29,53,21]
];

function drawDitherBar(ctx, x, y, w, h, rgb, cell=2) {{
  if (w <= 0 || h <= 0) return;
  ctx.fillStyle = `rgb(${{rgb[0]}},${{rgb[1]}},${{rgb[2]}})`;
  for (let py = 0; py < h; py += cell) {{
    const frac = py / Math.max(h, 1);
    const dens = 0.92 - 0.34 * frac;
    for (let px = 0; px < w; px += cell) {{
      const bx = Math.floor((x + px) / cell) & 7;
      const by = Math.floor((y + py) / cell) & 7;
      if (dens > (BAYER8[by][bx] + 0.5) / 64.0) {{
        ctx.fillRect(x + px, y + py, cell, cell);
      }}
    }}
  }}
  ctx.strokeStyle = `rgba(${{rgb[0]}},${{rgb[1]}},${{rgb[2]}},0.85)`;
  ctx.lineWidth = 1.2;
  ctx.strokeRect(x + 0.5, y + 0.5, w - 1, h - 1);
}}

document.fonts.ready.then(() => {{
  const canvas = document.getElementById('c');
  const ctx = canvas.getContext('2d');
  ctx.scale(2, 2);
  const W = 1280, H = 700;

  // Background + subtle dither grain
  ctx.fillStyle = '#0B0D0F';
  ctx.fillRect(0, 0, W, H);
  ctx.fillStyle = 'rgba(234,231,223,0.025)';
  for (let y = 0; y < H; y += 6) {{
    for (let x = 0; x < W; x += 6) {{
      if (BAYER8[(y/6)&7][(x/6)&7] < 10) ctx.fillRect(x, y, 2, 2);
    }}
  }}

  // Header
  ctx.fillStyle = '#7EB392';
  ctx.font = '500 11px "IBM Plex Mono"';
  ctx.fillText('PLATE IV · WAVE 4 EMPIRICAL CROSS-HOSPITAL BENCHMARK · 1,013,838 UNSEEN BEATS ACROSS 132 SUBJECTS', 44, 42);

  ctx.fillStyle = '#EAE7DF';
  ctx.font = '400 36px "Instrument Serif"';
  ctx.fillText('Generalization Across Three Hospitals: MIT-BIH, INCART & Blind EDB', 44, 84);

  ctx.strokeStyle = 'rgba(234,231,223,0.16)';
  ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(44, 102); ctx.lineTo(W - 44, 102); ctx.stroke();

  // Legend row
  let lx = 44;
  DATA.models.forEach((m) => {{
    drawDitherBar(ctx, lx, 118, 14, 14, m.color, 2);
    ctx.fillStyle = '#EAE7DF';
    ctx.font = '600 11px "IBM Plex Mono"';
    ctx.fillText(m.name, lx + 22, 129);
    ctx.fillStyle = '#8A8F98';
    ctx.font = '400 10px "IBM Plex Mono"';
    ctx.fillText(m.sub, lx + 22, 142);
    lx += 238;
  }});

  // Helper to draw grouped bar panel
  function drawPanel(px, py, pw, ph, title, subtitle, datasetObj, maxVal) {{
    ctx.fillStyle = '#111418';
    ctx.fillRect(px, py, pw, ph);
    ctx.strokeStyle = 'rgba(234,231,223,0.12)';
    ctx.strokeRect(px + 0.5, py + 0.5, pw - 1, ph - 1);

    ctx.fillStyle = '#EAE7DF';
    ctx.font = '400 21px "Instrument Serif"';
    ctx.fillText(title, px + 22, py + 32);
    ctx.fillStyle = '#8A8F98';
    ctx.font = '400 10.5px "IBM Plex Mono"';
    ctx.fillText(subtitle, px + 22, py + 50);

    const chartX = px + 48, chartY = py + 74, chartW = pw - 72, chartH = ph - 124;

    // Horizontal grid
    for (let g = 0; g <= 4; g++) {{
      const val = (maxVal * g) / 4;
      const gy = chartY + chartH - (g / 4) * chartH;
      ctx.strokeStyle = 'rgba(234,231,223,0.08)';
      ctx.beginPath(); ctx.moveTo(chartX, gy); ctx.lineTo(chartX + chartW, gy); ctx.stroke();
      ctx.fillStyle = '#6E747E';
      ctx.font = '400 10px "IBM Plex Mono"';
      ctx.fillText(val.toFixed(2), px + 12, gy + 3);
    }}

    const groups = Object.keys(datasetObj);
    const groupW = chartW / groups.length;
    const barGap = 5;
    const barW = Math.floor((groupW - 34 - barGap * 4) / 5);

    groups.forEach((gName, gi) => {{
      const vals = datasetObj[gName];
      const gx = chartX + gi * groupW + 17;
      const bestIdx = vals.indexOf(Math.max(...vals));

      vals.forEach((v, mi) => {{
        const bh = Math.max(2, (v / maxVal) * chartH);
        const bx = gx + mi * (barW + barGap);
        const by = chartY + chartH - bh;
        drawDitherBar(ctx, bx, by, barW, bh, DATA.models[mi].color, 2);

        ctx.fillStyle = mi === bestIdx ? '#EAE7DF' : '#9AA0A8';
        ctx.font = mi === bestIdx ? '600 9.5px "IBM Plex Mono"' : '400 9px "IBM Plex Mono"';
        ctx.textAlign = 'center';
        ctx.fillText(v.toFixed(3), bx + barW / 2, by - 6);
        ctx.textAlign = 'left';
      }});

      ctx.fillStyle = '#C9C6BE';
      ctx.font = '500 10.5px "IBM Plex Mono"';
      ctx.textAlign = 'center';
      ctx.fillText(gName, gx + (5 * barW + 4 * barGap) / 2, chartY + chartH + 22);
      ctx.textAlign = 'left';
    }});
  }}

  drawPanel(44, 162, 586, 424, 'Matthews Correlation Coefficient (MCC)', 'Overall multi-class balance under severe arrhythmia skew (higher = better)', DATA.mcc, 1.0);
  drawPanel(650, 162, 586, 424, '4-Class Macro F1 (N, S, V, F)', 'Unweighted mean across all 4 AAMI classes including rare Fusion (F)', DATA.mf1, 0.8);

  // Bottom empirical takeaway strip
  ctx.fillStyle = '#111418';
  ctx.fillRect(44, 604, W - 88, 64);
  ctx.strokeStyle = 'rgba(126,179,146,0.35)';
  ctx.strokeRect(44.5, 604.5, W - 89, 63);

  const callouts = [
    ['MEAN ENSEMBLE 4.1', 'Best MCC on DS2 (0.716) & Blind EDB (0.618).', 'Rescues TCN EDB collapse (+0.134 MCC, +0 params).', '#7EB392'],
    ['FUSION SYNTH 4.2', 'Best Macro F1 across DS2 (0.613) & Blind EDB (0.513).', `Lifts F Se: ${{DATA.fusion_f_se[0]}}% -> ${{DATA.fusion_f_se[1]}}% (DS2) & ${{DATA.fusion_f_se[3]}}% (EDB).`, '#D4A85C'],
    ['STREAMING 4.3 (sosfilt)', 'End-to-end causal 50ms, no post-RR: 0.849 MCC on INCART.', 'Tradeoff: drops to 0.400 MCC on ischemic EDB.', '#7EA4C4']
  ];
  callouts.forEach((c, idx) => {{
    const cx = 62 + idx * 398;
    ctx.fillStyle = c[3];
    ctx.font = '600 10.5px "IBM Plex Mono"';
    ctx.fillText(c[0], cx, 625);
    ctx.fillStyle = '#C9C6BE';
    ctx.font = '400 10px "IBM Plex Mono"';
    ctx.fillText(c[1], cx, 643);
    ctx.fillText(c[2], cx, 657);
  }});
}});
</script>
</body>
</html>
"""


def main() -> None:
    ens = json.loads(Path("artifacts/metrics/wave4_ensemble_evaluation.json").read_text(encoding="utf-8"))
    fus = json.loads(Path("artifacts/metrics/wave4_fusion_evaluation.json").read_text(encoding="utf-8"))
    strm = json.loads(Path("artifacts/metrics/wave4_streaming_evaluation.json").read_text(encoding="utf-8"))
    edb = json.loads(Path("artifacts/metrics/wave4_edb_evaluation.json").read_text(encoding="utf-8"))

    html = build_html(ens, fus, strm, edb)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False, encoding="utf-8") as f:
        f.write(html)
        html_path = Path(f.name)
    try:
        subprocess.run(
            [
                CHROME_BIN,
                "--headless=new",
                "--disable-gpu",
                "--hide-scrollbars",
                "--window-size=1280,700",
                "--force-device-scale-factor=2",
                f"--screenshot={OUT_PATH.resolve()}",
                f"file://{html_path.resolve()}",
            ],
            check=True,
            capture_output=True,
        )
    finally:
        html_path.unlink(missing_ok=True)
    print(f"Rendered {OUT_PATH}")


if __name__ == "__main__":
    main()
