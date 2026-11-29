"""Render a high-craft Swiss-editorial + Bayer 8x8 dithered hero banner using headless Chrome."""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from ecg_classifier.data.dataset import load_partition
from ecg_classifier.inference.gradcam import compute_gradcam_1d
from ecg_classifier.inference.predict import ECGPredictor

CHROME_BIN = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"


def extract_real_beat_payload() -> dict[str, object]:
    """Load an actual held-out MIT-BIH beat + its 1D Grad-CAM attribution for the hero trace."""
    test_part = load_partition(Path("data/processed/test.npz"))
    predictor = ECGPredictor.from_checkpoint("artifacts/checkpoints/best_cnn1d.pt", device="cpu")

    # Pick a clean, iconic normal beat from Record 200 (held-out unseen patient)
    candidates = np.flatnonzero((test_part.record_ids == "200") & (test_part.y == 0))
    idx = int(candidates[12]) if candidates.size > 12 else 0
    seg = test_part.X[idx].astype(np.float64)
    rr_vec = test_part.rr_features[idx] if test_part.rr_features is not None else None
    cam, pred_idx, _ = compute_gradcam_1d(predictor.model, seg.astype(np.float32), rr_features=rr_vec)

    # Normalize beat smoothly into [0, 1] for canvas plotting
    s_min, s_max = float(seg.min()), float(seg.max())
    norm_wave = ((seg - s_min) / max(1e-6, s_max - s_min)).tolist()
    return {
        "record_id": str(test_part.record_ids[idx]),
        "r_peak_sample": int(test_part.r_peaks[idx]),
        "wave": [round(v, 5) for v in norm_wave],
        "cam": [round(float(v), 5) for v in cam],
    }


def build_html(payload: dict[str, object]) -> str:
    payload_json = json.dumps(payload)
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<link rel="preconnect" href="https://fonts.googleapis.com" />
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=Instrument+Serif:ital@0;1&family=Inter:wght@400;500&display=swap" rel="stylesheet" />
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    width: 1400px;
    height: 440px;
    overflow: hidden;
    background: #0A0B0A;
    color: #ECE8DF;
    -webkit-font-smoothing: antialiased;
  }}

  .plate {{
    position: relative;
    width: 1400px;
    height: 440px;
    background: #0A0B0A;
    display: grid;
    grid-template-columns: 580px 1fr;
    border: 1px solid #222623;
  }}

  /* Left Swiss editorial column */
  .editorial {{
    position: relative;
    z-index: 3;
    padding: 44px 48px 36px 54px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    background: linear-gradient(90deg, #0A0B0A 86%, rgba(10, 11, 10, 0.0) 100%);
  }}

  .kicker {{
    display: flex;
    align-items: center;
    gap: 12px;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 11px;
    letter-spacing: 0.16em;
    text-transform: uppercase;
    color: #8E948D;
  }}

  .kicker-dot {{
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: #5EA896;
    display: inline-block;
  }}

  .headline-block {{
    margin-top: -8px;
  }}

  h1 {{
    font-family: 'Instrument Serif', Georgia, serif;
    font-weight: 400;
    font-size: 76px;
    line-height: 0.94;
    letter-spacing: -0.02em;
    color: #F2EEE6;
  }}

  h1 em {{
    font-style: italic;
    color: #9BC7BA;
  }}

  .sub {{
    margin-top: 22px;
    font-family: 'Inter', -apple-system, sans-serif;
    font-weight: 400;
    font-size: 15px;
    line-height: 1.55;
    color: #9E9B92;
    max-width: 44ch;
  }}

  .specs {{
    border-top: 1px solid #222623;
    padding-top: 18px;
    display: grid;
    grid-template-columns: repeat(3, max-content);
    gap: 32px;
  }}

  .spec-item {{
    display: flex;
    flex-direction: column;
    gap: 4px;
  }}

  .spec-val {{
    font-family: 'IBM Plex Mono', monospace;
    font-size: 14px;
    font-weight: 500;
    color: #ECE8DF;
    letter-spacing: -0.01em;
  }}

  .spec-lbl {{
    font-family: 'IBM Plex Mono', monospace;
    font-size: 10px;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #6F736E;
  }}

  /* Right Bayer 8x8 oscilloscope specimen field */
  .specimen {{
    position: relative;
    width: 100%;
    height: 440px;
    overflow: hidden;
    border-left: 1px solid #1B1F1C;
  }}

  canvas#dither {{
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    display: block;
  }}

  .trace-tag {{
    position: absolute;
    top: 24px;
    right: 28px;
    z-index: 4;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 10.5px;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #7D847E;
    text-align: right;
    line-height: 1.6;
  }}

  .trace-tag strong {{
    color: #C8C4BA;
    font-weight: 500;
  }}

  .rpeak-tag {{
    position: absolute;
    bottom: 24px;
    left: 35.15%;
    transform: translateX(8px);
    z-index: 4;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 10px;
    letter-spacing: 0.10em;
    text-transform: uppercase;
    color: #D45B4B;
  }}

  .axis-tag {{
    position: absolute;
    bottom: 24px;
    right: 28px;
    z-index: 4;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 10px;
    letter-spacing: 0.10em;
    color: #666B66;
  }}
</style>
</head>
<body>
  <div class="plate">
    <div class="editorial">
      <div class="kicker">
        <span class="kicker-dot"></span>
        <span>MIT-BIH ARRHYTHMIA &middot; LEAD MLII &middot; 360 HZ</span>
      </div>

      <div class="headline-block">
        <h1>ECG Heartbeat<br /><em>Classifier</em></h1>
        <p class="sub">
          A lightweight PyTorch 1D CNN trained and tested on unseen patients, built to run fast on any CPU.
        </p>
      </div>

      <div class="specs">
        <div class="spec-item">
          <span class="spec-val">9,336</span>
          <span class="spec-lbl">Parameters</span>
        </div>
        <div class="spec-item">
          <span class="spec-val">0.99 ms</span>
          <span class="spec-lbl">CPU / Beat</span>
        </div>
        <div class="spec-item">
          <span class="spec-val">0 overlap</span>
          <span class="spec-lbl">Patient Split</span>
        </div>
      </div>
    </div>

    <div class="specimen">
      <canvas id="dither"></canvas>
      <div class="trace-tag">
        HELD-OUT SPECIMEN &middot; <strong>REC {payload["record_id"]}</strong><br />
        BAYER 8&times;8 HALFTONE &middot; 1D GRAD-CAM
      </div>
      <div class="rpeak-tag">R-PEAK &middot; 0 MS</div>
      <div class="axis-tag">&minus;250 MS &rarr; +461 MS (256 SAMPLES)</div>
    </div>
  </div>

<script>
(function() {{
  const DATA = {payload_json};
  const canvas = document.getElementById('dither');
  const ctx = canvas.getContext('2d');
  const W = 820, H = 440;
  canvas.width = W;
  canvas.height = H;

  // Classic 8x8 ordered Bayer threshold matrix (0..63 / 64)
  const bayer8 = [
    [ 0, 32,  8, 40,  2, 34, 10, 42],
    [48, 16, 56, 24, 50, 18, 58, 26],
    [12, 44,  4, 36, 14, 46,  6, 38],
    [60, 28, 52, 20, 62, 30, 54, 22],
    [ 3, 35, 11, 43,  1, 33,  9, 41],
    [51, 19, 59, 27, 49, 17, 57, 25],
    [15, 47,  7, 39, 13, 45,  5, 37],
    [63, 31, 55, 23, 61, 29, 53, 21]
  ].map(r => r.map(v => (v + 0.5) / 64.0));

  ctx.fillStyle = '#0A0B0A';
  ctx.fillRect(0, 0, W, H);

  // Sample wave smoothly at fractional x
  const wave = DATA.wave;
  const cam = DATA.cam;
  const N = wave.length;
  function sampleArr(arr, t) {{
    const f = Math.max(0, Math.min(N - 1.0001, t * (N - 1)));
    const i = Math.floor(f);
    const a = f - i;
    return arr[i] * (1 - a) + arr[i + 1] * a;
  }}

  // Render ordered Bayer 8x8 phosphor halftone around the real ECG curve
  const cell = 3;
  const padX = 28;
  const plotW = W - padX * 2;
  const topY = 74;
  const botY = H - 72;
  const plotH = botY - topY;

  for (let gy = 0; gy < H; gy += cell) {{
    const by = ((gy / cell) | 0) & 7;
    for (let gx = 0; gx < W; gx += cell) {{
      const bx = ((gx / cell) | 0) & 7;
      const u = (gx - padX) / plotW;
      const uClamped = Math.max(0, Math.min(1, u));
      const wVal = sampleArr(wave, uClamped);
      const cVal = sampleArr(cam, uClamped);
      const curveY = botY - wVal * plotH;
      const dist = Math.abs(gy - curveY) / plotH;

      // Soft envelope fades cleanly at left & right edges
      const edgeFade = Math.min(1, Math.min(gx / 60, (W - gx) / 50));
      // Broad ambient phosphor halo + tighter Grad-CAM thermal bloom
      const halo = Math.exp(-dist * 7.8) * (0.58 + 0.42 * cVal) * edgeFade;
      const floorDot = 0.055 * edgeFade;
      const field = Math.max(floorDot, halo);
      const thr = bayer8[by][bx];

      if (field > thr) {{
        if (dist < 0.032 && cVal > 0.55) {{
          ctx.fillStyle = '#E2A85C'; // warm ochre Grad-CAM core
        }} else if (dist < 0.042) {{
          ctx.fillStyle = '#73BFA9'; // bright mineral sage core
        }} else if (dist < 0.14 && cVal > 0.48) {{
          ctx.fillStyle = '#7A5F3E'; // muted ochre halftone
        }} else if (dist < 0.22) {{
          ctx.fillStyle = '#2E4C43'; // deep sage stipple
        }} else {{
          ctx.fillStyle = '#191D1B'; // subtle dark paper grain
        }}
        ctx.fillRect(gx, gy, cell - 1, cell - 1);
      }}
    }}
  }}

  // Crisp 1px millimeter oscilloscope ticks along bottom
  ctx.strokeStyle = '#242926';
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(padX, H - 48);
  ctx.lineTo(W - padX, H - 48);
  ctx.stroke();
  for (let i = 0; i <= 32; i++) {{
    const tx = padX + (plotW * i) / 32;
    const major = i % 8 === 0;
    ctx.beginPath();
    ctx.moveTo(tx, H - 48);
    ctx.lineTo(tx, H - 48 - (major ? 8 : 4));
    ctx.stroke();
  }}

  // Sharp vermilion R-peak crosshair at sample 90 / 255
  const rX = padX + (90 / 255) * plotW;
  ctx.save();
  ctx.strokeStyle = 'rgba(212, 91, 75, 0.78)';
  ctx.setLineDash([4, 4]);
  ctx.lineWidth = 1.25;
  ctx.beginPath();
  ctx.moveTo(rX, 46);
  ctx.lineTo(rX, H - 48);
  ctx.stroke();
  ctx.restore();

  // Razor-sharp actual ECG vector trace overlaid cleanly on top of the halftone
  ctx.strokeStyle = '#ECE8DF';
  ctx.lineWidth = 1.75;
  ctx.lineJoin = 'round';
  ctx.beginPath();
  for (let i = 0; i < N; i++) {{
    const px = padX + (i / (N - 1)) * plotW;
    const py = botY - wave[i] * plotH;
    if (i === 0) ctx.moveTo(px, py);
    else ctx.lineTo(px, py);
  }}
  ctx.stroke();

  // Highlight R-peak dot
  const rY = botY - wave[90] * plotH;
  ctx.fillStyle = '#D45B4B';
  ctx.beginPath();
  ctx.arc(rX, rY, 4.2, 0, Math.PI * 2);
  ctx.fill();
}})();
</script>
</body>
</html>
"""


def main() -> None:
    payload = extract_real_beat_payload()
    html = build_html(payload)
    out_path = Path("docs/figures/hero_specimen.png").resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as td:
        html_path = Path(td) / "hero.html"
        html_path.write_text(html, encoding="utf-8")
        cmd = [
            CHROME_BIN,
            "--headless=new",
            "--disable-gpu",
            "--hide-scrollbars",
            "--force-device-scale-factor=2",
            "--window-size=1400,440",
            "--virtual-time-budget=4000",
            f"--screenshot={out_path}",
            html_path.as_uri(),
        ]
        subprocess.run(cmd, check=True)
    print(f"Rendered {out_path} using real MIT-BIH Record {payload['record_id']}")


if __name__ == "__main__":
    main()
