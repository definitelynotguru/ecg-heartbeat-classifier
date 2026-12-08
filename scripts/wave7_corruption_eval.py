"""Wave 7 corruption robustness battery.

Corruptions that survive per-beat z-score normalization (amplitude/DC corruptions are
invariant by construction and therefore meaningless on this input representation):

  powerline_50/60hz : additive narrowband sinusoid, amplitude as fraction of signal RMS
  jitter            : circular time shift of the window (R-peak misalignment), +/- samples
  polarity          : sign inversion (lead reversal)
  quantize          : bit-depth reduction on the z-scored signal
  clip              : symmetric saturation at fraction of max amplitude
  timewarp          : slight linear resample stretch/compress of the window

Each at 3 severity levels. Inference = sphygmos_offline_final.pt + control CNN on DS2
prevalence-preserving subsample. Output: artifacts/metrics/wave7_corruption_eval.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import torch
import torch.nn.functional as F

from ecg_classifier.evaluation.metrics import compute_classification_metrics
from ecg_classifier.models.sphygmosnet import SphygmosConfig, SphygmosNet

MAX_BEATS = 8000
FS = 360.0


def powerline(x: np.ndarray, freq: float, amp: float) -> np.ndarray:
    t = np.arange(x.shape[-1]) / FS
    wave = np.sin(2 * np.pi * freq * t).astype(np.float32)
    rms = np.sqrt(np.mean(x**2, axis=-1, keepdims=True)) + 1e-12
    return x + (amp * rms * wave).astype(np.float32)


def jitter(x: np.ndarray, max_shift: int, rng: np.random.Generator) -> np.ndarray:
    out = x.copy()
    shifts = rng.integers(-max_shift, max_shift + 1, size=len(x))
    for i, s in enumerate(shifts):
        out[i] = np.roll(out[i], s, axis=-1)
    return out


def polarity(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    flips = rng.choice([-1.0, 1.0], size=(len(x), 1, 1)).astype(np.float32)
    return x * flips


def quantize(x: np.ndarray, levels: int) -> np.ndarray:
    lo, hi = x.min(axis=-1, keepdims=True), x.max(axis=-1, keepdims=True)
    span = np.maximum(hi - lo, 1e-9)
    q = np.round((x - lo) / span * (levels - 1)) / (levels - 1) * span + lo
    return q.astype(np.float32)


def clip(x: np.ndarray, frac: float) -> np.ndarray:
    m = np.max(np.abs(x), axis=-1, keepdims=True) * frac
    return np.clip(x, -m, m).astype(np.float32)


def timewarp(x: np.ndarray, factor: float) -> np.ndarray:
    n = x.shape[-1]
    t_orig = np.arange(n)
    t_warp = np.clip((t_orig - n / 2) * factor + n / 2, 0, n - 1)
    out = np.empty_like(x)
    flat = x.reshape(-1, n)
    flat_out = out.reshape(-1, n)
    for i in range(len(flat)):
        flat_out[i] = np.interp(t_orig, t_warp, flat[i])
    return out


def apply_corruption(x2: np.ndarray, name: str, level: int, rng: np.random.Generator) -> np.ndarray:
    ch0 = x2[:, 0:1, :]
    if name == "powerline50":
        amps = [0.1, 0.25, 0.5]
        x2 = x2.copy(); x2[:, 0:1, :] = powerline(ch0, 50.0, amps[level]); return x2
    if name == "powerline60":
        amps = [0.1, 0.25, 0.5]
        x2 = x2.copy(); x2[:, 0:1, :] = powerline(ch0, 60.0, amps[level]); return x2
    if name == "jitter":
        return jitter(x2, [8, 16, 32][level], rng)
    if name == "polarity":
        return polarity(x2, rng)
    if name == "quantize":
        return quantize(x2, [256, 64, 16][level])
    if name == "clip":
        return clip(x2, [0.9, 0.7, 0.5][level])
    if name == "timewarp":
        return timewarp(x2, [1.02, 1.05, 1.10][level])
    raise ValueError(name)


CORRUPTIONS = ["powerline50", "powerline60", "jitter", "polarity", "quantize", "clip", "timewarp"]


def load_sphygmos(path: Path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = SphygmosConfig.from_dict(ck["model_payload"]["sphygmos_config"])
    model = SphygmosNet(cfg)
    model.load_state_dict(ck["model_state_dict"])
    model.eval()
    return model


def infer(model, x, aux, batch=1024):
    outs = []
    with torch.inference_mode():
        for i in range(0, len(x), batch):
            xb = torch.from_numpy(x[i:i + batch].astype(np.float32))
            ab = torch.from_numpy(aux[i:i + batch].astype(np.float32))
            outs.append(F.softmax(model(xb, ab), dim=-1).cpu().numpy())
    return np.concatenate(outs)


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--sphygmos-checkpoint", default="assets/checkpoints/sphygmos_offline_final.pt")
    ap.add_argument("--out", default="artifacts/metrics/wave7_corruption_eval.json")
    cli = ap.parse_args()

    torch.set_num_threads(6)
    rng = np.random.default_rng(42)
    z = np.load(ROOT / "data/processed/test.npz", allow_pickle=True)
    X = z["X"].astype(np.float32)
    R = z["template_residuals"].astype(np.float32)
    aux = np.concatenate([z["rr_features"].astype(np.float32), z["template_scalars"].astype(np.float32)], axis=1)
    y = z["y"].astype(np.int64)

    if len(y) > MAX_BEATS:
        idx = np.sort(rng.choice(len(y), size=MAX_BEATS, replace=False))
        X, R, aux, y = X[idx], R[idx], aux[idx], y[idx]
    x2 = np.stack([X, R], axis=1)

    sph = load_sphygmos(ROOT / cli.sphygmos_checkpoint)
    from ecg_classifier.inference.predict import ECGPredictor
    control = ECGPredictor.from_checkpoint(ROOT / "artifacts/checkpoints/best_cnn1d.pt", device="cpu").model

    def ctrl_probs(xinp, auxinp):
        return infer(control, xinp, auxinp)

    results = {"n_beats": int(len(y)), "configs": {}}

    def score(tag, xinp):
        ps = infer(sph, xinp, aux)
        pc = ctrl_probs(xinp, aux)
        ms = compute_classification_metrics(y, ps.argmax(1))["overall"]
        mc = compute_classification_metrics(y, pc.argmax(1))["overall"]
        results["configs"][tag] = {"sphygmos_mf1": float(ms["macro_f1"]), "control_mf1": float(mc["macro_f1"]),
                                   "sphygmos_mcc": float(ms["mcc"]), "control_mcc": float(mc["mcc"])}
        print(f"  {tag}: sphygmos {ms['macro_f1']:.4f} control {mc['macro_f1']:.4f}", flush=True)

    print(f"corruption battery: {len(y)} beats", flush=True)
    score("clean", x2)
    for name in CORRUPTIONS:
        levels = [0, 1, 2] if name != "polarity" else [0]
        for lv in levels:
            xc = apply_corruption(x2.copy(), name, lv, rng)
            score(f"{name}_L{lv}", xc)

    out = ROOT / cli.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(f"wrote {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
