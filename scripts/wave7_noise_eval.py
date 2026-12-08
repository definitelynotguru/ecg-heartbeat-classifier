"""Wave 7 noise-stress evaluation: NSTDB noise injected into unseen-patient beat windows.

Protocol (created eval — documented approximation):
  - Noise sources: PhysioNet NSTDB noise-only records bw (baseline wander),
    em (electrode motion artifact), ma (muscle artifact), resampled to 360 Hz if needed.
  - For each beat in an unseen-patient cohort (DS2/INCART), a random 256-sample noise
    segment is scaled so that 10*log10(P_beat/P_noise_scaled) hits the target SNR,
    then added to the beat's z-scored window (both channels of the 2ch input share the
    same noise realization scaled independently per channel semantics: channel 0 gets noise,
    channel 1 (template residual) gets noise scaled by the residual's own power).
  - This is a CLASSIFIER stress test, not a full simulation: real acquisition noise enters
    before filtering and z-scoring. The end-to-end engine noise eval covers that path.

Outputs artifacts/metrics/wave7_noise_eval.json with per-(cohort, noise, snr) macro F1/MCC
for the seed-mean SphygmosNet ensemble and the 9.5k control.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402

from ecg_classifier.evaluation.metrics import compute_classification_metrics  # noqa: E402
from ecg_classifier.models.sphygmosnet import SphygmosConfig, SphygmosNet  # noqa: E402

SNR_LEVELS = [24, 18, 12, 6, 0, -6]
NOISE_TYPES = ["bw", "em", "ma"]


_NOISE_CACHE: dict[str, np.ndarray] = {}


def noise_signal(noise_type: str, fs_target: int = 360) -> np.ndarray:
    """Full noise-record channel 0, mean-subtracted, resampled — cached (one wfdb read per type)."""
    if noise_type in _NOISE_CACHE:
        return _NOISE_CACHE[noise_type]
    import wfdb

    rec = wfdb.rdrecord(f"data/raw/nstdb/{noise_type}")
    sig = rec.p_signal[:, 0].astype(np.float64)
    if int(rec.fs) != fs_target:
        from scipy.signal import resample_poly
        import math

        g = math.gcd(fs_target, int(rec.fs))
        sig = resample_poly(sig, up=fs_target // g, down=int(rec.fs) // g)
    sig = sig - np.mean(sig)
    _NOISE_CACHE[noise_type] = sig
    return sig


def load_noise(noise_type: str, length: int, rng: np.random.Generator, fs_target: int = 360) -> np.ndarray:
    """Random noise segment of given length from the cached nstdb noise record."""
    sig = noise_signal(noise_type, fs_target)
    if len(sig) < length + 1:
        raise ValueError(f"noise record {noise_type} too short ({len(sig)})")
    start = int(rng.integers(0, len(sig) - length))
    return sig[start : start + length]


def scale_noise_to_snr(beat: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    p_sig = float(np.mean(beat**2)) + 1e-12
    p_noise = float(np.mean(noise**2)) + 1e-12
    target_ratio = 10.0 ** (snr_db / 10.0)
    scale = np.sqrt(p_sig / (target_ratio * p_noise))
    return noise * scale


def infer_batched(model, x: np.ndarray, aux: np.ndarray, batch: int = 512) -> np.ndarray:
    import torch.nn.functional as F

    outs = []
    with torch.inference_mode():
        for i in range(0, len(x), batch):
            xb = torch.from_numpy(x[i : i + batch].astype(np.float32))
            ab = torch.from_numpy(aux[i : i + batch].astype(np.float32))
            logits = model(xb, ab)
            outs.append(F.softmax(logits, dim=-1).cpu().numpy())
    return np.concatenate(outs, axis=0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohorts", nargs="+", default=["test", "incartdb"])
    ap.add_argument("--max-beats", type=int, default=12000, help="subsample per cohort for speed (stratified)")
    ap.add_argument("--out", default="artifacts/metrics/wave7_noise_eval.json")
    ap.add_argument("--models", nargs="+", default=["sphygmos", "control"])
    ap.add_argument("--sphygmos-checkpoint", default="assets/checkpoints/sphygmos_offline_final.pt",
                    help="sphygmos checkpoint to evaluate (round-2 winners get verified here)")
    args = ap.parse_args()

    torch.set_num_threads(4)

    # load models: sphygmos = canonical offline final s42 (single seed, deterministic);
    # control = wave-5 9.5k CNN (best_cnn1d)
    models = {}
    ck = torch.load(args.sphygmos_checkpoint, map_location="cpu", weights_only=False)
    cfg = SphygmosConfig.from_dict(ck["model_payload"]["sphygmos_config"])
    sph = SphygmosNet(cfg)
    sph.load_state_dict(ck["model_state_dict"])
    sph.eval()
    if "sphygmos" in args.models:
        models["sphygmos"] = sph

    if "control" in args.models:
        try:
            from ecg_classifier.inference.predict import ECGPredictor

            for cand in ("artifacts/checkpoints/best_cnn1d.pt", "artifacts/checkpoints/wave4_fusion_cnn1d.pt"):
                if Path(cand).exists():
                    pred = ECGPredictor.from_checkpoint(Path(cand), device="cpu")
                    models["control"] = pred.model
                    print(f"control model: {cand}")
                    break
        except Exception as e:
            print(f"control unavailable: {e}")

    rng = np.random.default_rng(42)
    out: dict = {"protocol": "classifier-level noise stress on z-scored beat windows; see script docstring", "results": {}}

    for cohort in args.cohorts:
        z = np.load(f"data/processed/{cohort}.npz", allow_pickle=True)
        X = z["X"].astype(np.float32)
        R = z["template_residuals"].astype(np.float32)
        aux_rr = z["rr_features"].astype(np.float32)
        aux_ts = z["template_scalars"].astype(np.float32)
        y = z["y"].astype(np.int64)
        # stratified subsample
        if len(y) > args.max_beats:
            idx_parts = []
            per = args.max_beats // 4
            for c in range(4):
                cidx = np.flatnonzero(y == c)
                take = min(len(cidx), per)
                idx_parts.append(rng.choice(cidx, size=take, replace=False))
            idx = np.sort(np.concatenate(idx_parts))
        else:
            idx = np.arange(len(y))
        X, R, y = X[idx], R[idx], y[idx]
        aux = np.concatenate([aux_rr[idx], aux_ts[idx]], axis=1).astype(np.float32)
        x2 = np.stack([X, R], axis=1)  # (N, 2, 256)
        print(f"{cohort}: {len(y)} beats")

        cohort_key = {"test": "DS2_strict", "incartdb": "INCART"}.get(cohort, cohort)
        res: dict = {}
        # clean baseline
        for mname, model in models.items():
            probs = infer_batched(model, x2, aux)
            pred = probs.argmax(axis=1)
            m = compute_classification_metrics(y, pred)["overall"]
            res.setdefault("clean", {})[mname] = {"macro_f1": float(m["macro_f1"]), "mcc": float(m["mcc"])}
        print(f"  clean: " + " ".join(f"{mname} MF1 {res['clean'][mname]['macro_f1']:.4f}" for mname in models))

        for noise_type in NOISE_TYPES:
            noise_sig = noise_signal(noise_type)
            for snr in SNR_LEVELS:
                # vectorized injection: sample (N*2) random noise segments at once, scale per-window
                n_beats = len(x2)
                n_win = n_beats * 2
                starts = rng.integers(0, len(noise_sig) - 256, size=n_win)
                idx_grid = starts[:, None] + np.arange(256)[None, :]
                noise_segments = noise_sig[idx_grid]  # (n_win, 256)
                p_sig = np.mean(x2.reshape(n_win, 256) ** 2, axis=1) + 1e-12
                p_noise = np.mean(noise_segments**2, axis=1) + 1e-12
                target_ratio = 10.0 ** (snr / 10.0)
                scales = np.sqrt(p_sig / (target_ratio * p_noise))
                xn = x2.reshape(n_win, 256) + (noise_segments * scales[:, None]).astype(np.float32)
                xn = xn.reshape(n_beats, 2, 256).astype(np.float32)
                key = f"{noise_type}_{snr}dB"
                for mname, model in models.items():
                    probs = infer_batched(model, xn, aux)
                    pred = probs.argmax(axis=1)
                    m = compute_classification_metrics(y, pred)["overall"]
                    res.setdefault(key, {})[mname] = {"macro_f1": float(m["macro_f1"]), "mcc": float(m["mcc"])}
                print(f"  {key}: " + " ".join(f"{mname} MF1 {res[key][mname]['macro_f1']:.4f}" for mname in models), flush=True)
        out["results"][cohort_key] = res

    outpath = ROOT / args.out
    outpath.parent.mkdir(parents=True, exist_ok=True)
    outpath.write_text(json.dumps(out, indent=2))
    print(f"wrote {outpath}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
