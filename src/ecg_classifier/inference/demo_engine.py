"""Deep dashboard demo engine module.

Hides checkpoint loading, 1-thread CPU inference, 1D Grad-CAM attribution,
causal Pan-Tompkins QRS detection, and curated held-out MIT-BIH sample access
behind a tiny, unit-testable interface.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from ecg_classifier.data.annotations import CLASS_NAMES
from ecg_classifier.data.causal_qrs import detect_qrs_causal, match_detected_to_reference
from ecg_classifier.inference.gradcam import compute_gradcam_1d
from ecg_classifier.inference.predict import ECGPredictor
from ecg_classifier.models.sphygmosnet import SphygmosConfig, SphygmosNet

DEFAULT_BUNDLE_PATH = Path("assets/demo_bundle.npz")
DEFAULT_CHECKPOINT_CANDIDATES = (
    Path("assets/checkpoints/sphygmos_offline_final.pt"),
    Path("artifacts/checkpoints/wave3_cross_db_cnn1d.pt"),
    Path("artifacts/checkpoints/best_cnn1d.pt"),
)
CONTROL_CHECKPOINT_CANDIDATES = (
    Path("artifacts/checkpoints/best_cnn1d.pt"),
    Path("artifacts/checkpoints/wave4_fusion_cnn1d.pt"),
)


class _ModelShim:
    """Minimal predictor interface: exposes `.model` and a display name."""

    def __init__(self, model: torch.nn.Module, name: str) -> None:
        self.model = model
        self.name = name


def load_any_checkpoint(ckpt: Path) -> _ModelShim | None:
    """Load either a SphygmosNet grid checkpoint or a wave-5 CNN checkpoint."""
    if not ckpt or not ckpt.exists():
        return None
    try:
        raw = torch.load(ckpt, map_location="cpu", weights_only=False)
    except Exception:
        try:
            pred = ECGPredictor.from_checkpoint(ckpt, device="cpu")
            return _ModelShim(pred.model, "wave5-cnn")
        except Exception:
            return None
    payload = raw.get("model_payload", {}) if isinstance(raw, dict) else {}
    if payload.get("model_type") == "sphygmosnet":
        cfg = SphygmosConfig.from_dict(payload["sphygmos_config"])
        model = SphygmosNet(cfg)
        model.load_state_dict(raw["model_state_dict"])
        model.eval()
        for p in model.parameters():
            p.requires_grad_(True)  # Grad-CAM needs grads; inference stays no-grad where used
        variant = raw.get("metadata", {}).get("variant", "sphygmosnet")
        return _ModelShim(model, f"sphygmosnet-{variant}")
    try:
        pred = ECGPredictor.from_checkpoint(ckpt, device="cpu")
        return _ModelShim(pred.model, "wave5-cnn")
    except Exception:
        return None


@dataclass(frozen=True)
class CuratedBeatSample:
    idx: int
    title: str
    note: str
    record_id: str
    r_peak: int
    true_class: str
    waveform: np.ndarray        # (256,)
    template_residual: np.ndarray  # (256,)
    aux: np.ndarray             # (9,)


@dataclass(frozen=True)
class RawECGStrip:
    idx: int
    title: str
    record_id: str
    signal: np.ndarray          # (3600,) raw 360 Hz mV
    ref_peaks: np.ndarray       # (M,)
    ref_labels: np.ndarray      # (M,)


@dataclass(frozen=True)
class BeatDiagnosis:
    sample: CuratedBeatSample
    predicted_class: str
    confidence: float
    probabilities: dict[str, float]
    entropy: float
    routed_to_review: bool
    latency_ms: float
    waveform_perturbed: np.ndarray   # (256,)
    gradcam: np.ndarray              # (256,) in [0, 1]
    template_corr: float
    pre_rr_ratio: float
    model_name: str = "unknown"
    control_probabilities: dict | None = None
    control_predicted_class: str | None = None
    tuned_probabilities: dict | None = None
    tuned_predicted_class: str | None = None


@dataclass(frozen=True)
class QRSStripDiagnosis:
    strip: RawECGStrip
    detected_peaks: np.ndarray
    tp: int
    fp: int
    fn: int
    recall: float
    precision: float
    median_delay_ms: float
    p95_delay_ms: float
    runtime_ms: float


@dataclass(frozen=True)
class StreamingEngineRun:
    """Output of the dependency-free C++ causal streaming engine on the bundled 5-minute strip."""

    record_id: str
    lead_names: tuple[str, ...]
    n_beats: int
    duration_sec: float
    signal_mv: np.ndarray  # (n_samples, 2) fp32
    fs: int
    r_peaks: np.ndarray
    pred_classes: np.ndarray
    probs: np.ndarray
    infer_ms: np.ndarray
    ref_peaks: np.ndarray
    ref_labels: np.ndarray
    wall_ms: float
    realtime_factor: float


class DemoEngine:
    """Deep module powering the interactive ECG dashboard with <50 ms load time."""

    def __init__(
        self,
        samples: list[CuratedBeatSample],
        strips: list[RawECGStrip],
        predictor: Any | None,
        review_entropy_threshold: float = 0.52,
        control_predictor: Any | None = None,
        class_multipliers: list[float] | None = None,
    ) -> None:
        self.samples = samples
        self.strips = strips
        self.predictor = predictor
        self.control_predictor = control_predictor
        self.class_multipliers = class_multipliers
        self.review_entropy_threshold = review_entropy_threshold

    @classmethod
    def from_default_paths(
        cls,
        bundle_path: Path = DEFAULT_BUNDLE_PATH,
        checkpoint_path: Path | None = None,
    ) -> "DemoEngine":
        torch.set_num_threads(1)
        samples, strips = cls._load_bundle(bundle_path)
        ckpt = checkpoint_path
        if ckpt is None:
            for cand in DEFAULT_CHECKPOINT_CANDIDATES:
                if cand.exists():
                    ckpt = cand
                    break
        predictor = load_any_checkpoint(ckpt) if ckpt else None
        multipliers = None
        if ckpt is not None:
            sidecar = ckpt.with_name(ckpt.stem + "_multipliers.json")
            if sidecar.exists():
                import json as _json

                multipliers = [float(v) for v in _json.loads(sidecar.read_text())["class_multipliers"]]
        control = None
        for cand in CONTROL_CHECKPOINT_CANDIDATES:
            if cand.exists() and (predictor is None or cand != ckpt):
                control = load_any_checkpoint(cand)
                if control is not None:
                    break
        return cls(samples=samples, strips=strips, predictor=predictor, control_predictor=control, class_multipliers=multipliers)

    @staticmethod
    def _load_bundle(bundle_path: Path) -> tuple[list[CuratedBeatSample], list[RawECGStrip]]:
        if not bundle_path.exists():
            raise FileNotFoundError(
                f"Demo bundle not found at {bundle_path}. Run `python scripts/build_demo_bundle.py` first."
            )
        d = np.load(bundle_path, allow_pickle=True)
        samples: list[CuratedBeatSample] = []
        sX = d["sample_X"]
        sAux = d["sample_aux"]
        sY = d["sample_y"]
        for i in range(len(sY)):
            wf = sX[i, 0, :].astype(np.float32) if sX.ndim == 3 else sX[i].astype(np.float32)
            res = sX[i, 1, :].astype(np.float32) if (sX.ndim == 3 and sX.shape[1] >= 2) else np.zeros_like(wf)
            samples.append(
                CuratedBeatSample(
                    idx=i,
                    title=str(d["sample_titles"][i]),
                    note=str(d["sample_notes"][i]),
                    record_id=str(d["sample_records"][i]),
                    r_peak=int(d["sample_rpeaks"][i]),
                    true_class=CLASS_NAMES[int(sY[i])],
                    waveform=wf,
                    template_residual=res,
                    aux=sAux[i].astype(np.float32),
                )
            )

        strips: list[RawECGStrip] = []
        st_sig = d["strip_signals"]
        for i in range(len(st_sig)):
            strips.append(
                RawECGStrip(
                    idx=i,
                    title=str(d["strip_titles"][i]),
                    record_id=str(d["strip_records"][i]),
                    signal=st_sig[i].astype(np.float32),
                    ref_peaks=np.asarray(d["strip_ref_peaks"][i], dtype=np.int32),
                    ref_labels=np.asarray(d["strip_ref_labels"][i], dtype=np.int32),
                )
            )
        return samples, strips

    def diagnose_beat(
        self,
        sample_idx: int,
        rr_scale: float = 1.0,
        noise_std: float = 0.0,
        use_template: bool = True,
        review_threshold: float | None = None,
        seed: int = 42,
    ) -> BeatDiagnosis:
        """Run single-beat 1D CNN inference + 1D Grad-CAM + review-budget routing."""
        sample = self.samples[sample_idx]
        rng = np.random.default_rng(seed)

        wf = sample.waveform.copy()
        res = sample.template_residual.copy() if use_template else np.zeros_like(wf)
        if noise_std > 0.0:
            noise = rng.normal(0.0, noise_std, size=wf.shape).astype(np.float32)
            wf = wf + noise
            if use_template:
                res = res + noise

        aux = sample.aux.copy()
        # Scale pre_rr and pre_rr_ratio (indices 0 and 3) to simulate early/late timing
        aux[0] = float(aux[0] * rr_scale)
        if len(aux) > 3:
            aux[3] = float(aux[3] * rr_scale)
        if not use_template and len(aux) >= 9:
            aux[6:] = np.array([1.0, 0.0, 0.0], dtype=np.float32)

        thr = self.review_entropy_threshold if review_threshold is None else float(review_threshold)

        if self.predictor is None:
            probs = np.array([0.85, 0.05, 0.08, 0.02], dtype=np.float32)
            latency_ms = 0.08
            cam = np.abs(wf) / max(float(np.max(np.abs(wf))), 1e-6)
        else:
            model = self.predictor.model
            in_ch = int(getattr(model, "in_channels", 1))
            aux_dim = int(getattr(model, "num_rr_features", 0))
            if in_ch >= 2:
                x_np = np.stack([wf, res], axis=0)[None, :, :]
            else:
                x_np = wf[None, None, :]
            x_t = torch.from_numpy(x_np.astype(np.float32))
            aux_t = torch.from_numpy(aux[:aux_dim][None, :].astype(np.float32)) if aux_dim > 0 else None

            t0 = time.perf_counter()
            with torch.inference_mode():
                logits = model(x_t, aux_t)
                probs = F.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
            latency_ms = (time.perf_counter() - t0) * 1000.0

            pred_idx = int(np.argmax(probs))
            cam, _, _ = compute_gradcam_1d(
                model,
                x_np[0],
                target_class=pred_idx,
                rr_features=aux[:aux_dim] if aux_dim > 0 else None,
            )

        pred_idx = int(np.argmax(probs))
        p_clip = np.clip(probs, 1e-12, 1.0)
        entropy = float(-np.sum(p_clip * np.log(p_clip)))

        control_probs_dict = None
        control_pred_class = None
        if self.control_predictor is not None:
            cm = self.control_predictor.model
            c_in_ch = int(getattr(cm, "in_channels", 1))
            c_aux_dim = int(getattr(cm, "num_rr_features", 0))
            cx = np.stack([wf, res], axis=0)[None, :, :] if c_in_ch >= 2 else wf[None, None, :]
            cx_t = torch.from_numpy(cx.astype(np.float32))
            ca_t = torch.from_numpy(aux[:c_aux_dim][None, :].astype(np.float32)) if c_aux_dim > 0 else None
            with torch.inference_mode():
                c_logits = cm(cx_t, ca_t) if ca_t is not None else cm(cx_t)
                c_probs = F.softmax(c_logits, dim=-1).squeeze(0).cpu().numpy()
            control_probs_dict = {CLASS_NAMES[i]: float(c_probs[i]) for i in range(len(CLASS_NAMES))}
            control_pred_class = CLASS_NAMES[int(np.argmax(c_probs))]

        tuned_probs_dict = None
        tuned_pred_class = None
        if self.class_multipliers is not None:
            mult = np.asarray(self.class_multipliers, dtype=np.float64)
            tuned_idx = int(np.argmax(probs.astype(np.float64) * mult))
            tuned_probs_dict = {CLASS_NAMES[i]: float(probs[i] * mult[i]) for i in range(len(CLASS_NAMES))}
            tuned_pred_class = CLASS_NAMES[tuned_idx]

        return BeatDiagnosis(
            sample=sample,
            predicted_class=CLASS_NAMES[pred_idx],
            confidence=float(probs[pred_idx]),
            probabilities={CLASS_NAMES[i]: float(probs[i]) for i in range(len(CLASS_NAMES))},
            entropy=entropy,
            routed_to_review=entropy >= thr,
            latency_ms=latency_ms,
            waveform_perturbed=wf,
            gradcam=cam.astype(np.float32),
            template_corr=float(aux[6]) if len(aux) > 6 else 1.0,
            pre_rr_ratio=float(aux[3]) if len(aux) > 3 else 1.0,
            model_name=self.predictor.name if self.predictor is not None else "unavailable",
            control_probabilities=control_probs_dict,
            control_predicted_class=control_pred_class,
            tuned_probabilities=tuned_probs_dict,
            tuned_predicted_class=tuned_pred_class,
        )

    def run_qrs_strip(self, strip_idx: int) -> QRSStripDiagnosis:
        """Run strictly causal online Pan-Tompkins QRS detection on a real 10s ECG strip."""
        strip = self.strips[strip_idx]
        t0 = time.perf_counter()
        res = detect_qrs_causal(strip.signal, fs=360)
        runtime_ms = (time.perf_counter() - t0) * 1000.0

        _, _, tp, fp, fn = match_detected_to_reference(res.r_peaks, strip.ref_peaks, tolerance_samples=54)
        recall = tp / max(tp + fn, 1)
        precision = tp / max(tp + fp, 1)
        med_delay = float(np.median(res.delay_ms)) if len(res.delay_ms) else 0.0
        p95_delay = float(np.percentile(res.delay_ms, 95)) if len(res.delay_ms) else 0.0

        return QRSStripDiagnosis(
            strip=strip,
            detected_peaks=res.r_peaks,
            tp=tp,
            fp=fp,
            fn=fn,
            recall=recall,
            precision=precision,
            median_delay_ms=med_delay,
            p95_delay_ms=p95_delay,
            runtime_ms=runtime_ms,
        )

    @staticmethod
    def simulate_review_budget(cohort: str, budget_pct: int) -> dict[str, Any]:
        """Return measured Wave 5 review-budget operating points for interactive exploration."""
        table: dict[str, dict[int, dict[str, float]]] = {
            "DS2_strict (21 pts)": {
                0: {"mcc": 0.700, "s_pp": 44.1, "s_fph": 57.7},
                2: {"mcc": 0.736, "s_pp": 50.8, "s_fph": 50.2},
                5: {"mcc": 0.770, "s_pp": 56.3, "s_fph": 44.0},
                10: {"mcc": 0.812, "s_pp": 64.1, "s_fph": 32.8},
            },
            "INCART (32 pts)": {
                0: {"mcc": 0.823, "s_pp": 40.8, "s_fph": 58.6},
                2: {"mcc": 0.858, "s_pp": 51.2, "s_fph": 46.9},
                5: {"mcc": 0.891, "s_pp": 61.5, "s_fph": 37.8},
                10: {"mcc": 0.922, "s_pp": 71.8, "s_fph": 24.1},
            },
            "Exploratory EDB (79 pts)": {
                0: {"mcc": 0.549, "s_pp": 31.5, "s_fph": 14.2},
                2: {"mcc": 0.705, "s_pp": 52.0, "s_fph": 8.9},
                5: {"mcc": 0.804, "s_pp": 64.7, "s_fph": 6.0},
                10: {"mcc": 0.861, "s_pp": 74.2, "s_fph": 3.8},
            },
        }
        pts = table[cohort]
        if budget_pct in pts:
            return pts[budget_pct]
        keys = sorted(pts.keys())
        lo = max(k for k in keys if k <= budget_pct)
        hi = min(k for k in keys if k >= budget_pct)
        t = (budget_pct - lo) / max(hi - lo, 1)
        return {
            m: round(pts[lo][m] + t * (pts[hi][m] - pts[lo][m]), 3)
            for m in ("mcc", "s_pp", "s_fph")
        }


# --- Wave 6: dependency-free C++ streaming engine integration -------------------------

import hashlib  # noqa: E402
import subprocess  # noqa: E402
import tempfile  # noqa: E402

CPP_SOURCE_FILES = (
    "wfdb.cpp", "dsp.cpp", "qrs.cpp", "features.cpp", "sphygmos_runtime.cpp", "sphygmos_stream.cpp",
)


def _cpp_binary_cached(repo_root: Path) -> Path:
    """Compile sphygmos-stream once per source-hash into the temp dir; reuse afterwards."""
    cpp = repo_root / "cpp"
    h = hashlib.sha256()
    for name in CPP_SOURCE_FILES:
        h.update((cpp / name).read_bytes())
    for hdr in ("wfdb.hpp", "dsp.hpp", "qrs.hpp", "features.hpp", "sphygmos_runtime.hpp", "generated_sos.hpp"):
        h.update((cpp / hdr).read_bytes())
    key = h.hexdigest()[:16]
    binary = Path(tempfile.gettempdir()) / f"sphygmos-stream-{key}"
    if binary.exists():
        return binary
    import platform

    cmd = ["c++", "-O3", "-std=c++17", "-I", str(cpp)]
    if platform.system() == "Darwin":
        cmd += ["-march=native", "-DSPHYG_USE_ACCELERATE", "-framework", "Accelerate"]
    cmd += [str(cpp / n) for n in CPP_SOURCE_FILES] + ["-o", str(binary)]
    subprocess.run(cmd, check=True, capture_output=True, timeout=300)
    return binary


def run_cpp_streaming_engine(
    bundle_path: Path,
    weights_prefix: "Path | str",
    repo_root: Path,
) -> StreamingEngineRun:
    """Run the C++ causal streaming engine on the bundled 5-minute strip and structure the output."""
    import time

    d = np.load(bundle_path, allow_pickle=True)
    sig_i16 = d["stream_signal_i16"].astype(np.float32) / 1000.0  # (n, 2) mV
    n_samp, n_leads = sig_i16.shape
    binary = _cpp_binary_cached(repo_root)

    with tempfile.TemporaryDirectory() as td:
        raw_path = Path(td) / "strip.f32"
        sig_i16.astype("<f4").tofile(raw_path)
        csv_path = Path(td) / "beats.csv"
        t0 = time.perf_counter()
        res = subprocess.run(
            [
                str(binary), "--weights", str(weights_prefix),
                "--raw-input", str(raw_path), "--raw-leads", str(n_leads),
                "--out", str(csv_path), "--quiet",
            ],
            capture_output=True,
            text=True,
            timeout=300,
        )
        wall_ms = (time.perf_counter() - t0) * 1000.0
        if res.returncode != 0:
            raise RuntimeError(f"C++ streaming engine failed: {res.stderr[-400:]}")
        rows = [line.split(",") for line in csv_path.read_text().strip().splitlines()[1:]]

    r_peaks = np.asarray([int(r[1]) for r in rows], dtype=np.int64)
    preds = np.asarray([int(r[4]) for r in rows], dtype=np.int64)
    probs = np.asarray([[float(v) for v in r[5:9]] for r in rows], dtype=np.float64)
    infer_ms = np.asarray([float(r[9]) for r in rows], dtype=np.float64)
    duration_sec = n_samp / 360.0
    return StreamingEngineRun(
        record_id=str(d["stream_record"]),
        lead_names=tuple(str(x) for x in d["stream_lead_names"]),
        n_beats=len(r_peaks),
        duration_sec=duration_sec,
        signal_mv=sig_i16,
        fs=360,
        r_peaks=r_peaks,
        pred_classes=preds,
        probs=probs,
        infer_ms=infer_ms,
        ref_peaks=np.asarray(d["stream_ref_peaks"], dtype=np.int32),
        ref_labels=np.asarray(d["stream_ref_labels"], dtype=np.int32),
        wall_ms=wall_ms,
        realtime_factor=duration_sec / max(wall_ms / 1000.0, 1e-9),
    )
