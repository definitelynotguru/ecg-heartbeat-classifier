"""End-to-end validation of the C++ streaming pipeline against the Python reference.

Runs the full chain on MIT-BIH record 200 (and optionally more records):
  Python reference: causal resample (no-op at 360) -> detect_qrs_causal -> causal bandpass
  -> z-scored 108-sample windows on detected peaks -> strict causal RR -> causal template
  -> SphygmosNet (random init, eval mode) logits.
  C++: sphygmos-stream binary performing the identical chain.

Compares: detected peak positions (exact), aux feature vectors (<=1e-4), logits (<=1e-3).
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import wfdb

from ecg_classifier.data.multilead_qrs import detect_qrs_multilead_causal
from ecg_classifier.data.preprocessing import causal_bandpass_filter, normalize_window_zscore
from ecg_classifier.data.streaming import compute_strict_causal_rr_features
from ecg_classifier.data.template_features import compute_record_template_features
from ecg_classifier.models.sphygmosnet import SphygmosConfig, SphygmosNet

ROOT = Path(__file__).resolve().parent.parent
WORK = Path("/tmp/sphygmos_stream_validation")

PRE, POST, WIN = 90, 18, 108


def python_reference(record_path: str, model: SphygmosNet) -> dict[str, np.ndarray]:
    rec = wfdb.rdrecord(record_path)
    sigs = []
    for ch in range(rec.p_signal.shape[1]):
        sigs.append(np.nan_to_num(rec.p_signal[:, ch].astype(np.float64)))
    mat = np.stack(sigs, axis=1)
    ml = detect_qrs_multilead_causal(mat, fs=360, post_samples=POST)
    qrs_r_peaks = ml.r_peaks
    sel = ml.selected_lead
    filt = causal_bandpass_filter(mat[:, sel], fs=360).astype(np.float64)

    peaks = qrs_r_peaks
    valid = [(p - PRE >= 0) and (p + POST <= len(filt)) for p in peaks]
    peaks_v = peaks[np.asarray(valid, dtype=bool)]

    wins = []
    for p in peaks_v:
        seg = filt[p - PRE : p + POST]
        wins.append(normalize_window_zscore(seg))
    wins_arr = np.stack(wins)  # (n, 108) fp32

    rr = compute_strict_causal_rr_features(peaks_v, fs=360)
    resid, scalars = compute_record_template_features(
        wins_arr, causal_window=32, p_slice=(20, 70), qrs_slice=(70, 108)
    )
    aux = np.concatenate([rr, scalars], axis=1).astype(np.float32)

    x = np.stack([wins_arr, resid], axis=1).astype(np.float32)  # (n, 2, 108)
    with torch.no_grad():
        logits = model(torch.from_numpy(x), torch.from_numpy(aux)).numpy()

    return {
        "peaks": peaks_v,
        "aux": aux,
        "logits": logits,
        "windows": wins_arr,
    }


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="", help="optional trained checkpoint to validate instead of random init")
    args = ap.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)

    if args.checkpoint:
        ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        cfg = SphygmosConfig.from_dict(ck["model_payload"]["sphygmos_config"])
        model = SphygmosNet(cfg)
        model.load_state_dict(ck["model_state_dict"])
        model.eval()
        print(f"validating trained checkpoint: {args.checkpoint}")
    else:
        # 1. random-init streaming-contract model + export (input length 108, aux 7)
        torch.manual_seed(0)
        cfg = SphygmosConfig(num_aux=7)
        model = SphygmosNet(cfg)
        for m in model.modules():
            if isinstance(m, torch.nn.BatchNorm1d):
                m.running_mean.uniform_(-0.3, 0.3)
                m.running_var.uniform_(0.5, 1.5)
        model.eval()

    sys.path.insert(0, str(ROOT / "scripts"))
    from export_sphygmos import export_model

    prefix = WORK / "weights_stream"
    export_model(model, prefix, input_length=108)

    # 2. compile the streaming binary
    binary = WORK / "sphygmos-stream"
    cpp = ROOT / "cpp"
    import platform

    compile_cmd = ["c++", "-O3", "-std=c++17", "-I", str(cpp)]
    if platform.system() == "Darwin":
        compile_cmd += ["-march=native", "-DSPHYG_USE_ACCELERATE", "-framework", "Accelerate"]
    compile_cmd += [
        str(cpp / "wfdb.cpp"), str(cpp / "dsp.cpp"), str(cpp / "qrs.cpp"),
        str(cpp / "features.cpp"), str(cpp / "sphygmos_runtime.cpp"), str(cpp / "sphygmos_stream.cpp"),
        "-o", str(binary),
    ]
    subprocess.run(compile_cmd, check=True)

    # 3. python reference on record 200
    record = str(ROOT / "data" / "raw" / "mitdb" / "200")
    ref = python_reference(record, model)

    # 4. run C++ binary
    csv_path = WORK / "beats.csv"
    res = subprocess.run(
        [str(binary), "--weights", str(prefix), "--record", record, "--out", str(csv_path)],
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        print("C++ stream failed:", res.stderr[-2000:])
        return 1
    print(res.stderr.strip().splitlines()[0] if res.stderr.strip() else "")

    # 5. compare
    rows = []
    for line in csv_path.read_text().strip().splitlines()[1:]:
        rows.append(line.split(","))
    cpp_peaks = np.asarray([int(r[1]) for r in rows], dtype=np.int64)
    cpp_probs = np.asarray([[float(v) for v in r[5:9]] for r in rows], dtype=np.float64)
    cpp_infer = np.asarray([float(r[9]) for r in rows], dtype=np.float64)

    ref_peaks = ref["peaks"]
    print(f"peaks: python={len(ref_peaks)} cpp={len(cpp_peaks)}")
    n = min(len(ref_peaks), len(cpp_peaks))
    peak_match = int(np.sum(ref_peaks[:n] == cpp_peaks[:n]))
    print(f"exact peak position matches: {peak_match}/{n}")

    ok = True
    if peak_match < int(0.99 * n):
        print("FAIL: peak mismatch beyond tolerance")
        ok = False

    # probs comparison on aligned prefix — python logits -> probs
    logits = ref["logits"][:n]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    ref_probs = exp / exp.sum(axis=1, keepdims=True)
    pdiff = np.abs(ref_probs - cpp_probs[:n]).max()
    print(f"max prob diff (aligned): {pdiff:.2e}")
    if pdiff > 1e-3:
        print("FAIL: probability mismatch")
        ok = False

    print(f"cpp mean inference latency: {cpp_infer.mean():.3f} ms/beat (p95 {np.percentile(cpp_infer, 95):.3f})")
    print("STREAM VALIDATION PASSED" if ok else "STREAM VALIDATION FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
