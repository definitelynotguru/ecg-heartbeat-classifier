"""Wave 4.3: Train and empirically benchmark strict online-causal Streaming CNN (50 ms post-R, no post-RR)."""

from __future__ import annotations

import json
import logging
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ecg_classifier.config import load_config
from ecg_classifier.data.dataset import BeatPartition, _concat_partitions, load_partition, prepare_datasets
from ecg_classifier.data.streaming import STREAMING_WINDOW_LEN, build_streaming_partition
from ecg_classifier.evaluation.bootstrap import patient_bootstrap_ci
from ecg_classifier.evaluation.evaluate import _ec57_summary, compute_ec57_record_average
from ecg_classifier.evaluation.metrics import compute_classification_metrics
from ecg_classifier.inference.predict import ECGPredictor
from ecg_classifier.training.train import train_model

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("train_wave4_streaming")


def _eval_raw(predictor: ECGPredictor, part: BeatPartition, seed: int) -> dict[str, Any]:
    y_pred, _ = predictor.predict_batch(
        part.waveform_tensor_array(use_template_channel=True),
        rr_features=part.aux_feature_array(use_template_scalars=True),
    )
    m = compute_classification_metrics(part.y, y_pred)
    return {
        "overall": m["overall"],
        "ec57_gross": _ec57_summary(m),
        "ec57_record_average": compute_ec57_record_average(part.y, y_pred, part.record_ids),
        "patient_bootstrap_ci": patient_bootstrap_ci(part.y, y_pred, part.subject_ids, n_bootstrap=1000, seed=seed),
    }


def _benchmark_single_beat_latency(predictor: ECGPredictor, n_runs: int = 200) -> dict[str, float]:
    x = torch.randn(1, 2, STREAMING_WINDOW_LEN)
    aux = torch.randn(1, 7)
    for _ in range(20):
        with torch.no_grad():
            predictor.model(x, aux)
    times_ms: list[float] = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        with torch.no_grad():
            predictor.model(x, aux)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(times_ms, dtype=np.float64)
    return {
        "median_ms": round(float(np.median(arr)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
    }


def main() -> None:
    cfg = load_config("configs/default.yaml")
    mitdb_parts, _ = prepare_datasets(cfg, force_reprocess=False, download_if_missing=False)
    svdb_part = load_partition(Path("data/processed/svdb.npz"))
    incart_part = load_partition(Path("data/processed/incartdb.npz"))

    logger.info("Building strictly online-causal streaming partitions (108 samples = 250ms pre + 50ms post, 4 causal RR + 3 template scalars)...")
    mit_train_s = build_streaming_partition(mitdb_parts["train"])
    mit_val_s = build_streaming_partition(mitdb_parts["val"])
    mit_test_s = build_streaming_partition(mitdb_parts["test"])
    svdb_s = build_streaming_partition(svdb_part)
    incart_s = build_streaming_partition(incart_part)

    combined_train_s = _concat_partitions([mit_train_s, svdb_s], window_len=STREAMING_WINDOW_LEN)

    stream_cfg = replace(
        cfg,
        data=replace(cfg.data, post_samples=18),
        model=replace(cfg.model, num_rr_features=7, use_template_channel=True),
        training=replace(cfg.training, batch_size=512, max_epochs=18, early_stopping_patience=5),
    )

    ckpt_path = Path("artifacts/checkpoints/wave4_streaming_cnn1d.pt")
    hist_path = Path("artifacts/metrics/wave4_streaming_history.json")
    res = train_model(
        config=stream_cfg,
        train_part=combined_train_s,
        val_part=mit_val_s,
        checkpoint_path=ckpt_path,
        history_path=hist_path,
        device_str="cpu",
    )

    predictor = ECGPredictor.from_checkpoint(ckpt_path, device="cpu")
    ds2 = _eval_raw(predictor, mit_test_s, seed=cfg.seed)
    incart = _eval_raw(predictor, incart_s, seed=cfg.seed)
    latency = _benchmark_single_beat_latency(predictor)

    report = {
        "window_samples": STREAMING_WINDOW_LEN,
        "post_r_ms": 50.0,
        "aux_features": 7,
        "uses_post_rr": False,
        "trainable_parameters": res.trainable_parameters,
        "best_epoch": res.best_epoch,
        "val_macro_f1": round(res.best_val_macro_f1, 4),
        "single_beat_cpu_latency": latency,
        "ds2_strict": ds2,
        "incart": incart,
        "note": "Removes post-50ms waveform, post_rr, and future-beat template lookahead; cached signals still used zero-phase filtfilt bandpass.",
    }
    out_path = Path("artifacts/metrics/wave4_streaming_evaluation.json")
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    d_o, d_e = ds2["overall"], ds2["ec57_gross"]
    i_o, i_e = incart["overall"], incart["ec57_gross"]
    print(
        f"STREAMING (50ms, {res.trainable_parameters} params, {latency['median_ms']}ms/beat) | "
        f"DS2: Acc={d_o['accuracy']:.4f} MF1={d_o['macro_f1']:.4f} Bal={d_o['balanced_accuracy']:.4f} MCC={d_o['mcc']:.4f} "
        f"S={d_e['S']['Se']*100:4.1f}%/{d_e['S']['+P']*100:4.1f}% V={d_e['V']['Se']*100:4.1f}%/{d_e['V']['+P']*100:4.1f}%"
    )
    print(
        f"STREAMING (50ms) | "
        f"INC: Acc={i_o['accuracy']:.4f} MF1={i_o['macro_f1']:.4f} Bal={i_o['balanced_accuracy']:.4f} MCC={i_o['mcc']:.4f} "
        f"S={i_e['S']['Se']*100:4.1f}%/{i_e['S']['+P']*100:4.1f}% V={i_e['V']['Se']*100:4.1f}%/{i_e['V']['+P']*100:4.1f}%"
    )


if __name__ == "__main__":
    main()
