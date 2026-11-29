#!/usr/bin/env python3
"""End-to-end CPU smoke test: read MIT-BIH record, segment, train 2 steps, save/reload checkpoint, infer."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import torch

from ecg_classifier.config import load_config
from ecg_classifier.data.download import download_mitdb
from ecg_classifier.data.preprocessing import bandpass_filter
from ecg_classifier.data.records import load_mitdb_record
from ecg_classifier.data.segmentation import segment_record_beats
from ecg_classifier.inference.predict import ECGPredictor
from ecg_classifier.models.cnn1d import ECGCNN1D
from ecg_classifier.training.checkpoints import save_checkpoint


def main() -> None:
    cfg = load_config("configs/default.yaml")
    raw_dir = Path(cfg.paths.raw_dir)
    download_mitdb(raw_dir, records=("100",))

    loaded = load_mitdb_record(raw_dir, "100", expected_fs=360, channel_priority=cfg.data.channel_priority)
    filtered = bandpass_filter(loaded.signal, fs=loaded.fs)
    seg_res = segment_record_beats(
        filtered,
        loaded.annotation_samples[:64],
        loaded.annotation_symbols[:64],
        pre_samples=cfg.data.pre_samples,
        post_samples=cfg.data.post_samples,
        boundary_mode=cfg.data.boundary_mode,
        normalize=True,
    )
    assert seg_res.segments.shape[1] == 256, f"Unexpected window shape {seg_res.segments.shape}"

    x = torch.from_numpy(seg_res.segments[:16]).unsqueeze(1)
    rr = torch.from_numpy(seg_res.rr_features[:16])
    y = torch.from_numpy(seg_res.labels[:16]).long()

    model = ECGCNN1D(num_classes=4, num_rr_features=6)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loss_fn = torch.nn.CrossEntropyLoss()

    for _ in range(2):
        opt.zero_grad()
        logits = model(x, rr)
        loss = loss_fn(logits, y)
        loss.backward()
        opt.step()

    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt = save_checkpoint(Path(tmpdir) / "smoke.pt", model, epoch=1, val_macro_f1=0.5)
        predictor = ECGPredictor.from_checkpoint(ckpt, device="cpu")
        pred = predictor.predict_segment(seg_res.segments[0], rr_features=seg_res.rr_features[0])
        assert pred.predicted_class in ("N", "S", "V", "F")
        assert abs(sum(pred.probabilities.values()) - 1.0) < 1e-5
        print(
            f"SMOKE TEST PASSED | record=100 ch={loaded.selected_channel} beats={seg_res.segments.shape[0]} "
            f"params={model.count_trainable_parameters()} pred={pred.predicted_class} "
            f"conf={pred.confidence:.3f} latency={pred.latency_ms:.3f}ms"
        )


if __name__ == "__main__":
    main()
