"""Unit tests for strictly causal patient-template channel and residual scalar features."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from ecg_classifier.data.template_features import compute_record_template_features
from ecg_classifier.evaluation.evaluate import compute_ec57_record_average
from ecg_classifier.inference.gradcam import compute_gradcam_1d
from ecg_classifier.inference.predict import ECGPredictor
from ecg_classifier.models.cnn1d import ECGCNN1D
from ecg_classifier.training.checkpoints import load_checkpoint, save_checkpoint


def test_patient_template_is_strictly_causal() -> None:
    rng = np.random.default_rng(7)
    base = np.sin(np.linspace(0.0, 4.0 * np.pi, 256, dtype=np.float32))
    segs = np.stack([base + rng.normal(0.0, 0.05, size=256).astype(np.float32) for _ in range(20)])
    segs_mod = segs.copy()
    segs_mod[15:] = -3.0 * base

    res_a, sc_a = compute_record_template_features(segs)
    res_b, sc_b = compute_record_template_features(segs_mod)

    np.testing.assert_allclose(res_a[:15], res_b[:15], atol=1e-6)
    np.testing.assert_allclose(sc_a[:15], sc_b[:15], atol=1e-6)


def test_template_cancels_consistent_bundle_branch_and_flags_ectopic_qrs() -> None:
    # Patient has a consistent unusual baseline (like LBBB Record 111) for 15 beats,
    # then a wide inverted PVC at beat 15.
    t = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    lbbb_beat = np.exp(-((t - 0.36) / 0.06) ** 2) - 0.5 * np.exp(-((t - 0.55) / 0.08) ** 2)
    pvc_beat = -1.8 * np.exp(-((t - 0.38) / 0.09) ** 2)

    segs = np.stack([lbbb_beat] * 15 + [pvc_beat])
    res, sc = compute_record_template_features(segs)

    # Normal LBBB beat 14 matches patient's own template: high corr, ~0 QRS residual
    assert sc[14, 0] > 0.99
    assert sc[14, 1] < 1e-5
    assert float(np.abs(res[14]).max()) < 1e-5

    # Ectopic PVC beat 15 diverges sharply in QRS from patient's own template
    assert sc[15, 0] < 0.0
    assert sc[15, 1] > 1.0


def test_two_channel_template_cnn_checkpoint_predict_and_gradcam(tmp_path: Path) -> None:
    model = ECGCNN1D(num_classes=4, num_rr_features=9, in_channels=2)
    assert sum(p.numel() for p in model.parameters()) == 9466
    x = torch.randn(4, 2, 256)
    aux = torch.randn(4, 9)
    logits = model(x, aux)
    assert logits.shape == (4, 4)

    ckpt = tmp_path / "tmpl_cnn.pt"
    save_checkpoint(ckpt, model, epoch=1, val_macro_f1=0.6)
    reloaded, _ = load_checkpoint(ckpt)
    assert reloaded.in_channels == 2
    assert reloaded.num_rr_features == 9

    predictor = ECGPredictor.from_checkpoint(ckpt)
    seg = np.random.default_rng(0).standard_normal(256).astype(np.float32)
    res = np.zeros(256, dtype=np.float32)
    pred = predictor.predict_segment(seg, rr_features=np.ones(9, dtype=np.float32), template_residual=res)
    assert pred.predicted_class in {"N", "S", "V", "F"}

    cam, pred_idx, probs = compute_gradcam_1d(reloaded, seg, rr_features=np.ones(9, dtype=np.float32), template_residual=res)
    assert cam.shape == (256,)
    assert 0 <= pred_idx < 4
    assert np.isclose(probs.sum(), 1.0, atol=1e-4)


def test_ec57_record_average_handles_absent_records_and_averages_exact() -> None:
    # Rec A: S has TP=1, FN=1 (Se=0.5), FP=0 (+P=1.0)
    # Rec B: S has TP=2, FN=0 (Se=1.0), FP=2 (+P=0.5)
    # Rec C: no true S, no pred S (ignored in S averages)
    y_true = np.array([1, 1, 0, 1, 1, 0, 0, 0, 0], dtype=np.int64)
    y_pred = np.array([1, 0, 0, 1, 1, 1, 1, 0, 0], dtype=np.int64)
    recs = np.array(["A", "A", "A", "B", "B", "B", "B", "C", "C"])

    avg = compute_ec57_record_average(y_true, y_pred, recs)
    assert avg["S"]["n_records_with_true"] == 2
    assert avg["S"]["n_records_with_pred"] == 2
    assert np.isclose(avg["S"]["avg_Se"], 0.75)
    assert np.isclose(avg["S"]["avg_+P"], 0.75)
