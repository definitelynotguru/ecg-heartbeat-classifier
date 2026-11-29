"""Unit tests for causal patient-normalized RR features and RR-augmented ECGCNN1D."""

from pathlib import Path

import numpy as np
import pytest
import torch

from ecg_classifier.data.rr_features import NUM_RR_FEATURES, compute_record_rr_features
from ecg_classifier.inference.gradcam import compute_gradcam_1d
from ecg_classifier.models.cnn1d import ECGCNN1D
from ecg_classifier.training.checkpoints import load_checkpoint, save_checkpoint


def test_premature_beat_produces_low_pre_ratio_and_high_post_ratio() -> None:
    fs = 360
    # 10 regular sinus beats at 0.80 s (288 samples), then 1 premature beat at 0.50 s (180 samples),
    # followed by a compensatory pause of 1.10 s (396 samples).
    intervals = [288] * 10 + [180, 396, 288]
    peaks = np.cumsum([500] + intervals)
    feats = compute_record_rr_features(peaks, fs=fs)

    assert feats.shape == (len(peaks), NUM_RR_FEATURES)
    assert feats.dtype == np.float32

    premature_idx = 11
    np.testing.assert_allclose(feats[premature_idx, 0], 0.50, atol=1e-3)
    np.testing.assert_allclose(feats[premature_idx, 1], 1.10, atol=1e-3)
    np.testing.assert_allclose(feats[premature_idx, 3], 0.50 / 0.80, atol=1e-3)
    np.testing.assert_allclose(feats[premature_idx, 4], 1.10 / 0.80, atol=1e-3)


def test_patient_normalization_is_strictly_causal() -> None:
    fs = 360
    peaks_a = np.cumsum([500] + [288] * 15 + [288] * 15)
    peaks_b = peaks_a.copy()
    # Mutate rhythm drastically after beat 16 (doubling heart rate in future).
    peaks_b[17:] = peaks_b[16] + np.cumsum([144] * (len(peaks_b) - 17))

    feats_a = compute_record_rr_features(peaks_a, fs=fs)
    feats_b = compute_record_rr_features(peaks_b, fs=fs)

    # All beats up to index 15 (whose post-RR ends at beat 16) must be bit-identical.
    np.testing.assert_array_equal(feats_a[:16], feats_b[:16])


def test_rr_cnn_forward_checkpoint_and_gradcam(tmp_path: Path) -> None:
    model = ECGCNN1D(num_classes=4, num_rr_features=NUM_RR_FEATURES)
    assert model.count_trainable_parameters() == 9336

    x = torch.randn(4, 1, 256)
    rr = torch.randn(4, NUM_RR_FEATURES)
    logits = model(x, rr)
    assert logits.shape == (4, 4)

    with pytest.raises(ValueError, match="expects rr_features"):
        model(x)

    ckpt_path = tmp_path / "rr_model.pt"
    save_checkpoint(ckpt_path, model, epoch=3, val_macro_f1=0.61)
    reloaded, _ = load_checkpoint(ckpt_path, device="cpu")
    assert reloaded.num_rr_features == NUM_RR_FEATURES

    model.eval()
    with torch.no_grad():
        np.testing.assert_allclose(model(x, rr).numpy(), reloaded(x, rr).numpy(), atol=1e-6)

    cam, pred_idx, probs = compute_gradcam_1d(reloaded, x[0, 0].numpy(), rr_features=rr[0].numpy())
    assert cam.shape == (256,)
    assert 0 <= pred_idx < 4
    assert probs.shape == (4,)
