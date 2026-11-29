"""Tests for ECGCNN1D architecture, class weighting, checkpoints, and 1D Grad-CAM."""

from pathlib import Path

import numpy as np
import pytest
import torch

from ecg_classifier.inference.gradcam import compute_gradcam_1d
from ecg_classifier.inference.predict import ECGPredictor
from ecg_classifier.models.cnn1d import ECGCNN1D
from ecg_classifier.training.checkpoints import load_checkpoint, save_checkpoint
from ecg_classifier.training.losses import compute_class_weights


def test_model_forward_output_shape_and_raw_logits():
    model = ECGCNN1D(num_classes=4, channels=(16, 32, 64), kernel_sizes=(7, 5, 3), dropout=0.3)
    model.eval()
    x = torch.randn(8, 1, 256)
    logits = model(x)
    assert logits.shape == (8, 4)
    # Raw logits should not be forced to sum to 1 (no softmax inside forward)
    row_sums = logits.sum(dim=1)
    assert not torch.allclose(row_sums, torch.ones(8), atol=1e-3)
    assert model.count_trainable_parameters() > 0


def test_checkpoint_save_and_reload_exact_match(tmp_path: Path):
    torch.manual_seed(0)
    model = ECGCNN1D(num_classes=4)
    model.eval()
    x = torch.randn(4, 1, 256)
    with torch.no_grad():
        expected_logits = model(x)

    ckpt_path = save_checkpoint(tmp_path / "test_ckpt.pt", model, epoch=5, val_macro_f1=0.72)
    reloaded, info = load_checkpoint(ckpt_path, device="cpu")
    assert info["epoch"] == 5
    assert abs(info["val_macro_f1"] - 0.72) < 1e-6

    with torch.no_grad():
        reloaded_logits = reloaded(x)
    assert torch.allclose(expected_logits, reloaded_logits, atol=1e-6)

    predictor = ECGPredictor.from_checkpoint(ckpt_path, device="cpu")
    pred = predictor.predict_segment(x[0, 0].numpy())
    assert pred.predicted_class in ("N", "S", "V", "F")
    assert abs(sum(pred.probabilities.values()) - 1.0) < 1e-5


def test_class_weights_derived_from_training_labels_only():
    train_labels = np.array([0] * 100 + [1] * 25 + [2] * 16 + [3] * 4, dtype=np.int64)
    w_sqrt = compute_class_weights(train_labels, num_classes=4, strategy="sqrt_inverse")
    w_inv = compute_class_weights(train_labels, num_classes=4, strategy="inverse")
    w_none = compute_class_weights(train_labels, num_classes=4, strategy="unweighted")

    assert w_none is None
    assert w_sqrt is not None and w_inv is not None
    assert w_sqrt.shape == (4,)
    assert abs(float(w_sqrt.mean()) - 1.0) < 1e-5
    # Rarer classes receive strictly larger weights
    assert w_sqrt[0] < w_sqrt[1] < w_sqrt[2] < w_sqrt[3]
    # Sqrt-inverse is strictly less extreme than full inverse
    assert (w_sqrt[3] / w_sqrt[0]) < (w_inv[3] / w_inv[0])

    with pytest.raises(ValueError):
        compute_class_weights(np.array([0, 0, 1]), num_classes=4, strategy="sqrt_inverse")


def test_gradcam_1d_output_shape_and_bounds():
    model = ECGCNN1D(num_classes=4)
    seg = np.sin(np.linspace(0, 6 * np.pi, 256)).astype(np.float32)
    cam, pred_idx, probs = compute_gradcam_1d(model, seg)
    assert cam.shape == (256,)
    assert float(cam.min()) >= 0.0
    assert float(cam.max()) <= 1.0 + 1e-6
    assert 0 <= pred_idx < 4
    assert abs(float(probs.sum()) - 1.0) < 1e-5
