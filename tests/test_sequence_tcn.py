"""Unit tests for strictly causal Wave 3.2 beat-sequence TCN."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from ecg_classifier.data.dataset import BeatPartition
from ecg_classifier.models.cnn1d import ECGCNN1D
from ecg_classifier.models.sequence_tcn import (
    CausalBeatTCN,
    load_sequence_checkpoint,
    predict_mean_ensemble,
    predict_partition_sequence,
    save_sequence_checkpoint,
)


def test_causal_tcn_has_zero_future_leakage() -> None:
    torch.manual_seed(0)
    model = CausalBeatTCN(in_dim=77, hidden_dim=32, num_classes=4, dilations=(1, 2, 4, 8))
    model.eval()
    assert model.receptive_field == 31

    x_a = torch.randn(1, 77, 40)
    x_b = x_a.clone()
    x_b[:, :, 20:] = torch.randn(1, 77, 20) * 5.0

    with torch.no_grad():
        y_a = model(x_a)
        y_b = model(x_b)

    assert y_a.shape == (1, 4, 40)
    # Perturbing beats >= 20 must have ZERO effect on outputs for beats < 20
    torch.testing.assert_close(y_a[:, :, :20], y_b[:, :, :20], atol=1e-6, rtol=1e-6)


def test_causal_tcn_isolates_records_and_reloads_checkpoint(tmp_path: Path) -> None:
    torch.manual_seed(1)
    model = CausalBeatTCN(in_dim=16, hidden_dim=16, num_classes=4, dilations=(1, 2, 4))
    ckpt = tmp_path / "seq_tcn.pt"
    save_sequence_checkpoint(ckpt, model, epoch=3, val_macro_f1=0.71)
    reloaded, info = load_sequence_checkpoint(ckpt)
    assert info["epoch"] == 3
    assert reloaded.receptive_field == 15

    rng = np.random.default_rng(42)
    feats = rng.standard_normal((30, 16)).astype(np.float32)
    rids = np.array(["R1"] * 15 + ["R2"] * 15)

    _, probs_a = predict_partition_sequence(reloaded, feats, rids)
    feats_mod = feats.copy()
    feats_mod[:15] *= -10.0  # Perturb Record R1 massively
    _, probs_b = predict_partition_sequence(reloaded, feats_mod, rids)

    # Record R2 predictions must be completely unaffected by Record R1
    np.testing.assert_allclose(probs_a[15:], probs_b[15:], atol=1e-6)


def test_mean_ensemble_averages_cnn_and_tcn_probabilities_exactly() -> None:
    torch.manual_seed(3)
    encoder = ECGCNN1D(num_classes=4, num_rr_features=9, in_channels=2)
    tcn = CausalBeatTCN(in_dim=77, hidden_dim=16, num_classes=4, dilations=(1, 2))
    rng = np.random.default_rng(11)
    n = 12
    part = BeatPartition(
        X=rng.standard_normal((n, 256)).astype(np.float32),
        y=np.zeros(n, dtype=np.int64),
        record_ids=np.array(["100"] * n),
        subject_ids=np.array(["100"] * n),
        r_peaks=np.arange(n, dtype=np.int64) * 300,
        raw_symbols=np.array(["N"] * n),
        rr_features=np.ones((n, 6), dtype=np.float32),
        template_residuals=np.zeros((n, 256), dtype=np.float32),
        template_scalars=np.ones((n, 3), dtype=np.float32),
    )
    ens_pred, ens_probs, cnn_probs, tcn_probs = predict_mean_ensemble(encoder, tcn, part, tcn_weight=0.5)
    assert ens_pred.shape == (n,)
    assert ens_probs.shape == (n, 4)
    np.testing.assert_allclose(ens_probs, 0.5 * cnn_probs + 0.5 * tcn_probs, atol=1e-6)
    np.testing.assert_array_equal(ens_pred, np.argmax(ens_probs, axis=1))
