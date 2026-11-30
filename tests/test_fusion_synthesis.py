"""Unit tests for Wave 4.2 same-record N/V fusion synthesis and fast exact bootstrap CI."""

from __future__ import annotations

import numpy as np

from ecg_classifier.data.dataset import BeatPartition
from ecg_classifier.data.fusion_synthesis import synthesize_same_record_fusion
from ecg_classifier.evaluation.bootstrap import _metrics_from_cm, paired_patient_bootstrap_diff_ci, patient_bootstrap_ci
from ecg_classifier.evaluation.metrics import compute_classification_metrics


def _make_two_record_partition() -> BeatPartition:
    rng = np.random.default_rng(7)
    # Record A has both N (10) and V (5); Record B has only N (10) so must produce 0 synthetic F.
    n_a_n, n_a_v, n_b_n = 10, 5, 10
    total = n_a_n + n_a_v + n_b_n
    X = rng.standard_normal((total, 256)).astype(np.float32)
    y = np.array([0] * n_a_n + [2] * n_a_v + [0] * n_b_n, dtype=np.int64)
    rids = np.array(["A"] * (n_a_n + n_a_v) + ["B"] * n_b_n)
    sids = np.array(["subA"] * (n_a_n + n_a_v) + ["subB"] * n_b_n)
    return BeatPartition(
        X=X,
        y=y,
        record_ids=rids,
        subject_ids=sids,
        r_peaks=np.arange(total, dtype=np.int64) * 300,
        raw_symbols=np.array(["N"] * n_a_n + ["V"] * n_a_v + ["N"] * n_b_n),
        rr_features=np.ones((total, 6), dtype=np.float32),
        template_residuals=np.zeros((total, 256), dtype=np.float32),
        template_scalars=np.ones((total, 3), dtype=np.float32),
    )


def test_fusion_synthesis_strictly_same_record_and_valid_shapes() -> None:
    part = _make_two_record_partition()
    aug = synthesize_same_record_fusion(part, target_count=30, seed=42)

    assert len(aug.y) == len(part.y) + 30
    syn_mask = aug.raw_symbols == "F_syn"
    assert int(syn_mask.sum()) == 30
    assert np.all(aug.y[syn_mask] == 3)
    # Record B has no V beats, so zero synthetic beats may belong to Record B / subB.
    assert set(aug.record_ids[syn_mask].tolist()) == {"A"}
    assert set(aug.subject_ids[syn_mask].tolist()) == {"subA"}
    assert aug.template_residuals is not None and aug.template_residuals.shape == aug.X.shape
    assert aug.template_scalars is not None and aug.template_scalars.shape == (len(aug.y), 3)
    assert np.isfinite(aug.X).all()
    assert np.isfinite(aug.template_residuals).all()
    assert np.isfinite(aug.template_scalars).all()


def test_fast_cm_metrics_match_sklearn_exactly() -> None:
    rng = np.random.default_rng(99)
    y_true = rng.integers(0, 4, size=500)
    y_pred = rng.integers(0, 4, size=500)
    ref = compute_classification_metrics(y_true, y_pred)
    cm = np.asarray(ref["confusion_matrix"], dtype=np.int64)
    acc, mf1, bal, mcc, f1 = _metrics_from_cm(cm)
    assert abs(acc - ref["overall"]["accuracy"]) < 1e-4
    assert abs(mf1 - ref["overall"]["macro_f1"]) < 1e-4
    assert abs(bal - ref["overall"]["balanced_accuracy"]) < 1e-4
    assert abs(mcc - ref["overall"]["mcc"]) < 1e-4

    boot = patient_bootstrap_ci(y_true, y_pred, subject_ids=np.repeat(["p1", "p2", "p3", "p4", "p5"], 100), n_bootstrap=200, seed=42)
    assert boot["n_subjects"] == 5
    assert 0.0 <= boot["overall"]["macro_f1"]["ci_low"] <= boot["overall"]["macro_f1"]["ci_high"] <= 1.0


def test_paired_patient_bootstrap_detects_clear_improvement_and_zero_self_diff() -> None:
    rng = np.random.default_rng(17)
    y_true = rng.integers(0, 4, size=600)
    sids = np.repeat([f"p{i}" for i in range(12)], 50)
    # Model A is noisy; Model B is exact on 85% of beats
    y_a = np.where(rng.random(600) < 0.5, y_true, (y_true + 1) % 4)
    y_b = np.where(rng.random(600) < 0.85, y_true, (y_true + 1) % 4)

    self_diff = paired_patient_bootstrap_diff_ci(y_true, y_a, y_a, sids, n_bootstrap=200, seed=42)
    assert self_diff["overall"]["mcc"]["point_diff"] == 0.0
    assert self_diff["overall"]["mcc"]["ci_low"] == 0.0
    assert self_diff["overall"]["mcc"]["ci_high"] == 0.0

    imp = paired_patient_bootstrap_diff_ci(y_true, y_a, y_b, sids, n_bootstrap=300, seed=42)
    assert imp["overall"]["mcc"]["ci_low"] > 0.0
    assert imp["overall"]["mcc"]["excludes_zero"] is True
    assert imp["overall"]["macro_f1"]["ci_low"] > 0.0
