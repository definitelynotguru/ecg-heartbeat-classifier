"""Unit tests for external DB preprocessing, strict INCART patient IDs, fixed-class bootstrap, and patient-CV thresholds."""

from __future__ import annotations

import warnings
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from ecg_classifier.data.external_dbs import (
    _extract_patient_id,
    _select_external_channel,
    prepare_external_database,
    resample_signal_and_peaks,
)
from ecg_classifier.evaluation.bootstrap import patient_bootstrap_ci
from ecg_classifier.evaluation.metrics import compute_classification_metrics
from ecg_classifier.evaluation.thresholds import tune_class_multipliers_patient_cv


def test_resample_signal_and_peaks_128_and_257_to_360() -> None:
    sig_128 = np.sin(np.linspace(0.0, 20.0 * np.pi, 1280, dtype=np.float64))
    peaks_128 = np.array([128, 256, 640], dtype=np.int64)
    res_sig, res_peaks = resample_signal_and_peaks(sig_128, peaks_128, orig_fs=128, target_fs=360)
    assert res_sig.shape[0] == 3600
    assert res_peaks.tolist() == [360, 720, 1800]

    sig_257 = np.cos(np.linspace(0.0, 10.0 * np.pi, 2570, dtype=np.float64))
    peaks_257 = np.array([257, 514, 2569], dtype=np.int64)
    res_sig2, res_peaks2 = resample_signal_and_peaks(sig_257, peaks_257, orig_fs=257, target_fs=360)
    assert res_sig2.shape[0] == 3600
    assert res_peaks2[0] == 360
    assert res_peaks2[1] == 720
    assert res_peaks2[-1] <= res_sig2.shape[0] - 1


def test_select_external_channel_priority_and_fallback() -> None:
    assert _select_external_channel(["V1", "MLII", "II"]) == (1, "MLII")
    assert _select_external_channel(["I", "II", "V5"]) == (1, "II")
    assert _select_external_channel(["ECG1", "ECG2"]) == (0, "ECG1")
    assert _select_external_channel(["LEAD_X", "LEAD_Y"]) == (0, "LEAD_X")


def test_extract_patient_id_strict_for_incart_and_fallback_for_svdb() -> None:
    assert _extract_patient_id("incartdb", "I01", ["<age>: 65 <sex>: M patient 7"]) == "incartdb_p07"
    assert _extract_patient_id("incartdb", "I42", ["Patient #23"]) == "incartdb_p23"
    with pytest.raises(ValueError, match="missing a parseable 'patient <id>'"):
        _extract_patient_id("incartdb", "I99", ["no id here"])
    with pytest.raises(ValueError, match="missing a parseable 'patient <id>'"):
        _extract_patient_id("incartdb", "I99", None)
    assert _extract_patient_id("svdb", "800", None) == "svdb_800"


def test_prepare_external_database_fails_loudly_without_writing_cache(tmp_path: Path) -> None:
    proc_path = tmp_path / "incartdb.npz"
    meta_path = tmp_path / "incartdb_audit.json"
    with (
        patch("ecg_classifier.data.external_dbs.wfdb.get_record_list", return_value=["I01", "I02"]),
        patch("ecg_classifier.data.external_dbs.wfdb.dl_database", return_value=None),
        patch("ecg_classifier.data.external_dbs.wfdb.rdrecord", side_effect=OSError("corrupt file")),
    ):
        with pytest.raises(RuntimeError, match="Failed to load 2 required incartdb record"):
            prepare_external_database(
                db_name="incartdb",
                raw_dir=tmp_path / "raw",
                processed_path=proc_path,
                metadata_path=meta_path,
                force_reprocess=True,
            )
    assert not proc_path.exists()
    assert not meta_path.exists()


def test_fixed_class_balanced_accuracy_and_bootstrap_with_absent_class() -> None:
    # Only classes 0 and 1 appear in y_true, while y_pred also predicts class 2.
    y_true = np.array([0, 0, 0, 1, 1, 1], dtype=np.int64)
    y_pred = np.array([0, 0, 2, 1, 1, 0], dtype=np.int64)
    subjects = np.array(["p1", "p1", "p1", "p2", "p2", "p2"])

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        m = compute_classification_metrics(y_true, y_pred)
        ci = patient_bootstrap_ci(y_true, y_pred, subjects, n_bootstrap=20, seed=7)

    # Fixed 4-class balanced accuracy == macro_recall == (2/3 + 2/3 + 0 + 0) / 4 == 1/3
    assert abs(m["overall"]["balanced_accuracy"] - m["overall"]["macro_recall"]) < 1e-12
    assert abs(m["overall"]["balanced_accuracy"] - (1.0 / 3.0)) < 1e-6
    assert ci["n_bootstrap"] == 20
    assert not any("y_pred contains classes not in y_true" in str(w.message) for w in caught)


def test_tune_class_multipliers_patient_cv_runs_disjoint_folds() -> None:
    rng = np.random.default_rng(42)
    n_subjects = 6
    y_parts, p_parts, s_parts = [], [], []
    for s in range(n_subjects):
        y = np.array([0] * 30 + [1] * 6 + [2] * 6 + [3] * 2, dtype=np.int64)
        logits = rng.normal(0.0, 0.3, size=(len(y), 4))
        for i, cls in enumerate(y):
            logits[i, cls] += 2.0 if cls != 1 else 0.6
        probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
        y_parts.append(y)
        p_parts.append(probs)
        s_parts.append(np.full(len(y), f"subj_{s}"))

    mult, oof_f1, folds = tune_class_multipliers_patient_cv(
        np.concatenate(y_parts),
        np.concatenate(p_parts),
        np.concatenate(s_parts),
        n_splits=3,
    )
    assert mult.shape == (4,)
    assert abs(float(mult[0]) - 1.0) < 1e-6
    assert 0.0 <= oof_f1 <= 1.0
    assert len(folds) == 3


def test_edb_subject_aliasing_maps_multi_record_patients_to_79_subjects() -> None:
    assert _extract_patient_id("edb", "e0118", []) == "edb_e0118"
    assert _extract_patient_id("edb", "e0119", []) == "edb_e0118"
    assert _extract_patient_id("edb", "e0122", []) == "edb_e0118"
    assert _extract_patient_id("edb", "e0126", []) == "edb_e0123"
    assert _extract_patient_id("edb", "e0103", []) == "edb_e0103"
