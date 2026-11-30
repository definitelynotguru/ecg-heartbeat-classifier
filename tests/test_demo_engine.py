"""Unit tests for the deep DemoEngine dashboard seam."""

from __future__ import annotations

import time
from pathlib import Path

from ecg_classifier.inference.demo_engine import DemoEngine


def test_demo_engine_loads_fast_and_diagnoses_all_curated_samples() -> None:
    t0 = time.perf_counter()
    engine = DemoEngine.from_default_paths(Path("assets/demo_bundle.npz"))
    load_ms = (time.perf_counter() - t0) * 1000.0
    assert load_ms < 2000.0
    assert len(engine.samples) == 8
    assert len(engine.strips) == 3

    for i in range(len(engine.samples)):
        diag = engine.diagnose_beat(i, rr_scale=1.0, noise_std=0.05)
        assert diag.predicted_class in ("N", "S", "V", "F")
        assert 0.0 <= diag.confidence <= 1.0
        assert abs(sum(diag.probabilities.values()) - 1.0) < 1e-4
        assert diag.gradcam.shape == (256,)
        assert diag.waveform_perturbed.shape == (256,)


def test_demo_engine_runs_causal_qrs_strip_and_review_budget() -> None:
    engine = DemoEngine.from_default_paths(Path("assets/demo_bundle.npz"))
    qrs = engine.run_qrs_strip(0)
    assert qrs.tp > 0
    assert 0.0 <= qrs.recall <= 1.0
    assert 0.0 <= qrs.precision <= 1.0
    assert qrs.p95_delay_ms >= 50.0

    rb = engine.simulate_review_budget("INCART (32 pts)", 5)
    assert rb["s_pp"] == 61.5
    assert rb["s_fph"] == 37.8
