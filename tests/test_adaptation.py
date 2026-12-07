"""Tests for the P2 unsupervised adaptation module — causality is the core contract."""

from __future__ import annotations

import numpy as np

from ecg_classifier.inference.adaptation import (
    NUM_CLASSES,
    AdaptationConfig,
    OnlinePatientAdapter,
    PriorAdapter,
    PrototypeAdapter,
    replay_adapted,
    softmax_np,
)


def _synth_seq(n: int = 200, dim: int = 64, seed: int = 0) -> tuple[list, list]:
    rng = np.random.default_rng(seed)
    logits = [rng.standard_normal(NUM_CLASSES) * 2.0 for _ in range(n)]
    xs = [rng.standard_normal(dim) for _ in range(n)]
    return logits, xs


def test_prefix_invariance_prior_and_proto() -> None:
    """Truncating the sequence must never change earlier adapted decisions."""
    logits, xs = _synth_seq()
    cfg = AdaptationConfig(use_prior=True, use_prototype=True, prior_warmup=5, proto_warmup=5)
    full = replay_adapted(logits, xs, cfg)
    for cut in (10, 37, 99, 150, 199):
        pref = replay_adapted(logits[:cut], xs[:cut], cfg)
        np.testing.assert_allclose(
            pref, full[:cut], atol=1e-10,
            err_msg=f"prefix-invariance violated at cutoff {cut}",
        )


def test_unadapted_replay_is_plain_softmax() -> None:
    logits, xs = _synth_seq(n=20)
    out = replay_adapted(logits, xs, None)
    for i, lg in enumerate(logits):
        np.testing.assert_allclose(out[i], softmax_np(np.asarray(lg, dtype=np.float64)), atol=1e-12)


def test_warmup_means_no_correction() -> None:
    """Inside warmup the corrected logits must equal the raw logits exactly."""
    cfg = AdaptationConfig(prior_warmup=50, proto_warmup=50)
    ad = OnlinePatientAdapter(cfg)
    rng = np.random.default_rng(1)
    for _ in range(30):
        lg = rng.standard_normal(NUM_CLASSES)
        x = rng.standard_normal(32)
        corrected = ad.correct(lg, x)
        np.testing.assert_array_equal(corrected, lg.astype(np.float64))
        ad.update(x, softmax_np(lg))


def test_prior_shifts_toward_empirical_class() -> None:
    """After many confident class-2 predictions, the prior correction must boost class 2."""
    p = PriorAdapter(alpha=1.0, conf_gate=0.5, warmup=10, ema_halflife=8.0)
    for _ in range(60):
        probs = np.array([0.02, 0.02, 0.94, 0.02])
        p.update(probs)
    lg = np.zeros(NUM_CLASSES)
    corrected = p.correct(lg)
    assert corrected[2] > corrected[0]
    assert corrected[2] > corrected[1]
    assert corrected[2] > corrected[3]


def test_prototype_no_correction_with_single_class() -> None:
    """With only one centroid there is no contrast direction; correction must be zero."""
    pp = PrototypeAdapter(beta=1.0, conf_gate=0.5, warmup=2)
    x = np.ones(16)
    for _ in range(20):
        pp.update(x, np.array([0.9, 0.03, 0.03, 0.04]))
    lg = np.zeros(NUM_CLASSES)
    corrected = pp.correct(lg, x)
    np.testing.assert_array_equal(corrected, lg)


def test_no_feedback_instant_collapse_within_warmup() -> None:
    """A pathological sequence that is one-class-confident must not corrupt decisions during warmup."""
    n = 25
    logits = [np.array([0.1, 0.1, 5.0, 0.1]) for _ in range(n)]
    xs = [np.random.default_rng(i).standard_normal(16) for i in range(n)]
    cfg = AdaptationConfig(prior_warmup=30, proto_warmup=30)
    out = replay_adapted(logits, xs, cfg)
    for i in range(n):
        np.testing.assert_allclose(out[i], softmax_np(logits[i]), atol=1e-10)
