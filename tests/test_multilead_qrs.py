"""Wave 6.4 tests: multi-lead causal QRS detection (lead scoring, search-back, prefix-invariance)."""

from __future__ import annotations

import numpy as np

from ecg_classifier.data.multilead_qrs import (
    detect_qrs_causal_v2,
    detect_qrs_multilead_causal,
    lead_quality_scores,
)


def _synthetic_ecg(n: int = 3600, fs: int = 360, hr_hz: float = 1.2, amp: float = 1.0, noise: float = 0.02, seed: int = 0):
    rng = np.random.default_rng(seed)
    t = np.arange(n) / fs
    phase = (t * hr_hz) % 1.0
    # simple synthetic QRS: narrow gaussian spike every beat + small T wave
    spike = np.exp(-((phase - 0.1) ** 2) / (2 * 0.008**2)) - 0.3 * np.exp(-((phase - 0.13) ** 2) / (2 * 0.01**2))
    twave = 0.25 * np.exp(-((phase - 0.45) ** 2) / (2 * 0.05**2))
    sig = amp * (spike + twave) + noise * rng.standard_normal(n)
    return sig


def test_v2_detects_synthetic_beats() -> None:
    sig = _synthetic_ecg()
    rp, ds, dec, delay = detect_qrs_causal_v2(sig, fs=360)
    # 1.2 Hz over 10 s ~= 12 beats; lose a couple at warm-up and edges
    assert len(rp) >= 8, f"too few detections: {len(rp)}"
    assert np.all(np.diff(rp) > 0), "peaks must be strictly increasing"
    assert np.all(delay >= 0), "decision latency must be non-negative"


def test_v2_searchback_recovers_dropped_beat() -> None:
    """A beat whose amplitude is too small for the adapted threshold should still be caught
    by search-back (halved effective threshold once 1.66x median RR elapses)."""
    sig = _synthetic_ecg(n=3600 * 4, hr_hz=1.0)
    fs = 360
    # attenuate beats 6-8 to 35% amplitude (MWI energy ~12% of normal — below the adapted
    # threshold but within reach of the search-back halved threshold, since energy scales
    # quadratically with amplitude; a realistic low-amplitude/axis-shifted beat)
    for b in range(6, 9):
        center = int((b + 0.1) * fs)
        lo, hi = max(0, center - 30), min(len(sig), center + 30)
        sig[lo:hi] *= 0.35
    rp, *_ = detect_qrs_causal_v2(sig, fs=fs)
    # beats at ~1 Hz for 14 s => expect detection near every integer second beyond warmup
    # count detections within +/-150 ms of expected beat positions 10, 11, 12 (after the crushed region)
    hits = 0
    for b in range(10, 13):
        center = int((b + 0.1) * fs)
        if np.any(np.abs(rp - center) < int(0.15 * fs)):
            hits += 1
    assert hits >= 2, "post-dropout beats should be recovered"
    # and at least one detection inside the crushed region thanks to search-back
    crushed_region = rp[(rp > 6 * fs) & (rp < 9 * fs)]
    assert len(crushed_region) >= 1, "search-back should fire inside the low-amplitude region"


def test_v2_prefix_invariance() -> None:
    """Detections emitted up to cutoff t on the full signal == detections on the truncated signal."""
    sig = _synthetic_ecg(n=3600 * 6, hr_hz=1.1, seed=3)
    fs = 360
    rp_full, ds_full, _, _ = detect_qrs_causal_v2(sig, fs=fs)
    for cutoff_s in [4.0, 7.5, 11.0, 15.5]:
        cutoff = int(cutoff_s * fs)
        rp_pre, ds_pre, _, _ = detect_qrs_causal_v2(sig[:cutoff], fs=fs)
        full_before = ds_full[ds_full < cutoff]
        assert len(full_before) == len(ds_pre), f"detection count mismatch at {cutoff_s}s: {len(full_before)} vs {len(ds_pre)}"
        assert np.array_equal(full_before, ds_pre), f"detection samples differ at cutoff {cutoff_s}s"


def test_lead_scoring_prefers_qrs_lead_over_noise() -> None:
    fs = 360
    n = 3600 * 3
    good = _synthetic_ecg(n=n, fs=fs, amp=1.0, noise=0.02, seed=1)
    rng = np.random.default_rng(7)
    noise_only = 0.4 * rng.standard_normal(n)  # strong noise, no periodic QRS
    flat = np.zeros(n)
    mat = np.stack([noise_only, good, flat], axis=1)
    scores = lead_quality_scores(mat, fs=fs, warmup_seconds=3.0)
    assert int(np.argmax(scores)) == 1, f"should pick the periodic-QRS lead, got scores {scores}"
    assert scores[2] == 0.0, "flat lead must score zero"


def test_multilead_end_to_end() -> None:
    fs = 360
    n = 3600 * 5
    rng = np.random.default_rng(11)
    weak = _synthetic_ecg(n=n, fs=fs, amp=0.05, noise=0.15, seed=5)  # QRS buried in noise
    strong = _synthetic_ecg(n=n, fs=fs, amp=1.0, noise=0.02, seed=5)
    mat = np.stack([weak, strong], axis=1)
    res = detect_qrs_multilead_causal(mat, fs=fs)
    assert res.selected_lead == 1
    assert len(res.r_peaks) >= 3
    assert res.lead_scores.shape == (2,)
    assert np.all(res.delay_ms >= 0)
