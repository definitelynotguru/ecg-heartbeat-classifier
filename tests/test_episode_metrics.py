"""Tests for episode-based alarm evaluation (Wave 6.5)."""

from __future__ import annotations

import numpy as np

from ecg_classifier.evaluation.episode_metrics import (
    compute_episode_metrics,
    episodes_overlap,
    extract_episodes,
)


def test_extract_episodes_min_run() -> None:
    # V=2; runs of 1, 3, 2 consecutive V beats — only the 3-run counts
    labels = np.array([0, 2, 0, 2, 2, 2, 0, 2, 2, 0], dtype=np.int64)
    peaks = np.arange(10) * 100
    eps = extract_episodes(labels, peaks, target_idx=2, min_run=3)
    assert eps == [(300, 500)]


def test_extract_episodes_trailing_run() -> None:
    labels = np.array([0, 2, 2, 2], dtype=np.int64)
    peaks = np.arange(4) * 100
    assert extract_episodes(labels, peaks, 2, min_run=3) == [(100, 300)]


def test_episodes_overlap_logic() -> None:
    assert episodes_overlap((0, 10), (5, 15))
    assert episodes_overlap((5, 15), (0, 10))
    assert episodes_overlap((0, 10), (0, 10))
    assert not episodes_overlap((0, 10), (11, 20))


def test_compute_episode_metrics_counts() -> None:
    # one record, 20 beats; true V run at beats 5-9, predicted V run overlapping at 7-11,
    # plus a false predicted run at 15-18
    y_t = np.zeros(20, dtype=np.int64)
    y_p = np.zeros(20, dtype=np.int64)
    y_t[5:10] = 2
    y_p[7:12] = 2
    y_p[15:19] = 2
    peaks = np.arange(20) * 300
    recs = np.array(["r1"] * 20)
    out = compute_episode_metrics(y_t, y_p, peaks, recs, fs=360.0, min_run=3, classes=("V",))
    v = out["classes"]["V"]
    assert v["true_episodes"] == 1
    assert v["detected_episodes"] == 1
    assert v["episode_sensitivity"] == 1.0
    assert v["false_episode_alarms"] == 1


def test_compute_episode_metrics_missed_episode() -> None:
    y_t = np.zeros(12, dtype=np.int64)
    y_p = np.zeros(12, dtype=np.int64)
    y_t[3:6] = 1  # true S episode never predicted
    peaks = np.arange(12) * 300
    recs = np.array(["r1"] * 12)
    out = compute_episode_metrics(y_t, y_p, peaks, recs, min_run=3, classes=("S",))
    s = out["classes"]["S"]
    assert s["true_episodes"] == 1
    assert s["detected_episodes"] == 0
    assert s["missed_episodes"] == 1
    assert s["false_episode_alarms"] == 0


def test_compute_episode_metrics_async_detection_output() -> None:
    from ecg_classifier.evaluation.episode_metrics import compute_episode_metrics_async

    # truth: 10 ref beats, V run at 4-6. predictions: detector sequence with extra spurious
    # beat inserted (shifting indices) but overlapping V run, plus false S run elsewhere
    y_t = np.zeros(10, dtype=np.int64)
    y_t[4:7] = 2
    p_t = np.arange(10) * 300
    y_p = np.zeros(12, dtype=np.int64)
    y_p[4:8] = 2  # overlapping predicted VT episode
    y_p[9:12] = 1  # false SVT episode
    p_p = np.array([0, 290, 310, 590, 880, 1180, 1480, 1780, 2080, 3800, 4100, 4400])
    rt = np.array(["r1"] * 10)
    rp_ = np.array(["r1"] * 12)
    out = compute_episode_metrics_async(y_t, p_t, y_p, p_p, rt, rp_, min_run=3, classes=("S", "V"))
    assert out["classes"]["V"]["detected_episodes"] == 1
    assert out["classes"]["V"]["false_episode_alarms"] == 0
    assert out["classes"]["S"]["false_episode_alarms"] == 1
    assert out["classes"]["S"]["true_episodes"] == 0
