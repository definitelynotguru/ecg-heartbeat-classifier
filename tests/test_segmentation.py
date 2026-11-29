"""Tests for R-peak-centered heartbeat segmentation and boundary handling."""

import numpy as np
import pytest

from ecg_classifier.data.segmentation import extract_single_window, segment_record_beats


def test_extract_single_window_interior():
    sig = np.arange(1000, dtype=np.float32)
    seg, status = extract_single_window(sig, r_peak=200, pre_samples=90, post_samples=166, boundary_mode="drop")
    assert status == "ok"
    assert seg is not None
    assert seg.shape == (256,)
    assert seg[0] == 110.0
    assert seg[90] == 200.0
    assert seg[-1] == 365.0


def test_extract_single_window_boundary_drop_and_edge_padding():
    sig = np.arange(500, dtype=np.float32)

    # Left boundary drop
    seg_drop, status_drop = extract_single_window(sig, r_peak=20, pre_samples=90, post_samples=166, boundary_mode="drop")
    assert seg_drop is None
    assert status_drop == "dropped"

    # Left boundary edge pad
    seg_pad, status_pad = extract_single_window(sig, r_peak=20, pre_samples=90, post_samples=166, boundary_mode="edge")
    assert status_pad == "padded"
    assert seg_pad is not None
    assert seg_pad.shape == (256,)
    assert np.all(seg_pad[:70] == sig[0])
    assert seg_pad[90] == 20.0

    # Right boundary edge pad
    seg_rpad, status_rpad = extract_single_window(sig, r_peak=450, pre_samples=90, post_samples=166, boundary_mode="edge")
    assert status_rpad == "padded"
    assert seg_rpad is not None
    assert seg_rpad.shape == (256,)
    assert np.all(seg_rpad[-116:] == sig[-1])


def test_segment_record_beats_filters_q_and_non_beats_and_preserves_dimensions():
    rng = np.random.default_rng(7)
    sig = rng.normal(0.0, 1.0, size=2000).astype(np.float32)
    samples = np.array([10, 300, 600, 900, 1200, 1500, 1950], dtype=np.int64)
    symbols = ["N", "N", "A", "V", "F", "Q", "+"]

    res_drop = segment_record_beats(sig, samples, symbols, pre_samples=90, post_samples=166, boundary_mode="drop")
    assert res_drop.segments.shape == (4, 256)
    assert res_drop.labels.tolist() == [0, 1, 2, 3]
    assert res_drop.dropped_boundary_count == 1
    assert res_drop.padded_boundary_count == 0

    res_edge = segment_record_beats(sig, samples, symbols, pre_samples=90, post_samples=166, boundary_mode="edge")
    assert res_edge.segments.shape == (5, 256)
    assert res_edge.labels.tolist() == [0, 0, 1, 2, 3]
    assert res_edge.dropped_boundary_count == 0
    assert res_edge.padded_boundary_count == 1

    with pytest.raises(ValueError):
        extract_single_window(sig, r_peak=10, boundary_mode="invalid")
