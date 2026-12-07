// Strictly prefix-causal online Pan-Tompkins-style QRS detector.
// Exact arithmetic port of src/ecg_classifier/data/causal_qrs.py (float64).
//
// Prefix-invariance guarantee: samples [0, warmup) only warm up the adaptive threshold;
// zero detections are emitted during warm-up; every detection decision at time t reads
// exclusively samples x[0..t].

#pragma once

#include <cstdint>
#include <vector>

namespace sphygmos {

struct CausalQRSResult {
    std::vector<int64_t> r_peaks;
    std::vector<int64_t> detect_samples;
    std::vector<int64_t> decision_samples;
    std::vector<double> delay_ms;
};

CausalQRSResult detect_qrs_causal(
    const std::vector<double>& raw_signal,
    int fs = 360,
    int post_samples = 18,
    double refractory_ms = 200.0,
    double mwi_ms = 150.0,
    double refine_back_ms = 90.0,
    double warmup_seconds = 1.5);

// Greedy sorted 1-to-1 EC57 matching within +/- tolerance_samples.
struct MatchResult {
    std::vector<int64_t> matched_det;
    std::vector<int64_t> matched_ref;
    int tp = 0, fp = 0, fn = 0;
};

MatchResult match_detected_to_reference(
    const std::vector<int64_t>& det_peaks,
    const std::vector<int64_t>& ref_peaks,
    int tolerance_samples = 54);

}  // namespace sphygmos
