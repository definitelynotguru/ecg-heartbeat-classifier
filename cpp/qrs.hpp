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

// v2: Pan-Tompkins search-back. When no detection fires for 1.66x the running median RR,
// the effective threshold halves until the next detection. Same prefix-invariance contract.
CausalQRSResult detect_qrs_causal_v2(
    const std::vector<double>& raw_signal,
    int fs = 360,
    int post_samples = 18,
    double refractory_ms = 200.0,
    double mwi_ms = 150.0,
    double refine_back_ms = 90.0,
    double warmup_seconds = 1.5,
    double searchback_rr_factor = 1.66,
    double searchback_thr_frac = 0.5);

// Regular-peak periodicity score per lead over [0, warmup_seconds). Higher is better.
// signals: n_samples x n_leads row-major (sample-major: index t*n_leads + ch).
std::vector<double> lead_quality_scores(
    const std::vector<double>& signals,
    int64_t n_samples,
    int n_leads,
    int fs = 360,
    double warmup_seconds = 3.0);

struct MultiLeadQRSResult {
    CausalQRSResult qrs;
    int selected_lead = 0;
    std::vector<double> scores;
};

// Strictly prefix-causal: lead scoring reads only the warmup window, during which the
// detector emits zero detections, so detection output is invariant to any prefix cut.
MultiLeadQRSResult detect_qrs_multilead_causal(
    const std::vector<double>& signals,
    int64_t n_samples,
    int n_leads,
    int fs = 360,
    int post_samples = 18,
    double warmup_seconds = 3.0);

// Union detection over the top-n_voting scored leads with first-wins causal merging:
// emit the first detection immediately, suppress detections in the other stream within
// merge_gap of an emitted one. Exactly implementable online with zero added latency.
MultiLeadQRSResult detect_qrs_union_causal(
    const std::vector<double>& signals,
    int64_t n_samples,
    int n_leads,
    int fs = 360,
    int post_samples = 18,
    double warmup_seconds = 3.0,
    double merge_gap_ms = 222.0,
    int n_voting = 2);

}  // namespace sphygmos
