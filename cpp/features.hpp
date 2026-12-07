// Strictly causal streaming feature extraction — exact port of the Python reference:
//   compute_strict_causal_rr_features (4 features, zero future-beat lookahead)
//   compute_record_template_features (causal 32-beat median template residual + 3 scalars)
//   per-window z-score normalization (population std, float64 math, fp32 output)
//
// Streaming contract: 108-sample windows [r-90, r+18) at 360 Hz, aux order:
//   [pre_rr_sec, local_mean_rr_sec, pre_rr_ratio, local_rr_ratio,
//    template_corr, qrs_residual_rms, p_wave_residual_rms]

#pragma once

#include <cstdint>
#include <vector>

namespace sphygmos {

constexpr int kStreamPreSamples = 90;
constexpr int kStreamPostSamples = 18;
constexpr int kStreamWindowLen = 108;
constexpr int kTemplateCausalWindow = 32;

// z-score a window in place (population std); returns false if std < eps (window zeroed)
bool zscore_inplace(std::vector<float>& w, double eps = 1e-8);

// 4 strictly causal RR features for a beat sequence. Returns (n x 4) row-major.
std::vector<std::vector<float>> strict_causal_rr_features(
    const std::vector<int64_t>& r_peaks,
    int fs = 360,
    int local_window = 10,
    int causal_median_window = 32,
    double min_rr_sec = 0.15,
    double max_rr_sec = 3.0,
    double default_rr_sec = 0.8);

// Online causal template tracker: feed z-scored windows in beat order; for each beat i>=1
// computes the elementwise median over up to 32 preceding beats, residual (clipped +/-6),
// cosine corr, qrs/p residual rms. Beat 0: zero residual, scalars [1,0,0].
class CausalTemplateTracker {
public:
    struct Out {
        std::vector<float> residual;  // 108 floats (fp32)
        float corr = 1.0f;
        float qrs_rms = 0.0f;
        float p_rms = 0.0f;
    };
    // process one z-scored window (108 floats); returns residual+scalars for THIS beat
    Out process(const std::vector<float>& zwindow);

private:
    std::vector<std::vector<float>> history_;  // up to 32 past windows
};

}  // namespace sphygmos
