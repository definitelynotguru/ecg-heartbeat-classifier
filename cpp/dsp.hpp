// Strictly causal DSP components matching scipy semantics exactly (float64):
//   - sosfilt_causal: transposed direct form II cascade with scipy-exact zi initialization
//   - resample_linear: np.interp-equivalent causal linear resampler
//
// zi initialization ports scipy.signal.sosfilt_zi closed form:
//   per section: y_inf = sum(b)/sum(a); zi_section = scale * flip(cumsum(flip(b - y_inf*a)))[1:]
//   cascaded by DC-gain scaling, then multiplied by x[0] at runtime.

#pragma once

#include <cmath>
#include <cstdint>
#include <vector>

namespace sphygmos {

// Causal one-pass SOS filter with x[0]-scaled steady-state initial conditions.
// sos: n_sections x 6 (b0,b1,b2,a0,a1,a2), a0 assumed 1. Input/output float64.
std::vector<double> sosfilt_causal(const std::vector<double>& x, const double sos[][6], int n_sections);

// np.interp-equivalent linear resample from orig_fs to target_fs.
// Returns resampled signal; peaks are scaled+rounded exactly like the Python reference.
std::vector<double> resample_linear(const std::vector<double>& sig, double orig_fs, double target_fs);

inline std::vector<int64_t> resample_peaks(const std::vector<int64_t>& peaks, double orig_fs, double target_fs, int64_t n_out) {
    double scale = target_fs / orig_fs;
    std::vector<int64_t> out;
    out.reserve(peaks.size());
    for (int64_t p : peaks) {
        int64_t np = static_cast<int64_t>(std::llround(p * scale));
        if (np < 0) np = 0;
        if (np > n_out - 1) np = n_out - 1;
        out.push_back(np);
    }
    return out;
}

}  // namespace sphygmos
