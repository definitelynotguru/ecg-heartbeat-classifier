#include "dsp.hpp"

#include <cmath>
#include <stdexcept>

namespace sphygmos {

// scipy lfilter_zi closed form for a 2nd-order section (b,a length 3, a0=1):
//   y_inf = (b0+b1+b2)/(a0+a1+a2)
//   d = b - y_inf*a (elementwise, length 3)
//   zi = flip(cumsum(flip(d)))[1:]  -> zi[0] = d[1]+d[2], zi[1] = d[2]
//     (verify: flip(d)=[d2,d1,d0], cumsum=[d2,d2+d1,d2+d1+d0], flip back=[d0+d1+d2, d1+d2, d2], drop first)
static inline void lfilter_zi2(const double* b, const double* a, double* zi) {
    double bs = b[0] + b[1] + b[2];
    double as = a[0] + a[1] + a[2];
    double y_inf = bs / as;
    double d1 = b[1] - y_inf * a[1];
    double d2 = b[2] - y_inf * a[2];
    zi[0] = d1 + d2;
    zi[1] = d2;
}

std::vector<double> sosfilt_causal(const std::vector<double>& x, const double sos[][6], int n_sections) {
    if (x.empty()) return {};
    // scipy sosfilt_zi: cascade of per-section step steady states scaled by cumulative DC gain,
    // then multiplied by x[0].
    std::vector<std::array<double, 2>> z(n_sections);
    double scale = x[0];
    for (int s = 0; s < n_sections; ++s) {
        const double* b = sos[s];
        const double* a = sos[s] + 3;
        double zi1[2];
        lfilter_zi2(b, a, zi1);
        z[s][0] = scale * zi1[0];
        z[s][1] = scale * zi1[1];
        scale *= (b[0] + b[1] + b[2]) / (a[0] + a[1] + a[2]);
        // note: scipy multiplies the unit-step zi (x0=1) by the running DC-gain scale,
        // and the whole thing by x[0] at the call site; folding x[0] into the initial scale
        // is algebraically identical because DC gain is dimensionless per section.
    }
    std::vector<double> cur = x;
    std::vector<double> out(x.size());
    for (int s = 0; s < n_sections; ++s) {
        const double b0 = sos[s][0], b1 = sos[s][1], b2 = sos[s][2];
        const double a1 = sos[s][4], a2 = sos[s][5];
        double z0 = z[s][0], z1 = z[s][1];
        for (size_t t = 0; t < cur.size(); ++t) {
            double xn = cur[t];
            double yn = b0 * xn + z0;
            z0 = b1 * xn - a1 * yn + z1;
            z1 = b2 * xn - a2 * yn;
            out[t] = yn;
        }
        cur = out;
    }
    return cur;
}

std::vector<double> resample_linear(const std::vector<double>& sig, double orig_fs, double target_fs) {
    if (sig.empty()) return {};
    if (orig_fs == target_fs) return sig;
    const int64_t n_in = static_cast<int64_t>(sig.size());
    const int64_t n_out = static_cast<int64_t>(std::llround(static_cast<double>(n_in) * target_fs / orig_fs));
    std::vector<double> out(n_out);
    for (int64_t i = 0; i < n_out; ++i) {
        double t_sec = static_cast<double>(i) / target_fs;
        double pos = t_sec * orig_fs;  // position in input samples
        int64_t j = static_cast<int64_t>(pos);
        if (j >= n_in - 1) {
            out[i] = sig[n_in - 1];
        } else {
            double frac = pos - static_cast<double>(j);
            out[i] = sig[j] * (1.0 - frac) + sig[j + 1] * frac;
        }
    }
    return out;
}

}  // namespace sphygmos
