#include "features.hpp"

#include <algorithm>
#include <cmath>

namespace sphygmos {

bool zscore_inplace(std::vector<float>& w, double eps) {
    double mean = 0.0;
    for (float v : w) mean += v;
    mean /= static_cast<double>(w.size());
    double var = 0.0;
    for (float v : w) {
        double d = v - mean;
        var += d * d;
    }
    var /= static_cast<double>(w.size());
    double std_dev = std::sqrt(var);
    if (std_dev < eps) {
        for (auto& v : w) v = 0.0f;
        return false;
    }
    for (auto& v : w) v = static_cast<float>((static_cast<double>(v) - mean) / std_dev);
    return true;
}

// np.median semantics: average of two middle elements for even counts
static double median_exact(std::vector<double> vals) {
    if (vals.empty()) return 0.0;
    std::sort(vals.begin(), vals.end());
    size_t n = vals.size();
    if (n % 2 == 1) return vals[n / 2];
    return 0.5 * (vals[n / 2 - 1] + vals[n / 2]);
}

std::vector<std::vector<float>> strict_causal_rr_features(
    const std::vector<int64_t>& r_peaks,
    int fs,
    int local_window,
    int causal_median_window,
    double min_rr_sec,
    double max_rr_sec,
    double default_rr_sec) {
    const size_t n = r_peaks.size();
    std::vector<std::vector<float>> out(n, std::vector<float>(4, 0.0f));
    if (n == 0) return out;

    std::vector<double> pre_rr(n, default_rr_sec);
    for (size_t i = 1; i < n; ++i) {
        double d = static_cast<double>(r_peaks[i] - r_peaks[i - 1]) / fs;
        pre_rr[i] = std::min(max_rr_sec, std::max(min_rr_sec, d));
    }

    for (size_t i = 0; i < n; ++i) {
        size_t loc_start = (i + 1 > static_cast<size_t>(local_window)) ? i + 1 - local_window : 0;
        size_t med_start = (i + 1 > static_cast<size_t>(causal_median_window)) ? i + 1 - causal_median_window : 0;
        double loc_sum = 0.0;
        int cnt = 0;
        for (size_t j = loc_start; j <= i; ++j) {
            loc_sum += pre_rr[j];
            ++cnt;
        }
        double local_mean = loc_sum / cnt;
        std::vector<double> window_vals(pre_rr.begin() + med_start, pre_rr.begin() + i + 1);
        double patient_med = std::max(0.25, median_exact(window_vals));

        double pre_ratio = std::min(4.0, std::max(0.2, pre_rr[i] / patient_med));
        double local_ratio = std::min(4.0, std::max(0.2, local_mean / patient_med));
        out[i][0] = static_cast<float>(pre_rr[i]);
        out[i][1] = static_cast<float>(local_mean);
        out[i][2] = static_cast<float>(pre_ratio);
        out[i][3] = static_cast<float>(local_ratio);
    }
    return out;
}

CausalTemplateTracker::Out CausalTemplateTracker::process(const std::vector<float>& zwindow) {
    Out out;
    out.residual.assign(kStreamWindowLen, 0.0f);
    if (history_.empty()) {
        history_.push_back(zwindow);
        return out;  // beat 0: zero residual, default scalars
    }
    // elementwise median over up to last 32 windows (np.median exact semantics)
    std::vector<double> tmpl(kStreamWindowLen);
    for (int t = 0; t < kStreamWindowLen; ++t) {
        std::vector<double> col;
        col.reserve(history_.size());
        for (const auto& h : history_) col.push_back(h[t]);
        tmpl[t] = median_exact(col);
    }
    double dot = 0.0, bn = 0.0, tn = 0.0;
    double qrs_acc = 0.0, p_acc = 0.0;
    for (int t = 0; t < kStreamWindowLen; ++t) {
        double diff = static_cast<double>(zwindow[t]) - tmpl[t];
        diff = std::min(6.0, std::max(-6.0, diff));
        out.residual[t] = static_cast<float>(diff);
        dot += static_cast<double>(zwindow[t]) * tmpl[t];
        bn += static_cast<double>(zwindow[t]) * zwindow[t];
        tn += tmpl[t] * tmpl[t];
        if (t >= 70 && t < kStreamWindowLen) qrs_acc += diff * diff;
        if (t >= 20 && t < 70) p_acc += diff * diff;
    }
    bn = std::sqrt(bn);
    tn = std::sqrt(tn);
    float corr = 0.0f;
    if (bn > 1e-6 && tn > 1e-6) {
        corr = static_cast<float>(std::min(1.0, std::max(-1.0, dot / (bn * tn))));
    }
    out.corr = corr;
    out.qrs_rms = static_cast<float>(std::min(5.0, std::sqrt(qrs_acc / (kStreamWindowLen - 70))));
    out.p_rms = static_cast<float>(std::min(5.0, std::sqrt(p_acc / 50.0)));

    history_.push_back(zwindow);
    if (static_cast<int>(history_.size()) > kTemplateCausalWindow) {
        history_.erase(history_.begin());
    }
    return out;
}

}  // namespace sphygmos
