#include "qrs.hpp"

#include <cmath>
#include <cstdlib>

#include "dsp.hpp"
#include "generated_sos.hpp"

namespace sphygmos {

CausalQRSResult detect_qrs_causal(
    const std::vector<double>& raw_signal,
    int fs,
    int post_samples,
    double refractory_ms,
    double mwi_ms,
    double refine_back_ms,
    double warmup_seconds) {
    CausalQRSResult res;
    const int64_t n = static_cast<int64_t>(raw_signal.size());
    const int64_t warmup_samples = std::max<int64_t>(1, static_cast<int64_t>(std::llround(warmup_seconds * fs)));
    if (n <= warmup_samples) return res;

    // 1. causal QRS bandpass 5-15 Hz + causal 0.5-40 Hz signal for refinement
    std::vector<double> qrs_bp = sosfilt_causal(raw_signal, SOS_QRS_5_15_ORDER2, SOS_QRS_NSECTIONS);
    std::vector<double> ecg_filt = sosfilt_causal(raw_signal, SOS_BP_05_40_ORDER4, SOS_BP_NSECTIONS);

    // 2. backward difference + square
    std::vector<double> sq(n);
    sq[0] = 0.0;
    for (int64_t t = 1; t < n; ++t) {
        double d = qrs_bp[t] - qrs_bp[t - 1];
        sq[t] = d * d;
    }

    // 3. causal moving-window integrator (lfilter with ones(win)/win)
    const int win = std::max(1, static_cast<int>(std::llround(mwi_ms * fs / 1000.0)));
    std::vector<double> mwi(n);
    double acc = 0.0;
    for (int64_t t = 0; t < n; ++t) {
        acc += sq[t];
        if (t >= win) acc -= sq[t - win];
        // lfilter semantics: y[t] = (sum of last win samples, zero-padded at start) / win
        mwi[t] = acc / static_cast<double>(win);
    }

    // 4. adaptive threshold state machine, warm-up suppressed
    double init_max = 0.0;
    for (int64_t t = 0; t < warmup_samples; ++t) init_max = std::max(init_max, mwi[t]);
    double spki = 0.5 * std::max(init_max, 1e-8);
    double npki = 0.1 * std::max(init_max, 1e-8);
    double thr = npki + 0.25 * (spki - npki);

    const int64_t refrac = static_cast<int64_t>(std::llround(refractory_ms * fs / 1000.0));
    const int64_t refine_back = static_cast<int64_t>(std::llround(refine_back_ms * fs / 1000.0));
    const int64_t peak_confirm_max = static_cast<int64_t>(std::llround(50.0 * fs / 1000.0));

    int64_t last_detect = -refrac - 1;
    bool in_candidate = false;
    int64_t cand_start = 0;
    double cand_peak_val = 0.0;

    for (int64_t t = warmup_samples; t < n; ++t) {
        double val = mwi[t];
        if (!in_candidate) {
            if ((t - last_detect) >= refrac && val > thr) {
                in_candidate = true;
                cand_start = t;
                cand_peak_val = val;
            } else {
                if (val < thr) {
                    npki = 0.05 * val + 0.95 * npki;
                    thr = npki + 0.25 * (spki - npki);
                }
            }
        } else {
            if (val >= cand_peak_val) cand_peak_val = val;
            if (val < cand_peak_val * 0.92 || (t - cand_start) >= peak_confirm_max) {
                int64_t t_detect = t;
                int64_t lo = std::max<int64_t>(0, t_detect - refine_back);
                // argmax of |ecg_filt| in [lo, t_detect]
                int64_t r_idx = lo;
                double best = std::fabs(ecg_filt[lo]);
                for (int64_t u = lo + 1; u <= t_detect; ++u) {
                    double a = std::fabs(ecg_filt[u]);
                    if (a > best) {
                        best = a;
                        r_idx = u;
                    }
                }
                if (res.r_peaks.empty() || (r_idx - res.r_peaks.back()) >= refrac) {
                    res.r_peaks.push_back(r_idx);
                    res.detect_samples.push_back(t_detect);
                    last_detect = t_detect;
                    spki = 0.125 * cand_peak_val + 0.875 * spki;
                } else {
                    npki = 0.125 * cand_peak_val + 0.875 * npki;
                }
                thr = npki + 0.25 * (spki - npki);
                in_candidate = false;
            }
        }
    }

    res.decision_samples.resize(res.r_peaks.size());
    res.delay_ms.resize(res.r_peaks.size());
    for (size_t i = 0; i < res.r_peaks.size(); ++i) {
        res.decision_samples[i] = std::max(res.detect_samples[i], res.r_peaks[i] + post_samples);
        res.delay_ms[i] = static_cast<double>(res.decision_samples[i] - res.r_peaks[i]) / fs * 1000.0;
    }
    return res;
}

MatchResult match_detected_to_reference(
    const std::vector<int64_t>& det_peaks,
    const std::vector<int64_t>& ref_peaks,
    int tolerance_samples) {
    MatchResult r;
    size_t i = 0, j = 0;
    while (i < det_peaks.size() && j < ref_peaks.size()) {
        int64_t diff = det_peaks[i] - ref_peaks[j];
        if (std::llabs(diff) <= tolerance_samples) {
            r.matched_det.push_back(static_cast<int64_t>(i));
            r.matched_ref.push_back(static_cast<int64_t>(j));
            ++i;
            ++j;
        } else if (diff < -tolerance_samples) {
            ++i;
        } else {
            ++j;
        }
    }
    r.tp = static_cast<int>(r.matched_det.size());
    r.fp = static_cast<int>(det_peaks.size()) - r.tp;
    r.fn = static_cast<int>(ref_peaks.size()) - r.tp;
    return r;
}

}  // namespace sphygmos
