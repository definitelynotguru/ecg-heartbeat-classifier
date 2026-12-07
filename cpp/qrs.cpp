#include "qrs.hpp"

#include <algorithm>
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

namespace {

// exact np.percentile linear interpolation on a copy of the data
double percentile_linear(std::vector<double> v, double q) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    double rank = (static_cast<double>(v.size()) - 1.0) * q / 100.0;
    int64_t lo = static_cast<int64_t>(std::floor(rank));
    int64_t hi = std::min<int64_t>(lo + 1, static_cast<int64_t>(v.size()) - 1);
    double frac = rank - static_cast<double>(lo);
    return v[lo] * (1.0 - frac) + v[hi] * frac;
}

std::vector<double> qrs_mwi(const std::vector<double>& arr, int fs, double mwi_ms) {
    std::vector<double> qrs_bp = sosfilt_causal(arr, SOS_QRS_5_15_ORDER2, SOS_QRS_NSECTIONS);
    int64_t n = static_cast<int64_t>(arr.size());
    std::vector<double> sq(n);
    sq[0] = 0.0;
    for (int64_t t = 1; t < n; ++t) {
        double d = qrs_bp[t] - qrs_bp[t - 1];
        sq[t] = d * d;
    }
    const int win = std::max(1, static_cast<int>(std::llround(mwi_ms * fs / 1000.0)));
    std::vector<double> mwi(n);
    double acc = 0.0;
    for (int64_t t = 0; t < n; ++t) {
        acc += sq[t];
        if (t >= win) acc -= sq[t - win];
        mwi[t] = acc / static_cast<double>(win);
    }
    return mwi;
}

// exact np.median over a small window of int64 diffs (sorted copy, average two middles)
double median_i64(std::vector<int64_t> v) {
    std::sort(v.begin(), v.end());
    size_t n = v.size();
    if (n % 2 == 1) return static_cast<double>(v[n / 2]);
    return (static_cast<double>(v[n / 2 - 1]) + static_cast<double>(v[n / 2])) / 2.0;
}

}  // namespace

CausalQRSResult detect_qrs_causal_v2(
    const std::vector<double>& raw_signal,
    int fs,
    int post_samples,
    double refractory_ms,
    double mwi_ms,
    double refine_back_ms,
    double warmup_seconds,
    double searchback_rr_factor,
    double searchback_thr_frac) {
    CausalQRSResult res;
    const int64_t n = static_cast<int64_t>(raw_signal.size());
    const int64_t warmup_samples = std::max<int64_t>(1, static_cast<int64_t>(std::llround(warmup_seconds * fs)));
    if (n <= warmup_samples) return res;

    std::vector<double> mwi = qrs_mwi(raw_signal, fs, mwi_ms);
    std::vector<double> ecg_filt = sosfilt_causal(raw_signal, SOS_BP_05_40_ORDER4, SOS_BP_NSECTIONS);

    double init_max = 0.0;
    for (int64_t t = 0; t < warmup_samples; ++t) init_max = std::max(init_max, mwi[t]);
    double spki = 0.5 * std::max(init_max, 1e-8);
    double npki = 0.1 * std::max(init_max, 1e-8);
    double thr = npki + 0.25 * (spki - npki);

    const int64_t refrac = static_cast<int64_t>(std::llround(refractory_ms * fs / 1000.0));
    const int64_t refine_back = static_cast<int64_t>(std::llround(refine_back_ms * fs / 1000.0));
    const int64_t peak_confirm_max = static_cast<int64_t>(std::llround(50.0 * fs / 1000.0));

    int64_t last_detect = -refrac - 1;
    std::vector<int64_t> rr_hist;
    double mean_rr = 0.8 * fs;
    bool in_candidate = false;
    int64_t cand_start = 0;
    double cand_peak_val = 0.0;

    for (int64_t t = warmup_samples; t < n; ++t) {
        double val = mwi[t];
        bool overdue = static_cast<double>(t - last_detect) > searchback_rr_factor * mean_rr;
        double eff_thr = overdue ? thr * searchback_thr_frac : thr;
        if (!in_candidate) {
            if ((t - last_detect) >= refrac && val > eff_thr) {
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
                    if (res.r_peaks.size() > 1) {
                        rr_hist.push_back(r_idx - res.r_peaks[res.r_peaks.size() - 2]);
                        std::vector<int64_t> tail(
                            rr_hist.begin() + static_cast<int64_t>(std::max<size_t>(0, rr_hist.size() > 8 ? rr_hist.size() - 8 : 0)),
                            rr_hist.end());
                        mean_rr = median_i64(tail);
                    }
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

std::vector<double> lead_quality_scores(
    const std::vector<double>& signals,
    int64_t n_samples,
    int n_leads,
    int fs,
    double warmup_seconds) {
    int64_t n_warm = static_cast<int64_t>(std::llround(warmup_seconds * fs));
    n_warm = std::min(n_warm, n_samples);
    std::vector<double> scores(n_leads, 0.0);
    for (int ch = 0; ch < n_leads; ++ch) {
        // gather warmup window of this lead
        std::vector<double> sig(n_warm);
        double mean = 0.0;
        for (int64_t t = 0; t < n_warm; ++t) {
            double v = signals[t * n_leads + ch];
            if (!std::isfinite(v)) v = 0.0;
            sig[t] = v;
            mean += v;
        }
        mean /= std::max<int64_t>(1, n_warm);
        double var = 0.0;
        for (int64_t t = 0; t < n_warm; ++t) var += (sig[t] - mean) * (sig[t] - mean);
        var /= std::max<int64_t>(1, n_warm);
        if (std::sqrt(var) < 1e-9) {
            scores[ch] = 0.0;
            continue;
        }
        // mwi needs the full prefix semantics: filter only uses past samples, so
        // filtering the warmup window standalone == prefix of filtering the full signal.
        std::vector<double> mwi = qrs_mwi(sig, fs, 150.0);
        // regular-peaks score: count of above-p90 peaks weighted by interval regularity.
        // exact port of _regular_peaks_score in multilead_qrs.py.
        std::vector<double> w(mwi.begin(), mwi.begin() + n_warm);
        if (n_warm < 4) {
            scores[ch] = 0.0;
            continue;
        }
        double thr90 = percentile_linear(w, 90.0);
        std::vector<int64_t> peaks;
        int64_t i = 0;
        while (i < n_warm) {
            if (w[i] > thr90) {
                int64_t j = i;
                double best = w[i];
                int64_t bi = i;
                while (j < n_warm && w[j] > thr90) {
                    if (w[j] > best) {
                        best = w[j];
                        bi = j;
                    }
                    ++j;
                }
                peaks.push_back(bi);
                i = j;
            } else {
                ++i;
            }
        }
        if (peaks.size() < 3) {
            scores[ch] = 0.0;
            continue;
        }
        std::vector<double> rr(peaks.size() - 1);
        double rr_mean = 0.0;
        for (size_t k = 0; k + 1 < peaks.size(); ++k) {
            rr[k] = static_cast<double>(peaks[k + 1] - peaks[k]);
            rr_mean += rr[k];
        }
        rr_mean /= static_cast<double>(rr.size());
        double rr_var = 0.0;
        for (double v : rr) rr_var += (v - rr_mean) * (v - rr_mean);
        rr_var /= static_cast<double>(rr.size());
        double cv = std::sqrt(rr_var) / (rr_mean + 1e-9);
        scores[ch] = static_cast<double>(peaks.size()) * std::max(0.0, 1.0 - cv);
    }
    return scores;
}

MultiLeadQRSResult detect_qrs_multilead_causal(
    const std::vector<double>& signals,
    int64_t n_samples,
    int n_leads,
    int fs,
    int post_samples,
    double warmup_seconds) {
    MultiLeadQRSResult out;
    out.scores = lead_quality_scores(signals, n_samples, n_leads, fs, warmup_seconds);
    int best = 0;
    for (int ch = 1; ch < n_leads; ++ch) {
        if (out.scores[ch] > out.scores[best]) best = ch;
    }
    out.selected_lead = best;
    std::vector<double> lead_sig(n_samples);
    for (int64_t t = 0; t < n_samples; ++t) lead_sig[t] = signals[t * n_leads + best];
    out.qrs = detect_qrs_causal_v2(lead_sig, fs, post_samples, 200.0, 150.0, 90.0, warmup_seconds);
    return out;
}

MultiLeadQRSResult detect_qrs_union_causal(
    const std::vector<double>& signals,
    int64_t n_samples,
    int n_leads,
    int fs,
    int post_samples,
    double warmup_seconds,
    double merge_gap_ms,
    int n_voting) {
    MultiLeadQRSResult out;
    out.scores = lead_quality_scores(signals, n_samples, n_leads, fs, warmup_seconds);
    std::vector<int> order(n_leads);
    for (int i = 0; i < n_leads; ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](int a, int b) { return out.scores[a] > out.scores[b]; });
    int nv = std::max(1, std::min(n_voting, n_leads));

    struct Stream { std::vector<int64_t> peaks; std::vector<int64_t> dets; };
    std::vector<Stream> streams;
    for (int k = 0; k < nv; ++k) {
        int ch = order[k];
        std::vector<double> sig(n_samples);
        for (int64_t t = 0; t < n_samples; ++t) sig[t] = signals[t * n_leads + ch];
        auto q = detect_qrs_causal_v2(sig, fs, post_samples, 200.0, 150.0, 90.0, warmup_seconds);
        streams.push_back({q.r_peaks, q.detect_samples});
    }
    out.selected_lead = order[0];

    std::vector<int64_t> rp, ds;
    if (streams.size() == 1) {
        rp = streams[0].peaks;
        ds = streams[0].dets;
    } else {
        // first-wins merge of stream 0 and 1
        int64_t gap = static_cast<int64_t>(std::llround(merge_gap_ms * fs / 1000.0));
        size_t i = 0, j = 0;
        int64_t last_emit = -1000000000;
        while (i < streams[0].dets.size() || j < streams[1].dets.size()) {
            int src;
            if (j >= streams[1].dets.size() || (i < streams[0].dets.size() && streams[0].dets[i] <= streams[1].dets[j])) {
                src = 0;
            } else {
                src = 1;
            }
            int64_t d = src == 0 ? streams[0].dets[i] : streams[1].dets[j];
            int64_t peak = src == 0 ? streams[0].peaks[i] : streams[1].peaks[j];
            if (d - last_emit > gap) {
                rp.push_back(peak);
                ds.push_back(d);
                last_emit = d;
            }
            if (src == 0) ++i; else ++j;
        }
    }

    out.qrs.r_peaks = rp;
    out.qrs.detect_samples = ds;
    out.qrs.decision_samples.resize(rp.size());
    out.qrs.delay_ms.resize(rp.size());
    for (size_t k = 0; k < rp.size(); ++k) {
        out.qrs.decision_samples[k] = std::max(ds[k], rp[k] + post_samples);
        out.qrs.delay_ms[k] = static_cast<double>(out.qrs.decision_samples[k] - rp[k]) / fs * 1000.0;
    }
    return out;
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
