// sphygmos-stream: end-to-end strictly causal ECG streaming classification, dependency-free C++.
//
// Pipeline (zero future samples read after each decision):
//   WFDB record -> select lead -> causal linear resample (if fs != 360) -> causal 0.5-40 Hz sosfilt
//   -> causal online QRS detection (warm-up suppressed, prefix-invariant)
//   -> per detected beat: 108-sample window [r-90, r+18) -> z-score -> causal RR features (4)
//   -> causal 32-beat template residual + scalars (3) -> SphygmosNet inference (C++ runtime)
//
// Usage:
//   sphygmos-stream --weights <prefix>[,<prefix2>,...] --record <wfdb_base_path> [--out beats.csv]
//     Multiple comma-separated weight prefixes run as a probability-averaged seed ensemble.
//                   [--ref-peaks peaks.txt] [--max-beats N] [--quiet]
//   sphygmos-stream --weights <prefix> --raw-input signal.f32 [--raw-fs 360] [--raw-leads 1]
//                   [--out beats.csv] [--quiet]
// --raw-input: little-endian fp32 samples, sample-major interleaved for multi-lead.
//
// Output CSV columns: beat_idx,r_peak,detect_sample,decision_sample,pred_idx,pN,pS,pV,pF,infer_ms
// --ref-peaks: text file with one reference peak sample per line (original fs if record fs != 360:
//   reference peaks are rescaled inside). Prints EC57 matching summary to stderr.

#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "dsp.hpp"
#include "features.hpp"
#include "generated_sos.hpp"
#include "qrs.hpp"
#include "sphygmos_runtime.hpp"
#include "wfdb.hpp"

static std::vector<int64_t> read_peaks_file(const std::string& path) {
    std::ifstream f(path);
    std::vector<int64_t> out;
    int64_t v;
    while (f >> v) out.push_back(v);
    return out;
}

int main(int argc, char** argv) {
    std::string weights, record, out_path, ref_path, raw_path;
    double raw_fs = 360.0;
    int raw_leads = 1;
    int max_beats = 0;
    bool quiet = false;
    bool use_union = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&](const char* n) -> std::string {
            if (i + 1 >= argc) { std::cerr << "missing value for " << n << "\n"; exit(2); }
            return argv[++i];
        };
        if (a == "--weights") weights = next("--weights");
        else if (a == "--record") record = next("--record");
        else if (a == "--out") out_path = next("--out");
        else if (a == "--ref-peaks") ref_path = next("--ref-peaks");
        else if (a == "--max-beats") max_beats = std::stoi(next("--max-beats"));
        else if (a == "--raw-input") raw_path = next("--raw-input");
        else if (a == "--raw-fs") raw_fs = std::stod(next("--raw-fs"));
        else if (a == "--raw-leads") raw_leads = std::stoi(next("--raw-leads"));
        else if (a == "--union") use_union = true;
        else if (a == "--quiet") quiet = true;
        else { std::cerr << "unknown arg: " << a << "\n"; return 2; }
    }
    if (weights.empty() || (record.empty() && raw_path.empty())) {
        std::cerr << "need --weights and (--record or --raw-input)\n";
        return 2;
    }

    try {
        sphygmos::WfdbRecord rec;
        double orig_fs;
        if (!raw_path.empty()) {
            std::ifstream rf(raw_path, std::ios::binary | std::ios::ate);
            if (!rf) throw std::runtime_error("cannot open raw input: " + raw_path);
            size_t nbytes = static_cast<size_t>(rf.tellg());
            rf.seekg(0);
            size_t nvals = nbytes / sizeof(float);
            if (raw_leads < 1 || nvals % static_cast<size_t>(raw_leads) != 0)
                throw std::runtime_error("raw input size not divisible by --raw-leads");
            std::vector<float> buf(nvals);
            rf.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(nvals * sizeof(float)));
            int64_t nsamp = static_cast<int64_t>(nvals) / raw_leads;
            rec.num_signals = raw_leads;
            rec.fs = raw_fs;
            rec.num_samples = nsamp;
            rec.record_name = raw_path;
            rec.channels.assign(raw_leads, std::vector<float>(nsamp));
            for (int c = 0; c < raw_leads; ++c) {
                sphygmos::WfdbSignalSpec spec;
                spec.name = "raw" + std::to_string(c);
                rec.signals.push_back(spec);
                for (int64_t t = 0; t < nsamp; ++t) rec.channels[c][t] = buf[t * raw_leads + c];
            }
        } else {
            rec = sphygmos::read_wfdb_record(record);
        }
        orig_fs = rec.fs;

        // resample every channel to 360 Hz (no-op for MIT-BIH), build sample-major matrix
        int64_t n_out = 0;
        std::vector<std::vector<double>> chans360;
        for (int c = 0; c < rec.num_signals; ++c) {
            std::vector<double> sig(rec.channels[c].begin(), rec.channels[c].end());
            auto r360 = sphygmos::resample_linear(sig, orig_fs, 360.0);
            n_out = static_cast<int64_t>(r360.size());
            chans360.push_back(std::move(r360));
        }
        std::vector<double> mat(n_out * rec.num_signals);
        for (int c = 0; c < rec.num_signals; ++c)
            for (int64_t t = 0; t < n_out; ++t) mat[t * rec.num_signals + c] = chans360[c][t];

        // causal multi-lead QRS detection (warm-up suppressed lead scoring + search-back)
        auto t0 = std::chrono::steady_clock::now();
        auto ml = use_union
            ? sphygmos::detect_qrs_union_causal(mat, n_out, rec.num_signals, 360)
            : sphygmos::detect_qrs_multilead_causal(mat, n_out, rec.num_signals, 360);
        sphygmos::CausalQRSResult qrs = ml.qrs;
        int ch = ml.selected_lead;
        // classification features use the same causally-selected lead as detection
        std::vector<double> filt = sphygmos::sosfilt_causal(chans360[ch], SOS_BP_05_40_ORDER4, SOS_BP_NSECTIONS);
        auto t1 = std::chrono::steady_clock::now();
        double dsp_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        // comma-separated weight prefixes -> probability-averaged ensemble
        std::vector<std::string> prefixes;
        {
            std::string cur;
            for (char c : weights) {
                if (c == ',') { if (!cur.empty()) prefixes.push_back(cur); cur.clear(); }
                else cur += c;
            }
            if (!cur.empty()) prefixes.push_back(cur);
        }
        std::vector<sphygmos::Runtime> runtimes;
        runtimes.reserve(prefixes.size());
        for (const auto& p : prefixes) {
            runtimes.emplace_back(p);
            if (runtimes.back().length() != sphygmos::kStreamWindowLen) {
                std::cerr << "warning: runtime manifest length=" << runtimes.back().length()
                          << " but streaming window is " << sphygmos::kStreamWindowLen << "\n";
            }
        }

        // boundary-valid detected peaks (window must fit): features are computed over this sequence
        std::vector<int64_t> valid_idx;
        for (size_t i = 0; i < qrs.r_peaks.size(); ++i) {
            int64_t r = qrs.r_peaks[i];
            if (r - sphygmos::kStreamPreSamples >= 0 && r + sphygmos::kStreamPostSamples <= n_out) {
                valid_idx.push_back(static_cast<int64_t>(i));
            }
        }
        std::vector<int64_t> valid_peaks;
        for (int64_t i : valid_idx) valid_peaks.push_back(qrs.r_peaks[i]);
        auto rr = sphygmos::strict_causal_rr_features(valid_peaks, 360);
        sphygmos::CausalTemplateTracker tracker;

        std::ostream* out = &std::cout;
        std::ofstream fout;
        if (!out_path.empty()) {
            fout.open(out_path);
            out = &fout;
        }
        *out << "beat_idx,r_peak,detect_sample,decision_sample,pred_idx,pN,pS,pV,pF,infer_ms\n";

        size_t nbeats = valid_peaks.size();
        if (max_beats > 0 && static_cast<size_t>(max_beats) < nbeats) nbeats = max_beats;
        double infer_total_ms = 0.0;
        size_t infer_count = 0;

        for (size_t i = 0; i < nbeats; ++i) {
            int64_t r = valid_peaks[i];
            int64_t start = r - sphygmos::kStreamPreSamples;
            int64_t end = r + sphygmos::kStreamPostSamples;  // exclusive

            std::vector<float> win(sphygmos::kStreamWindowLen);
            for (int t = 0; t < sphygmos::kStreamWindowLen; ++t) {
                win[t] = static_cast<float>(filt[start + t]);
            }
            sphygmos::zscore_inplace(win);
            auto templ = tracker.process(win);

            // assemble input tensor: ch0 z-scored window, ch1 template residual
            std::vector<float> x(2 * sphygmos::kStreamWindowLen);
            for (int t = 0; t < sphygmos::kStreamWindowLen; ++t) {
                x[t] = win[t];
                x[sphygmos::kStreamWindowLen + t] = templ.residual[t];
            }
            std::vector<float> aux = {
                rr[i][0], rr[i][1], rr[i][2], rr[i][3], templ.corr, templ.qrs_rms, templ.p_rms,
            };

            auto ti0 = std::chrono::steady_clock::now();
            // probability-averaged ensemble: softmax each member, mean the probabilities
            double probs[4] = {0.0, 0.0, 0.0, 0.0};
            for (const auto& rt : runtimes) {
                std::vector<float> logits = rt.forward(x, aux);
                float mx = logits[0];
                for (float v : logits) mx = std::max(mx, v);
                double denom = 0.0;
                double member[4];
                for (int c = 0; c < 4; ++c) {
                    member[c] = std::exp(static_cast<double>(logits[c]) - mx);
                    denom += member[c];
                }
                for (int c = 0; c < 4; ++c) probs[c] += member[c] / denom;
            }
            auto ti1 = std::chrono::steady_clock::now();
            double infer_ms = std::chrono::duration<double, std::milli>(ti1 - ti0).count();
            infer_total_ms += infer_ms;
            ++infer_count;

            int pred = 0;
            double best = 0.0;
            for (int c = 0; c < 4; ++c) {
                probs[c] /= static_cast<double>(runtimes.size());
                if (probs[c] > best) { best = probs[c]; pred = c; }
            }
            int64_t orig_i = valid_idx[i];
            *out << i << "," << r << "," << qrs.detect_samples[orig_i] << "," << qrs.decision_samples[orig_i]
                 << "," << pred;
            for (int c = 0; c < 4; ++c) *out << "," << probs[c];
            *out << "," << infer_ms << "\n";
        }

        if (!quiet) {
            std::cerr << "record=" << rec.record_name << " fs=" << orig_fs << " lead=" << rec.signals[ch].name
                      << " beats_detected=" << qrs.r_peaks.size()
                      << " ensemble_size=" << runtimes.size()
                      << " dsp_ms=" << dsp_ms
                      << " mean_infer_ms=" << (infer_count ? infer_total_ms / infer_count : 0.0) << "\n";
        }

        if (!ref_path.empty()) {
            std::vector<int64_t> ref = read_peaks_file(ref_path);
            std::vector<int64_t> ref360 = (orig_fs == 360.0)
                ? ref
                : sphygmos::resample_peaks(ref, orig_fs, 360.0, n_out);
            auto m = sphygmos::match_detected_to_reference(qrs.r_peaks, ref360, 54);
            double rec_rate = m.tp + m.fn > 0 ? 100.0 * m.tp / (m.tp + m.fn) : 0.0;
            double prec = m.tp + m.fp > 0 ? 100.0 * m.tp / (m.tp + m.fp) : 0.0;
            std::cerr << "qrs_ec57 tp=" << m.tp << " fp=" << m.fp << " fn=" << m.fn
                      << " recall=" << rec_rate << "% precision=" << prec << "%\n";
        }
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
