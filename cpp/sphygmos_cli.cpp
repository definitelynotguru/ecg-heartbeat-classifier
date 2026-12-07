// sphygmos-cli: dependency-free SphygmosNet inference CLI.
//
// Usage:
//   sphygmos-cli --weights <prefix> --input <x.fp32> --aux <aux.fp32> [--expect <logits.fp32>]
//   sphygmos-cli --weights <prefix> --input <x.fp32> --aux <aux.fp32> --bench <n>
//
// File formats: raw little-endian fp32. input = in_channels*length floats channel-major;
// aux = num_aux floats; expect = num_classes floats (reference logits for validation).
// Prints: logits then probabilities, one per line key=value; with --expect prints max_abs_diff.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "sphygmos_runtime.hpp"

static std::vector<float> read_fp32(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("cannot open " + path);
    std::streamsize n = f.tellg();
    f.seekg(0, std::ios::beg);
    std::vector<float> out(static_cast<size_t>(n) / sizeof(float));
    if (!f.read(reinterpret_cast<char*>(out.data()), n)) throw std::runtime_error("read failed " + path);
    return out;
}

int main(int argc, char** argv) {
    std::string weights, input, aux, expect;
    int bench = 0;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&](const char* name) -> std::string {
            if (i + 1 >= argc) {
                std::cerr << "missing value for " << name << "\n";
                exit(2);
            }
            return argv[++i];
        };
        if (a == "--weights") weights = next("--weights");
        else if (a == "--input") input = next("--input");
        else if (a == "--aux") aux = next("--aux");
        else if (a == "--expect") expect = next("--expect");
        else if (a == "--bench") bench = std::stoi(next("--bench"));
        else {
            std::cerr << "unknown arg: " << a << "\n";
            return 2;
        }
    }
    if (weights.empty() || input.empty() || aux.empty()) {
        std::cerr << "need --weights --input --aux\n";
        return 2;
    }

    try {
        sphygmos::Runtime rt(weights);
        std::vector<float> x = read_fp32(input);
        std::vector<float> a = read_fp32(aux);

        if (bench > 0) {
            // warmup
            for (int i = 0; i < 3; ++i) (void)rt.forward(x, a);
            std::vector<double> times;
            times.reserve(bench);
            for (int i = 0; i < bench; ++i) {
                auto t0 = std::chrono::steady_clock::now();
                (void)rt.forward(x, a);
                auto t1 = std::chrono::steady_clock::now();
                times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
            }
            std::sort(times.begin(), times.end());
            double sum = 0.0;
            for (double t : times) sum += t;
            std::cout << "bench n=" << bench
                      << " mean_ms=" << sum / bench
                      << " p50_ms=" << times[bench / 2]
                      << " p95_ms=" << times[static_cast<size_t>(bench * 0.95)]
                      << " min_ms=" << times.front() << "\n";
            return 0;
        }

        std::vector<float> logits = rt.forward(x, a);
        float mx = logits[0];
        for (float v : logits) mx = v > mx ? v : mx;
        double denom = 0.0;
        std::vector<double> probs(logits.size());
        for (size_t i = 0; i < logits.size(); ++i) {
            probs[i] = std::exp(static_cast<double>(logits[i]) - mx);
            denom += probs[i];
        }
        for (size_t i = 0; i < logits.size(); ++i) {
            probs[i] /= denom;
            std::printf("logit_%zu=%.6f prob_%zu=%.6f\n", i, logits[i], i, probs[i]);
        }

        if (!expect.empty()) {
            std::vector<float> ref = read_fp32(expect);
            if (ref.size() != logits.size()) {
                std::cerr << "expect size mismatch\n";
                return 3;
            }
            float maxdiff = 0.0f;
            for (size_t i = 0; i < logits.size(); ++i) {
                float d = std::fabs(logits[i] - ref[i]);
                maxdiff = d > maxdiff ? d : maxdiff;
            }
            std::printf("max_abs_diff=%.8f\n", maxdiff);
            return maxdiff < 1e-3f ? 0 : 4;
        }
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
