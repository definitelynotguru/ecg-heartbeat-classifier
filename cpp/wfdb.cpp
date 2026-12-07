#include "wfdb.hpp"

#include <algorithm>
#include <cctype>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace sphygmos {

static std::string upper(std::string s) {
    for (auto& c : s) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    return s;
}

WfdbRecord read_wfdb_record(const std::string& base_path) {
    std::ifstream hf(base_path + ".hea");
    if (!hf) throw std::runtime_error("cannot open header: " + base_path + ".hea");

    WfdbRecord rec;
    std::string line;
    if (!std::getline(hf, line)) throw std::runtime_error("empty header");
    {
        std::istringstream iss(line);
        iss >> rec.record_name >> rec.num_signals >> rec.fs >> rec.num_samples;
        if (rec.num_signals < 1 || rec.num_samples < 1) {
            throw std::runtime_error("bad record line: " + line);
        }
    }
    while (std::getline(hf, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream iss(line);
        WfdbSignalSpec spec;
        std::string gain_tok;
        int checksum = 0, block_size = 0;
        if (!(iss >> spec.filename >> spec.format >> gain_tok >> spec.adc_bits >> spec.adc_zero
              >> spec.initial_value >> checksum >> block_size)) {
            throw std::runtime_error("bad signal line: " + line);
        }
        // gain token may carry an 'x<scale>' suffix or trailing resolution in parens; take leading number
        spec.gain = std::stod(gain_tok);
        iss >> spec.name;
        rec.signals.push_back(spec);
        if (static_cast<int>(rec.signals.size()) >= rec.num_signals) break;
    }
    if (static_cast<int>(rec.signals.size()) != rec.num_signals) {
        throw std::runtime_error("signal count mismatch in header");
    }

    // decode: all signals in this layout share one file (rec.signals[0].filename), interleaved per frame
    const std::string dat_path = base_path.substr(0, base_path.find_last_of('/') + 1) + rec.signals[0].filename;
    std::ifstream df(dat_path, std::ios::binary);
    if (!df) {
        // fallback: same directory as base path already included? try direct concatenation
        throw std::runtime_error("cannot open data file: " + dat_path);
    }

    const int nsig = rec.num_signals;
    rec.channels.assign(nsig, {});
    for (auto& ch : rec.channels) ch.resize(static_cast<size_t>(rec.num_samples), 0.0f);

    const int fmt = rec.signals[0].format;
    for (int s = 1; s < nsig; ++s) {
        if (rec.signals[s].format != fmt) throw std::runtime_error("mixed formats unsupported");
        if (rec.signals[s].filename != rec.signals[0].filename) {
            throw std::runtime_error("multi-file records unsupported");
        }
    }

    if (fmt == 212) {
        // Format 212 bit-packs pairs of consecutive samples in FRAME order (sample i of the flat
        // frame-ordered stream belongs to channel i % nsig at time i / nsig); each pair = 3 bytes.
        const int64_t total = rec.num_samples * nsig;
        std::vector<unsigned char> buf(3);
        for (int64_t i = 0; i < total; i += 2) {
            if (!df.read(reinterpret_cast<char*>(buf.data()), 3)) {
                throw std::runtime_error("unexpected eof in 212 data");
            }
            int s0 = buf[0] | ((buf[1] & 0x0F) << 8);
            int s1 = buf[2] | ((buf[1] & 0xF0) << 4);
            if (s0 >= 2048) s0 -= 4096;
            if (s1 >= 2048) s1 -= 4096;
            for (int k = 0; k < 2; ++k) {
                int64_t idx = i + k;
                if (idx >= total) break;
                int ch = static_cast<int>(idx % nsig);
                int64_t t = idx / nsig;
                if (t >= rec.num_samples) continue;
                const WfdbSignalSpec& spec = rec.signals[ch];
                rec.channels[ch][static_cast<size_t>(t)] =
                    static_cast<float>(((k == 0 ? s0 : s1) - spec.adc_zero) / spec.gain);
            }
        }
    } else if (fmt == 16) {
        std::vector<unsigned char> buf(2);
        for (int64_t t = 0; t < rec.num_samples; ++t) {
            for (int s = 0; s < nsig; ++s) {
                if (!df.read(reinterpret_cast<char*>(buf.data()), 2)) {
                    throw std::runtime_error("unexpected eof in fmt16 data");
                }
                int16_t v = static_cast<int16_t>(buf[0] | (buf[1] << 8));
                const WfdbSignalSpec& spec = rec.signals[s];
                rec.channels[s][static_cast<size_t>(t)] =
                    static_cast<float>((v - spec.adc_zero) / spec.gain);
            }
        }
    } else {
        throw std::runtime_error("unsupported wfdb format: " + std::to_string(fmt));
    }
    return rec;
}

int select_lead_index(const WfdbRecord& rec) {
    static const char* priority[] = {"MLII", "II", "V5", "V2", "V1", "V4"};
    for (const char* want : priority) {
        for (size_t i = 0; i < rec.signals.size(); ++i) {
            if (upper(rec.signals[i].name) == want) return static_cast<int>(i);
        }
    }
    return 0;
}

}  // namespace sphygmos
