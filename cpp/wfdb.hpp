// Minimal WFDB reader: header (.hea) parsing + signal (.dat) decoding for formats 212 and 16.
//
// Physical units conversion follows WFDB convention: p_signal = (raw_counts - adc_zero) / gain.
// Supported layouts: single .dat file shared by all signals (the standard PhysioNet layout).

#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace sphygmos {

struct WfdbSignalSpec {
    std::string filename;
    int format = 0;
    double gain = 1.0;
    int adc_bits = 0;
    int adc_zero = 0;
    int initial_value = 0;
    std::string name;
};

struct WfdbRecord {
    std::string record_name;
    int num_signals = 0;
    double fs = 360.0;
    int64_t num_samples = 0;
    std::vector<WfdbSignalSpec> signals;
    // decoded physical units, channel-major: channels[c][t]
    std::vector<std::vector<float>> channels;
};

// Read a WFDB record given the base path without extension (e.g. "data/raw/mitdb/200").
// Throws std::runtime_error on any inconsistency.
WfdbRecord read_wfdb_record(const std::string& base_path);

// Select the preferred channel index: MLII if present, then II, V5, V2, V1, V4, else 0.
int select_lead_index(const WfdbRecord& rec);

}  // namespace sphygmos
