// SphygmosNet dependency-free C++ inference runtime.
//
// Loads the exported weight blob (.bin) + text manifest (.txt) and interprets the
// flat op tape: conv1d, gelu, push, add_pop, se, pool_concat, aux_affine_gelu,
// linear_gelu, linear. BatchNorm is pre-folded at export time, so the runtime
// implements no normalization state. Batch size is 1 (streaming deployment).
//
// Layout convention: activations are channel-major contiguous: data[c * L + t].

#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace sphygmos {

struct ActTensor {
    int channels = 0;
    int length = 0;
    std::vector<float> data;  // channel-major: data[c * length + t]

    float& at(int c, int t) { return data[static_cast<size_t>(c) * length + t]; }
    float at(int c, int t) const { return data[static_cast<size_t>(c) * length + t]; }
};

struct WeightTensor {
    std::vector<int64_t> shape;
    size_t offset = 0;  // in floats, into the blob
    size_t count = 0;
};

struct Op {
    std::string kind;
    std::unordered_map<std::string, std::string> args;
};

class Runtime {
public:
    // Load manifest (<prefix>.txt) and weight blob (<prefix>.bin).
    explicit Runtime(const std::string& prefix);

    // Run one forward pass. x: channel-major input (in_channels x length),
    // aux: num_aux features. Returns logits (num_classes).
    std::vector<float> forward(const std::vector<float>& x, const std::vector<float>& aux) const;

    int in_channels() const { return in_channels_; }
    int length() const { return length_; }
    int num_aux() const { return num_aux_; }
    int num_classes() const { return num_classes_; }

private:
    std::vector<float> blob_;
    std::unordered_map<std::string, WeightTensor> tensors_;
    std::vector<Op> ops_;
    int in_channels_ = 0;
    int length_ = 0;
    int num_aux_ = 0;
    int num_classes_ = 0;

    const float* tensor_data(const std::string& name) const;
};

}  // namespace sphygmos
