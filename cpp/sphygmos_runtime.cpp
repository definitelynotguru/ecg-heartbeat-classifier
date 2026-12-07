// SphygmosNet dependency-free C++ inference runtime — implementation.
//
// conv1d uses a zero-padded copy of the input so inner loops are branch-free and
// auto-vectorize (NEON on arm64, AVX on x86). Compile with -O3.

#include "sphygmos_runtime.hpp"

#include <cmath>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>

#if defined(__APPLE__) && defined(SPHYG_USE_ACCELERATE)
#include <Accelerate/Accelerate.h>
#define SPHYG_HAVE_GEMM 1
#endif

namespace sphygmos {

static inline float gelu_exact(float x) {
    // PyTorch default GELU: x * 0.5 * (1 + erf(x / sqrt(2)))
    return x * 0.5f * (1.0f + std::erf(x / 1.4142135623730951f));
}

#ifdef SPHYG_HAVE_GEMM
// Vectorized erf: Abramowitz-Stegun 7.1.26 5-term rational-polynomial with vvexpf for the
// exponential. Max abs error ~1.5e-7 vs libm erff — far below the 1e-3 logit tolerance,
// and ~5-10x faster than scalar std::erf because every step auto-vectorizes.
static void gelu_inplace_fast(std::vector<float>& data) {
    int n = static_cast<int>(data.size());
    // reused scratch to avoid per-call allocation (single-threaded runtime)
    static thread_local std::vector<float> xs, expx;
    if ((int)xs.size() < n) { xs.resize(n); expx.resize(n); }
    const float inv_sqrt2 = 1.0f / 1.4142135623730951f;
    for (int i = 0; i < n; ++i) xs[i] = -data[i] * inv_sqrt2 * data[i] * inv_sqrt2;  // -(x/sqrt2)^2
    int nn = n;
    vvexpf(expx.data(), xs.data(), &nn);  // exp(-(x/sqrt2)^2)
    for (int i = 0; i < n; ++i) {
        float xscaled = data[i] * inv_sqrt2;
        float ax = xscaled < 0.0f ? -xscaled : xscaled;
        float t = 1.0f / (1.0f + 0.3275911f * ax);
        float poly = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f + t * (-1.453152027f + t * 1.061405429f))));
        float r = 1.0f - poly * expx[i];
        float erfv = xscaled < 0.0f ? -r : r;
        data[i] = data[i] * 0.5f * (1.0f + erfv);
    }
}
#endif

static inline float sigmoid(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

Runtime::Runtime(const std::string& prefix) {
    // ---- parse manifest ----
    std::ifstream mf(prefix + ".txt");
    if (!mf) throw std::runtime_error("cannot open manifest: " + prefix + ".txt");
    std::string line;
    while (std::getline(mf, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream iss(line);
        std::string head;
        iss >> head;
        if (head == "input:") {
            std::string kv;
            while (iss >> kv) {
                auto eq = kv.find('=');
                std::string k = kv.substr(0, eq), v = kv.substr(eq + 1);
                if (k == "in_channels") in_channels_ = std::stoi(v);
                if (k == "length") length_ = std::stoi(v);
                if (k == "num_aux") num_aux_ = std::stoi(v);
                if (k == "num_classes") num_classes_ = std::stoi(v);
            }
        } else if (head == "tensor") {
            std::string name, kv;
            iss >> name;
            WeightTensor wt;
            while (iss >> kv) {
                auto eq = kv.find('=');
                std::string k = kv.substr(0, eq), v = kv.substr(eq + 1);
                if (k == "shape") {
                    std::stringstream ss(v);
                    std::string dim;
                    while (std::getline(ss, dim, 'x')) wt.shape.push_back(std::stoll(dim));
                } else if (k == "offset") {
                    wt.offset = static_cast<size_t>(std::stoull(v));
                } else if (k == "count") {
                    wt.count = static_cast<size_t>(std::stoull(v));
                }
            }
            tensors_[name] = wt;
        } else if (head == "op") {
            Op op;
            iss >> op.kind;
            std::string kv;
            while (iss >> kv) {
                auto eq = kv.find('=');
                op.args[kv.substr(0, eq)] = kv.substr(eq + 1);
            }
            ops_.push_back(op);
        }
    }

    // ---- load blob ----
    std::ifstream bf(prefix + ".bin", std::ios::binary | std::ios::ate);
    if (!bf) throw std::runtime_error("cannot open weights: " + prefix + ".bin");
    std::streamsize nbytes = bf.tellg();
    bf.seekg(0, std::ios::beg);
    blob_.resize(static_cast<size_t>(nbytes) / sizeof(float));
    if (!bf.read(reinterpret_cast<char*>(blob_.data()), nbytes)) {
        throw std::runtime_error("failed reading weights blob");
    }
}

const float* Runtime::tensor_data(const std::string& name) const {
    auto it = tensors_.find(name);
    if (it == tensors_.end()) throw std::runtime_error("missing tensor: " + name);
    return blob_.data() + it->second.offset;
}

// conv1d with zero padding, stride, dilation. w: (cout, cin, k) row-major as exported
// (PyTorch layout). Input padded once; inner loops branch-free.
// With Accelerate available, reformulated as im2col + sgemm: out(cout,lout) = W(cout,cin*k) @ col(cin*k,lout),
// accumulating onto bias-initialized output rows (beta=1).
static ActTensor conv1d(const ActTensor& x, const float* w, const float* b,
                        int cout, int cin, int k, int stride, int pad, int dilation) {
    const int lin = x.length;
    const int lout = (lin + 2 * pad - dilation * (k - 1) - 1) / stride + 1;
    ActTensor out;
    out.channels = cout;
    out.length = lout;
    out.data.assign(static_cast<size_t>(cout) * lout, 0.0f);

    // padded input copy: length lin + 2*pad per channel
    const int lp = lin + 2 * pad;
    std::vector<float> xp(static_cast<size_t>(cin) * lp, 0.0f);
    for (int c = 0; c < cin; ++c) {
        std::memcpy(&xp[static_cast<size_t>(c) * lp + pad], &x.data[static_cast<size_t>(c) * lin],
                    static_cast<size_t>(lin) * sizeof(float));
    }

    for (int oc = 0; oc < cout; ++oc) {
        float* out_row = &out.data[static_cast<size_t>(oc) * lout];
        float acc_bias = b[oc];
        for (int t = 0; t < lout; ++t) out_row[t] = acc_bias;
    }

#ifdef SPHYG_HAVE_GEMM
    // im2col: rows (ic,kk) in weight order, cols = output positions. row-major (cin*k, lout)
    const int rows = cin * k;
    std::vector<float> col(static_cast<size_t>(rows) * lout);
    for (int ic = 0; ic < cin; ++ic) {
        const float* xin = &xp[static_cast<size_t>(ic) * lp];
        for (int kk = 0; kk < k; ++kk) {
            float* crow = &col[static_cast<size_t>(ic * k + kk) * lout];
            const int off = kk * dilation;
            if (stride == 1) {
                std::memcpy(crow, xin + off, static_cast<size_t>(lout) * sizeof(float));
            } else {
                for (int t = 0; t < lout; ++t) crow[t] = xin[t * stride + off];
            }
        }
    }
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                cout, lout, rows,
                1.0f, w, rows,
                col.data(), lout,
                1.0f, out.data.data(), lout);
    return out;
#else
    for (int oc = 0; oc < cout; ++oc) {
        float* out_row = &out.data[static_cast<size_t>(oc) * lout];
        for (int ic = 0; ic < cin; ++ic) {
            const float* xin = &xp[static_cast<size_t>(ic) * lp];
            for (int kk = 0; kk < k; ++kk) {
                const float wv = w[(static_cast<size_t>(oc) * cin + ic) * k + kk];
                const int off = kk * dilation;
                if (stride == 1) {
                    const float* src = xin + off;
                    for (int t = 0; t < lout; ++t) out_row[t] += wv * src[t];
                } else {
                    for (int t = 0; t < lout; ++t) out_row[t] += wv * xin[t * stride + off];
                }
            }
        }
    }
    return out;
#endif
}

static void gelu_inplace(ActTensor& x) {
#ifdef SPHYG_HAVE_GEMM
    gelu_inplace_fast(x.data);
#else
    for (auto& v : x.data) v = gelu_exact(v);
#endif
}

// linear layer on a vector: y = W x + b, W shape (out, in) row-major
static std::vector<float> linear_apply(const std::vector<float>& x, const float* w, const float* b,
                                       int out_dim, int in_dim) {
    std::vector<float> y(out_dim, 0.0f);
    for (int o = 0; o < out_dim; ++o) {
        const float* wrow = w + static_cast<size_t>(o) * in_dim;
        float acc = b[o];
        for (int i = 0; i < in_dim; ++i) acc += wrow[i] * x[i];
        y[o] = acc;
    }
    return y;
}

std::vector<float> Runtime::forward(const std::vector<float>& x_in, const std::vector<float>& aux) const {
    if (static_cast<int>(x_in.size()) != in_channels_ * length_) {
        throw std::runtime_error("input size mismatch");
    }
    if (static_cast<int>(aux.size()) != num_aux_) {
        throw std::runtime_error("aux size mismatch");
    }

    ActTensor act;
    act.channels = in_channels_;
    act.length = length_;
    act.data = x_in;

    std::vector<float> aux_embed;  // aux register
    std::vector<ActTensor> stack;  // residual stack
    std::vector<float> feature;    // post-pool feature vector register

    bool in_vector_mode = false;

    for (const Op& op : ops_) {
        const std::string& k = op.kind;
        if (k == "aux_affine_gelu") {
            const float* w = tensor_data(op.args.at("w"));
            const float* b = tensor_data(op.args.at("b"));
            const WeightTensor& wt = tensors_.at(op.args.at("w"));
            int out_dim = static_cast<int>(wt.shape[0]);
            int in_dim = static_cast<int>(wt.shape[1]);
            aux_embed = linear_apply(aux, w, b, out_dim, in_dim);
            for (auto& v : aux_embed) v = gelu_exact(v);
        } else if (k == "conv1d") {
            const float* w = tensor_data(op.args.at("w"));
            const float* b = tensor_data(op.args.at("b"));
            const WeightTensor& wt = tensors_.at(op.args.at("w"));
            int cout = static_cast<int>(wt.shape[0]);
            int cin = static_cast<int>(wt.shape[1]);
            int kk = static_cast<int>(wt.shape[2]);
            int stride = std::stoi(op.args.at("stride"));
            int pad = std::stoi(op.args.at("pad"));
            int dil = std::stoi(op.args.at("dilation"));
            act = conv1d(act, w, b, cout, cin, kk, stride, pad, dil);
        } else if (k == "gelu") {
            if (in_vector_mode) {
                for (auto& v : feature) v = gelu_exact(v);
            } else {
                gelu_inplace(act);
            }
        } else if (k == "push") {
            stack.push_back(act);
        } else if (k == "add_pop") {
            if (stack.empty()) throw std::runtime_error("add_pop with empty stack");
            ActTensor& res = stack.back();
            if (res.channels != act.channels || res.length != act.length) {
                throw std::runtime_error("residual shape mismatch");
            }
            for (size_t i = 0; i < act.data.size(); ++i) act.data[i] += res.data[i];
            stack.pop_back();
        } else if (k == "se") {
            const float* w1 = tensor_data(op.args.at("fc1w"));
            const float* b1 = tensor_data(op.args.at("fc1b"));
            const float* w2 = tensor_data(op.args.at("fc2w"));
            const float* b2 = tensor_data(op.args.at("fc2b"));
            int ch = act.channels;
            int hidden = static_cast<int>(tensors_.at(op.args.at("fc1w")).shape[0]);
            // squeeze: mean over time per channel
            std::vector<float> s(ch, 0.0f);
            for (int c = 0; c < ch; ++c) {
                const float* row = &act.data[static_cast<size_t>(c) * act.length];
                float acc = 0.0f;
                for (int t = 0; t < act.length; ++t) acc += row[t];
                s[c] = acc / static_cast<float>(act.length);
            }
            std::vector<float> h = linear_apply(s, w1, b1, hidden, ch);
            for (auto& v : h) v = v > 0.0f ? v : 0.0f;  // relu
            std::vector<float> g = linear_apply(h, w2, b2, ch, hidden);
            for (int c = 0; c < ch; ++c) {
                float scale = sigmoid(g[c]);
                float* row = &act.data[static_cast<size_t>(c) * act.length];
                for (int t = 0; t < act.length; ++t) row[t] *= scale;
            }
        } else if (k == "pool_concat") {
            int ch = act.channels;
            feature.assign(2 * ch, 0.0f);
            for (int c = 0; c < ch; ++c) {
                const float* row = &act.data[static_cast<size_t>(c) * act.length];
                float acc = 0.0f, mx = row[0];
                for (int t = 0; t < act.length; ++t) {
                    acc += row[t];
                    mx = row[t] > mx ? row[t] : mx;
                }
                feature[c] = acc / static_cast<float>(act.length);
                feature[ch + c] = mx;
            }
            feature.insert(feature.end(), aux_embed.begin(), aux_embed.end());
            in_vector_mode = true;
        } else if (k == "linear_gelu" || k == "linear") {
            const float* w = tensor_data(op.args.at("w"));
            const float* b = tensor_data(op.args.at("b"));
            const WeightTensor& wt = tensors_.at(op.args.at("w"));
            int out_dim = static_cast<int>(wt.shape[0]);
            int in_dim = static_cast<int>(wt.shape[1]);
            feature = linear_apply(feature, w, b, out_dim, in_dim);
            if (k == "linear_gelu") {
                for (auto& v : feature) v = gelu_exact(v);
            }
            in_vector_mode = true;
        } else {
            throw std::runtime_error("unknown op: " + k);
        }
    }

    return feature;
}

}  // namespace sphygmos
