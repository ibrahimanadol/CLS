#include "cls/transformer.hpp"
#include "cls/log.hpp"
#include "cls/ops.hpp"
#include "cls/util.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <random>
#include <unordered_map>

namespace cls {
namespace {

struct Parameter {
    std::string name;
    std::vector<std::uint64_t> shape;
    std::vector<float> value;
    std::vector<float> grad;
    std::vector<float> m;
    std::vector<float> v;
};

std::uint64_t product(const std::vector<std::uint64_t>& shape) {
    std::uint64_t count = 1;
    for (const auto dim : shape) {
        if (!checked_mul(count, dim, count)) throw Error("parameter shape overflow");
    }
    return count;
}

std::uint32_t metadata_u32(const std::map<std::string, std::string>& metadata, const std::string& key) {
    const auto it = metadata.find(key);
    if (it == metadata.end()) throw Error("model metadata is missing '" + key + "'");
    const std::uint64_t value = parse_u64(it->second, key);
    if (value > std::numeric_limits<std::uint32_t>::max()) throw Error("metadata value is too large: " + key);
    return static_cast<std::uint32_t>(value);
}

float metadata_float(const std::map<std::string, std::string>& metadata, const std::string& key, float fallback) {
    const auto it = metadata.find(key);
    if (it == metadata.end()) return fallback;
    return static_cast<float>(parse_double(it->second, key));
}

} // namespace

std::uint64_t TransformerConfig::parameter_count() const {
    const std::uint64_t d = embd;
    const std::uint64_t f = ffn;
    const std::uint64_t v = vocab;
    return v * d + static_cast<std::uint64_t>(layers) * (2 * d + 4 * d * d + 2 * f * d) + d + v * d;
}

void TransformerConfig::validate() const {
    if (vocab < 2) throw Error("transformer vocabulary must contain at least two tokens");
    if (context < 2) throw Error("transformer context must be at least two tokens");
    if (embd < 8) throw Error("transformer embedding size is too small");
    if (heads < 1 || embd % heads != 0) throw Error("embedding size must be divisible by the head count");
    const std::uint32_t head_dim = embd / heads;
    if (head_dim < 2 || head_dim % 2 != 0) throw Error("attention head size must be even and at least 2");
    if (layers < 1) throw Error("transformer must contain at least one layer");
    if (ffn < embd) throw Error("FFN size must be at least the embedding size");
    if (rms_eps <= 0.0f) throw Error("RMSNorm epsilon must be positive");
    if (rope_base <= 1.0f) throw Error("RoPE base must be greater than 1");
}

struct Transformer::Impl {
    TransformerConfig config;
    std::vector<Parameter> params;
    std::unordered_map<std::string, std::size_t> index;

    struct LayerRefs {
        std::size_t attn_norm = 0;
        std::size_t wq = 0;
        std::size_t wk = 0;
        std::size_t wv = 0;
        std::size_t wo = 0;
        std::size_t ffn_norm = 0;
        std::size_t w1 = 0;
        std::size_t w2 = 0;
    };
    std::vector<LayerRefs> layers;
    std::size_t tok_emb = 0;
    std::size_t final_norm = 0;
    std::size_t lm_head = 0;

    struct LayerCache {
        std::vector<float> input;
        std::vector<float> norm1;
        std::vector<float> q;
        std::vector<float> k;
        std::vector<float> v;
        std::vector<float> probs;
        std::vector<float> attn;
        std::vector<float> mid;
        std::vector<float> norm2;
        std::vector<float> ffn_pre;
        std::vector<float> ffn_gelu;
    };
    struct Cache {
        std::vector<int> tokens;
        std::vector<float> xfinal;
        std::vector<float> norm_final;
        std::vector<float> logits;
        std::vector<LayerCache> layers;
    } cache;

    Parameter& param(std::size_t i) { return params[i]; }
    const Parameter& param(std::size_t i) const { return params[i]; }
    Parameter& by_name(const std::string& name) {
        const auto it = index.find(name);
        if (it == index.end()) throw Error("unknown parameter: " + name);
        return params[it->second];
    }
    const Parameter& by_name(const std::string& name) const {
        const auto it = index.find(name);
        if (it == index.end()) throw Error("unknown parameter: " + name);
        return params[it->second];
    }

    std::size_t add(std::string name, std::vector<std::uint64_t> shape, std::mt19937_64& rng) {
        if (index.count(name)) throw Error("duplicate parameter name: " + name);
        Parameter parameter;
        parameter.name = std::move(name);
        parameter.shape = std::move(shape);
        const std::uint64_t count = product(parameter.shape);
        parameter.value.resize(static_cast<std::size_t>(count));
        parameter.grad.assign(static_cast<std::size_t>(count), 0.0f);
        parameter.m.assign(static_cast<std::size_t>(count), 0.0f);
        parameter.v.assign(static_cast<std::size_t>(count), 0.0f);
        const bool norm = parameter.name.size() >= 10 &&
                          parameter.name.compare(parameter.name.size() - 10, 10, "norm.weight") == 0;
        if (norm) {
            std::fill(parameter.value.begin(), parameter.value.end(), 1.0f);
        } else {
            std::normal_distribution<float> distribution(0.0f, 0.02f);
            for (float& value : parameter.value) value = distribution(rng);
        }
        const std::size_t position = params.size();
        index.emplace(parameter.name, position);
        params.push_back(std::move(parameter));
        return position;
    }

    void wire() {
        layers.assign(config.layers, LayerRefs{});
        tok_emb = index.at("tok_emb.weight");
        final_norm = index.at("final_norm.weight");
        lm_head = index.at("lm_head.weight");
        for (std::uint32_t l = 0; l < config.layers; ++l) {
            const std::string prefix = "layer." + std::to_string(l) + ".";
            auto& ref = layers[l];
            ref.attn_norm = index.at(prefix + "attn_norm.weight");
            ref.wq = index.at(prefix + "wq.weight");
            ref.wk = index.at(prefix + "wk.weight");
            ref.wv = index.at(prefix + "wv.weight");
            ref.wo = index.at(prefix + "wo.weight");
            ref.ffn_norm = index.at(prefix + "ffn_norm.weight");
            ref.w1 = index.at(prefix + "w1.weight");
            ref.w2 = index.at(prefix + "w2.weight");
        }
    }

    void initialize(std::uint64_t seed) {
        params.clear();
        index.clear();
        std::mt19937_64 rng(seed);
        const std::uint64_t d = config.embd;
        const std::uint64_t f = config.ffn;
        const std::uint64_t v = config.vocab;
        add("tok_emb.weight", {v, d}, rng);
        for (std::uint32_t l = 0; l < config.layers; ++l) {
            const std::string prefix = "layer." + std::to_string(l) + ".";
            add(prefix + "attn_norm.weight", {d}, rng);
            add(prefix + "wq.weight", {d, d}, rng);
            add(prefix + "wk.weight", {d, d}, rng);
            add(prefix + "wv.weight", {d, d}, rng);
            add(prefix + "wo.weight", {d, d}, rng);
            add(prefix + "ffn_norm.weight", {d}, rng);
            add(prefix + "w1.weight", {f, d}, rng);
            add(prefix + "w2.weight", {d, f}, rng);
        }
        add("final_norm.weight", {d}, rng);
        add("lm_head.weight", {v, d}, rng);
        wire();
    }

    void forward(const std::vector<int>& tokens) {
        const int T = static_cast<int>(tokens.size());
        const int D = static_cast<int>(config.embd);
        const int H = static_cast<int>(config.heads);
        const int dh = D / H;
        const int F = static_cast<int>(config.ffn);
        const int V = static_cast<int>(config.vocab);
        if (T <= 0) throw Error("cannot run an empty sequence");
        if (T > static_cast<int>(config.context)) {
            throw Error("sequence length " + std::to_string(T) + " exceeds context " +
                        std::to_string(config.context));
        }
        for (const int token : tokens) {
            if (token < 0 || token >= V) throw Error("token id out of range: " + std::to_string(token));
        }

        if (Log::get().enabled(LogLevel::Trace)) {
            log_trace("Model:Forward", "tokens={} context={} embd={} layers={} ffn={}", T, config.context,
                      D, config.layers, F);
        }
        cache.tokens = tokens;
        cache.layers.resize(config.layers);
        std::vector<float> x(static_cast<std::size_t>(T) * D);
        const auto& embedding = param(tok_emb).value;
        for (int t = 0; t < T; ++t) {
            std::memcpy(x.data() + static_cast<std::size_t>(t) * D,
                        embedding.data() + static_cast<std::size_t>(tokens[t]) * D,
                        static_cast<std::size_t>(D) * sizeof(float));
        }

        const float scale = 1.0f / std::sqrt(static_cast<float>(dh));
        for (std::uint32_t l = 0; l < config.layers; ++l) {
            auto& lc = cache.layers[l];
            const auto& ref = layers[l];
            lc.input = x;
            lc.norm1.resize(static_cast<std::size_t>(T) * D);
            ops::rmsnorm(x.data(), param(ref.attn_norm).value.data(), lc.norm1.data(), T, D, config.rms_eps);

            lc.q.resize(static_cast<std::size_t>(T) * D);
            lc.k.resize(static_cast<std::size_t>(T) * D);
            lc.v.resize(static_cast<std::size_t>(T) * D);
            ops::matmul(lc.norm1.data(), param(ref.wq).value.data(), lc.q.data(), T, D, D);
            ops::matmul(lc.norm1.data(), param(ref.wk).value.data(), lc.k.data(), T, D, D);
            ops::matmul(lc.norm1.data(), param(ref.wv).value.data(), lc.v.data(), T, D, D);
            ops::rope_forward(lc.q.data(), T, H, dh, 0, config.rope_base);
            ops::rope_forward(lc.k.data(), T, H, dh, 0, config.rope_base);

            lc.probs.assign(static_cast<std::size_t>(H) * T * T, 0.0f);
            lc.attn.assign(static_cast<std::size_t>(T) * D, 0.0f);
            for (int h = 0; h < H; ++h) {
                const int head_offset = h * dh;
                for (int t = 0; t < T; ++t) {
                    float* probabilities = lc.probs.data() + (static_cast<std::size_t>(h) * T + t) * T;
                    const float* q_row = lc.q.data() + static_cast<std::size_t>(t) * D + head_offset;
                    for (int s = 0; s <= t; ++s) {
                        const float* k_row = lc.k.data() + static_cast<std::size_t>(s) * D + head_offset;
                        probabilities[s] = ops::dot(q_row, k_row, static_cast<std::size_t>(dh)) * scale;
                    }
                    ops::softmax_inplace(probabilities, t + 1);
                    float* out_row = lc.attn.data() + static_cast<std::size_t>(t) * D + head_offset;
                    for (int s = 0; s <= t; ++s) {
                        const float weight = probabilities[s];
                        if (weight == 0.0f) continue;
                        const float* v_row = lc.v.data() + static_cast<std::size_t>(s) * D + head_offset;
                        for (int j = 0; j < dh; ++j) out_row[j] += weight * v_row[j];
                    }
                }
            }

            std::vector<float> attn_out(static_cast<std::size_t>(T) * D);
            ops::matmul(lc.attn.data(), param(ref.wo).value.data(), attn_out.data(), T, D, D);
            lc.mid.resize(static_cast<std::size_t>(T) * D);
            for (std::size_t i = 0; i < lc.mid.size(); ++i) lc.mid[i] = x[i] + attn_out[i];

            lc.norm2.resize(static_cast<std::size_t>(T) * D);
            ops::rmsnorm(lc.mid.data(), param(ref.ffn_norm).value.data(), lc.norm2.data(), T, D,
                         config.rms_eps);
            lc.ffn_pre.resize(static_cast<std::size_t>(T) * F);
            ops::matmul(lc.norm2.data(), param(ref.w1).value.data(), lc.ffn_pre.data(), T, D, F);
            lc.ffn_gelu.resize(static_cast<std::size_t>(T) * F);
            ops::gelu(lc.ffn_pre.data(), lc.ffn_gelu.data(), lc.ffn_gelu.size());
            std::vector<float> mlp_out(static_cast<std::size_t>(T) * D);
            ops::matmul(lc.ffn_gelu.data(), param(ref.w2).value.data(), mlp_out.data(), T, F, D);
            for (std::size_t i = 0; i < x.size(); ++i) x[i] = lc.mid[i] + mlp_out[i];
        }

        cache.xfinal = x;
        cache.norm_final.resize(static_cast<std::size_t>(T) * D);
        ops::rmsnorm(cache.xfinal.data(), param(final_norm).value.data(), cache.norm_final.data(), T, D,
                     config.rms_eps);
        cache.logits.resize(static_cast<std::size_t>(T) * V);
        ops::matmul(cache.norm_final.data(), param(lm_head).value.data(), cache.logits.data(), T, D, V);
    }

    void backward(const std::vector<int>& tokens, const std::vector<float>& dlogits) {
        const int T = static_cast<int>(tokens.size());
        const int D = static_cast<int>(config.embd);
        const int H = static_cast<int>(config.heads);
        const int dh = D / H;
        const int F = static_cast<int>(config.ffn);
        const int V = static_cast<int>(config.vocab);
        if (cache.tokens != tokens) throw Error("internal error: backward called without matching forward cache");
        if (dlogits.size() != static_cast<std::size_t>(T) * V) throw Error("logit gradient size mismatch");

        std::vector<float> dx(static_cast<std::size_t>(T) * D, 0.0f);
        std::vector<float> dnorm(static_cast<std::size_t>(T) * D);
        ops::matmul_backward_input(dlogits.data(), param(lm_head).value.data(), dnorm.data(), T, D, V);
        ops::matmul_backward_weight(dlogits.data(), cache.norm_final.data(), param(lm_head).grad.data(), T, D, V);
        ops::rmsnorm_backward_weight(dnorm.data(), cache.xfinal.data(), param(final_norm).grad.data(), T, D,
                                     config.rms_eps);
        ops::rmsnorm_backward(dnorm.data(), cache.xfinal.data(), param(final_norm).value.data(), dx.data(), T, D,
                              config.rms_eps);

        const float scale = 1.0f / std::sqrt(static_cast<float>(dh));
        for (int l = static_cast<int>(config.layers) - 1; l >= 0; --l) {
            auto& lc = cache.layers[static_cast<std::size_t>(l)];
            const auto& ref = layers[static_cast<std::size_t>(l)];
            std::vector<float> d_mid = dx;

            // MLP branch.
            std::vector<float> d_gelu(static_cast<std::size_t>(T) * F);
            std::vector<float> d_pre(static_cast<std::size_t>(T) * F, 0.0f);
            std::vector<float> d_norm2(static_cast<std::size_t>(T) * D);
            std::vector<float> d_norm2_back(static_cast<std::size_t>(T) * D);
            ops::matmul_backward_weight(dx.data(), lc.ffn_gelu.data(), param(ref.w2).grad.data(), T, F, D);
            ops::matmul_backward_input(dx.data(), param(ref.w2).value.data(), d_gelu.data(), T, F, D);
            ops::gelu_backward(lc.ffn_pre.data(), d_gelu.data(), d_pre.data(), d_pre.size());
            ops::matmul_backward_weight(d_pre.data(), lc.norm2.data(), param(ref.w1).grad.data(), T, D, F);
            ops::matmul_backward_input(d_pre.data(), param(ref.w1).value.data(), d_norm2.data(), T, D, F);
            ops::rmsnorm_backward_weight(d_norm2.data(), lc.mid.data(), param(ref.ffn_norm).grad.data(), T, D,
                                         config.rms_eps);
            ops::rmsnorm_backward(d_norm2.data(), lc.mid.data(), param(ref.ffn_norm).value.data(),
                                  d_norm2_back.data(), T, D, config.rms_eps);
            ops::add_inplace(d_mid.data(), d_norm2_back.data(), d_mid.size());

            // Attention branch.
            std::vector<float> d_attn(static_cast<std::size_t>(T) * D);
            std::vector<float> dq(static_cast<std::size_t>(T) * D, 0.0f);
            std::vector<float> dk(static_cast<std::size_t>(T) * D, 0.0f);
            std::vector<float> dv(static_cast<std::size_t>(T) * D, 0.0f);
            ops::matmul_backward_weight(d_mid.data(), lc.attn.data(), param(ref.wo).grad.data(), T, D, D);
            ops::matmul_backward_input(d_mid.data(), param(ref.wo).value.data(), d_attn.data(), T, D, D);

            std::vector<float> ds(static_cast<std::size_t>(T));
            for (int h = 0; h < H; ++h) {
                const int head_offset = h * dh;
                for (int t = 0; t < T; ++t) {
                    const float* probabilities = lc.probs.data() + (static_cast<std::size_t>(h) * T + t) * T;
                    const float* d_attn_row = d_attn.data() + static_cast<std::size_t>(t) * D + head_offset;
                    std::fill(ds.begin(), ds.end(), 0.0f);
                    for (int s = 0; s <= t; ++s) {
                        const float* v_row = lc.v.data() + static_cast<std::size_t>(s) * D + head_offset;
                        ds[static_cast<std::size_t>(s)] = ops::dot(d_attn_row, v_row, static_cast<std::size_t>(dh));
                        float* dv_row = dv.data() + static_cast<std::size_t>(s) * D + head_offset;
                        const float weight = probabilities[s];
                        for (int j = 0; j < dh; ++j) dv_row[j] += weight * d_attn_row[j];
                    }
                    float sum = 0.0f;
                    for (int s = 0; s <= t; ++s) {
                        sum += ds[static_cast<std::size_t>(s)] * probabilities[s];
                    }
                    for (int s = 0; s <= t; ++s) {
                        ds[static_cast<std::size_t>(s)] =
                            probabilities[s] * (ds[static_cast<std::size_t>(s)] - sum);
                    }
                    float* dq_row = dq.data() + static_cast<std::size_t>(t) * D + head_offset;
                    const float* q_row = lc.q.data() + static_cast<std::size_t>(t) * D + head_offset;
                    for (int s = 0; s <= t; ++s) {
                        const float g = ds[static_cast<std::size_t>(s)] * scale;
                        if (g == 0.0f) continue;
                        const float* k_row = lc.k.data() + static_cast<std::size_t>(s) * D + head_offset;
                        float* dk_row = dk.data() + static_cast<std::size_t>(s) * D + head_offset;
                        for (int j = 0; j < dh; ++j) {
                            dq_row[j] += g * k_row[j];
                            dk_row[j] += g * q_row[j];
                        }
                    }
                }
            }
            ops::rope_backward(dq.data(), T, H, dh, 0, config.rope_base);
            ops::rope_backward(dk.data(), T, H, dh, 0, config.rope_base);

            ops::matmul_backward_weight(dq.data(), lc.norm1.data(), param(ref.wq).grad.data(), T, D, D);
            ops::matmul_backward_weight(dk.data(), lc.norm1.data(), param(ref.wk).grad.data(), T, D, D);
            ops::matmul_backward_weight(dv.data(), lc.norm1.data(), param(ref.wv).grad.data(), T, D, D);

            std::vector<float> d_norm1(static_cast<std::size_t>(T) * D, 0.0f);
            std::vector<float> tmp(static_cast<std::size_t>(T) * D);
            ops::matmul_backward_input(dq.data(), param(ref.wq).value.data(), tmp.data(), T, D, D);
            ops::add_inplace(d_norm1.data(), tmp.data(), tmp.size());
            ops::matmul_backward_input(dk.data(), param(ref.wk).value.data(), tmp.data(), T, D, D);
            ops::add_inplace(d_norm1.data(), tmp.data(), tmp.size());
            ops::matmul_backward_input(dv.data(), param(ref.wv).value.data(), tmp.data(), T, D, D);
            ops::add_inplace(d_norm1.data(), tmp.data(), tmp.size());

            ops::rmsnorm_backward_weight(d_norm1.data(), lc.input.data(), param(ref.attn_norm).grad.data(), T, D,
                                         config.rms_eps);
            std::vector<float> d_input(static_cast<std::size_t>(T) * D);
            ops::rmsnorm_backward(d_norm1.data(), lc.input.data(), param(ref.attn_norm).value.data(),
                                  d_input.data(), T, D, config.rms_eps);
            ops::add_inplace(d_mid.data(), d_input.data(), d_mid.size());
            dx = std::move(d_mid);
        }

        auto& embedding = param(tok_emb);
        for (int t = 0; t < T; ++t) {
            float* target = embedding.grad.data() + static_cast<std::size_t>(tokens[t]) * D;
            const float* source = dx.data() + static_cast<std::size_t>(t) * D;
            for (int i = 0; i < D; ++i) target[i] += source[i];
        }
    }

    void zero_grad() {
        for (auto& parameter : params) std::fill(parameter.grad.begin(), parameter.grad.end(), 0.0f);
    }

    void update(float learning_rate, int step, float grad_scale, float weight_decay, float grad_clip) {
        double norm_sq = 0.0;
        for (const auto& parameter : params) {
            for (const float grad : parameter.grad) {
                const double scaled = static_cast<double>(grad) * grad_scale;
                norm_sq += scaled * scaled;
            }
        }
        double clip_scale = 1.0;
        if (grad_clip > 0.0f) {
            const double norm = std::sqrt(norm_sq);
            if (norm > grad_clip) clip_scale = grad_clip / norm;
        }
        const float scale = static_cast<float>(grad_scale * clip_scale);
        constexpr float beta1 = 0.9f;
        constexpr float beta2 = 0.999f;
        constexpr float adam_eps = 1e-8f;
        const float bias1 = 1.0f - std::pow(beta1, static_cast<float>(step));
        const float bias2 = 1.0f - std::pow(beta2, static_cast<float>(step));

        for (auto& parameter : params) {
            const bool is_norm = parameter.shape.size() == 1;
            for (std::size_t i = 0; i < parameter.value.size(); ++i) {
                const float grad = parameter.grad[i] * scale;
                parameter.m[i] = beta1 * parameter.m[i] + (1.0f - beta1) * grad;
                parameter.v[i] = beta2 * parameter.v[i] + (1.0f - beta2) * grad * grad;
                const float m_hat = parameter.m[i] / bias1;
                const float v_hat = parameter.v[i] / bias2;
                float update_value = learning_rate * m_hat / (std::sqrt(v_hat) + adam_eps);
                if (!is_norm && weight_decay > 0.0f) update_value += learning_rate * weight_decay * parameter.value[i];
                parameter.value[i] -= update_value;
            }
        }
    }
};

Transformer::Transformer() = default;
Transformer::~Transformer() = default;
Transformer::Transformer(Transformer&&) noexcept = default;
Transformer& Transformer::operator=(Transformer&&) noexcept = default;

Transformer::Transformer(TransformerConfig config, std::uint64_t seed) : impl_(std::make_unique<Impl>()) {
    config.validate();
    impl_->config = config;
    impl_->initialize(seed);
    log_info("Model:Init", "transformer vocab={} context={} embd={} heads={} layers={} ffn={} params={}",
             config.vocab, config.context, config.embd, config.heads, config.layers, config.ffn,
             config.parameter_count());
}

const TransformerConfig& Transformer::config() const { return impl_->config; }
std::uint64_t Transformer::parameter_count() const { return impl_->config.parameter_count(); }

Transformer Transformer::load(const ModelFile& model) {
    const auto& metadata = model.metadata();
    TransformerConfig config;
    config.vocab = metadata_u32(metadata, "transformer.vocab");
    config.context = metadata_u32(metadata, "transformer.context");
    config.embd = metadata_u32(metadata, "transformer.embd");
    config.heads = metadata_u32(metadata, "transformer.heads");
    config.layers = metadata_u32(metadata, "transformer.layers");
    config.ffn = metadata_u32(metadata, "transformer.ffn");
    config.rms_eps = metadata_float(metadata, "transformer.rms_eps", 1e-5f);
    config.rope_base = metadata_float(metadata, "transformer.rope_base", 10000.0f);
    config.validate();

    Transformer transformer(config, 0);
    std::uint64_t bytes = 0;
    for (auto& parameter : transformer.impl_->params) {
        const TensorInfo* tensor = model.find_tensor(parameter.name);
        if (!tensor) throw Error("model is missing tensor: " + parameter.name);
        if (tensor->shape != parameter.shape) throw Error("tensor shape mismatch: " + parameter.name);
        parameter.value = model.tensor_as_f32(parameter.name);
        bytes += static_cast<std::uint64_t>(parameter.value.size()) * sizeof(float);
    }
    log_info("Model:Load", "loaded transformer weights ({} parameters)", config.parameter_count());
    log_debug("Model:Load", "tensors={} weights={} dtype=f32 layers={} heads={} head_dim={}",
              model.tensors().size(), format_bytes(bytes), config.layers, config.heads,
              config.embd / config.heads);
    return transformer;
}

void Transformer::write(ModelWriter& writer) const {
    const auto& c = impl_->config;
    writer.set_metadata_value("arch", "transformer");
    writer.set_metadata_value("transformer.vocab", std::to_string(c.vocab));
    writer.set_metadata_value("transformer.context", std::to_string(c.context));
    writer.set_metadata_value("transformer.embd", std::to_string(c.embd));
    writer.set_metadata_value("transformer.heads", std::to_string(c.heads));
    writer.set_metadata_value("transformer.layers", std::to_string(c.layers));
    writer.set_metadata_value("transformer.ffn", std::to_string(c.ffn));
    writer.set_metadata_value("transformer.rms_eps", std::to_string(c.rms_eps));
    writer.set_metadata_value("transformer.rope_base", std::to_string(c.rope_base));
    writer.set_metadata_value("transformer.params", std::to_string(c.parameter_count()));
    for (const auto& parameter : impl_->params) {
        writer.add_tensor(parameter.name, DType::F32, parameter.shape, parameter.value.data(),
                          static_cast<std::uint64_t>(parameter.value.size()) * sizeof(float));
    }
}

std::vector<float> Transformer::logits(const std::vector<int>& tokens) {
    impl_->forward(tokens);
    const int vocab = static_cast<int>(impl_->config.vocab);
    const std::size_t offset = (tokens.size() - 1) * static_cast<std::size_t>(vocab);
    return std::vector<float>(impl_->cache.logits.begin() + static_cast<std::ptrdiff_t>(offset),
                              impl_->cache.logits.begin() + static_cast<std::ptrdiff_t>(offset + vocab));
}

std::vector<float> Transformer::all_logits(const std::vector<int>& tokens) {
    impl_->forward(tokens);
    return impl_->cache.logits;
}

float Transformer::train_batch(const std::vector<std::vector<int>>& sequences, float learning_rate,
                               int step, float grad_clip, float weight_decay) {
    if (sequences.empty()) throw Error("empty training batch");
    if (learning_rate <= 0.0f) throw Error("learning rate must be positive");
    impl_->zero_grad();
    double loss_sum = 0.0;
    int used = 0;
    const int V = static_cast<int>(impl_->config.vocab);
    for (const auto& sequence : sequences) {
        if (sequence.size() < 2) continue;
        if (sequence.size() > impl_->config.context) throw Error("training sequence exceeds context size");
        impl_->forward(sequence);
        std::vector<float> dlogits(sequence.size() * static_cast<std::size_t>(V), 0.0f);
        const float loss = ops::softmax_cross_entropy(
            impl_->cache.logits.data(), static_cast<int>(sequence.size()) - 1, V, sequence.data() + 1,
            dlogits.data());
        impl_->backward(sequence, dlogits);
        loss_sum += loss;
        ++used;
    }
    if (used == 0) throw Error("training batch contains no usable sequence");
    impl_->update(learning_rate, step, 1.0f / static_cast<float>(used), weight_decay, grad_clip);
    return static_cast<float>(loss_sum / used);
}

float Transformer::evaluate(const std::vector<std::vector<int>>& sequences) {
    if (sequences.empty()) throw Error("empty evaluation set");
    double loss_sum = 0.0;
    int used = 0;
    const int V = static_cast<int>(impl_->config.vocab);
    for (const auto& sequence : sequences) {
        if (sequence.size() < 2) continue;
        if (sequence.size() > impl_->config.context) throw Error("evaluation sequence exceeds context size");
        impl_->forward(sequence);
        std::vector<float> dlogits(sequence.size() * static_cast<std::size_t>(V), 0.0f);
        loss_sum += ops::softmax_cross_entropy(impl_->cache.logits.data(),
                                               static_cast<int>(sequence.size()) - 1, V,
                                               sequence.data() + 1, dlogits.data());
        ++used;
    }
    if (used == 0) throw Error("evaluation set contains no usable sequence");
    return static_cast<float>(loss_sum / used);
}

void Transformer::zero_grad() { impl_->zero_grad(); }

std::vector<std::string> Transformer::tensor_names() const {
    std::vector<std::string> names;
    names.reserve(impl_->params.size());
    for (const auto& parameter : impl_->params) names.push_back(parameter.name);
    return names;
}

} // namespace cls
