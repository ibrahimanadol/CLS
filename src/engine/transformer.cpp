#include "cls/transformer.hpp"
#include "cls/gpu.hpp"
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
    std::vector<std::vector<float>> inference_keys;
    std::vector<std::vector<float>> inference_values;
    std::size_t inference_tokens = 0;

    struct LoRATarget {
        std::uint32_t rank = 0;
        std::vector<float> a;
        std::vector<float> b;
        std::vector<float> grad_a;
        std::vector<float> grad_b;
        std::vector<float> m_a;
        std::vector<float> v_a;
        std::vector<float> m_b;
        std::vector<float> v_b;
    };
    struct LoRAExpert {
        float weight = 1.0f;
        std::unordered_map<std::string, LoRATarget> targets;
    };
    std::unordered_map<std::string, LoRAExpert> experts;
    std::vector<std::string> active_experts;
    std::string training_expert;

    GpuBackend* gpu = nullptr;
    mutable bool gpu_ready = false;
    mutable bool gpu_failure_warned = false;
    std::unordered_map<const float*, std::uint64_t> gpu_matrices;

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

    bool attach_gpu(GpuBackend* backend) {
        detach_gpu();
        if (backend == nullptr || !backend->initialized()) return false;
        gpu = backend;
        std::vector<const Parameter*> matrices;
        for (const auto& ref : layers) {
            matrices.push_back(&param(ref.wq));
            matrices.push_back(&param(ref.wk));
            matrices.push_back(&param(ref.wv));
            matrices.push_back(&param(ref.wo));
            matrices.push_back(&param(ref.w1));
            matrices.push_back(&param(ref.w2));
        }
        matrices.push_back(&param(lm_head));
        std::size_t uploaded = 0;
        for (const Parameter* matrix : matrices) {
            if (matrix->shape.size() != 2) continue;
            // Weight buffers are stored as [out, inner] even though the tensor
            // shape records [inner, out].
            const std::uint64_t out = matrix->shape[1];
            const std::uint64_t inner = matrix->shape[0];
            if (out * inner < 4096) continue;
            std::uint64_t handle = 0;
            std::string error;
            if (!backend->upload_matrix(matrix->value.data(), static_cast<int>(out),
                                        static_cast<int>(inner), handle, error)) {
                log_warn("GPU:Offload", "upload {} failed: {}", matrix->name, error);
                detach_gpu();
                return false;
            }
            gpu_matrices[matrix->value.data()] = handle;
            ++uploaded;
        }
        gpu_ready = uploaded > 0;
        if (gpu_ready) {
            log_info("GPU:Offload", "resident matrices={} adapter={}", uploaded, backend->adapter_name());
        }
        return gpu_ready;
    }

    void detach_gpu() {
        if (gpu != nullptr) {
            for (const auto& entry : gpu_matrices) gpu->release_matrix(entry.second);
        }
        gpu_matrices.clear();
        gpu = nullptr;
        gpu_ready = false;
        gpu_failure_warned = false;
    }

    void matmul_with_experts(const float* input, const float* weight, float* output,
                             int rows, int inner, int columns, const std::string& target_name) const {
        bool projected = false;
        if (gpu_ready && gpu != nullptr && rows >= 32) {
            const auto handle = gpu_matrices.find(weight);
            if (handle != gpu_matrices.end()) {
                std::string error;
                if (gpu->matmul_resident(handle->second, input, output, rows, columns, inner, error)) {
                    projected = true;
                } else {
                    if (!gpu_failure_warned) {
                        log_warn("GPU:Offload", "resident matmul failed, using CPU: {}", error);
                        gpu_failure_warned = true;
                    }
                    gpu_ready = false;
                }
            }
        }
        if (!projected) ops::matmul(input, weight, output, rows, inner, columns);
        for (const auto& expert_name : active_experts) {
            const auto expert_it = experts.find(expert_name);
            if (expert_it == experts.end()) throw Error("active expert is not loaded: " + expert_name);
            const auto target_it = expert_it->second.targets.find(target_name);
            if (target_it == expert_it->second.targets.end()) continue;
            const auto& target = target_it->second;
            const int rank = static_cast<int>(target.rank);
            std::vector<float> projected(static_cast<std::size_t>(rows) * rank);
            std::vector<float> delta(static_cast<std::size_t>(rows) * columns);
            ops::matmul(input, target.a.data(), projected.data(), rows, inner, rank);
            ops::matmul(projected.data(), target.b.data(), delta.data(), rows, rank, columns);
            for (std::size_t i = 0; i < delta.size(); ++i) {
                output[i] += expert_it->second.weight * delta[i];
            }
        }
    }

    void backward_lora(const std::string& target_name, const float* input,
                       const float* output_gradient, float* input_gradient,
                       int rows, int inner, int columns) {
        for (const auto& expert_name : active_experts) {
            auto expert_it = experts.find(expert_name);
            if (expert_it == experts.end()) throw Error("active expert is not loaded: " + expert_name);
            auto target_it = expert_it->second.targets.find(target_name);
            if (target_it == expert_it->second.targets.end()) continue;
            if (training_expert != expert_name) continue;
            auto& target = target_it->second;
            const int rank = static_cast<int>(target.rank);
            const float scale = expert_it->second.weight;
            std::vector<float> projected(static_cast<std::size_t>(rows) * rank, 0.0f);
            std::vector<float> projected_gradient(static_cast<std::size_t>(rows) * rank, 0.0f);
            for (int row = 0; row < rows; ++row) {
                const float* x = input + static_cast<std::size_t>(row) * inner;
                float* p = projected.data() + static_cast<std::size_t>(row) * rank;
                for (int i = 0; i < inner; ++i) {
                    for (int r = 0; r < rank; ++r) {
                        p[r] += x[i] * target.a[static_cast<std::size_t>(i) * rank + r];
                    }
                }
                const float* dy = output_gradient + static_cast<std::size_t>(row) * columns;
                float* dp = projected_gradient.data() + static_cast<std::size_t>(row) * rank;
                for (int r = 0; r < rank; ++r) {
                    for (int j = 0; j < columns; ++j) {
                        dp[r] += scale * dy[j] *
                                 target.b[static_cast<std::size_t>(r) * columns + j];
                    }
                }
                float* dx = input_gradient + static_cast<std::size_t>(row) * inner;
                for (int i = 0; i < inner; ++i) {
                    for (int r = 0; r < rank; ++r) {
                        dx[i] += dp[r] * target.a[static_cast<std::size_t>(i) * rank + r];
                    }
                }
            }
            for (int i = 0; i < inner; ++i) {
                for (int r = 0; r < rank; ++r) {
                    float sum = 0.0f;
                    for (int row = 0; row < rows; ++row) {
                        sum += input[static_cast<std::size_t>(row) * inner + i] *
                               projected_gradient[static_cast<std::size_t>(row) * rank + r];
                    }
                    target.grad_a[static_cast<std::size_t>(i) * rank + r] += sum;
                }
            }
            for (int r = 0; r < rank; ++r) {
                for (int j = 0; j < columns; ++j) {
                    float sum = 0.0f;
                    for (int row = 0; row < rows; ++row) {
                        sum += projected[static_cast<std::size_t>(row) * rank + r] *
                               output_gradient[static_cast<std::size_t>(row) * columns + j];
                    }
                    target.grad_b[static_cast<std::size_t>(r) * columns + j] += scale * sum;
                }
            }
        }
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
            add(prefix + "w1.weight", {d, f}, rng);
            add(prefix + "w2.weight", {f, d}, rng);
        }
        add("final_norm.weight", {d}, rng);
        add("lm_head.weight", {d, v}, rng);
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
            matmul_with_experts(lc.norm1.data(), param(ref.wq).value.data(), lc.q.data(), T, D, D,
                                param(ref.wq).name);
            matmul_with_experts(lc.norm1.data(), param(ref.wk).value.data(), lc.k.data(), T, D, D,
                                param(ref.wk).name);
            matmul_with_experts(lc.norm1.data(), param(ref.wv).value.data(), lc.v.data(), T, D, D,
                                param(ref.wv).name);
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
            matmul_with_experts(lc.attn.data(), param(ref.wo).value.data(), attn_out.data(), T, D, D,
                                param(ref.wo).name);
            lc.mid.resize(static_cast<std::size_t>(T) * D);
            for (std::size_t i = 0; i < lc.mid.size(); ++i) lc.mid[i] = x[i] + attn_out[i];

            lc.norm2.resize(static_cast<std::size_t>(T) * D);
            ops::rmsnorm(lc.mid.data(), param(ref.ffn_norm).value.data(), lc.norm2.data(), T, D,
                         config.rms_eps);
            lc.ffn_pre.resize(static_cast<std::size_t>(T) * F);
            matmul_with_experts(lc.norm2.data(), param(ref.w1).value.data(), lc.ffn_pre.data(), T, D, F,
                                param(ref.w1).name);
            lc.ffn_gelu.resize(static_cast<std::size_t>(T) * F);
            ops::gelu(lc.ffn_pre.data(), lc.ffn_gelu.data(), lc.ffn_gelu.size());
            std::vector<float> mlp_out(static_cast<std::size_t>(T) * D);
            matmul_with_experts(lc.ffn_gelu.data(), param(ref.w2).value.data(), mlp_out.data(), T, F, D,
                                param(ref.w2).name);
            for (std::size_t i = 0; i < x.size(); ++i) x[i] = lc.mid[i] + mlp_out[i];
        }

        cache.xfinal = x;
        cache.norm_final.resize(static_cast<std::size_t>(T) * D);
        ops::rmsnorm(cache.xfinal.data(), param(final_norm).value.data(), cache.norm_final.data(), T, D,
                     config.rms_eps);
        cache.logits.resize(static_cast<std::size_t>(T) * V);
        matmul_with_experts(cache.norm_final.data(), param(lm_head).value.data(), cache.logits.data(), T, D, V,
                            param(lm_head).name);
    }

    std::vector<float> inference_step(int token) {
        const int D = static_cast<int>(config.embd);
        const int H = static_cast<int>(config.heads);
        const int dh = D / H;
        const int F = static_cast<int>(config.ffn);
        const int V = static_cast<int>(config.vocab);
        const std::size_t position = inference_tokens;
        if (token < 0 || token >= V) throw Error("token id out of range: " + std::to_string(token));
        if (position >= config.context) throw Error("KV cache reached the model context limit");
        if (inference_keys.size() != config.layers || inference_values.size() != config.layers) {
            throw Error("KV cache is not initialized; call prefill() first");
        }

        std::vector<float> x(static_cast<std::size_t>(D));
        std::memcpy(x.data(), param(tok_emb).value.data() + static_cast<std::size_t>(token) * D,
                    static_cast<std::size_t>(D) * sizeof(float));
        const float scale = 1.0f / std::sqrt(static_cast<float>(dh));
        for (std::uint32_t l = 0; l < config.layers; ++l) {
            const auto& ref = layers[l];
            std::vector<float> norm1(static_cast<std::size_t>(D));
            ops::rmsnorm(x.data(), param(ref.attn_norm).value.data(), norm1.data(), 1, D, config.rms_eps);
            std::vector<float> q(static_cast<std::size_t>(D));
            std::vector<float> key(static_cast<std::size_t>(D));
            std::vector<float> value(static_cast<std::size_t>(D));
            matmul_with_experts(norm1.data(), param(ref.wq).value.data(), q.data(), 1, D, D,
                                param(ref.wq).name);
            matmul_with_experts(norm1.data(), param(ref.wk).value.data(), key.data(), 1, D, D,
                                param(ref.wk).name);
            matmul_with_experts(norm1.data(), param(ref.wv).value.data(), value.data(), 1, D, D,
                                param(ref.wv).name);
            ops::rope_forward(q.data(), 1, H, dh, static_cast<int>(position), config.rope_base);
            ops::rope_forward(key.data(), 1, H, dh, static_cast<int>(position), config.rope_base);
            auto& keys = inference_keys[l];
            auto& values = inference_values[l];
            keys.insert(keys.end(), key.begin(), key.end());
            values.insert(values.end(), value.begin(), value.end());
            std::vector<float> attention(static_cast<std::size_t>(D), 0.0f);
            std::vector<float> probabilities(position + 1);
            for (int h = 0; h < H; ++h) {
                const int head_offset = h * dh;
                const float* q_head = q.data() + head_offset;
                float* p_head = probabilities.data();
                for (std::size_t s = 0; s <= position; ++s) {
                    const float* k_head = keys.data() + s * D + head_offset;
                    p_head[s] = ops::dot(q_head, k_head, static_cast<std::size_t>(dh)) * scale;
                }
                ops::softmax_inplace(p_head, static_cast<int>(position + 1));
                float* out_head = attention.data() + head_offset;
                for (std::size_t s = 0; s <= position; ++s) {
                    const float weight = p_head[s];
                    const float* v_head = values.data() + s * D + head_offset;
                    for (int j = 0; j < dh; ++j) out_head[j] += weight * v_head[j];
                }
            }
            std::vector<float> attn_out(static_cast<std::size_t>(D));
            matmul_with_experts(attention.data(), param(ref.wo).value.data(), attn_out.data(), 1, D, D,
                                param(ref.wo).name);
            std::vector<float> mid(static_cast<std::size_t>(D));
            for (int i = 0; i < D; ++i) mid[i] = x[i] + attn_out[i];
            std::vector<float> norm2(static_cast<std::size_t>(D));
            ops::rmsnorm(mid.data(), param(ref.ffn_norm).value.data(), norm2.data(), 1, D, config.rms_eps);
            std::vector<float> ffn_pre(static_cast<std::size_t>(F));
            matmul_with_experts(norm2.data(), param(ref.w1).value.data(), ffn_pre.data(), 1, D, F,
                                param(ref.w1).name);
            std::vector<float> ffn_gelu(static_cast<std::size_t>(F));
            ops::gelu(ffn_pre.data(), ffn_gelu.data(), ffn_gelu.size());
            std::vector<float> mlp_out(static_cast<std::size_t>(D));
            matmul_with_experts(ffn_gelu.data(), param(ref.w2).value.data(), mlp_out.data(), 1, F, D,
                                param(ref.w2).name);
            for (int i = 0; i < D; ++i) x[i] = mid[i] + mlp_out[i];
        }
        ++inference_tokens;
        std::vector<float> norm_final(static_cast<std::size_t>(D));
        ops::rmsnorm(x.data(), param(final_norm).value.data(), norm_final.data(), 1, D, config.rms_eps);
        std::vector<float> result(static_cast<std::size_t>(V));
        matmul_with_experts(norm_final.data(), param(lm_head).value.data(), result.data(), 1, D, V,
                            param(lm_head).name);
        return result;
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
        backward_lora(param(lm_head).name, cache.norm_final.data(), dlogits.data(), dnorm.data(),
                      T, D, V);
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
            backward_lora(param(ref.w2).name, lc.ffn_gelu.data(), dx.data(), d_gelu.data(), T, F, D);
            ops::gelu_backward(lc.ffn_pre.data(), d_gelu.data(), d_pre.data(), d_pre.size());
            ops::matmul_backward_weight(d_pre.data(), lc.norm2.data(), param(ref.w1).grad.data(), T, D, F);
            ops::matmul_backward_input(d_pre.data(), param(ref.w1).value.data(), d_norm2.data(), T, D, F);
            backward_lora(param(ref.w1).name, lc.norm2.data(), d_pre.data(), d_norm2.data(), T, D, F);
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
            backward_lora(param(ref.wo).name, lc.attn.data(), d_mid.data(), d_attn.data(), T, D, D);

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
            backward_lora(param(ref.wq).name, lc.norm1.data(), dq.data(), d_norm1.data(), T, D, D);
            ops::matmul_backward_input(dk.data(), param(ref.wk).value.data(), tmp.data(), T, D, D);
            ops::add_inplace(d_norm1.data(), tmp.data(), tmp.size());
            backward_lora(param(ref.wk).name, lc.norm1.data(), dk.data(), d_norm1.data(), T, D, D);
            ops::matmul_backward_input(dv.data(), param(ref.wv).value.data(), tmp.data(), T, D, D);
            ops::add_inplace(d_norm1.data(), tmp.data(), tmp.size());
            backward_lora(param(ref.wv).name, lc.norm1.data(), dv.data(), d_norm1.data(), T, D, D);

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
        for (auto& [_, expert] : experts) {
            for (auto& [__, target] : expert.targets) {
                std::fill(target.grad_a.begin(), target.grad_a.end(), 0.0f);
                std::fill(target.grad_b.begin(), target.grad_b.end(), 0.0f);
            }
        }
    }

    void ensure_optimizer_state() {
        for (auto& parameter : params) {
            const std::size_t size = parameter.value.size();
            if (parameter.grad.size() != size) parameter.grad.assign(size, 0.0f);
            if (parameter.m.size() != size) parameter.m.assign(size, 0.0f);
            if (parameter.v.size() != size) parameter.v.assign(size, 0.0f);
        }
        if (!training_expert.empty()) {
            auto expert_it = experts.find(training_expert);
            if (expert_it == experts.end()) throw Error("LoRA training expert is not loaded");
            for (auto& [_, target] : expert_it->second.targets) {
                if (target.grad_a.size() != target.a.size()) target.grad_a.assign(target.a.size(), 0.0f);
                if (target.grad_b.size() != target.b.size()) target.grad_b.assign(target.b.size(), 0.0f);
                if (target.m_a.size() != target.a.size()) target.m_a.assign(target.a.size(), 0.0f);
                if (target.v_a.size() != target.a.size()) target.v_a.assign(target.a.size(), 0.0f);
                if (target.m_b.size() != target.b.size()) target.m_b.assign(target.b.size(), 0.0f);
                if (target.v_b.size() != target.b.size()) target.v_b.assign(target.b.size(), 0.0f);
            }
        }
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

    void update_lora(float learning_rate, int step, float weight_decay, float grad_clip) {
        auto expert_it = experts.find(training_expert);
        if (expert_it == experts.end()) throw Error("LoRA training adapter is not loaded");
        double norm_sq = 0.0;
        for (const auto& [_, target] : expert_it->second.targets) {
            for (const float grad : target.grad_a) norm_sq += static_cast<double>(grad) * grad;
            for (const float grad : target.grad_b) norm_sq += static_cast<double>(grad) * grad;
        }
        double clip_scale = 1.0;
        if (grad_clip > 0.0f) {
            const double norm = std::sqrt(norm_sq);
            if (norm > grad_clip) clip_scale = grad_clip / norm;
        }
        constexpr float beta1 = 0.9f;
        constexpr float beta2 = 0.999f;
        constexpr float adam_eps = 1e-8f;
        const float bias1 = 1.0f - std::pow(beta1, static_cast<float>(step));
        const float bias2 = 1.0f - std::pow(beta2, static_cast<float>(step));
        const float scale = static_cast<float>(clip_scale);
        for (auto& [_, target] : expert_it->second.targets) {
            auto update_values = [&](std::vector<float>& values, const std::vector<float>& grads,
                                     std::vector<float>& first, std::vector<float>& second) {
                for (std::size_t i = 0; i < values.size(); ++i) {
                    const float grad = grads[i] * scale;
                    first[i] = beta1 * first[i] + (1.0f - beta1) * grad;
                    second[i] = beta2 * second[i] + (1.0f - beta2) * grad * grad;
                    const float m_hat = first[i] / bias1;
                    const float v_hat = second[i] / bias2;
                    float update_value = learning_rate * m_hat / (std::sqrt(v_hat) + adam_eps);
                    if (weight_decay > 0.0f) update_value += learning_rate * weight_decay * values[i];
                    values[i] -= update_value;
                }
            };
            update_values(target.a, target.grad_a, target.m_a, target.v_a);
            update_values(target.b, target.grad_b, target.m_b, target.v_b);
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
        const bool legacy_transposed_ffn_shape =
            parameter.shape.size() == 2 && tensor->shape.size() == 2 &&
            tensor->shape[0] == parameter.shape[1] && tensor->shape[1] == parameter.shape[0] &&
            (parameter.name.ends_with(".w1.weight") || parameter.name.ends_with(".w2.weight") ||
             parameter.name == "lm_head.weight");
        if (tensor->shape != parameter.shape && !legacy_transposed_ffn_shape) {
            throw Error("tensor shape mismatch: " + parameter.name);
        }
        parameter.value = model.tensor_as_f32(parameter.name);
        std::vector<float>().swap(parameter.grad);
        std::vector<float>().swap(parameter.m);
        std::vector<float>().swap(parameter.v);
        bytes += static_cast<std::uint64_t>(parameter.value.size()) * sizeof(float);
    }
    log_info("Model:Load", "loaded transformer weights ({} parameters)", config.parameter_count());
    log_debug("Model:Load", "tensors={} weights={} dtype=f32 layers={} heads={} head_dim={}",
              model.tensors().size(), format_bytes(bytes), config.layers, config.heads,
              config.embd / config.heads);
    return transformer;
}

void Transformer::create_lora_expert(std::string name, std::uint32_t rank, std::uint64_t seed) {
    if (!impl_) throw Error("transformer is not initialized");
    if (name.empty() || name.size() >= 48) throw Error("invalid expert name");
    if (rank == 0) throw Error("LoRA rank must be positive");
    if (impl_->experts.count(name)) throw Error("expert is already loaded: " + name);

    Impl::LoRAExpert expert;
    expert.weight = 1.0f;
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> init(0.0f, 0.02f);
    for (const auto& parameter : impl_->params) {
        const bool linear_weight =
            parameter.shape.size() == 2 &&
            (parameter.name.starts_with("layer.") || parameter.name == "lm_head.weight");
        if (!linear_weight) continue;
        const std::uint64_t input_width = parameter.shape[0];
        const std::uint64_t output_width = parameter.shape[1];
        if (rank > std::min(input_width, output_width)) {
            throw Error("LoRA rank exceeds a target matrix dimension: " + parameter.name);
        }
        Impl::LoRATarget target;
        target.rank = rank;
        target.a.resize(static_cast<std::size_t>(input_width * rank));
        target.b.assign(static_cast<std::size_t>(rank * output_width), 0.0f);
        for (float& value : target.a) value = init(rng);
        target.grad_a.assign(target.a.size(), 0.0f);
        target.grad_b.assign(target.b.size(), 0.0f);
        target.m_a.assign(target.a.size(), 0.0f);
        target.v_a.assign(target.a.size(), 0.0f);
        target.m_b.assign(target.b.size(), 0.0f);
        target.v_b.assign(target.b.size(), 0.0f);
        expert.targets.emplace(parameter.name, std::move(target));
    }
    if (expert.targets.empty()) throw Error("Core contains no eligible LoRA target matrices");
    impl_->experts.emplace(name, std::move(expert));
    impl_->active_experts.clear();
    impl_->active_experts.push_back(name);
    impl_->training_expert = std::move(name);
    log_info("Expert:Create", "{} type=lora rank={} targets={} core=frozen",
             impl_->training_expert, rank, impl_->experts.at(impl_->training_expert).targets.size());
}

void Transformer::load_lora_expert(const ModelFile& model, std::string_view name) {
    if (!impl_) throw Error("transformer is not initialized");
    const auto existing = impl_->experts.find(std::string(name));
    if (existing != impl_->experts.end()) {
        if (std::find(impl_->active_experts.begin(), impl_->active_experts.end(), name) ==
            impl_->active_experts.end()) {
            impl_->active_experts.emplace_back(name);
        }
        log_info("Expert:Reuse", "{} already loaded", name);
        return;
    }

    const auto info = std::find_if(model.experts().begin(), model.experts().end(),
                                   [&](const ExpertInfo& expert) { return expert.name == name; });
    if (info == model.experts().end()) throw Error("expert not found: " + std::string(name));
    if (info->type != static_cast<std::uint32_t>(ExpertType::LoRA)) {
        throw Error("expert is not a LoRA adapter: " + std::string(name));
    }

    struct TensorPair {
        const TensorInfo* a = nullptr;
        const TensorInfo* b = nullptr;
    };
    const std::string prefix = "expert." + std::string(name) + ".";
    constexpr std::string_view kASuffix = ".lora_a";
    constexpr std::string_view kBSuffix = ".lora_b";
    std::unordered_map<std::string, TensorPair> pairs;
    std::uint64_t parameter_count = 0;
    for (const auto& tensor : model.tensors()) {
        if (tensor.name.compare(0, prefix.size(), prefix) != 0) continue;
        std::string_view suffix;
        bool is_a = false;
        if (tensor.name.size() >= kASuffix.size() &&
            tensor.name.compare(tensor.name.size() - kASuffix.size(), kASuffix.size(), kASuffix) == 0) {
            suffix = kASuffix;
            is_a = true;
        } else if (tensor.name.size() >= kBSuffix.size() &&
                   tensor.name.compare(tensor.name.size() - kBSuffix.size(), kBSuffix.size(),
                                       kBSuffix) == 0) {
            suffix = kBSuffix;
        } else {
            throw Error("unrecognized LoRA tensor name: " + tensor.name);
        }
        const std::size_t target_start = prefix.size();
        const std::size_t target_size = tensor.name.size() - target_start - suffix.size();
        if (target_size == 0) throw Error("LoRA tensor has an empty target name: " + tensor.name);
        const std::string target_name = tensor.name.substr(target_start, target_size);
        auto& pair = pairs[target_name];
        const TensorInfo*& slot = is_a ? pair.a : pair.b;
        if (slot) throw Error("duplicate LoRA tensor for target: " + target_name);
        slot = &tensor;
        if (tensor.element_count() > std::numeric_limits<std::uint64_t>::max() - parameter_count) {
            throw Error("LoRA parameter count overflows: " + std::string(name));
        }
        parameter_count += tensor.element_count();
    }
    if (pairs.empty()) throw Error("LoRA expert has no tensors: " + std::string(name));
    if (info->param_count != parameter_count) {
        throw Error("LoRA expert parameter count does not match its tensors: " + std::string(name));
    }

    Impl::LoRAExpert adapter;
    adapter.weight = info->weight;
    for (const auto& [target_name, pair] : pairs) {
        if (!pair.a || !pair.b) throw Error("LoRA target is missing A or B tensor: " + target_name);
        const auto parameter_it = impl_->index.find(target_name);
        if (parameter_it == impl_->index.end()) {
            throw Error("LoRA target does not exist in Core: " + target_name);
        }
        const auto& parameter = impl_->param(parameter_it->second);
        if (parameter.shape.size() != 2 || pair.a->shape.size() != 2 || pair.b->shape.size() != 2) {
            throw Error("LoRA tensors and target must be rank-2: " + target_name);
        }
        const std::uint64_t rank = info->rank;
        if (pair.a->shape[0] != parameter.shape[0] || pair.a->shape[1] != rank ||
            pair.b->shape[0] != rank || pair.b->shape[1] != parameter.shape[1]) {
            throw Error("LoRA tensor shape does not match target/rank: " + target_name);
        }
        Impl::LoRATarget target;
        target.rank = info->rank;
        target.a = model.tensor_as_f32(pair.a->name);
        target.b = model.tensor_as_f32(pair.b->name);
        adapter.targets.emplace(target_name, std::move(target));
    }
    impl_->experts.emplace(std::string(name), std::move(adapter));
    impl_->active_experts.emplace_back(name);
    log_info("Expert:Load", "{} type=lora rank={} params={} bytes={}", name, info->rank,
             parameter_count, format_bytes(parameter_count * sizeof(float)));
}

void Transformer::set_active_experts(const std::vector<std::string>& names) {
    if (!impl_) throw Error("transformer is not initialized");
    std::vector<std::string> active;
    for (const auto& name : names) {
        if (!impl_->experts.count(name)) throw Error("expert is not loaded: " + name);
        if (std::find(active.begin(), active.end(), name) == active.end()) active.push_back(name);
    }
    impl_->active_experts = std::move(active);
}

void Transformer::set_training_expert(std::string_view name) {
    if (!impl_) throw Error("transformer is not initialized");
    const std::string key(name);
    if (!impl_->experts.count(key)) throw Error("LoRA training expert is not loaded: " + key);
    impl_->training_expert = key;
    impl_->active_experts.assign(1, key);
}

void Transformer::unload_lora_expert(std::string_view name) {
    if (!impl_) return;
    const std::string key(name);
    impl_->active_experts.erase(
        std::remove(impl_->active_experts.begin(), impl_->active_experts.end(), key),
        impl_->active_experts.end());
    const std::size_t removed = impl_->experts.erase(key);
    if (impl_->training_expert == key) impl_->training_expert.clear();
    if (removed) log_info("Expert:Unload", "{} reason=explicit", name);
}

std::vector<std::string> Transformer::loaded_experts() const {
    std::vector<std::string> names;
    if (!impl_) return names;
    names.reserve(impl_->experts.size());
    for (const auto& [name, _] : impl_->experts) names.push_back(name);
    std::sort(names.begin(), names.end());
    return names;
}

bool Transformer::attach_gpu_backend(GpuBackend* backend) {
    if (!impl_) return false;
    return impl_->attach_gpu(backend);
}

void Transformer::detach_gpu_backend() {
    if (impl_) impl_->detach_gpu();
}

bool Transformer::gpu_active() const { return impl_ && impl_->gpu_ready; }

std::size_t Transformer::gpu_matrix_count() const {
    return impl_ ? impl_->gpu_matrices.size() : 0;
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
    std::vector<std::string> expert_names;
    expert_names.reserve(impl_->experts.size());
    for (const auto& [expert_name, _] : impl_->experts) expert_names.push_back(expert_name);
    std::sort(expert_names.begin(), expert_names.end());
    for (const auto& expert_name : expert_names) {
        const auto& expert = impl_->experts.at(expert_name);
        std::uint64_t parameter_count = 0;
        std::vector<std::string> target_names;
        target_names.reserve(expert.targets.size());
        for (const auto& [target_name, _] : expert.targets) target_names.push_back(target_name);
        std::sort(target_names.begin(), target_names.end());
        for (const auto& target_name : target_names) {
            const auto& target = expert.targets.at(target_name);
            const std::string prefix = "expert." + expert_name + "." + target_name;
            const std::vector<std::uint64_t> a_shape = {
                impl_->by_name(target_name).shape[0], target.rank};
            const std::vector<std::uint64_t> b_shape = {
                target.rank, impl_->by_name(target_name).shape[1]};
            writer.add_tensor(prefix + ".lora_a", DType::F32, a_shape, target.a.data(),
                              static_cast<std::uint64_t>(target.a.size()) * sizeof(float));
            writer.add_tensor(prefix + ".lora_b", DType::F32, b_shape, target.b.data(),
                              static_cast<std::uint64_t>(target.b.size()) * sizeof(float));
            parameter_count += target.a.size() + target.b.size();
        }
        writer.add_expert(ExpertInfo{expert_name, static_cast<std::uint32_t>(ExpertType::LoRA),
                                     expert.targets.empty() ? 0u : expert.targets.begin()->second.rank,
                                     0, parameter_count, expert.weight});
    }
}

std::vector<float> Transformer::logits(const std::vector<int>& tokens) {
    impl_->forward(tokens);
    const int vocab = static_cast<int>(impl_->config.vocab);
    const std::size_t offset = (tokens.size() - 1) * static_cast<std::size_t>(vocab);
    return std::vector<float>(impl_->cache.logits.begin() + static_cast<std::ptrdiff_t>(offset),
                              impl_->cache.logits.begin() + static_cast<std::ptrdiff_t>(offset + vocab));
}

std::vector<float> Transformer::prefill(const std::vector<int>& tokens) {
    if (!impl_) throw Error("transformer is not initialized");
    if (tokens.empty()) throw Error("cannot prefill an empty sequence");
    if (tokens.size() > impl_->config.context) throw Error("prefill exceeds model context");
    reset_kv_cache();
    impl_->inference_keys.resize(impl_->config.layers);
    impl_->inference_values.resize(impl_->config.layers);
    std::vector<float> result;
    for (const int token : tokens) result = impl_->inference_step(token);
    return result;
}

std::vector<float> Transformer::decode_token(int token) {
    if (!impl_) throw Error("transformer is not initialized");
    return impl_->inference_step(token);
}

void Transformer::reset_kv_cache() {
    if (!impl_) throw Error("transformer is not initialized");
    impl_->inference_keys.clear();
    impl_->inference_values.clear();
    impl_->inference_tokens = 0;
}

std::vector<float> Transformer::all_logits(const std::vector<int>& tokens) {
    impl_->forward(tokens);
    return impl_->cache.logits;
}

float Transformer::train_batch(const std::vector<std::vector<int>>& sequences, float learning_rate,
                               int step, float grad_clip, float weight_decay) {
    // Host weights are about to change, so resident GPU copies must be dropped.
    impl_->detach_gpu();
    if (!impl_->active_experts.empty() && impl_->training_expert.empty()) {
        throw Error("cannot train Core while LoRA experts are active");
    }
    if (!impl_->training_expert.empty() &&
        std::find(impl_->active_experts.begin(), impl_->active_experts.end(),
                  impl_->training_expert) == impl_->active_experts.end()) {
        throw Error("LoRA training expert must be active");
    }
    if (sequences.empty()) throw Error("empty training batch");
    if (learning_rate <= 0.0f) throw Error("learning rate must be positive");
    std::size_t total_targets = 0;
    for (const auto& sequence : sequences) {
        if (sequence.size() < 2) continue;
        if (sequence.size() > impl_->config.context) throw Error("training sequence exceeds context size");
        total_targets += sequence.size() - 1;
    }
    if (total_targets == 0) throw Error("training batch contains no usable sequence");

    impl_->ensure_optimizer_state();
    impl_->zero_grad();
    double loss_sum = 0.0;
    std::size_t used_targets = 0;
    const int V = static_cast<int>(impl_->config.vocab);
    for (const auto& sequence : sequences) {
        if (sequence.size() < 2) continue;
        impl_->forward(sequence);
        std::vector<float> dlogits(sequence.size() * static_cast<std::size_t>(V), 0.0f);
        const int rows = static_cast<int>(sequence.size()) - 1;
        const float loss = ops::softmax_cross_entropy(impl_->cache.logits.data(), rows, V,
                                                      sequence.data() + 1, dlogits.data());
        const float sequence_scale = static_cast<float>(rows) / static_cast<float>(total_targets);
        for (std::size_t i = 0; i < static_cast<std::size_t>(rows) * V; ++i) {
            dlogits[i] *= sequence_scale;
        }
        impl_->backward(sequence, dlogits);
        loss_sum += static_cast<double>(loss) * rows;
        used_targets += static_cast<std::size_t>(rows);
    }
    if (impl_->training_expert.empty()) {
        impl_->update(learning_rate, step, 1.0f, weight_decay, grad_clip);
    } else {
        impl_->update_lora(learning_rate, step, weight_decay, grad_clip);
    }
    return static_cast<float>(loss_sum / static_cast<double>(used_targets));
}

float Transformer::evaluate(const std::vector<std::vector<int>>& sequences) {
    if (sequences.empty()) throw Error("empty evaluation set");
    double loss_sum = 0.0;
    std::size_t target_count = 0;
    const int V = static_cast<int>(impl_->config.vocab);
    for (const auto& sequence : sequences) {
        if (sequence.size() < 2) continue;
        if (sequence.size() > impl_->config.context) throw Error("evaluation sequence exceeds context size");
        impl_->forward(sequence);
        std::vector<float> dlogits(sequence.size() * static_cast<std::size_t>(V), 0.0f);
        const int rows = static_cast<int>(sequence.size()) - 1;
        loss_sum += static_cast<double>(ops::softmax_cross_entropy(
                          impl_->cache.logits.data(), rows, V, sequence.data() + 1, dlogits.data())) *
                    rows;
        target_count += static_cast<std::size_t>(rows);
    }
    if (target_count == 0) throw Error("evaluation set contains no usable sequence");
    return static_cast<float>(loss_sum / static_cast<double>(target_count));
}

void Transformer::zero_grad() { impl_->zero_grad(); }

std::vector<std::string> Transformer::tensor_names() const {
    std::vector<std::string> names;
    names.reserve(impl_->params.size());
    for (const auto& parameter : impl_->params) names.push_back(parameter.name);
    return names;
}

} // namespace cls
