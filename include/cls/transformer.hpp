#pragma once

#include "cls/cls3.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace cls {

class GpuBackend;

struct TransformerConfig {
    std::uint32_t vocab = 256;
    std::uint32_t context = 128;
    std::uint32_t embd = 128;
    std::uint32_t heads = 4;
    std::uint32_t layers = 4;
    std::uint32_t ffn = 256;
    float rms_eps = 1e-5f;
    float rope_base = 10000.0f;

    std::uint64_t parameter_count() const;
    void validate() const;
};

// Small decoder-only transformer with RMSNorm, RoPE, causal multi-head
// attention and a GELU MLP. Training uses an explicit forward/backward pass
// (no generic autograd) and AdamW with global gradient clipping.
class Transformer {
public:
    Transformer();
    Transformer(TransformerConfig config, std::uint64_t seed);
    ~Transformer();
    Transformer(Transformer&&) noexcept;
    Transformer& operator=(Transformer&&) noexcept;
    Transformer(const Transformer&) = delete;
    Transformer& operator=(const Transformer&) = delete;

    static Transformer load(const ModelFile& model);
    void write(ModelWriter& writer) const;
    void create_lora_expert(std::string name, std::uint32_t rank, std::uint64_t seed);
    void load_lora_expert(const ModelFile& model, std::string_view name);
    void set_active_experts(const std::vector<std::string>& names);
    void set_training_expert(std::string_view name);
    void unload_lora_expert(std::string_view name);
    std::vector<std::string> loaded_experts() const;

    // Copies 2D weight matrices to a resident GPU backend and runs inference
    // projections there. Returns false when no matrix could be uploaded; CPU
    // remains the fallback. Call detach_gpu_backend() before training or when
    // weights change on the host so stale copies are not used.
    bool attach_gpu_backend(GpuBackend* backend);
    void detach_gpu_backend();
    bool gpu_active() const;
    std::size_t gpu_matrix_count() const;

    const TransformerConfig& config() const;
    std::uint64_t parameter_count() const;

    // Returns the logits for the final position of the sequence.
    std::vector<float> logits(const std::vector<int>& tokens);
    // Inference-only incremental path. Prefill a prompt once, then pass each
    // generated token to decode_token() to reuse per-layer attention K/V state.
    std::vector<float> prefill(const std::vector<int>& tokens);
    std::vector<float> decode_token(int token);
    void reset_kv_cache();
    // Raw logits for every position (useful for tests and diagnostics).
    std::vector<float> all_logits(const std::vector<int>& tokens);

    // Trains on one batch of token sequences and performs one AdamW update.
    // Each sequence must contain at least two tokens and at most config.context.
    float train_batch(const std::vector<std::vector<int>>& sequences, float learning_rate,
                      int step, float grad_clip, float weight_decay = 0.01f);
    // Token-weighted mean next-token loss without touching gradients or optimizer state.
    float evaluate(const std::vector<std::vector<int>>& sequences);

    void zero_grad();
    std::vector<std::string> tensor_names() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace cls
