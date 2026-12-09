#pragma once

#include <cstdint>
#include <random>
#include <vector>

namespace cls {

struct SamplerConfig {
    float temperature = 0.8f;
    int top_k = 40;
    float top_p = 0.95f;
    float min_p = 0.0f;
    float repetition_penalty = 1.1f;
    int repetition_window = 256;
    std::uint64_t seed = 42;
};

class Sampler {
public:
    explicit Sampler(SamplerConfig config);

    // Applies repetition penalty, temperature, top-k, top-p and min-p, then
    // draws one token from the resulting distribution.
    int pick(std::vector<float>& logits, const std::vector<int>& history);

    const SamplerConfig& config() const { return config_; }
    void reset(std::uint64_t seed);

private:
    SamplerConfig config_;
    std::mt19937_64 rng_;
};

} // namespace cls
