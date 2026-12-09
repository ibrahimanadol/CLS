#include "cls/sampler.hpp"
#include "cls/log.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace cls {

Sampler::Sampler(SamplerConfig config) : config_(config), rng_(config.seed) {}

void Sampler::reset(std::uint64_t seed) {
    config_.seed = seed;
    rng_.seed(seed);
}

int Sampler::pick(std::vector<float>& logits, const std::vector<int>& history) {
    if (logits.empty()) return 0;
    const int vocab = static_cast<int>(logits.size());

    if (config_.repetition_penalty > 1.0f && !history.empty()) {
        const int window = std::max(1, config_.repetition_window);
        const int begin = std::max(0, static_cast<int>(history.size()) - window);
        for (int i = begin; i < static_cast<int>(history.size()); ++i) {
            const int token = history[static_cast<std::size_t>(i)];
            if (token < 0 || token >= vocab) continue;
            if (logits[token] > 0.0f) {
                logits[token] /= config_.repetition_penalty;
            } else {
                logits[token] *= config_.repetition_penalty;
            }
        }
    }

    const float temperature = std::max(0.01f, config_.temperature);
    for (float& value : logits) value /= temperature;

    std::vector<int> order(static_cast<std::size_t>(vocab));
    std::iota(order.begin(), order.end(), 0);
    const int keep = config_.top_k > 0 ? std::min(vocab, std::max(1, config_.top_k)) : vocab;
    std::partial_sort(order.begin(), order.begin() + keep, order.end(),
                      [&](int a, int b) { return logits[a] > logits[b]; });

    // Softmax over the kept candidates, then apply top-p and min-p.
    float max_value = logits[order[0]];
    double sum = 0.0;
    for (int i = 0; i < keep; ++i) {
        const float value = std::exp(logits[order[i]] - max_value);
        logits[order[i]] = value;
        sum += value;
    }
    if (sum <= 0.0) return order[0];

    float cumulative = 0.0f;
    int cutoff = keep;
    for (int i = 0; i < keep; ++i) {
        const float probability = static_cast<float>(logits[order[i]] / sum);
        if (probability < config_.min_p) {
            cutoff = i;
            break;
        }
        cumulative += probability;
        if (config_.top_p > 0.0f && config_.top_p < 1.0f && cumulative >= config_.top_p) {
            cutoff = i + 1;
            break;
        }
    }
    cutoff = std::max(1, cutoff);

    double kept_sum = 0.0;
    for (int i = 0; i < cutoff; ++i) kept_sum += logits[order[i]];
    std::uniform_real_distribution<double> distribution(0.0, kept_sum);
    double target = distribution(rng_);
    for (int i = 0; i < cutoff; ++i) {
        target -= logits[order[i]];
        if (target <= 0.0) {
            if (Log::get().enabled(LogLevel::Trace)) {
                log_trace("Sampler:Pick", "token={} rank={} candidates={} kept={} top_p={:.4f}",
                          order[i], i, keep, cutoff,
                          kept_sum > 0.0 ? static_cast<double>(logits[order[i]]) / kept_sum : 0.0);
            }
            return order[i];
        }
    }
    return order[cutoff - 1];
}

} // namespace cls
