#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace cls {

struct NativeRnnOptions {
    std::uint32_t hidden_size = 64;
    std::uint32_t vocabulary_limit = 384;
    std::uint32_t epochs = 12;
    std::uint32_t truncation = 32;
    float learning_rate = 0.01f;
    std::uint32_t seed = 1234;
};

// RNN2 uses whitespace-prefixed UTF-8 word tokens; RNN1 codepoint models remain readable.
std::vector<std::byte> train_native_rnn(const std::vector<std::vector<std::uint32_t>>& documents,
                                        const NativeRnnOptions& options = {},
                                        double* average_loss = nullptr);
std::string generate_native_rnn(const std::byte* payload, std::size_t payload_size,
                                const std::string& prompt, std::size_t max_bytes,
                                std::uint32_t seed = 42, bool greedy = false,
                                std::string* error = nullptr,
                                float temperature = 0.8f, std::uint32_t top_k = 40,
                                const std::function<bool(std::string_view)>& on_token = {});

} // namespace cls
