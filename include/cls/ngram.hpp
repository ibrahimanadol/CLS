#pragma once

#include "cls/model.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

namespace cls {

inline constexpr std::size_t kByteVocab = 256;
// Bigram table: counts[prev * 256 + next] as uint32.
// Size: 256*256*4 = 262144 bytes (256 KB) - small and fixed.
inline constexpr std::size_t kBigramCount = kByteVocab * kByteVocab;

struct NGramTrainOptions {
    std::uint32_t smoothing = 1; // add-one smoothing to avoid dead ends
    std::string model_name = "n0lanv3";
    std::uint32_t rnn_epochs = 12;
    std::uint32_t rnn_hidden_size = 64;
    std::uint32_t rnn_vocabulary_limit = 384;
    std::uint32_t rnn_truncation = 32;
    float rnn_learning_rate = 0.01f;
    std::uint32_t rnn_seed = 1234;
};

struct TrainReport {
    std::filesystem::path output;
    std::uint64_t bytes_scanned = 0;
    std::uint64_t tokens_observed = 0; // byte transitions
    std::uint32_t categories = 0;
    std::uint32_t block_count = 0;
    std::uint64_t file_size = 0;
    double average_neural_loss = 0.0;
};

struct UpdateReport {
    TrainReport model;
    std::uint32_t reused_blocks = 0;
    std::uint32_t changed_blocks = 0;
    std::uint32_t removed_blocks = 0;
};

struct GenerateOptions {
    std::size_t max_bytes = 200;
    std::uint32_t seed = 42;
    bool greedy = true; // deterministic, low-cost
    float temperature = 0.8f;
    std::uint32_t top_k = 40;
    bool thinking = false;
    std::function<bool(std::string_view)> on_token;
    std::string backend = "auto";
};

// Trains per-category byte-bigram weights and a small UTF-8 codepoint Elman RNN.
// The RNN is a compact CPU model, not a transformer or a general-purpose LLM.
TrainReport train_byte_bigram(const ScanResult& scan, const std::filesystem::path& output,
                              const NGramTrainOptions& options = {}, std::string* error = nullptr);

// Trains a candidate and atomically writes a merged model, reusing identical payloads.
UpdateReport update_byte_bigram_model(const std::filesystem::path& base_model,
                                      const ScanResult& scan,
                                      const std::filesystem::path& output,
                                      const NGramTrainOptions& options = {},
                                      std::string* error = nullptr);

// Generates text using a trained byte-bigram weights block. Opens model read-only.
std::string generate_byte_bigram(const std::filesystem::path& model_path, const std::string& prompt,
                                 const GenerateOptions& options = {}, std::string* error = nullptr,
                                 std::string* selected_block = nullptr, bool include_context = true);

} // namespace cls
