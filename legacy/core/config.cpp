#include "cls/config.hpp"

#include <charconv>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <string>
#include <string_view>

namespace cls {
namespace {
std::string_view trim(std::string_view value) {
    const auto first = value.find_first_not_of(" \t\r\n");
    if (first == std::string_view::npos) return {};
    const auto last = value.find_last_not_of(" \t\r\n");
    return value.substr(first, last - first + 1);
}

bool parse_u32(std::string_view value, std::uint32_t* out) {
    std::uint32_t parsed = 0;
    const auto result = std::from_chars(value.data(), value.data() + value.size(), parsed);
    if (result.ec != std::errc{} || result.ptr != value.data() + value.size()) return false;
    *out = parsed;
    return true;
}

bool parse_float(std::string_view value, float* out) {
    std::string text(value);
    char* end = nullptr;
    const float parsed = std::strtof(text.c_str(), &end);
    if (end != text.c_str() + text.size() || !std::isfinite(parsed)) return false;
    *out = parsed;
    return true;
}

bool parse_string(std::string_view value, std::string* out) {
    if (value.size() < 2 || value.front() != '"' || value.back() != '"') return false;
    *out = std::string(value.substr(1, value.size() - 2));
    return true;
}

void set_error(std::string* error, const std::string& value) {
    if (error) *error = value;
}
} // namespace

bool load_training_config(const std::filesystem::path& path, TrainingConfig* config,
                          std::string* error) {
    if (!config) { set_error(error, "Training config output is null."); return false; }
    std::ifstream input(path);
    if (!input) { set_error(error, "Training config could not be opened: " + path.string()); return false; }
    TrainingConfig parsed;
    std::string line;
    std::size_t line_number = 0;
    while (std::getline(input, line)) {
        ++line_number;
        auto text = trim(line);
        if (text.empty() || text.front() == '#' || (text.front() == '[' && text.back() == ']')) continue;
        const auto comment = text.find('#');
        if (comment != std::string_view::npos) text = trim(text.substr(0, comment));
        const auto equals = text.find('=');
        if (equals == std::string_view::npos) {
            set_error(error, "Invalid config line " + std::to_string(line_number)); return false;
        }
        const auto key = trim(text.substr(0, equals));
        const auto value = trim(text.substr(equals + 1));
        std::string string_value;
        std::uint32_t uint_value = 0;
        float float_value = 0.0f;
        if (key == "dataset" || key == "output" || key == "model_name") {
            if (!parse_string(value, &string_value)) {
                set_error(error, "Expected quoted string on config line " + std::to_string(line_number)); return false;
            }
            if (key == "dataset") parsed.dataset = string_value;
            else if (key == "output") parsed.output = string_value;
            else parsed.training.model_name = string_value;
        } else if (key == "learning_rate") {
            if (!parse_float(value, &float_value)) {
                set_error(error, "Invalid learning_rate on config line " + std::to_string(line_number)); return false;
            }
            parsed.training.rnn_learning_rate = float_value;
        } else if (key == "epochs" || key == "hidden_size" || key == "vocabulary_limit" ||
                   key == "truncation" || key == "seed" || key == "smoothing") {
            if (!parse_u32(value, &uint_value)) {
                set_error(error, "Invalid integer on config line " + std::to_string(line_number)); return false;
            }
            if (key == "epochs") parsed.training.rnn_epochs = uint_value;
            else if (key == "hidden_size") parsed.training.rnn_hidden_size = uint_value;
            else if (key == "vocabulary_limit") parsed.training.rnn_vocabulary_limit = uint_value;
            else if (key == "truncation") parsed.training.rnn_truncation = uint_value;
            else if (key == "seed") parsed.training.rnn_seed = uint_value;
            else parsed.training.smoothing = uint_value;
        } else {
            set_error(error, "Unknown training config key on line " + std::to_string(line_number) + ": " + std::string(key));
            return false;
        }
    }
    if (parsed.training.model_name.empty()) { set_error(error, "model_name cannot be empty."); return false; }
    if (parsed.training.rnn_epochs < 1 || parsed.training.rnn_epochs > 64 ||
        parsed.training.rnn_hidden_size < 4 || parsed.training.rnn_hidden_size > 256 ||
        parsed.training.rnn_vocabulary_limit < 2 || parsed.training.rnn_vocabulary_limit > 1024 ||
        parsed.training.rnn_truncation < 1 || parsed.training.rnn_truncation > 32 ||
        parsed.training.rnn_learning_rate < 0.00001f || parsed.training.rnn_learning_rate > 0.05f ||
        parsed.training.smoothing < 1 || parsed.training.smoothing > 1000) {
        set_error(error, "Training values exceed stable limits (epochs 1..64, hidden 4..256, vocab 2..1024, truncation 1..32, lr 0.00001..0.05, smoothing 1..1000).");
        return false;
    }
    *config = std::move(parsed);
    return true;
}

} // namespace cls
