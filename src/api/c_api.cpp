#include "cls/libcls.h"

#include "cls/chat.hpp"
#include "cls/config.hpp"
#include "cls/model.hpp"
#include "cls/ngram.hpp"
#include "cls/scanner.hpp"
#include "cls/tokenizer.hpp"

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <new>
#include <mutex>
#include <string>

struct cls_session {
    std::filesystem::path model_path;
    std::string backend = "auto";
    std::string history;
    std::mutex mutex;
};

namespace {
void write_error(char* out, size_t capacity, const std::string& message) {
    if (!out || capacity == 0) return;
    const size_t count = std::min(capacity - 1, message.size());
    std::memcpy(out, message.data(), count);
    out[count] = '\0';
}

} // namespace

extern "C" {

const char* cls_version(void) { return "0.2.0"; }

int cls_train_from_config(const char* config_path, char* error, size_t error_capacity) {
    try {
        if (!config_path || !*config_path) { write_error(error, error_capacity, "config_path is required"); return 1; }
        cls::TrainingConfig config;
        std::string message;
        if (!cls::load_training_config(config_path, &config, &message)) {
            write_error(error, error_capacity, message); return 2;
        }
        const auto scan = cls::scan_training_set(config.dataset);
        if (scan.entries.empty()) { write_error(error, error_capacity, "No .txt training data found"); return 3; }
        const auto report = cls::train_byte_bigram(scan, config.output, config.training, &message);
        if (!message.empty()) { write_error(error, error_capacity, message); return 4; }
        if (report.file_size == 0) { write_error(error, error_capacity, "Training did not produce a model"); return 5; }
        write_error(error, error_capacity, "");
        return 0;
    } catch (const std::exception& ex) {
        write_error(error, error_capacity, ex.what()); return 10;
    } catch (...) {
        write_error(error, error_capacity, "Unknown training failure"); return 11;
    }
}

int cls_session_load(const char* model_path, const char* backend,
                     cls_session** out_session, char* error, size_t error_capacity) {
    try {
        if (!model_path || !*model_path || !out_session) {
            write_error(error, error_capacity, "model_path and out_session are required"); return 1;
        }
        *out_session = nullptr;
        cls::ModelInfo info;
        std::string message;
        if (!cls::read_model_info(model_path, &info, &message)) {
            write_error(error, error_capacity, message); return 2;
        }
        auto* created = new (std::nothrow) cls_session;
        if (!created) { write_error(error, error_capacity, "Could not allocate CLS session"); return 3; }
        created->model_path = model_path;
        if (backend && *backend) created->backend = backend;
        *out_session = created;
        write_error(error, error_capacity, "");
        return 0;
    } catch (const std::exception& ex) {
        write_error(error, error_capacity, ex.what()); return 10;
    } catch (...) {
        write_error(error, error_capacity, "Unknown model load failure"); return 11;
    }
}

int cls_session_generate(cls_session* session, const char* prompt,
                         const cls_generate_options* options,
                         cls_token_callback on_token, void* user_data,
                         char* error, size_t error_capacity) {
    try {
        if (!session || !prompt || !on_token) {
            write_error(error, error_capacity, "session, prompt, and on_token callback are required"); return 1;
        }
        std::lock_guard<std::mutex> guard(session->mutex);
        cls_generate_options config{};
        config.struct_size = sizeof(config);
        config.max_tokens = 256;
        config.seed = 42;
        config.top_k = 40;
        config.temperature = 0.8f;
        config.backend = session->backend.c_str();
        if (options) {
            if (options->struct_size != 0 && options->struct_size < sizeof(cls_generate_options)) {
                write_error(error, error_capacity, "cls_generate_options struct_size is too small"); return 2;
            }
            config = *options;
            if (config.max_tokens == 0) config.max_tokens = 256;
            if (!config.backend || !*config.backend) config.backend = session->backend.c_str();
            if (config.temperature <= 0.0f) config.temperature = 0.8f;
        }
        config.max_tokens = std::min<std::uint32_t>(config.max_tokens, 1u << 20);
        const std::string chat_turn = std::string("User: ") + prompt + "\nAssistant:" +
                                      (config.thinking ? " [analysis]" : "");
        const std::string query = session->history + chat_turn;
        std::string emitted;
        auto forward_token = [&](const char* data, size_t length) {
            emitted.append(data, length);
            return on_token(data, length, user_data) != 0;
        };
        if (config.thinking) {
            std::string thought_result;
            if (cls::solve_arithmetic(prompt, &thought_result, true)) {
                for (std::uint32_t cp : cls::encode_utf8(thought_result)) {
                    const std::string token = cls::decode_utf8({cp});
                    if (!forward_token(token.data(), token.size())) break;
                }
                session->history += "User: " + std::string(prompt) + "\nAssistant: " + emitted + "\n";
                write_error(error, error_capacity, "");
                return 0;
            }
        } else {
            std::string math_result;
            if (cls::solve_arithmetic(prompt, &math_result, false)) {
                for (std::uint32_t cp : cls::encode_utf8(math_result)) {
                    const std::string token = cls::decode_utf8({cp});
                    if (!forward_token(token.data(), token.size())) break;
                }
                session->history += "User: " + std::string(prompt) + "\nAssistant: " + emitted + "\n";
                write_error(error, error_capacity, "");
                return 0;
            }
        }
        cls::GenerateOptions generate;
        generate.max_bytes = config.max_tokens;
        generate.seed = config.seed;
        generate.greedy = config.greedy != 0;
        generate.temperature = config.temperature;
        generate.top_k = config.top_k;
        generate.backend = config.backend;
        generate.on_token = [&](std::string_view token) { return forward_token(token.data(), token.size()); };
        std::string message;
        (void)cls::generate_byte_bigram(session->model_path, query, generate, &message, nullptr, false);
        if (!message.empty()) { write_error(error, error_capacity, message); return 3; }
        session->history += "User: " + std::string(prompt) + "\nAssistant: " + emitted + "\n";
        if (session->history.size() > 8192) session->history.erase(0, session->history.size() - 8192);
        write_error(error, error_capacity, "");
        return 0;
    } catch (const std::exception& ex) {
        write_error(error, error_capacity, ex.what()); return 10;
    } catch (...) {
        write_error(error, error_capacity, "Unknown generation failure"); return 11;
    }
}

void cls_session_close(cls_session* session) { delete session; }

} // extern "C"
