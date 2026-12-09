#include "cls/libcls.h"

#include "cls/bpe.hpp"
#include "cls/cls3.hpp"
#include "cls/transformer.hpp"
#include "cls/util.hpp"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

namespace {

int failures = 0;

void check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << "\n";
        ++failures;
    }
}

std::filesystem::path make_model() {
    using namespace cls;
    const std::string corpus =
        "the runtime loads a model and the session generates tokens. "
        "the runtime streams tokens to the caller. the sdk exposes a stable c abi. ";
    BpeTokenizer tokenizer = BpeTokenizer::train(corpus, 300, 2);
    TransformerConfig config;
    config.vocab = tokenizer.vocab_size();
    config.context = 16;
    config.embd = 32;
    config.heads = 4;
    config.layers = 1;
    config.ffn = 64;
    Transformer model(config, 99);

    ModelWriter writer;
    writer.set_metadata_value("name", "api_test");
    writer.set_metadata_value("tokenizer", "bpe");
    writer.set_tokenizer(tokenizer.serialize());
    model.write(writer);

    const auto directory = std::filesystem::temp_directory_path() / "cls_api_tests";
    std::filesystem::create_directories(directory);
    const auto path = directory / "api_test.cls";
    writer.save(path);
    return path;
}

struct StreamCapture {
    std::string text;
    int tokens = 0;
    bool final_seen = false;
};

void capture_token(const cls_token_callback_info* info, void* user) {
    auto* capture = static_cast<StreamCapture*>(user);
    if (info->flags & 2) {
        capture->final_seen = true;
        return;
    }
    if (info->bytes && info->length) capture->text.append(info->bytes, info->length);
    ++capture->tokens;
}

} // namespace

int main() {
    try {
        const auto path = make_model();
        const std::string path_text = path.string();

        char error[512] = {};
        cls_runtime_options runtime_options{};
        runtime_options.struct_size = sizeof(runtime_options);
        runtime_options.log_level = CLS_LOG_ERROR;
        cls_runtime* runtime = cls_runtime_create(&runtime_options, error, sizeof(error));
        check(runtime != nullptr, std::string("runtime creation: ") + error);
        if (!runtime) return 1;

        cls_capabilities capabilities{};
        capabilities.struct_size = sizeof(capabilities);
        check(cls_runtime_capabilities(runtime, &capabilities) == CLS_OK, "capabilities query");
        check(capabilities.logical_cores > 0, "capabilities report logical cores");
        check(std::strlen(capabilities.platform) > 0, "capabilities report a platform");

        cls_load_options load_options{};
        load_options.struct_size = sizeof(load_options);
        load_options.verify_mode = CLS_VERIFY_FULL;
        load_options.backend = CLS_BACKEND_CPU;
        cls_model* model = cls_model_load(runtime, path_text.c_str(), &load_options, error, sizeof(error));
        check(model != nullptr, std::string("model load: ") + error);
        if (!model) {
            cls_runtime_destroy(runtime);
            return 1;
        }

        cls_model_info info{};
        info.struct_size = sizeof(info);
        check(cls_model_info_get(model, &info) == CLS_OK, "model info");
        check(info.vocab >= 260 && info.vocab <= 300, "model vocabulary");
        check(info.layers == 1, "model layer count");
        check(info.tensors > 0, "model tensor count");
        check(std::string(info.arch) == "transformer", "model architecture");

        const std::string prompt = "the runtime";
        std::size_t token_count = 0;
        check(cls_model_tokenize(model, prompt.c_str(), nullptr, 0, &token_count, error, sizeof(error)) == CLS_OK,
              "tokenize size query");
        check(token_count > 0, "prompt token count");
        std::vector<int32_t> ids(token_count);
        check(cls_model_tokenize(model, prompt.c_str(), ids.data(), ids.size(), &token_count,
                                 error, sizeof(error)) == CLS_OK, "tokenize");
        std::size_t text_size = 0;
        check(cls_model_detokenize(model, ids.data(), ids.size(), nullptr, 0, &text_size,
                                   error, sizeof(error)) == CLS_OK, "detokenize size query");
        std::string decoded(text_size, '\0');
        check(cls_model_detokenize(model, ids.data(), ids.size(), decoded.data(), decoded.size(),
                                   &text_size, error, sizeof(error)) == CLS_OK, "detokenize");
        check(decoded == prompt, "tokenize/detokenize roundtrip");

        cls_context_options context_options{};
        context_options.struct_size = sizeof(context_options);
        context_options.max_context = 16;
        cls_context* context = cls_context_create(model, &context_options, error, sizeof(error));
        check(context != nullptr, std::string("context creation: ") + error);
        check(cls_context_length(context) == 16, "context length");

        cls_session_options session_options{};
        session_options.struct_size = sizeof(session_options);
        session_options.temperature = 0.01f;
        session_options.top_k = 1;
        session_options.seed = 123;
        cls_session* session = cls_session_create(context, &session_options, error, sizeof(error));
        check(session != nullptr, std::string("session creation: ") + error);

        StreamCapture capture;
        cls_generate_options generate_options{};
        generate_options.struct_size = sizeof(generate_options);
        generate_options.prompt = prompt.c_str();
        generate_options.max_tokens = 8;
        generate_options.temperature = 0.01f;
        generate_options.top_k = 1;
        const int generated = cls_session_generate(session, &generate_options, capture_token, &capture,
                                                   error, sizeof(error));
        check(generated >= 0, std::string("session generate: ") + error);
        check(capture.final_seen, "final token callback");
        check(!capture.text.empty(), "generated text is not empty");

        check(cls_session_reset(session, error, sizeof(error)) == CLS_OK, "session reset");
        check(cls_session_token_count(session) == 1, "session reset keeps BOS");

        cls_session_destroy(session);
        cls_context_destroy(context);
        cls_model_destroy(model);
        cls_runtime_destroy(runtime);

        check(std::string(cls_version()) == "1.0.0", "SDK version string");
        check(cls_abi_version() == CLS_ABI_VERSION, "SDK ABI version");
        check(std::string(cls_status_string(CLS_ERR_FORMAT)) == "format error", "status string");
    } catch (const std::exception& error) {
        std::cerr << "FAIL: unexpected exception: " << error.what() << "\n";
        return 1;
    }
    if (failures != 0) {
        std::cerr << failures << " test(s) failed\n";
        return 1;
    }
    std::cout << "all API tests passed\n";
    return 0;
}
