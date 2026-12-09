#include "cls/libcls.h"

#include <filesystem>
#include <fstream>
#include <string>

namespace {
int collect(const char* token, size_t length, void* target) {
    static_cast<std::string*>(target)->append(token, length);
    return 1;
}

void put(const std::filesystem::path& path, const std::string& text) {
    std::filesystem::create_directories(path.parent_path());
    std::ofstream output(path, std::ios::binary);
    output << text;
}
}

int main() {
    if (!cls_version()) return 1;
    const auto root = std::filesystem::temp_directory_path() / "libcls_api_test";
    std::filesystem::remove_all(root);
    const auto dataset = root / "TrainingSet";
    const auto model = root / "api-test.cls";
    const auto config = root / "training.toml";
    put(dataset / "Core" / "seed.txt", "Simple text corpus for engine generation.\n");
    put(config,
        "dataset = \"" + dataset.generic_string() + "\"\n" +
        "output = \"" + model.generic_string() + "\"\n" +
        "model_name = \"api-test\"\n" +
        "epochs = 1\nhidden_size = 8\nvocabulary_limit = 32\ntruncation = 4\nlearning_rate = 0.01\nseed = 7\n");
    char error[1024]{};
    if (cls_train_from_config(config.string().c_str(), error, sizeof(error)) != 0) return 2;

    cls_session* session = nullptr;
    if (cls_session_load(model.string().c_str(), "cpu", &session, error, sizeof(error)) != 0 || !session) return 3;
    cls_generate_options options{};
    options.struct_size = sizeof(options);
    options.max_tokens = 32;
    options.seed = 7;
    options.temperature = 0.8f;
    options.backend = "cpu";
    options.thinking = 1;
    std::string streamed;
    if (cls_session_generate(session, "8+8", &options, collect, &streamed, error, sizeof(error)) != 0) {
        cls_session_close(session); return 4;
    }
    if (streamed.find("Result: 16") == std::string::npos) { cls_session_close(session); return 5; }
    cls_session_close(session);
    std::filesystem::remove_all(root);
    return 0;
}
