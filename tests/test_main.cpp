#include "cls/bpe.hpp"
#include "cls/cls3.hpp"
#include "cls/sampler.hpp"
#include "cls/transformer.hpp"
#include "cls/util.hpp"

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

using namespace cls;

namespace {

int failures = 0;

void check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << "\n";
        ++failures;
    }
}

template <typename T>
void check_equal(const T& actual, const T& expected, const std::string& message) {
    if (!(actual == expected)) {
        std::cerr << "FAIL: " << message << "\n";
        ++failures;
    }
}

std::filesystem::path temp_dir() {
    const auto dir = std::filesystem::temp_directory_path() / "cls_tests";
    std::filesystem::create_directories(dir);
    return dir;
}

void test_tokenizer() {
    const std::string corpus = "the quick brown fox jumps over the lazy dog. "
                               "the quick brown fox jumps over the lazy dog.\n";
    BpeTokenizer tokenizer = BpeTokenizer::train(corpus, 320, 2);
    check(tokenizer.vocab_size() >= 260 && tokenizer.vocab_size() <= 320,
          "BPE vocabulary must stay within the requested bound");
    const std::string text = "the quick brown fox";
    const auto ids = tokenizer.encode(text);
    check(!ids.empty(), "BPE encoding must not be empty");
    check_equal(tokenizer.decode(ids), text, "BPE encode/decode roundtrip");

    const auto serialized = tokenizer.serialize();
    BpeTokenizer restored = BpeTokenizer::deserialize(serialized.data(), serialized.size());
    check_equal(restored.decode(restored.encode(text)), text, "serialized BPE roundtrip");
    check_equal(restored.merges(), tokenizer.merges(), "serialized BPE merge count");
}

void test_model_roundtrip() {
    const std::string corpus = "hello world. hello model. hello runtime. hello tokenizer.\n";
    BpeTokenizer tokenizer = BpeTokenizer::train(corpus, 300, 2);

    TransformerConfig config;
    config.vocab = tokenizer.vocab_size();
    config.context = 16;
    config.embd = 32;
    config.heads = 4;
    config.layers = 2;
    config.ffn = 64;
    Transformer model(config, 1234);

    const auto prompt = to_int_ids(tokenizer.encode("hello world"));
    const auto before = model.logits(prompt);

    ModelWriter writer;
    writer.set_metadata_value("name", "roundtrip");
    writer.set_tokenizer(tokenizer.serialize());
    model.write(writer);
    const auto path = temp_dir() / "roundtrip.cls";
    writer.save(path);

    ModelFile file = ModelFile::open(path, VerifyMode::Full);
    check_equal(file.metadata_value("arch"), std::string("transformer"), "model architecture metadata");
    check_equal(file.tensors().size(), model.tensor_names().size(), "tensor count after reload");
    Transformer loaded = Transformer::load(file);
    const auto after = loaded.logits(prompt);
    check(before.size() == after.size(), "logit count after reload");
    float max_diff = 0.0f;
    for (std::size_t i = 0; i < before.size(); ++i) {
        max_diff = std::max(max_diff, std::abs(before[i] - after[i]));
    }
    check(max_diff < 1e-4f, "reloaded model produces identical logits");

    // Corrupt one byte inside the file; full verification must reject it.
    auto bytes = read_binary_file(path);
    bytes[bytes.size() - 33] ^= 0x5A;
    const auto corrupt = temp_dir() / "corrupt.cls";
    {
        std::ofstream stream(corrupt, std::ios::binary | std::ios::trunc);
        stream.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    }
    bool rejected = false;
    try {
        ModelFile::open(corrupt, VerifyMode::Full);
    } catch (const Error&) {
        rejected = true;
    }
    check(rejected, "full verification rejects a corrupted model");
}

void test_training_reduces_loss() {
    std::string corpus;
    for (int i = 0; i < 120; ++i) {
        corpus += "the quick brown fox jumps over the lazy dog. ";
    }
    BpeTokenizer tokenizer = BpeTokenizer::train(corpus, 300, 2);

    TransformerConfig config;
    config.vocab = tokenizer.vocab_size();
    config.context = 16;
    config.embd = 32;
    config.heads = 4;
    config.layers = 2;
    config.ffn = 64;
    Transformer model(config, 7);

    const auto ids = to_int_ids(tokenizer.encode(corpus));
    check(ids.size() > 64, "training corpus should tokenize to a reasonable size");
    std::vector<std::vector<int>> windows;
    for (std::size_t start = 0; start + config.context <= ids.size() && windows.size() < 96; start += config.context) {
        windows.emplace_back(ids.begin() + static_cast<std::ptrdiff_t>(start),
                             ids.begin() + static_cast<std::ptrdiff_t>(start + config.context));
    }

    float first = 0.0f;
    float last = 0.0f;
    int step = 0;
    for (int epoch = 0; epoch < 8; ++epoch) {
        float epoch_loss = 0.0f;
        int batches = 0;
        for (std::size_t i = 0; i + 4 <= windows.size(); i += 4) {
            std::vector<std::vector<int>> batch(windows.begin() + static_cast<std::ptrdiff_t>(i),
                                                windows.begin() + static_cast<std::ptrdiff_t>(i + 4));
            const float loss = model.train_batch(batch, 0.01f, ++step, 1.0f, 0.01f);
            epoch_loss += loss;
            ++batches;
        }
        const float mean = batches ? epoch_loss / static_cast<float>(batches) : 0.0f;
        if (epoch == 0) first = mean;
        last = mean;
        std::cout << "training epoch " << epoch << " loss=" << mean << "\n";
    }
    check(last < first - 0.2f, "training should reduce the loss");
}

void test_sampler() {
    SamplerConfig config;
    config.temperature = 0.01f;
    config.top_k = 1;
    config.top_p = 1.0f;
    config.repetition_penalty = 1.0f;
    Sampler sampler(config);
    std::vector<float> logits = {0.1f, 5.0f, 0.2f, -1.0f};
    const int token = sampler.pick(logits, {});
    check_equal(token, 1, "greedy sampler picks the highest logit");
}

} // namespace

int main() {
    try {
        test_tokenizer();
        test_model_roundtrip();
        test_training_reduces_loss();
        test_sampler();
    } catch (const std::exception& error) {
        std::cerr << "FAIL: unexpected exception: " << error.what() << "\n";
        return 1;
    }
    if (failures != 0) {
        std::cerr << failures << " test(s) failed\n";
        return 1;
    }
    std::cout << "all tests passed\n";
    return 0;
}
