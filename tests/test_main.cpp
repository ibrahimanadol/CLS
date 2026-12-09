#include "cls/bpe.hpp"
#include "cls/cls3.hpp"
#include "cls/ops.hpp"
#include "cls/router.hpp"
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
    writer.add_expert(ExpertInfo{"mathematics",
                                 static_cast<std::uint32_t>(ExpertType::LoRA),
                                 4,
                                 0,
                                 128,
                                 0.75f});
    model.write(writer);
    const auto path = temp_dir() / "roundtrip.cls";
    writer.save(path);

    ModelFile file = ModelFile::open(path, VerifyMode::Full);
    check_equal(file.metadata_value("arch"), std::string("transformer"), "model architecture metadata");
    check_equal(file.tensors().size(), model.tensor_names().size(), "tensor count after reload");
    check_equal(file.experts().size(), std::size_t(1), "expert table round-trips");
    if (!file.experts().empty()) {
        check_equal(file.experts()[0].name, std::string("mathematics"), "expert name round-trips");
        check_equal(file.experts()[0].type, static_cast<std::uint32_t>(ExpertType::LoRA),
                    "expert type round-trips");
        check_equal(file.experts()[0].rank, std::uint32_t(4), "expert rank round-trips");
        check_equal(file.experts()[0].param_count, std::uint64_t(128),
                    "expert parameter count round-trips");
    }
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

void test_lora_expert_load_and_unload() {
    const std::string corpus = "math expert test";
    BpeTokenizer tokenizer = BpeTokenizer::train(corpus, 260, 2);
    TransformerConfig config;
    config.vocab = tokenizer.vocab_size();
    config.context = 8;
    config.embd = 8;
    config.heads = 2;
    config.layers = 1;
    config.ffn = 16;
    Transformer model(config, 29);

    std::vector<float> a(8 * 2, 0.5f);
    std::vector<float> b(2 * 16, 0.5f);
    ModelWriter writer;
    writer.set_tokenizer(tokenizer.serialize());
    model.write(writer);
    writer.add_tensor("expert.mathematics.layer.0.w1.weight.lora_a", DType::F32, {8, 2},
                      a.data(), a.size() * sizeof(float));
    writer.add_tensor("expert.mathematics.layer.0.w1.weight.lora_b", DType::F32, {2, 16},
                      b.data(), b.size() * sizeof(float));
    writer.add_expert(ExpertInfo{"mathematics", static_cast<std::uint32_t>(ExpertType::LoRA),
                                 2, 0, a.size() + b.size(), 1.0f});
    const auto path = temp_dir() / "lora-expert.cls";
    writer.save(path);

    ModelFile file = ModelFile::open(path, VerifyMode::Full);
    Transformer loaded = Transformer::load(file);
    const auto prompt = to_int_ids(tokenizer.encode("math"));
    const auto base_logits = loaded.logits(prompt);
    loaded.load_lora_expert(file, "mathematics");
    check_equal(loaded.loaded_experts(), std::vector<std::string>{"mathematics"},
                "selected LoRA expert is loaded");
    const auto adapted_logits = loaded.logits(prompt);
    float max_diff = 0.0f;
    for (std::size_t i = 0; i < base_logits.size(); ++i) {
        max_diff = std::max(max_diff, std::abs(base_logits[i] - adapted_logits[i]));
    }
    check(max_diff > 1e-7f, "active LoRA expert changes model logits");

    ModelWriter rewritten;
    rewritten.set_tokenizer(tokenizer.serialize());
    loaded.write(rewritten);
    const auto rewritten_path = temp_dir() / "lora-expert-roundtrip.cls";
    rewritten.save(rewritten_path);
    ModelFile rewritten_file = ModelFile::open(rewritten_path, VerifyMode::Full);
    check_equal(rewritten_file.experts().size(), std::size_t(1),
                "Transformer writer preserves loaded expert records");
    Transformer rewritten_model = Transformer::load(rewritten_file);
    rewritten_model.load_lora_expert(rewritten_file, "mathematics");
    const auto rewritten_logits = rewritten_model.logits(prompt);
    max_diff = 0.0f;
    for (std::size_t i = 0; i < adapted_logits.size(); ++i) {
        max_diff = std::max(max_diff, std::abs(adapted_logits[i] - rewritten_logits[i]));
    }
    check(max_diff < 1e-6f, "saved and reloaded LoRA expert preserves logits");

    loaded.unload_lora_expert("mathematics");
    check(loaded.loaded_experts().empty(), "LoRA expert unload releases it");
    const auto restored_logits = loaded.logits(prompt);
    max_diff = 0.0f;
    for (std::size_t i = 0; i < base_logits.size(); ++i) {
        max_diff = std::max(max_diff, std::abs(base_logits[i] - restored_logits[i]));
    }
    check(max_diff < 1e-6f, "unloading LoRA expert restores Core logits");
}

void test_lora_training_freezes_core() {
    TransformerConfig config;
    config.vocab = 260;
    config.context = 8;
    config.embd = 8;
    config.heads = 2;
    config.layers = 1;
    config.ffn = 16;
    Transformer model(config, 37);
    const std::vector<int> sequence = {1, 4, 5, 6, 5, 6};
    const std::vector<std::vector<int>> batch(4, sequence);
    const auto core_logits_before = model.logits(sequence);
    model.create_lora_expert("mathematics", 2, 41);
    const float initial_loss = model.evaluate(batch);
    for (int step = 1; step <= 30; ++step) {
        model.train_batch(batch, 0.01f, step, 1.0f, 0.0f);
    }
    const float final_loss = model.evaluate(batch);
    check(final_loss < initial_loss, "LoRA-only training reduces the batch loss");
    model.set_active_experts({});
    const auto core_logits_after = model.logits(sequence);
    float max_diff = 0.0f;
    for (std::size_t i = 0; i < core_logits_before.size(); ++i) {
        max_diff = std::max(max_diff, std::abs(core_logits_before[i] - core_logits_after[i]));
    }
    check(max_diff < 1e-6f, "LoRA-only training leaves Core weights unchanged");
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

void test_evaluation_is_token_weighted() {
    TransformerConfig config;
    config.vocab = 260;
    config.context = 8;
    config.embd = 8;
    config.heads = 2;
    config.layers = 1;
    config.ffn = 16;
    Transformer model(config, 19);
    const std::vector<int> short_sequence = {1, 4, 5};
    const std::vector<int> long_sequence = {1, 4, 6, 7, 8};

    auto sequence_loss = [&](const std::vector<int>& sequence) {
        const auto logits = model.all_logits(sequence);
        std::vector<float> gradients(sequence.size() * config.vocab, 0.0f);
        return ops::softmax_cross_entropy(logits.data(), static_cast<int>(sequence.size()) - 1,
                                          static_cast<int>(config.vocab), sequence.data() + 1,
                                          gradients.data());
    };
    const float short_loss = sequence_loss(short_sequence);
    const float long_loss = sequence_loss(long_sequence);
    const float expected = (short_loss * 2.0f + long_loss * 4.0f) / 6.0f;
    const float actual = model.evaluate({short_sequence, long_sequence});
    check(std::abs(actual - expected) < 1e-5f,
          "evaluation loss should weight each next-token target equally");
}

void test_rule_router() {
    check(route_domain("Hello there") == std::nullopt,
          "greeting stays on Core/Chat without an expert");
    check(route_domain("What is 2 + 2?") == std::optional<std::string>("mathematics"),
          "arithmetic question routes to mathematics");
    check(route_domain("I have a fever") == std::optional<std::string>("health"),
          "health question routes to health");
    check(route_domain("There is a fire in the house") == std::optional<std::string>("safety"),
          "emergency routes to safety");
    check(route_domain("Tell me an unknown fact") == std::nullopt,
          "unmatched question falls back to Core");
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
        test_lora_expert_load_and_unload();
        test_lora_training_freezes_core();
        test_training_reduces_loss();
        test_evaluation_is_token_weighted();
        test_rule_router();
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
