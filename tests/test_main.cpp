#include "cls/bpe.hpp"
#include "cls/cls3.hpp"
#include "cls/gpu.hpp"
#include "cls/ops.hpp"
#include "cls/router.hpp"
#include "cls/sampler.hpp"
#include "cls/transformer.hpp"
#include "cls/util.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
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

    const BpeTokenizer tokenizer = BpeTokenizer::train("lora update resume test", 260, 1);
    ModelWriter checkpoint_writer;
    checkpoint_writer.set_tokenizer(tokenizer.serialize());
    model.write(checkpoint_writer);
    const auto checkpoint_path = temp_dir() / "lora-update-resume.cls";
    checkpoint_writer.save(checkpoint_path);
    ModelFile checkpoint = ModelFile::open(checkpoint_path, VerifyMode::Full);
    Transformer resumed = Transformer::load(checkpoint);
    resumed.load_lora_expert(checkpoint, "mathematics");
    resumed.set_training_expert("mathematics");
    const auto adapted_before_update = resumed.logits(sequence);
    for (int step = 1; step <= 8; ++step) {
        resumed.train_batch(batch, 0.005f, step, 1.0f, 0.0f);
    }
    const auto adapted_after_update = resumed.logits(sequence);
    max_diff = 0.0f;
    for (std::size_t i = 0; i < adapted_before_update.size(); ++i) {
        max_diff = std::max(max_diff, std::abs(adapted_before_update[i] - adapted_after_update[i]));
    }
    check(max_diff > 1e-7f, "loaded LoRA expert can be fine-tuned in place");
    resumed.set_active_experts({});
    const auto resumed_core_logits = resumed.logits(sequence);
    max_diff = 0.0f;
    for (std::size_t i = 0; i < core_logits_before.size(); ++i) {
        max_diff = std::max(max_diff, std::abs(core_logits_before[i] - resumed_core_logits[i]));
    }
    check(max_diff < 1e-6f, "updating a loaded LoRA expert keeps the Core unchanged");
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

void test_incremental_kv_cache_matches_full_forward() {
    TransformerConfig config;
    config.vocab = 260;
    config.context = 8;
    config.embd = 16;
    config.heads = 2;
    config.layers = 2;
    config.ffn = 32;
    Transformer model(config, 73);
    const std::vector<int> tokens = {1, 4, 7, 3, 9, 5};
    const std::vector<int> prefix(tokens.begin(), tokens.begin() + 3);
    const auto first_logits = model.prefill(prefix);
    const auto full_prefix_logits = model.logits(prefix);
    float max_diff = 0.0f;
    for (std::size_t i = 0; i < first_logits.size(); ++i) {
        max_diff = std::max(max_diff, std::abs(first_logits[i] - full_prefix_logits[i]));
    }
    check(max_diff < 1e-5f, "KV prefill matches full forward logits");

    model.prefill(prefix);
    for (std::size_t position = 3; position < tokens.size(); ++position) {
        const auto cached_logits = model.decode_token(tokens[position]);
        const std::vector<int> current(tokens.begin(),
                                       tokens.begin() + static_cast<std::ptrdiff_t>(position + 1));
        const auto full_logits = model.logits(current);
        max_diff = 0.0f;
        for (std::size_t i = 0; i < cached_logits.size(); ++i) {
            max_diff = std::max(max_diff, std::abs(cached_logits[i] - full_logits[i]));
        }
        check(max_diff < 1e-5f, "incremental KV decode matches full forward logits");
    }
    model.reset_kv_cache();
    const auto restarted_logits = model.prefill(tokens);
    const auto expected_logits = model.logits(tokens);
    max_diff = 0.0f;
    for (std::size_t i = 0; i < restarted_logits.size(); ++i) {
        max_diff = std::max(max_diff, std::abs(restarted_logits[i] - expected_logits[i]));
    }
    check(max_diff < 1e-5f, "KV cache reset starts a clean inference sequence");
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
    const RouteDecision emergency = route_prompt("There is fire and bleeding, call emergency");
    check(emergency.domain == std::optional<std::string>("safety"),
          "emergency route reports the safety domain");
    check(emergency.confidence > 0.6f, "repeated emergency terms raise confidence");
    check(emergency.reason == "keyword match", "router reports a reason");
    const RouteDecision unknown = route_prompt("tell me an unknown fact");
    check(unknown.domain == std::nullopt && unknown.confidence == 0.0f,
          "unmatched route has zero confidence and no domain");
}

void test_quantized_tensor_loading() {
    BpeTokenizer tokenizer = BpeTokenizer::train("quantization roundtrip corpus", 260, 1);
    ModelWriter writer;
    writer.set_metadata_value("name", "quantized");
    writer.set_tokenizer(tokenizer.serialize());
    const std::uint16_t scale_one = 0x3C00; // fp16 1.0

    std::vector<std::uint8_t> q8(34, 0);
    std::memcpy(q8.data(), &scale_one, sizeof(scale_one));
    for (int i = 0; i < 32; ++i) q8[2 + static_cast<std::size_t>(i)] = static_cast<std::uint8_t>(i + 1);
    writer.add_tensor("q8.weight", DType::Q8_0, {32}, q8.data(), q8.size());

    std::vector<std::uint8_t> q4(18, 0);
    std::memcpy(q4.data(), &scale_one, sizeof(scale_one));
    std::vector<float> expected_q4(32);
    for (int i = 0; i < 16; ++i) {
        const int low_value = (i % 16) - 8;
        const int high_value = ((i + 5) % 16) - 8;
        expected_q4[static_cast<std::size_t>(i) * 2] = static_cast<float>(low_value);
        expected_q4[static_cast<std::size_t>(i) * 2 + 1] = static_cast<float>(high_value);
        q4[2 + static_cast<std::size_t>(i)] =
            static_cast<std::uint8_t>((low_value & 0x0F) | ((high_value & 0x0F) << 4));
    }
    writer.add_tensor("q4.weight", DType::Q4_0, {32}, q4.data(), q4.size());
    const auto path = temp_dir() / "quantized.cls";
    writer.save(path);
    ModelFile model = ModelFile::open(path, VerifyMode::Full);
    const auto values_q8 = model.tensor_as_f32("q8.weight");
    bool q8_ok = values_q8.size() == 32;
    for (std::size_t i = 0; q8_ok && i < values_q8.size(); ++i) {
        q8_ok = std::abs(values_q8[i] - static_cast<float>(i + 1)) < 1e-6f;
    }
    check(q8_ok, "Q8_0 tensor dequantizes to the original scale");
    const auto values_q4 = model.tensor_as_f32("q4.weight");
    bool q4_ok = values_q4.size() == expected_q4.size();
    for (std::size_t i = 0; q4_ok && i < values_q4.size(); ++i) {
        q4_ok = std::abs(values_q4[i] - expected_q4[i]) < 1e-6f;
    }
    check(q4_ok, "Q4_0 tensor dequantizes packed signed nibbles");
}

void test_gpu_resident_matmul() {
    GpuBackend gpu;
    std::string error;
    if (!gpu.initialize(error)) {
        std::cerr << "SKIP: GPU unavailable (" << error << ")\n";
        return;
    }
    constexpr int rows = 32;
    constexpr int in = 24;
    constexpr int out = 16;
    std::vector<float> x(static_cast<std::size_t>(rows) * in);
    std::vector<float> w(static_cast<std::size_t>(out) * in);
    for (std::size_t i = 0; i < x.size(); ++i) x[i] = static_cast<float>((i % 9) - 4) * 0.125f;
    for (std::size_t i = 0; i < w.size(); ++i) w[i] = static_cast<float>((i % 5) - 2) * 0.25f;
    std::uint64_t handle = 0;
    check(gpu.upload_matrix(w.data(), out, in, handle, error), "GPU uploads a resident matrix");
    std::vector<float> expected(static_cast<std::size_t>(rows) * out, 0.0f);
    std::vector<float> actual(static_cast<std::size_t>(rows) * out, 0.0f);
    ops::matmul(x.data(), w.data(), expected.data(), rows, in, out);
    check(gpu.matmul_resident(handle, x.data(), actual.data(), rows, out, in, error),
          "GPU runs a resident matmul");
    bool match = true;
    for (std::size_t i = 0; i < expected.size(); ++i) {
        if (std::abs(expected[i] - actual[i]) > 1e-3f) match = false;
    }
    check(match, "resident GPU matmul matches the CPU result");
    check(!gpu.matmul_resident(handle + 1, x.data(), actual.data(), rows, out, in, error),
          "unknown resident handle is rejected");
    gpu.release_matrix(handle);
}

void test_threaded_matmul_matches_serial() {
    constexpr int rows = 16;
    constexpr int in = 17;
    constexpr int out = 13;
    std::vector<float> x(static_cast<std::size_t>(rows) * in);
    std::vector<float> w(static_cast<std::size_t>(out) * in);
    for (std::size_t i = 0; i < x.size(); ++i) x[i] = static_cast<float>((i % 11) - 5) * 0.25f;
    for (std::size_t i = 0; i < w.size(); ++i) w[i] = static_cast<float>((i % 7) - 3) * 0.5f;
    std::vector<float> serial(static_cast<std::size_t>(rows) * out, 0.0f);
    std::vector<float> threaded(static_cast<std::size_t>(rows) * out, 0.0f);
    ops::set_threads(1);
    ops::matmul(x.data(), w.data(), serial.data(), rows, in, out);
    ops::set_threads(4);
    ops::matmul(x.data(), w.data(), threaded.data(), rows, in, out);
    ops::set_threads(1);
    bool match = true;
    for (std::size_t i = 0; i < serial.size(); ++i) {
        if (std::abs(serial[i] - threaded[i]) > 1e-5f) match = false;
    }
    check(match, "threaded matmul matches the serial result");
    check_equal(ops::thread_count(), 1, "thread count resets to serial");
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
        test_incremental_kv_cache_matches_full_forward();
        test_rule_router();
        test_quantized_tensor_loading();
        test_gpu_resident_matmul();
        test_threaded_matmul_matches_serial();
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
