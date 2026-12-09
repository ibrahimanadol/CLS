#include "cls/backend.hpp"
#include "cls/chat.hpp"
#include "cls/config.hpp"
#ifdef CLS_PLATFORM_WINDOWS
#include "cls/d3d12_backend.hpp"
#endif
#include "cls/format.hpp"
#include "cls/kernels.hpp"
#include "cls/model.hpp"
#include "cls/ngram.hpp"
#include "cls/scanner.hpp"
#include "cls/service.hpp"
#include "cls/tokenizer.hpp"

#include <filesystem>
#include <cmath>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(expr) do { \
    if (!(expr)) { \
        std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << " " << #expr << "\n"; \
        ++g_failures; \
    } else { \
        std::cout << "[OK] " << #expr << "\n"; \
    } \
} while (0)

std::filesystem::path make_temp_dir(const std::string& name) {
    auto base = std::filesystem::temp_directory_path() / "cls_tests";
    std::filesystem::create_directories(base);
    auto p = base / name;
    std::filesystem::remove_all(p);
    std::filesystem::create_directories(p);
    return p;
}

void write_text(const std::filesystem::path& p, const std::string& text) {
    std::filesystem::create_directories(p.parent_path());
    std::ofstream out(p, std::ios::binary);
    out << text;
}

void test_scan_deterministic_and_filtered() {
    const auto root = make_temp_dir("scan");
    write_text(root / "Core" / "b.txt", "core-b");
    write_text(root / "Core" / "a.txt", "core-a");
    write_text(root / "All" / "Python" / "intro.txt", "print('hi')\n");
    write_text(root / "All" / "Cpp_Sistem" / "mem" / "mmap.txt", "mmap");
    write_text(root / "Other" / "ignore.txt", "ignore");
    write_text(root / "All" / "Python" / "image.png", "not text");

    auto r = cls::scan_training_set(root);
    CHECK(r.entries.size() == 4);
    CHECK(r.entries[0].category == "Core");
    CHECK(r.entries[0].relative_path == "Core/a.txt");
    CHECK(r.entries[1].relative_path == "Core/b.txt");
    CHECK(r.entries[2].category == "Cpp_Sistem");
    CHECK(r.entries[3].category == "Python");
}

void test_build_and_inspect_roundtrip() {
    const auto root = make_temp_dir("build");
    write_text(root / "Core" / "genel.txt", "merhaba dunya");
    write_text(root / "All" / "Python" / "giris.txt", "python giris");
    auto scan = cls::scan_training_set(root);
    const auto out = root / "model.cls";

    std::string err;
    auto report = cls::build_model_from_scan(scan, out, {}, &err);
    CHECK(err.empty());
    CHECK(std::filesystem::exists(out));
    CHECK(report.block_count >= 3); // manifest + core + 1 expert

    cls::ModelInfo info;
    err.clear();
    CHECK(cls::read_model_info(out, &info, &err));
    CHECK(err.empty());
    CHECK(info.header.magic == cls::kMagic);
    CHECK(info.checksum_ok);
    CHECK(info.blocks.size() == report.block_count);
}

void test_backend_fallback() {
    auto sel = cls::select_backend("gpu");
    const bool cpu = sel.selected == cls::ComputeBackendKind::CpuBaseline || sel.selected == cls::ComputeBackendKind::CpuAvx2 || sel.selected == cls::ComputeBackendKind::CpuAvx512;
    CHECK(cpu || sel.selected == cls::ComputeBackendKind::Direct3D12);
    CHECK(sel.requested == cls::ComputeBackendKind::Direct3D12);
    CHECK(!sel.reason.empty());
#ifdef CLS_PLATFORM_WINDOWS
    if (sel.selected == cls::ComputeBackendKind::Direct3D12) {
        std::vector<std::uint32_t> a(37), b(37), expected(37);
        for (std::size_t i = 0; i < a.size(); ++i) {
            a[i] = static_cast<std::uint32_t>(i * 11); b[i] = static_cast<std::uint32_t>(i * 3);
            expected[i] = a[i] + b[i];
        }
        std::string err;
        CHECK(cls::d3d12_merge_u32(a.data(), b.data(), a.size(), &err));
        CHECK(a == expected);
    }
#endif
}

void test_chat_examples_and_math() {
    const auto root = make_temp_dir("chat");
    write_text(root / "All" / "Conversation" / "chat.txt",
        "User: Adın ne?\nAssistant: Ben CLS.\n\nUser: Merhaba?\nAssistant: Merhaba!\n");
    const auto scan = cls::scan_training_set(root);
    const auto model = root / "model.cls";
    std::string err;
    const auto trained = cls::train_byte_bigram(scan, model, {}, &err);
    CHECK(err.empty());
    CHECK(trained.block_count >= 3);
    cls::ModelInfo trained_info;
    err.clear();
    CHECK(cls::read_model_info(model, &trained_info, &err));
    CHECK(trained_info.model_name == "n0lanv3");
    bool has_rnn = false;
    for (const auto& block : trained_info.blocks) if (block.kind == cls::BlockKind::Neural) has_rnn = true;
    CHECK(has_rnn);
    err.clear();
    CHECK(cls::respond_chat(model, "Adın ne?", false, &err) == "Ben CLS.");
    CHECK(err.empty());
    CHECK(cls::respond_chat(model, "12 + 7 * 2", false, &err) == "26");
    const auto steps = cls::respond_chat(model, "(12 + 7) * 2", true, &err);
    CHECK(steps.find("Adımlar:") != std::string::npos);
    CHECK(steps.find("38") != std::string::npos);
    const auto proof = cls::reason_from_premises("All cats are mammals; Felix is a cat", "Is Felix a mammal?", true);
    CHECK(proof.find("Therefore, Felix is a mammal") != std::string::npos);
    CHECK(cls::reason_from_premises("All cats are mammals; Felix is a cat", "Is Felix a reptile?").empty());
    cls::GenerateOptions gen; gen.max_bytes = 48; gen.greedy = false; gen.seed = 3;
    std::string selected;
    const auto generated = cls::generate_byte_bigram(model, "Adın ne?", gen, &err, &selected, false);
    CHECK(err.empty());
    CHECK(selected.find("native-RNN") != std::string::npos);
    CHECK(cls::decode_utf8(cls::encode_utf8(generated)) == generated);
    CHECK(generated.find("\xEF\xBF\xBD") == std::string::npos);
    std::string streamed;
    gen.on_token = [&](std::string_view token) { streamed.append(token); return true; };
    const auto generated_again = cls::generate_byte_bigram(model, "Adın ne?", gen, &err, nullptr, false);
    CHECK(err.empty());
    CHECK(generated_again == generated);
    CHECK(streamed == generated_again);
}

void test_utf8_scalar_roundtrip() {
    const std::string text = "İngilizce, çığ ve 😀";
    const auto tokens = cls::encode_utf8(text);
    CHECK(tokens.size() < text.size()); // multibyte text is not split into bytes
    CHECK(cls::decode_utf8(tokens) == text);
    const std::string invalid("bad\xF0\x28\x8C\x28", 7);
    const auto repaired = cls::decode_utf8(cls::encode_utf8(invalid));
    CHECK(repaired.find("\xEF\xBF\xBD") != std::string::npos);
}

void test_dot_product_dispatch() {
    const float a[] = {1.0f, -2.0f, 3.5f, 4.0f, -5.0f, 6.0f, 7.0f, 8.0f,
                       9.0f, 1.25f, -0.5f, 2.0f, 3.0f, -4.0f, 5.0f, 6.0f, 1.0f};
    const float b[] = {2.0f, 3.0f, -1.0f, 0.5f, 2.0f, -3.0f, 1.0f, 4.0f,
                       -2.0f, 2.0f, 3.0f, -1.0f, 0.25f, 2.0f, -3.0f, 1.0f, 7.0f};
    const float scalar = cls::dot_f32_scalar(a, b, 17);
    const float dispatched = cls::dot_f32_runtime(a, b, 17);
    CHECK(std::abs(scalar - dispatched) < 0.001f);
}

void test_service_protocol() {
    std::string error;
    const std::string good_morning = std::string("[service] translate-to-en: G") + "\xC3\xBC" + "nayd" + "\xC4\xB1" + "n";
    CHECK(cls::process_service_message(good_morning, &error) == "[service] translated-to-en: good morning");
    CHECK(error.empty());
    CHECK(cls::process_service_message("[service] translate-to-tr: thank you", &error) ==
          std::string("[service] translated-to-tr: te\xC5\x9F" "ekk\xC3\xBCr ederim"));
    CHECK(cls::process_service_message("translate-to-en: hello", &error).empty());
    CHECK(!error.empty());
    error.clear();
    CHECK(cls::process_service_message("[service] translate-to-en: not-in-glossary", &error) ==
          "[service] untranslated-to-en: not-in-glossary");
    const auto config_path = make_temp_dir("config") / "training.toml";
    write_text(config_path, "model_name = \"test-model\"\nepochs = 9\nhidden_size = 48\nlearning_rate = 0.005\n");
    cls::TrainingConfig config;
    CHECK(cls::load_training_config(config_path, &config, &error));
    CHECK(config.training.model_name == "test-model");
    CHECK(config.training.rnn_epochs == 9);
    CHECK(config.training.rnn_hidden_size == 48);
    CHECK(config.training.rnn_learning_rate == 0.005f);
}

void test_simd_saturating_merge() {
    std::vector<std::uint32_t> initial(37), add(37), expected(37), scalar(37);
    for (std::size_t i = 0; i < initial.size(); ++i) {
        initial[i] = (i % 3 == 0) ? 0xFFFFFFF0u : static_cast<std::uint32_t>(i * 19);
        add[i] = (i % 3 == 0) ? 0x30u : static_cast<std::uint32_t>(i * 7);
        const std::uint64_t sum = static_cast<std::uint64_t>(initial[i]) + add[i];
        expected[i] = sum > 0xFFFFFFFFull ? 0xFFFFFFFFu : static_cast<std::uint32_t>(sum);
    }
    scalar = initial;
    cls::merge_u32_saturating_scalar(scalar.data(), add.data(), scalar.size());
    CHECK(scalar == expected);
#if defined(CLS_HAS_AVX2_KERNELS)
    if (cls::detect_cpu_features().avx2) {
        auto avx2 = initial;
        cls::merge_u32_saturating_avx2(avx2.data(), add.data(), avx2.size());
        CHECK(avx2 == expected);
    }
#endif
#if defined(CLS_HAS_AVX512_KERNELS)
    const auto features = cls::detect_cpu_features();
    if (features.avx512f && features.avx512bw && features.avx512dq) {
        auto avx512 = initial;
        cls::merge_u32_saturating_avx512(avx512.data(), add.data(), avx512.size());
        CHECK(avx512 == expected);
    }
#endif
}

void test_incremental_update_and_diff() {
    const auto root = make_temp_dir("update");
    write_text(root / "Core" / "base.txt", "shared core data");
    write_text(root / "All" / "English" / "words.txt", "apple banana orange");
    write_text(root / "All" / "Math" / "numbers.txt", "one two three");
    const auto base = root / "model.cls";
    std::string err;
    auto first_scan = cls::scan_training_set(root);
    CHECK(!first_scan.entries.empty());
    auto first = cls::train_byte_bigram(first_scan, base, {}, &err);
    CHECK(err.empty());
    const auto old = root / "old.cls";
    std::filesystem::copy_file(base, old);

    write_text(root / "All" / "Math" / "numbers.txt", "one two three four");
    auto second_scan = cls::scan_training_set(root);
    err.clear();
    const auto update = cls::update_byte_bigram_model(base, second_scan, base, {}, &err);
    CHECK(err.empty());
    CHECK(update.reused_blocks >= 2); // core and unchanged English expert
    CHECK(update.changed_blocks >= 2); // manifest and changed Math expert
    cls::ModelInfo updated;
    err.clear();
    CHECK(cls::read_model_info(base, &updated, &err));
    CHECK(err.empty());
    std::vector<std::string> diff;
    CHECK(cls::compare_models(old, base, &diff, &err));
    bool saw_math_change = false;
    for (const auto& line : diff) if (line.find("CHANGED Weights/Math") == 0) saw_math_change = true;
    CHECK(saw_math_change);
}

} // namespace

int main() {
    test_scan_deterministic_and_filtered();
    test_build_and_inspect_roundtrip();
    test_backend_fallback();
    test_chat_examples_and_math();
    test_utf8_scalar_roundtrip();
    test_dot_product_dispatch();
    test_service_protocol();
    test_simd_saturating_merge();
    test_incremental_update_and_diff();

    if (g_failures != 0) {
        std::cerr << g_failures << " test basarisiz\n";
        return 1;
    }
    std::cout << "Tum testler gecti\n";
    return 0;
}
