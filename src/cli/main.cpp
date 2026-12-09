#include "cls/backend.hpp"
#include "cls/chat.hpp"
#include "cls/config.hpp"
#include "cls/kernels.hpp"
#include "cls/model.hpp"
#include "cls/ngram.hpp"
#include "cls/scanner.hpp"
#include "cls/service.hpp"

#include <filesystem>
#include <iomanip>
#include <iostream>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <string>
#include <string_view>
#include <numeric>
#include <vector>
#ifdef _WIN32
#include <windows.h>
#include <shellapi.h>
#include <psapi.h>
#include "cls/d3d12_backend.hpp"
#elif defined(__unix__) || defined(__APPLE__)
#include <sys/resource.h>
#endif

namespace {

struct Args {
    std::vector<std::string> pos;
    std::string dataset = "./TrainingSet";
    std::string model = "n0lanv3.cls";
    std::string output = "n0lanv3.cls";
    std::string backend = "auto";
    std::string prompt;
    std::string history;
    std::string against;
    std::string premises;
    std::string query;
    std::string message;
    std::string config_path;
    std::string model_name = "n0lanv3";
    std::string parse_error;
    std::uint32_t epochs = 12;
    std::uint32_t hidden_size = 64;
    std::uint32_t vocabulary_limit = 384;
    std::uint32_t truncation = 32;
    std::uint32_t seed = 1234;
    std::uint32_t smoothing = 1;
    std::uint32_t top_k = 40;
    float temperature = 0.8f;
    float learning_rate = 0.01f;
    std::size_t max_bytes = 200;
    bool output_specified = false;
    bool think = false;
    bool stream_chat = false;
    bool help = false;
};

void print_usage() {
    std::cout
        << "cls (Continual Learning System) - deneysel MVP\n\n"
        << "Kullanim:\n"
        << "  cls scan    --dataset <path>\n"
        << "  cls train   --dataset <path> --output <model.cls>   (native RNN + byte-bigram)\n"
        << "              [--config n0lanv3.train.toml] [--epochs N --hidden N --vocab N --lr F --seed N]\n"
        << "  cls update  --model <existing.cls> --dataset <path> [--output <model.cls>]\n"
        << "  cls build   --dataset <path> --output <model.cls>   (ham veri konteyneri)\n"
        << "  cls inspect --model <model.cls>\n"
        << "  cls diff    --model <old.cls> --against <new.cls>\n"
        << "  cls run     --model <model.cls> --prompt <text> [--history <text>] [--max-bytes N] [--backend auto|cpu|gpu]\n"
        << "  cls chat    --model <model.cls> --backend <b> [--prompt <text> | --history <text>] [--think]\n"
        << "              [--stream] emit model tokens immediately\n"
        << "  cls reason  --premise <facts and rules> --query <claim> [--think]\n"
        << "  cls service --message \"[service] translate-to-en: Merhaba\"\n"
        << "  cls bench   --model <model.cls> [--backend auto|cpu|gpu]\n\n"
        << "Notlar:\n"
        << "  - train: dataset'ten byte-bigram ve CLS Native UTF-8 kelime-token RNN egitir.\n"
        << "  - run: native recurrent modeli salt okunur acar; model Transformer/LLM degildir.\n"
        << "  - update degismeyen bloklari tekrar kullanir; diff blok checksum/hash'lerini karsilastirir.\n";
}

Args parse_args(int argc, char** argv) {
    Args a;
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::string_view(argv[i]) == "--config") { a.config_path = argv[i + 1]; break; }
    }
    if (!a.config_path.empty()) {
        cls::TrainingConfig config;
        if (!cls::load_training_config(a.config_path, &config, &a.parse_error)) return a;
        a.dataset = config.dataset.string();
        a.output = config.output.string();
        a.model = config.output.string();
        a.model_name = config.training.model_name;
        a.epochs = config.training.rnn_epochs;
        a.hidden_size = config.training.rnn_hidden_size;
        a.vocabulary_limit = config.training.rnn_vocabulary_limit;
        a.truncation = config.training.rnn_truncation;
        a.learning_rate = config.training.rnn_learning_rate;
        a.seed = config.training.rnn_seed;
        a.smoothing = config.training.smoothing;
    }
    for (int i = 1; i < argc; ++i) {
        std::string tok = argv[i];
        if (tok == "--config") { if (i + 1 < argc) ++i; continue; }
        if (tok == "--help" || tok == "-h") { a.help = true; continue; }
        if (tok == "--think") { a.think = true; continue; }
        if (tok == "--stream") { a.stream_chat = true; continue; }
        auto next = [&](std::string& dst) {
            if (i + 1 < argc) dst = argv[++i];
        };
        auto next_u32 = [&](std::uint32_t& dst) {
            std::string value; next(value);
            try {
                std::size_t used = 0;
                const auto parsed = std::stoull(value, &used);
                if (used != value.size() || parsed > UINT32_MAX) throw std::out_of_range("uint32");
                dst = static_cast<std::uint32_t>(parsed);
            } catch (...) { a.parse_error = "Invalid integer value for " + tok; }
        };
        auto next_float = [&](float& dst) {
            std::string value; next(value);
            try {
                std::size_t used = 0;
                const float parsed = std::stof(value, &used);
                if (used != value.size() || !std::isfinite(parsed)) throw std::out_of_range("float");
                dst = parsed;
            } catch (...) { a.parse_error = "Invalid numeric value for " + tok; }
        };
        if (tok == "--dataset") { next(a.dataset); continue; }
        if (tok == "--model") { next(a.model); continue; }
        if (tok == "--output") { next(a.output); a.output_specified = true; continue; }
        if (tok == "--against") { next(a.against); continue; }
        if (tok == "--premise") { next(a.premises); continue; }
        if (tok == "--query") { next(a.query); continue; }
        if (tok == "--message") { next(a.message); continue; }
        if (tok == "--epochs") { next_u32(a.epochs); continue; }
        if (tok == "--hidden") { next_u32(a.hidden_size); continue; }
        if (tok == "--vocab") { next_u32(a.vocabulary_limit); continue; }
        if (tok == "--truncation") { next_u32(a.truncation); continue; }
        if (tok == "--seed") { next_u32(a.seed); continue; }
        if (tok == "--smoothing") { next_u32(a.smoothing); continue; }
        if (tok == "--lr") { next_float(a.learning_rate); continue; }
        if (tok == "--temperature") { next_float(a.temperature); continue; }
        if (tok == "--top-k") { next_u32(a.top_k); continue; }
        if (tok == "--backend") { next(a.backend); continue; }
        if (tok == "--prompt") { next(a.prompt); continue; }
        if (tok == "--history") { next(a.history); continue; }
        if (tok == "--max-bytes") {
            std::string v; next(v);
            if (!v.empty()) a.max_bytes = static_cast<std::size_t>(std::stoull(v));
            continue;
        }
        if (!tok.empty() && tok[0] == '-') {
            std::cerr << "Bilinmeyen secenek: " << tok << "\n";
            continue;
        }
        a.pos.push_back(tok);
    }
    return a;
}

int cmd_scan(const Args& args) {
    const auto result = cls::scan_training_set(args.dataset);
    std::cout << "Dataset: " << std::filesystem::absolute(result.root).string() << "\n";
    std::cout << "Entries: " << result.entries.size() << "\n";
    std::cout << "Total bytes: " << result.total_bytes << "\n";
    std::cout << "\nKategoriler ve dosyalar (deterministik sira):\n";
    std::string last_cat;
    for (const auto& e : result.entries) {
        if (e.category != last_cat) {
            last_cat = e.category;
            std::cout << "\n[" << last_cat << "]\n";
        }
        std::cout << "  - " << e.relative_path << "  (" << e.size_bytes << " B, fnv1a64=" << std::hex << e.content_hash << std::dec << ")\n";
    }
    if (!result.warnings.empty()) {
        std::cout << "\nUyarilar:\n";
        for (const auto& w : result.warnings) std::cout << "  - " << w << "\n";
    }
    return 0;
}

int cmd_build(const Args& args) {
    const auto result = cls::scan_training_set(args.dataset);
    if (result.entries.empty()) {
        std::cerr << "Hata: Taranabilir .txt dosyasi bulunamadi. Dataset: " << args.dataset << "\n";
        for (const auto& w : result.warnings) std::cerr << "  - " << w << "\n";
        return 2;
    }
    std::string err;
    const auto report = cls::build_model_from_scan(result, args.output, {}, &err);
    if (!err.empty()) {
        std::cerr << "Model olusturulamadi: " << err << "\n";
        return 3;
    }
    std::cout << "Model olusturuldu: " << std::filesystem::absolute(report.output).string() << "\n";
    std::cout << "Blok sayisi: " << report.block_count << "\n";
    std::cout << "Dosya boyutu: " << report.total_bytes << " B\n";
    std::cout << "Kategoriler: ";
    for (size_t i = 0; i < report.categories.size(); ++i) {
        if (i) std::cout << ", ";
        std::cout << report.categories[i];
    }
    std::cout << "\n";
    std::cout << "Not: Bu cikti, veri bloklarini paketleyen temel CLS2 konteyneridir; egitilmis agirlik degildir.\n";
    return 0;
}

int cmd_train(const Args& args) {
    if (args.epochs < 1 || args.epochs > 64 || args.hidden_size < 4 || args.hidden_size > 256 ||
        args.vocabulary_limit < 2 || args.vocabulary_limit > 1024 || args.truncation < 1 || args.truncation > 32 ||
        !std::isfinite(args.learning_rate) || args.learning_rate < 0.00001f || args.learning_rate > 0.05f ||
        args.smoothing < 1 || args.smoothing > 1000) {
        std::cerr << "Egitim ayarlari kararlilik sinirlarini asti; n0lanv3.train.toml dosyasindaki deger araliklarini kullanin.\n";
        return 2;
    }
    const auto result = cls::scan_training_set(args.dataset);
    if (result.entries.empty()) {
        std::cerr << "Hata: Taranabilir .txt dosyasi bulunamadi. Dataset: " << args.dataset << "\n";
        for (const auto& w : result.warnings) std::cerr << "  - " << w << "\n";
        return 2;
    }
    std::string err;
    cls::NGramTrainOptions options;
    options.rnn_epochs = args.epochs;
    options.rnn_hidden_size = args.hidden_size;
    options.rnn_vocabulary_limit = args.vocabulary_limit;
    options.rnn_truncation = args.truncation;
    options.rnn_learning_rate = args.learning_rate;
    options.rnn_seed = args.seed;
    options.smoothing = args.smoothing;
    options.model_name = args.model_name;
    const auto report = cls::train_byte_bigram(result, args.output, options, &err);
    if (!err.empty()) {
        std::cerr << "Egitim basarisiz: " << err << "\n";
        return 3;
    }
    std::cout << "Egitim tamamlandi: " << options.model_name << " (CLS Native RNN + byte-bigram)\n"
              << "Dosya: " << std::filesystem::absolute(report.output).string() << "\n";
    std::cout << "Dataset dosyalari: " << result.entries.size() << "\n";
    std::cout << "Taranan byte: " << report.bytes_scanned << "\n";
    std::cout << "Gozlenen token gecisi: " << report.tokens_observed << "\n";
    std::cout << "RNN ayarlari: epochs=" << options.rnn_epochs << ", hidden=" << options.rnn_hidden_size
              << ", vocab_limit=" << options.rnn_vocabulary_limit << ", truncation=" << options.rnn_truncation
              << ", learning_rate=" << options.rnn_learning_rate << "\n"
              << "Ortalama neural egitim loss: " << report.average_neural_loss << " (dusuk daha iyi; egitim metni olcumu)\n";
    std::cout << "Kategori/ag blok sayisi: " << report.categories << "\n";
    std::cout << "Toplam blok: " << report.block_count << "\n";
    std::cout << "Model boyutu: " << report.file_size << " B\n";
    std::cout << "Not: UTF-8 kod noktasi next-token RNN egitildi; bu kucuk model Transformer/LLM degildir.\n";
    return 0;
}

int cmd_update(const Args& args) {
    const auto scan = cls::scan_training_set(args.dataset);
    if (scan.entries.empty()) { std::cerr << "Guncelleme icin .txt veri bulunamadi.\n"; return 2; }
    const auto output = args.output_specified ? std::filesystem::path(args.output) : std::filesystem::path(args.model);
    std::string err;
    const auto report = cls::update_byte_bigram_model(args.model, scan, output, {}, &err);
    if (!err.empty()) { std::cerr << "Guncelleme basarisiz: " << err << "\n"; return 3; }
    std::cout << "Model atomik olarak guncellendi: " << std::filesystem::absolute(output).string() << "\n"
              << "Tekrar kullanilan blok: " << report.reused_blocks << "\n"
              << "Degistirilen/yeni blok: " << report.changed_blocks << "\n"
              << "Kaldirilan blok: " << report.removed_blocks << "\n"
              << "Yeni model boyutu: " << report.model.file_size << " B\n";
    return 0;
}

int cmd_diff(const Args& args) {
    if (args.against.empty()) { std::cerr << "diff icin --against <new.cls> gerekli.\n"; return 2; }
    std::vector<std::string> lines;
    std::string err;
    if (!cls::compare_models(args.model, args.against, &lines, &err)) { std::cerr << "Diff basarisiz: " << err << "\n"; return 3; }
    std::cout << "Blok diff: " << args.model << " -> " << args.against << "\n";
    for (const auto& line : lines) std::cout << "  " << line << "\n";
    return 0;
}

int cmd_inspect(const Args& args) {
    cls::ModelInfo info;
    std::string err;
    if (!cls::read_model_info(args.model, &info, &err)) {
        std::cerr << "Inspect basarisiz: " << err << "\n";
        return 4;
    }
    std::cout << "Model: " << std::filesystem::absolute(args.model).string() << "\n";
    if (!info.model_name.empty()) std::cout << "Model name: " << info.model_name << "\n";
    std::cout << "Magic: " << std::string(info.header.magic.data(), info.header.magic.size()) << "\n";
    std::cout << "Version: " << info.header.version << "\n";
    std::cout << "File size: " << info.header.file_size << " B\n";
    std::cout << "Block count: " << info.header.block_count << "\n";
    std::cout << "Checksum: " << (info.checksum_ok ? "OK" : "HATALI") << " (" << std::hex << info.footer.checksum << std::dec << ")\n";
    std::cout << "\nBloklar:\n";
    for (const auto& b : info.blocks) {
        std::string name(b.name.data());
        std::cout << "  - id=" << b.id
                  << " kind=" << cls::block_kind_name(b.kind)
                  << " dtype=" << cls::dtype_name(b.dtype)
                  << " name=" << name
                  << " offset=" << b.offset
                  << " size=" << b.size
                  << " hash=" << std::hex << b.content_hash << std::dec
                  << "\n";
    }
    return 0;
}

int cmd_run(const Args& args) {
    const auto selection = cls::select_backend(args.backend);
    std::cout << "Run (CLS Native recurrent model; byte-bigram fallback)\n";

    cls::ModelInfo info;
    std::string err;
    if (!cls::read_model_info(args.model, &info, &err)) {
        std::cerr << "Model acilamadi/dogrulanamadi: " << err << "\n";
        if (std::filesystem::path(args.model).filename() == "n0lan.cls") {
            const auto suggested = std::filesystem::path(args.model).parent_path() / "n0lanv3.cls";
            if (std::filesystem::exists(suggested)) std::cerr << "Model adi onerisi: " << suggested.string() << "\n";
        }
        return 5;
    }

    // Determine if this is a trained weights model.
    bool has_weights = false;
    bool has_neural = false;
    for (const auto& b : info.blocks) {
        if (b.kind == cls::BlockKind::Weights) has_weights = true;
        if (b.kind == cls::BlockKind::Neural) has_neural = true;
    }
    if (!has_weights) {
        std::cout << "Bu modelde Weights blogu yok (muhtemelen 'build' ile olusturulmus konteyner).\n";
        std::cout << "Once: cls train --dataset <path> --output <model.cls>\n";
        return 6;
    }
    std::cout << "Secilen backend: " << (has_neural ? "cpu-baseline (native RNN inference)" : cls::backend_name(selection.selected))
              << " (" << (has_neural ? "RNN yolu su an CPU'da calisir." : selection.reason) << ")\n";
    std::cout << "Model: " << args.model << "\n";
    std::cout << "Mod: salt okunur inference (model dosyasina yazma yok)\n";

    std::string context = args.history.empty() ? args.prompt : args.history;
    std::string arithmetic;
    if (cls::solve_arithmetic(context, &arithmetic, args.think)) {
        std::cout << "Secilen blok: Arithmetic evaluator\n\n--- PROMPT ---\n" << context
                  << "\n--- OUTPUT ---\n" << arithmetic << "\n";
        return 0;
    }
    const std::string generation_prompt = args.think
        ? "User: " + context + "\nAssistant: [analysis]" : context;
    cls::GenerateOptions gen;
    gen.max_bytes = args.max_bytes;
    gen.greedy = false; // seeded sampling avoids the byte model's newline greedy attractor
    gen.seed = 42;
    gen.temperature = args.temperature;
    gen.top_k = args.top_k;
    gen.thinking = args.think;
    gen.backend = args.backend;
    std::string selected;
    std::string streamed;
    gen.on_token = [&](std::string_view token) {
        std::cout.write(token.data(), static_cast<std::streamsize>(token.size()));
        std::cout.flush();
        streamed.append(token.data(), token.size());
        return true;
    };
    std::cout << "\n--- PROMPT ---\n" << context << "\n--- OUTPUT ---\n" << std::flush;
    std::string out = cls::generate_byte_bigram(args.model, generation_prompt, gen, &err, &selected, false);
    if (!err.empty()) {
        std::cerr << "Uretim hatasi: " << err << "\n";
        return 7;
    }
    if (streamed.empty()) std::cout << out;
    std::cout << "\n";
    std::cout << "Secilen blok: " << (selected.empty() ? "(bilinmiyor)" : selected) << "\n";
    return 0;
}

int cmd_chat(const Args& args) {
    const auto selection = cls::select_backend(args.backend);
    (void)selection;
    cls::ModelInfo info;
    std::string err;
    if (!cls::read_model_info(args.model, &info, &err)) {
        std::cerr << "Model acilamadi/dogrulanamadi: " << err << "\n";
        return 5;
    }
    bool has_weights = false;
    for (const auto& b : info.blocks) if (b.kind == cls::BlockKind::Weights) { has_weights = true; break; }
    if (!has_weights) {
        std::cerr << "Bu modelde Weights blogu yok (chat icin egitilmis model gerekir).\n";
        return 6;
    }
    std::string context = args.history.empty() ? args.prompt : args.history;
    if (args.stream_chat) {
        std::string arithmetic;
        if (cls::solve_arithmetic(context, &arithmetic, args.think)) {
            std::cout << arithmetic << "\n";
            return 0;
        }
        std::string model_prompt = "User: " + context + "\nAssistant:";
        if (args.think) model_prompt += " [analysis]";
        cls::GenerateOptions options;
        options.max_bytes = args.max_bytes;
        options.seed = 42;
        options.temperature = args.temperature;
        options.top_k = args.top_k;
        options.greedy = false;
        options.backend = args.backend;
        options.on_token = [](std::string_view token) {
            std::cout.write(token.data(), static_cast<std::streamsize>(token.size()));
            std::cout.flush();
            return true;
        };
        std::string stream_error;
        (void)cls::generate_byte_bigram(args.model, model_prompt, options, &stream_error, nullptr, false);
        if (!stream_error.empty()) { std::cerr << "Streaming generation failed: " << stream_error << "\n"; return 7; }
        std::cout << "\n";
        return 0;
    }
    std::string out = cls::respond_chat(args.model, context, args.think, &err);
    if (!err.empty()) { std::cerr << "Sohbet hatasi: " << err << "\n"; return 7; }
    std::cout << "Yanit: " << out << "\n";
    return 0;
}

int cmd_reason(const Args& args) {
    if (args.premises.empty() || args.query.empty()) {
        std::cerr << "reason komutu --premise ve --query ister.\n";
        return 2;
    }
    const auto result = cls::reason_from_premises(args.premises, args.query, args.think);
    std::cout << (result.empty() ? "Bu sonucu verilen onculle cikarim yapamiyorum.\n" : result + "\n");
    return result.empty() ? 1 : 0;
}

int cmd_service(const Args& args) {
    std::string error;
    const auto reply = cls::process_service_message(args.message, &error);
    if (!error.empty()) { std::cerr << "Service error: " << error << "\n"; return 2; }
    std::cout << reply << "\n";
    return 0;
}

int cmd_bench(const Args& args) {
    const auto selection = cls::select_backend(args.backend);
    cls::CpuFeatures f = cls::detect_cpu_features();
    std::cout << "CLS Bench (temel ortam raporu)\n";
    std::cout << "Model: " << args.model << "\n";
    std::cout << "Secilen backend: " << cls::backend_name(selection.selected) << " (" << selection.reason << ")\n";
    std::cout << "CPU ozellikleri: sse2=" << f.sse2 << " avx=" << f.avx << " avx2=" << f.avx2
              << " avx512f=" << f.avx512f << " avx512bw=" << f.avx512bw << " avx512dq=" << f.avx512dq << "\n";
    cls::ModelInfo info;
    std::string err;
    if (!cls::read_model_info(args.model, &info, &err)) { std::cerr << "Benchmark modeli acilamadi: " << err << "\n"; return 4; }
    bool has_weights = false;
    for (const auto& b : info.blocks) if (b.kind == cls::BlockKind::Weights) { has_weights = true; break; }
    if (!has_weights) { std::cerr << "Benchmark icin egitilmis Weights bloklari gerekli.\n"; return 5; }
    bool has_neural = false;
    for (const auto& block : info.blocks) if (block.kind == cls::BlockKind::Neural) has_neural = true;
    cls::DispatchEstimate estimate;
    estimate.ops = 1000000ull;
    estimate.bytes = info.header.file_size;
    const auto device = has_neural ? cls::ComputeBackendKind::CpuBaseline : cls::decide_device(estimate, selection);
    std::cout << "Olcum backend'i: " << cls::backend_name(device)
              << (has_neural ? " (native RNN yolu CPU-only)" : "") << "\n";
    cls::GenerateOptions gen; gen.max_bytes = 256; gen.greedy = true; gen.seed = 42;
    gen.backend = args.backend;
    std::string benchmark_prompt = "The";
    for (const auto& block : info.blocks) {
        if (block.kind == cls::BlockKind::Weights && std::string(block.name.data()) != "Core") {
            benchmark_prompt = block.name.data();
            break;
        }
    }
    std::vector<double> samples;
    std::uint64_t generated = 0;
    for (int i = 0; i < 5; ++i) cls::generate_byte_bigram(args.model, benchmark_prompt, gen, &err, nullptr, false);
    for (int i = 0; i < 40; ++i) {
        const auto start = std::chrono::steady_clock::now();
        const auto output = cls::generate_byte_bigram(args.model, benchmark_prompt, gen, &err, nullptr, false);
        const auto end = std::chrono::steady_clock::now();
        if (!err.empty()) { std::cerr << "Benchmark inference hatasi: " << err << "\n"; return 6; }
        generated += output.size();
        samples.push_back(std::chrono::duration<double, std::micro>(end - start).count());
    }
    const double total_us = std::accumulate(samples.begin(), samples.end(), 0.0);
    std::sort(samples.begin(), samples.end());
    const double average_us = total_us / samples.size();
    const double p95_us = samples[static_cast<std::size_t>(0.95 * (samples.size() - 1))];
    const double bytes_per_second = total_us > 0 ? generated * 1.0e6 / total_us : 0;
    std::cout << "Inference latency: avg=" << average_us << " us, p95=" << p95_us << " us\n"
              << "Generated bytes/s: " << bytes_per_second << " (UTF-8 output bytes; not word tokens/s)\n";
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS_EX pmc{}; pmc.cb = sizeof(pmc);
    if (GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&pmc), sizeof(pmc)))
        std::cout << "Peak working set: " << (pmc.PeakWorkingSetSize / 1024) << " KiB\n";
#elif defined(__unix__) || defined(__APPLE__)
    rusage usage{};
    if (getrusage(RUSAGE_SELF, &usage) == 0) std::cout << "Peak RSS: " << usage.ru_maxrss << " KiB (platform units may vary)\n";
#endif
    constexpr std::size_t merge_count = 1u << 18;
    std::vector<std::uint32_t> left(merge_count), right(merge_count), destination(merge_count);
    for (std::size_t i = 0; i < merge_count; ++i) { left[i] = static_cast<std::uint32_t>(i % 997); right[i] = static_cast<std::uint32_t>(i % 127); }
    const std::string cpu_request = args.backend == "gpu" ? "auto" : args.backend;
    cls::BackendSelection cpu_selection = cls::select_backend(cpu_request);
    cls::DispatchEstimate merge_estimate; merge_estimate.ops = merge_count; merge_estimate.bytes = merge_count * 12;
    const auto cpu_kernel = cls::decide_device(merge_estimate, cpu_selection);
    auto merge_cpu = [&](std::uint32_t* out) {
        if (cpu_kernel == cls::ComputeBackendKind::CpuAvx512) {
#if defined(CLS_HAS_AVX512_KERNELS)
            cls::merge_u32_saturating_avx512(out, right.data(), merge_count); return;
#endif
        }
        if (cpu_kernel == cls::ComputeBackendKind::CpuAvx2) {
#if defined(CLS_HAS_AVX2_KERNELS)
            cls::merge_u32_saturating_avx2(out, right.data(), merge_count); return;
#endif
        }
        cls::merge_u32_saturating_scalar(out, right.data(), merge_count);
    };
    std::vector<double> cpu_merge_samples;
    for (int i = 0; i < 5; ++i) { destination = left; merge_cpu(destination.data()); }
    for (int i = 0; i < 40; ++i) {
        destination = left;
        const auto start = std::chrono::steady_clock::now(); merge_cpu(destination.data());
        const auto end = std::chrono::steady_clock::now();
        cpu_merge_samples.push_back(std::chrono::duration<double, std::micro>(end - start).count());
    }
    const double cpu_merge_avg = std::accumulate(cpu_merge_samples.begin(), cpu_merge_samples.end(), 0.0) / cpu_merge_samples.size();
    std::sort(cpu_merge_samples.begin(), cpu_merge_samples.end());
    const double cpu_merge_p50 = cpu_merge_samples[cpu_merge_samples.size() / 2];
    std::cout << "Core+expert merge CPU (" << cls::backend_name(cpu_kernel) << "): avg=" << cpu_merge_avg
              << " us, p50=" << cpu_merge_p50 << " us (5 warmups, 40 samples)\n";
#ifdef _WIN32
    cls::D3D12DeviceInfo gpu_info; std::string gpu_error;
    if (cls::d3d12_get_device_info(&gpu_info, &gpu_error)) {
        std::vector<double> gpu_samples;
        bool gpu_ok = true;
        for (int i = 0; i < 2; ++i) {
            destination = left;
            if (!cls::d3d12_merge_u32(destination.data(), right.data(), merge_count, &gpu_error)) { gpu_ok = false; break; }
        }
        for (int i = 0; gpu_ok && i < 10; ++i) {
            destination = left;
            const auto start = std::chrono::steady_clock::now();
            if (!cls::d3d12_merge_u32(destination.data(), right.data(), merge_count, &gpu_error)) { gpu_ok = false; break; }
            const auto end = std::chrono::steady_clock::now();
            gpu_samples.push_back(std::chrono::duration<double, std::micro>(end - start).count());
        }
        if (gpu_ok) {
            const double gpu_avg = std::accumulate(gpu_samples.begin(), gpu_samples.end(), 0.0) / gpu_samples.size();
            std::sort(gpu_samples.begin(), gpu_samples.end());
            const double gpu_p50 = gpu_samples[gpu_samples.size() / 2];
            std::cout << "Core+expert merge D3D12 (" << gpu_info.adapter << "): avg=" << gpu_avg
                      << " us, p50=" << gpu_p50 << " us (2 warmups, 10 samples)"
                      << "; CPU/GPU p50 ratio=" << (gpu_p50 > 0 ? cpu_merge_p50 / gpu_p50 : 0) << "\n"
                      << "VRAM budget/used/available: " << gpu_info.local_budget / (1024 * 1024) << "/"
                      << gpu_info.local_usage / (1024 * 1024) << "/" << gpu_info.available_bytes / (1024 * 1024) << " MiB\n";
        } else std::cout << "D3D12 merge olculemedi, CPU kullanin: " << gpu_error << "\n";
    } else std::cout << "D3D12 karsilastirmasi yok: " << gpu_error << "\n";
#endif
    return 0;
}

} // namespace

int main(int argc, char** argv) {
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);
    int wide_argc = 0;
    LPWSTR* wide_argv = CommandLineToArgvW(GetCommandLineW(), &wide_argc);
    std::vector<std::string> utf8_storage;
    std::vector<char*> utf8_argv;
    if (wide_argv) {
        utf8_storage.reserve(static_cast<std::size_t>(wide_argc));
        utf8_argv.reserve(static_cast<std::size_t>(wide_argc));
        for (int i = 0; i < wide_argc; ++i) {
            const int needed = WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, wide_argv[i], -1, nullptr, 0, nullptr, nullptr);
            if (needed <= 0) { LocalFree(wide_argv); std::cerr << "Invalid UTF-16 command-line argument.\n"; return 2; }
            std::string value(static_cast<std::size_t>(needed), '\0');
            WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, wide_argv[i], -1, value.data(), needed, nullptr, nullptr);
            value.resize(static_cast<std::size_t>(needed - 1));
            utf8_storage.push_back(std::move(value));
        }
        LocalFree(wide_argv);
        for (auto& value : utf8_storage) utf8_argv.push_back(value.data());
        argc = wide_argc;
        argv = utf8_argv.data();
    }
#endif
    const Args args = parse_args(argc, argv);
    if (!args.parse_error.empty()) {
        std::cerr << "Config error: " << args.parse_error << "\n";
        return 2;
    }
    if (args.help || args.pos.empty()) {
        print_usage();
        return args.help ? 0 : 1;
    }

    const std::string cmd = args.pos[0];
    if (cmd == "scan") return cmd_scan(args);
    if (cmd == "build") return cmd_build(args);
    if (cmd == "train") return cmd_train(args);
    if (cmd == "update") return cmd_update(args);
    if (cmd == "diff") return cmd_diff(args);
    if (cmd == "inspect") return cmd_inspect(args);
    if (cmd == "run") return cmd_run(args);
    if (cmd == "chat") return cmd_chat(args);
    if (cmd == "reason") return cmd_reason(args);
    if (cmd == "service") return cmd_service(args);
    if (cmd == "bench") return cmd_bench(args);
    std::cerr << "Bilinmeyen komut: " << cmd << "\n\n";
    print_usage();
    return 1;
}
