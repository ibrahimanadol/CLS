#include "cls/bpe.hpp"
#include "cls/cls3.hpp"
#include "cls/gpu.hpp"
#include "cls/log.hpp"
#include "cls/ops.hpp"
#include "cls/router.hpp"
#include "cls/runtime.hpp"
#include "cls/sampler.hpp"
#include "cls/transformer.hpp"
#include "cls/util.hpp"
#include "cls/version.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <random>
#include <set>
#include <string>
#include <string_view>
#include <vector>

#if defined(_WIN32)
#include <io.h>
#define CLS_ISATTY _isatty(_fileno(stdin))
#else
#include <unistd.h>
#define CLS_ISATTY isatty(fileno(stdin))
#endif

namespace {

using namespace cls;
namespace fs = std::filesystem;

constexpr const char* kRuntimeService = "Core:Runtime";

std::string json_escape(std::string_view text) {
    std::string out;
    out.reserve(text.size() + 8);
    for (const char c : text) {
        switch (c) {
        case '"': out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        default:
            if (static_cast<unsigned char>(c) < 0x20) {
                char buffer[8];
                std::snprintf(buffer, sizeof(buffer), "\\u%04x", static_cast<unsigned>(c));
                out += buffer;
            } else {
                out += c;
            }
        }
    }
    return out;
}

std::string json_string(std::string_view value) {
    return "\"" + json_escape(value) + "\"";
}

struct ParsedArgs {
    std::vector<std::string> positional;
    std::map<std::string, std::string> values;
    std::set<std::string> flags;

    bool has(const std::string& name) const { return flags.count(name) != 0 || values.count(name) != 0; }
    bool flag(const std::string& name) const { return flags.count(name) != 0; }
    std::string get(const std::string& name, const std::string& fallback = {}) const {
        const auto it = values.find(name);
        return it == values.end() ? fallback : it->second;
    }
    std::string require(const std::string& name) const {
        const auto it = values.find(name);
        if (it == values.end()) throw Error("missing required option " + name);
        return it->second;
    }
};

bool is_value_flag(const std::string& name) {
    static const std::set<std::string> kValues = {
        "--log-level", "--prompt", "--max-tokens", "--temp", "--top-k", "--top-p", "--min-p",
        "--repetition-penalty", "--seed", "--ctx", "--backend", "--threads", "--output", "--arch",
        "--vocab", "--context", "--embd", "--heads", "--layers", "--ffn", "--epochs", "--batch",
        "--lr", "--weight-decay", "--grad-clip", "--eval-split", "--min-frequency",
        "--checkpoint-dir", "--checkpoint-every", "--resume", "--stride", "--name", "--text", "--ids",
        "--prefill", "--decode", "--chat-format", "--expert", "--ram-budget", "--system",
        "--adapter", "--rank", "--alias", "--registry", "--memory-limit", "--dtype", "--min-elements",
        "--max-experts", "--max-windows", "--eval-data", "--dataset",
    };
    return kValues.count(name) != 0;
}

bool is_bool_flag(const std::string& name) {
    static const std::set<std::string> kFlags = {
        "--debug", "--trace", "--quiet", "--json-logs", "--help", "--version", "--json",
        "--stream", "--no-stream", "--ids-only", "--print-config", "--full", "--raw", "--gpu-test",
        "--chat", "--no-chat", "--freeze-core", "--update-expert", "--inference",
        "--require-improvement", "-h",
    };
    return kFlags.count(name) != 0;
}

ParsedArgs parse_args(const std::vector<std::string>& args) {
    ParsedArgs parsed;
    for (std::size_t i = 0; i < args.size(); ++i) {
        std::string value = args[i];
        if (!starts_with(value, "-")) {
            parsed.positional.push_back(value);
            continue;
        }
        std::string name = value;
        std::string inline_value;
        const std::size_t equals = value.find('=');
        if (equals != std::string::npos) {
            name = value.substr(0, equals);
            inline_value = value.substr(equals + 1);
        }
        if (name == "-h") name = "--help";
        if (is_bool_flag(name)) {
            parsed.flags.insert(name);
            continue;
        }
        if (!is_value_flag(name)) throw Error("unknown option: " + name);
        if (!inline_value.empty()) {
            parsed.values[name] = inline_value;
            continue;
        }
        if (i + 1 >= args.size()) throw Error("option " + name + " requires a value");
        parsed.values[name] = args[++i];
    }
    return parsed;
}

std::uint32_t u32_arg(const ParsedArgs& args, const std::string& name, std::uint32_t fallback) {
    const auto it = args.values.find(name);
    if (it == args.values.end()) return fallback;
    const auto value = parse_u64(it->second, name);
    if (value > std::numeric_limits<std::uint32_t>::max()) throw Error("value is too large for " + name);
    return static_cast<std::uint32_t>(value);
}

int int_arg(const ParsedArgs& args, const std::string& name, int fallback) {
    const auto it = args.values.find(name);
    if (it == args.values.end()) return fallback;
    const auto value = parse_i64(it->second, name);
    if (value < std::numeric_limits<int>::min() || value > std::numeric_limits<int>::max()) {
        throw Error("value is out of range for " + name);
    }
    return static_cast<int>(value);
}

float float_arg(const ParsedArgs& args, const std::string& name, float fallback) {
    const auto it = args.values.find(name);
    if (it == args.values.end()) return fallback;
    return static_cast<float>(parse_double(it->second, name));
}

std::uint64_t u64_arg(const ParsedArgs& args, const std::string& name, std::uint64_t fallback) {
    const auto it = args.values.find(name);
    if (it == args.values.end()) return fallback;
    return parse_u64(it->second, name);
}

std::uint64_t byte_size_arg(const ParsedArgs& args, const std::string& name,
                            std::uint64_t fallback) {
    const auto it = args.values.find(name);
    if (it == args.values.end()) return fallback;
    const std::string value = to_lower(trim(it->second));
    std::size_t suffix_at = 0;
    while (suffix_at < value.size() &&
           (value[suffix_at] >= '0' && value[suffix_at] <= '9')) {
        ++suffix_at;
    }
    if (suffix_at == 0) throw Error("invalid byte size for " + name);
    const std::uint64_t amount = parse_u64(std::string_view(value).substr(0, suffix_at), name);
    const std::string suffix = value.substr(suffix_at);
    std::uint64_t multiplier = 1;
    if (suffix.empty() || suffix == "b") multiplier = 1;
    else if (suffix == "kb") multiplier = 1'000ull;
    else if (suffix == "kib") multiplier = 1'024ull;
    else if (suffix == "mb") multiplier = 1'000'000ull;
    else if (suffix == "mib") multiplier = 1'048'576ull;
    else if (suffix == "gb") multiplier = 1'000'000'000ull;
    else if (suffix == "gib") multiplier = 1'073'741'824ull;
    else throw Error("unsupported byte-size suffix for " + name + ": " + suffix);
    std::uint64_t bytes = 0;
    if (!checked_mul(amount, multiplier, bytes)) throw Error("byte size overflows for " + name);
    return bytes;
}

void apply_global_options(const ParsedArgs& args) {
    LogLevel level = Log::get().min_level();
    const bool json = Log::get().json();
    if (args.flag("--quiet")) level = LogLevel::Error;
    if (args.flag("--debug")) level = LogLevel::Debug;
    if (args.flag("--trace")) level = LogLevel::Trace;
    if (args.values.count("--log-level")) {
        if (!parse_log_level(to_lower(args.get("--log-level")), level)) {
            throw Error("invalid log level (expected error, warn, info, debug or trace)");
        }
    }
    Runtime::get().configure_logging(level, json || args.flag("--json-logs"));
    if (args.values.count("--threads")) {
        const int threads = int_arg(args, "--threads", 1);
        if (threads < 1) throw Error("--threads must be at least 1");
        ops::set_threads(threads);
    }
}

struct LoadedModel {
    ModelFile file;
    BpeTokenizer tokenizer;
    Transformer model;
};

LoadedModel load_model(const fs::path& path, VerifyMode verify) {
    log_info("Core:Loader", "loading {}", path_to_utf8(path));
    LoadedModel loaded;
    loaded.file = ModelFile::open(path, verify);
    const auto& metadata = loaded.file.metadata();
    const auto arch = metadata.find("arch");
    if (arch == metadata.end() || arch->second != "transformer") {
        throw Error("model is not a transformer model (arch=" +
                    (arch == metadata.end() ? std::string("<missing>") : arch->second) + ")");
    }
    log_info("Core:Loader", "format=CLS3 version={} size={} tensors={} experts={}", loaded.file.model_version(),
             format_bytes(loaded.file.file_size()), loaded.file.tensors().size(), loaded.file.experts().size());
    if (loaded.file.tokenizer_section().empty()) throw Error("model does not contain a tokenizer section");
    loaded.tokenizer = BpeTokenizer::deserialize(loaded.file.tokenizer_section().data(),
                                                 loaded.file.tokenizer_section().size());
    loaded.model = Transformer::load(loaded.file);
    const auto& config = loaded.model.config();
    log_info("Core:Model", "arch=transformer vocab={} context={} embd={} heads={} layers={} ffn={} params={}",
             config.vocab, config.context, config.embd, config.heads, config.layers, config.ffn,
             config.parameter_count());
    return loaded;
}

void save_model(const fs::path& path, const Transformer& model, const BpeTokenizer& tokenizer,
                std::map<std::string, std::string> metadata) {
    fs::path parent = path.parent_path();
    if (!parent.empty()) fs::create_directories(parent);
    metadata["tokenizer"] = "bpe";
    metadata["tokenizer.vocab"] = std::to_string(tokenizer.vocab_size());
    metadata["tokenizer.merges"] = std::to_string(tokenizer.merges());
    metadata["cls.version"] = kVersion;
    ModelWriter writer;
    writer.set_metadata(std::move(metadata));
    writer.set_tokenizer(tokenizer.serialize());
    model.write(writer);
    writer.save(path);
}

std::vector<fs::path> collect_dataset_files(const fs::path& path) {
    static const std::set<std::string> kExtensions = {".txt", ".md", ".markdown", ".jsonl", ".json", ".csv"};
    std::vector<fs::path> files;
    std::error_code ec;
    if (fs::is_regular_file(path, ec)) {
        files.push_back(path);
    } else if (fs::is_directory(path, ec)) {
        for (fs::recursive_directory_iterator it(path, fs::directory_options::skip_permission_denied, ec), end;
             it != end; it.increment(ec)) {
            if (ec) break;
            if (!it->is_regular_file(ec)) continue;
            const std::string extension = to_lower(path_to_utf8(it->path().extension()));
            if (kExtensions.count(extension)) files.push_back(it->path());
        }
    } else {
        throw Error("dataset path does not exist: " + path_to_utf8(path));
    }
    std::sort(files.begin(), files.end(), [](const fs::path& a, const fs::path& b) {
        return path_to_utf8(a) < path_to_utf8(b);
    });
    return files;
}

struct DatasetText {
    std::vector<fs::path> files;
    std::uint64_t bytes = 0;
    std::string text;
};

DatasetText read_dataset(const fs::path& path) {
    DatasetText dataset;
    dataset.files = collect_dataset_files(path);
    if (dataset.files.empty()) {
        throw Error("no training files found under " + path_to_utf8(path) +
                    " (supported: .txt .md .markdown .jsonl .json .csv)");
    }
    for (const auto& file : dataset.files) {
        const std::string text = read_text_file(file);
        dataset.bytes += text.size();
        dataset.text += text;
        if (!text.empty() && text.back() != '\n') dataset.text += '\n';
    }
    log_info("Train:Data", "files={} bytes={}", dataset.files.size(), format_bytes(dataset.bytes));
    return dataset;
}

struct DatasetFileSplit {
    std::vector<fs::path> train;
    std::vector<fs::path> eval;
};

DatasetFileSplit split_dataset_files(const std::vector<fs::path>& files, float eval_split,
                                    std::uint64_t seed) {
    DatasetFileSplit split;
    if (files.size() < 2 || eval_split <= 0.0f) {
        split.train = files;
        return split;
    }
    std::vector<std::size_t> order(files.size());
    for (std::size_t i = 0; i < order.size(); ++i) order[i] = i;
    std::mt19937_64 rng(seed ^ 0x6a09e667f3bcc909ull);
    std::shuffle(order.begin(), order.end(), rng);
    const std::size_t eval_count = std::min(
        files.size() - 1,
        std::max<std::size_t>(1, static_cast<std::size_t>(files.size() * eval_split)));
    std::vector<bool> is_eval(files.size(), false);
    for (std::size_t i = 0; i < eval_count; ++i) is_eval[order[i]] = true;
    for (std::size_t i = 0; i < files.size(); ++i) {
        (is_eval[i] ? split.eval : split.train).push_back(files[i]);
    }
    return split;
}

std::string join_dataset_files(const std::vector<fs::path>& files) {
    std::string text;
    for (const auto& file : files) {
        const std::string part = read_text_file(file);
        text += part;
        if (!part.empty() && part.back() != '\n') text += '\n';
    }
    return text;
}

std::vector<std::vector<int>> build_windows(const std::vector<int>& ids, std::size_t context,
                                            std::size_t stride) {
    std::vector<std::vector<int>> windows;
    if (ids.size() < 2) return windows;
    if (context < 2) context = 2;
    if (stride == 0) stride = context;
    for (std::size_t start = 0; start + 2 <= ids.size(); start += stride) {
        const std::size_t end = std::min(ids.size(), start + context);
        if (end - start >= 2) {
            windows.emplace_back(ids.begin() + static_cast<std::ptrdiff_t>(start),
                                 ids.begin() + static_cast<std::ptrdiff_t>(end));
        }
        if (end == ids.size()) break;
    }
    return windows;
}

std::vector<std::vector<int>> build_file_windows(const std::vector<fs::path>& files,
                                                 const BpeTokenizer& tokenizer,
                                                 std::size_t context, std::size_t stride) {
    std::vector<std::vector<int>> windows;
    for (const auto& file : files) {
        std::vector<int> ids;
        ids.push_back(static_cast<int>(BpeTokenizer::kBosId));
        const auto encoded = to_int_ids(tokenizer.encode(read_text_file(file)));
        ids.insert(ids.end(), encoded.begin(), encoded.end());
        ids.push_back(static_cast<int>(BpeTokenizer::kEosId));
        auto file_windows = build_windows(ids, context, stride);
        windows.insert(windows.end(), std::make_move_iterator(file_windows.begin()),
                       std::make_move_iterator(file_windows.end()));
    }
    return windows;
}

std::vector<std::string> split_examples(std::string_view text) {
    std::string normalized(text);
    normalized.erase(std::remove(normalized.begin(), normalized.end(), '\r'), normalized.end());
    std::vector<std::string> examples;
    std::size_t start = 0;
    while (start < normalized.size()) {
        std::size_t end = normalized.find("\n\n", start);
        const bool last = end == std::string::npos;
        if (last) end = normalized.size();
        std::string example = trim(std::string_view(normalized).substr(start, end - start));
        if (!example.empty()) examples.push_back(std::move(example));
        if (last) break;
        start = end + 2;
    }
    return examples;
}

std::vector<std::string> read_chat_examples(const std::vector<fs::path>& files) {
    std::vector<std::string> examples;
    for (const auto& file : files) {
        auto file_examples = split_examples(read_text_file(file));
        for (auto& example : file_examples) {
            const auto separator = example.find('\n');
            if (separator == std::string::npos ||
                example.compare(0, 6, "User: ") != 0 ||
                example.compare(separator + 1, 11, "Assistant: ") != 0) {
                throw Error("invalid chat example in " + path_to_utf8(file) +
                            " (expected one User:/Assistant: pair per paragraph)");
            }
            examples.push_back(std::move(example));
        }
    }
    return examples;
}

// Chat data is trained one example at a time so every turn gets a BOS/EOS
// boundary instead of being mixed into arbitrary context windows.
std::vector<std::vector<int>> build_example_windows(const std::vector<std::string>& examples,
                                                    const BpeTokenizer& tokenizer,
                                                    std::size_t context) {
    std::vector<std::vector<int>> windows;
    for (const auto& example : examples) {
        std::vector<int> ids;
        ids.push_back(static_cast<int>(BpeTokenizer::kBosId));
        const auto encoded = to_int_ids(tokenizer.encode(example));
        ids.insert(ids.end(), encoded.begin(), encoded.end());
        ids.push_back(static_cast<int>(BpeTokenizer::kEosId));
        if (ids.size() < 2) continue;
        if (ids.size() <= context) {
            windows.push_back(std::move(ids));
        } else {
            const auto chunks = build_windows(ids, context, std::max<std::size_t>(1, context / 2));
            windows.insert(windows.end(), chunks.begin(), chunks.end());
        }
    }
    return windows;
}

float learning_rate_at(int step, int total_steps, int warmup_steps, float base) {
    if (step <= 0) return 0.0f;
    if (warmup_steps > 0 && step <= warmup_steps) {
        return base * static_cast<float>(step) / static_cast<float>(warmup_steps);
    }
    const int decay_steps = std::max(1, total_steps - warmup_steps);
    const float progress = std::min(1.0f, static_cast<float>(step - warmup_steps) / static_cast<float>(decay_steps));
    const float cosine = 0.5f * (1.0f + std::cos(3.14159265358979323846f * progress));
    return base * (0.1f + 0.9f * cosine);
}

std::uint64_t estimate_training_memory(const TransformerConfig& config) {
    // Parameters plus gradients and AdamW moments, and a conservative estimate
    // of one sequence's forward/backward activations (train_batch processes
    // sequences serially inside each batch).
    const long double parameters = static_cast<long double>(config.parameter_count());
    const long double model_state = parameters * sizeof(float) * 4.0L;
    const long double activations =
        static_cast<long double>(config.context) *
        (static_cast<long double>(config.embd) * 20.0L +
         static_cast<long double>(config.ffn) * 8.0L +
         static_cast<long double>(config.vocab) * 2.0L) *
        sizeof(float) * config.layers;
    const long double total = model_state + activations;
    if (total > static_cast<long double>(std::numeric_limits<std::uint64_t>::max())) {
        throw Error("estimated training memory overflows 64-bit bytes; reduce model dimensions");
    }
    return static_cast<std::uint64_t>(std::ceil(total));
}

struct GenerateStats {
    int tokens = 0;
    double seconds = 0.0;
    double tokens_per_second = 0.0;
    bool stopped_on_eos = false;
};

GenerateStats generate(LoadedModel& loaded, std::vector<int>& history, int max_tokens,
                       int context_limit, const SamplerConfig& sampler_config, bool stream,
                       std::string_view stop_sequence = {}) {
    GenerateStats stats;
    Sampler sampler(sampler_config);
    const int context = std::max(2, std::min(context_limit,
                                             static_cast<int>(loaded.model.config().context)));
    const int eos = static_cast<int>(BpeTokenizer::kEosId);
    const std::vector<int> prompt = history;
    std::vector<int> working = history;
    std::vector<int> cached_tokens;
    std::vector<float> next_logits;
    bool have_logits = false;
    std::string collected;
    const auto begin = std::chrono::steady_clock::now();
    for (int i = 0; i < max_tokens; ++i) {
        if (working.empty()) working.push_back(static_cast<int>(BpeTokenizer::kBosId));
        if (static_cast<int>(working.size()) > context) {
            working.erase(working.begin(), working.begin() + (static_cast<int>(working.size()) - context));
        }
        if (!have_logits || cached_tokens != working) {
            next_logits = loaded.model.prefill(working);
            cached_tokens = working;
            have_logits = true;
        }
        const int token = sampler.pick(next_logits, working);
        if (token == eos) {
            stats.stopped_on_eos = true;
            break;
        }
        working.push_back(token);
        bool stop_on_sequence = false;
        const std::string piece = loaded.tokenizer.token_text(static_cast<std::uint32_t>(token));
        if (!loaded.tokenizer.is_special(static_cast<std::uint32_t>(token))) {
            if (stop_sequence.empty()) {
                std::fwrite(piece.data(), 1, piece.size(), stdout);
                if (stream) std::fflush(stdout);
            } else {
                collected += piece;
                if (collected.size() >= stop_sequence.size() &&
                    collected.compare(collected.size() - stop_sequence.size(), stop_sequence.size(),
                                      stop_sequence) == 0) {
                    collected.resize(collected.size() - stop_sequence.size());
                    stop_on_sequence = true;
                }
            }
        }
        ++stats.tokens;
        if (stop_on_sequence) break;
        if (i + 1 < max_tokens) {
            next_logits = loaded.model.decode_token(token);
            cached_tokens.push_back(token);
        } else {
            have_logits = false;
        }
    }
    if (stop_sequence.empty()) {
        history = std::move(working);
    } else {
        // Keep the visible answer in the context but drop the role marker the
        // model tried to continue with, so the next user turn stays clean.
        history = prompt;
        const auto ids = to_int_ids(loaded.tokenizer.encode(collected));
        history.insert(history.end(), ids.begin(), ids.end());
        std::fwrite(collected.data(), 1, collected.size(), stdout);
        if (stream) std::fflush(stdout);
    }
    const auto end = std::chrono::steady_clock::now();
    stats.seconds = std::chrono::duration<double>(end - begin).count();
    if (stats.seconds > 0.0) stats.tokens_per_second = stats.tokens / stats.seconds;
    if (stream) std::fflush(stdout);
    return stats;
}

void print_help() {
    std::printf(R"(CLS %s - model runtime, trainer and SDK

Usage:
  cls <command> [options]

Commands:
  run        Load a model and generate text (interactive when --prompt is omitted)
  train      Train a tokenizer and transformer from a text dataset
  inspect    Print model header, metadata, tensors and experts
  tokenize   Encode text with the model tokenizer
  detokenize Decode token ids with the model tokenizer
  learn      Fine-tune or create a LoRA expert and report the quality delta
  benchmark  Run model, memory, quality and CPU/GPU throughput in one report
  bench      Measure prefill/decode throughput (CPU) or matmul throughput (GPU)
  eval       Measure held-out loss and perplexity on a dataset
  quantize   Rewrite a model with INT8 or INT4 matrix weights
  doctor     Report CPU, GPU and backend capabilities (--gpu-test runs a reference matmul)
  diff       Compare two model files
  registry   Manage named local model checkpoints

Global options:
  --log-level <error|warn|info|debug|trace>
  --debug | --trace | --quiet
  --json-logs
  --help, --version

Examples:
  cls run model.cls --prompt "Once upon a time" --max-tokens 128
  cls run model.cls --prompt "Hello" --chat
  cls run model.cls --prompt "What is 12 times 8?" --expert mathematics
  cls run model.cls --prompt "What is 12 times 8?" --expert auto --ram-budget 256MB
  cls run model.cls --prompt "Hello" --chat --system "Answer in concise English."
  cls train .\data --output model.cls --vocab 4096 --context 256 --embd 256 --layers 4
  cls train .\chat --resume model-base.cls --output model.cls --chat-format user-assistant --lr 0.00005
  cls train .\TrainingSet\Core\Mathematics --resume model-base.cls --output model-math.cls --expert mathematics --adapter lora --rank 8 --freeze-core
  cls inspect model.cls --json
  cls learn model.cls .\TrainingSet\Core\Health --expert health --output model-health.cls --eval-data .\held-out
  cls benchmark model.cls --dataset .\TrainingSet\Evaluation --backend both --json
  cls bench model.cls --prefill 128 --decode 64
  cls bench model.cls --backend gpu --inference --json
  cls doctor --gpu-test
)", kVersion);
}

void print_version() {
    std::printf("cls %s (CLS3, ABI %u)\n", kVersion, kAbiVersion);
}

std::string shape_string(const std::vector<std::uint64_t>& shape) {
    std::string out = "[";
    for (std::size_t i = 0; i < shape.size(); ++i) {
        if (i) out += ", ";
        out += std::to_string(shape[i]);
    }
    out += "]";
    return out;
}

static int run_gpu_diagnostic(const Capabilities& caps);

int command_doctor(const ParsedArgs& args) {
    const Capabilities& caps = Runtime::get().capabilities();
    const bool json = args.flag("--json");
    if (json) {
        std::printf("{\"version\":%s,\"platform\":%s,\"compiler\":%s,", json_string(kVersion).c_str(),
                    json_string(caps.platform).c_str(), json_string(caps.compiler).c_str());
        std::printf("\"cpu\":{\"brand\":%s,\"logical_cores\":%d,\"sse2\":%s,\"avx\":%s,\"avx2\":%s,\"fma\":%s,\"avx512f\":%s},",
                    json_string(caps.cpu.brand).c_str(), caps.cpu.logical_cores,
                    caps.cpu.sse2 ? "true" : "false", caps.cpu.avx ? "true" : "false",
                    caps.cpu.avx2 ? "true" : "false", caps.cpu.fma ? "true" : "false",
                    caps.cpu.avx512f ? "true" : "false");
        std::printf("\"gpu\":{\"available\":%s,\"name\":%s,\"backend\":%s,\"vram_bytes\":%llu}}\n",
                    caps.gpu.available ? "true" : "false", json_string(caps.gpu.name).c_str(),
                    json_string(caps.gpu.backend).c_str(),
                    static_cast<unsigned long long>(caps.gpu.vram_bytes));
        return 0;
    }
    std::printf("CLS %s\n", kVersion);
    std::printf("Platform : %s (%s)\n", caps.platform.c_str(), caps.compiler.c_str());
    std::printf("CPU      : %s\n", caps.cpu.brand.c_str());
    std::printf("Threads  : %d\n", caps.cpu.logical_cores);
    std::printf("Features : sse2=%d avx=%d avx2=%d fma=%d avx512f=%d\n", caps.cpu.sse2, caps.cpu.avx,
                caps.cpu.avx2, caps.cpu.fma, caps.cpu.avx512f);
    if (caps.gpu.available) {
        std::printf("GPU      : %s (%s, %s)\n", caps.gpu.name.c_str(), caps.gpu.backend.c_str(),
                    format_bytes(caps.gpu.vram_bytes).c_str());
    } else {
        std::printf("GPU      : not available\n");
    }
    std::printf("Backends : cpu%s\n", caps.gpu.available ? ", gpu" : "");
    if (args.flag("--gpu-test")) return run_gpu_diagnostic(caps);
    return 0;
}

static int run_gpu_diagnostic(const Capabilities& caps) {
    if (!caps.gpu.available) {
        std::printf("GPU test : skipped (no D3D12 adapter)\n");
        return 0;
    }
    GpuBackend gpu;
    std::string error;
    if (!gpu.initialize(error)) {
        std::printf("GPU test : FAILED (%s)\n", error.c_str());
        return 1;
    }
    if (!gpu.self_test(error)) {
        std::printf("GPU test : FAILED (%s)\n", error.c_str());
        return 1;
    }
    std::printf("GPU test : ok (%s, matmul reference matched)\n", gpu.adapter_name().c_str());
    return 0;
}

int command_inspect(const ParsedArgs& args) {
    if (args.positional.size() < 2) throw Error("usage: cls inspect <model.cls> [--json]");
    const fs::path path = path_from_utf8(args.positional[1]);
    ModelFile file = ModelFile::open(path, args.flag("--full") ? VerifyMode::Full : VerifyMode::Header);
    if (args.flag("--full")) file.verify_full();
    const bool json = args.flag("--json");
    if (json) {
        std::printf("{\"path\":%s,\"version\":%u,\"file_size\":%llu,\"tensor_count\":%zu,\"expert_count\":%zu,",
                    json_string(path_to_utf8(path)).c_str(), file.model_version(),
                    static_cast<unsigned long long>(file.file_size()), file.tensors().size(),
                    file.experts().size());
        std::printf("\"metadata\":{");
        bool first = true;
        for (const auto& [key, value] : file.metadata()) {
            if (!first) std::printf(",");
            first = false;
            std::printf("%s:%s", json_string(key).c_str(), json_string(value).c_str());
        }
        std::printf("},\"tensors\":[");
        for (std::size_t i = 0; i < file.tensors().size(); ++i) {
            const auto& tensor = file.tensors()[i];
            if (i) std::printf(",");
            std::printf("{\"name\":%s,\"dtype\":%s,\"shape\":[", json_string(tensor.name).c_str(),
                        json_string(dtype_name(tensor.dtype)).c_str());
            for (std::size_t d = 0; d < tensor.shape.size(); ++d) {
                if (d) std::printf(",");
                std::printf("%llu", static_cast<unsigned long long>(tensor.shape[d]));
            }
            std::printf("],\"bytes\":%llu,\"hash\":\"%s\"}",
                        static_cast<unsigned long long>(tensor.size), hex_u64(tensor.hash).c_str());
        }
        std::printf("],\"experts\":[");
        for (std::size_t i = 0; i < file.experts().size(); ++i) {
            const auto& expert = file.experts()[i];
            if (i) std::printf(",");
            std::printf("{\"name\":%s,\"type\":%u,\"rank\":%u,\"params\":%llu}",
                        json_string(expert.name).c_str(), expert.type, expert.rank,
                        static_cast<unsigned long long>(expert.param_count));
        }
        std::printf("]}\n");
        return 0;
    }

    std::printf("Model      : %s\n", path_to_utf8(path).c_str());
    std::printf("Format     : CLS3 v%u\n", file.model_version());
    std::printf("File size  : %s (%llu bytes)\n", format_bytes(file.file_size()).c_str(),
                static_cast<unsigned long long>(file.file_size()));
    std::printf("Tensors    : %zu\n", file.tensors().size());
    std::printf("Experts    : %zu\n", file.experts().size());
    std::printf("Metadata\n");
    for (const auto& [key, value] : file.metadata()) {
        std::printf("  %-24s %s\n", key.c_str(), value.c_str());
    }
    std::printf("Tensor table\n");
    for (const auto& tensor : file.tensors()) {
        std::printf("  %-28s %-5s %-18s %10s  %s\n", tensor.name.c_str(), dtype_name(tensor.dtype),
                    shape_string(tensor.shape).c_str(), format_bytes(tensor.size).c_str(),
                    hex_u64(tensor.hash).c_str());
    }
    if (!file.experts().empty()) {
        std::printf("Expert table\n");
        for (const auto& expert : file.experts()) {
            std::printf("  %-24s type=%u rank=%u params=%llu weight=%.3f\n", expert.name.c_str(),
                        expert.type, expert.rank, static_cast<unsigned long long>(expert.param_count),
                        expert.weight);
        }
    }
    return 0;
}

int command_tokenize(const ParsedArgs& args) {
    if (args.positional.size() < 2) throw Error("usage: cls tokenize <model.cls> --text <text>");
    const fs::path path = path_from_utf8(args.positional[1]);
    ModelFile file = ModelFile::open(path, VerifyMode::Header);
    if (file.tokenizer_section().empty()) throw Error("model does not contain a tokenizer");
    BpeTokenizer tokenizer = BpeTokenizer::deserialize(file.tokenizer_section().data(),
                                                       file.tokenizer_section().size());
    const std::string text = args.get("--text");
    if (text.empty() && !args.values.count("--text")) throw Error("missing --text");
    const auto ids = tokenizer.encode(text);
    if (args.flag("--ids-only")) {
        for (std::size_t i = 0; i < ids.size(); ++i) {
            if (i) std::printf(" ");
            std::printf("%u", ids[i]);
        }
        std::printf("\n");
        return 0;
    }
    if (args.flag("--json")) {
        std::printf("[");
        for (std::size_t i = 0; i < ids.size(); ++i) {
            if (i) std::printf(",");
            std::printf("{\"id\":%u,\"text\":%s}", ids[i], json_string(tokenizer.token_display(ids[i])).c_str());
        }
        std::printf("]\n");
        return 0;
    }
    std::printf("tokens=%zu bytes=%zu\n", ids.size(), text.size());
    for (std::size_t i = 0; i < ids.size(); ++i) {
        std::printf("%6u  %s\n", ids[i], tokenizer.token_display(ids[i]).c_str());
    }
    return 0;
}

int command_detokenize(const ParsedArgs& args) {
    if (args.positional.size() < 2) throw Error("usage: cls detokenize <model.cls> --ids 1,2,3");
    const fs::path path = path_from_utf8(args.positional[1]);
    ModelFile file = ModelFile::open(path, VerifyMode::Header);
    if (file.tokenizer_section().empty()) throw Error("model does not contain a tokenizer");
    BpeTokenizer tokenizer = BpeTokenizer::deserialize(file.tokenizer_section().data(),
                                                       file.tokenizer_section().size());
    const std::string text = args.require("--ids");
    std::vector<std::uint32_t> ids;
    for (const auto& part : split(text, ',')) {
        if (trim(part).empty()) continue;
        const auto id = parse_u64(part, "--ids");
        if (id >= tokenizer.vocab_size()) throw Error("token id out of range: " + std::to_string(id));
        ids.push_back(static_cast<std::uint32_t>(id));
    }
    const std::string decoded = tokenizer.decode(ids);
    std::fwrite(decoded.data(), 1, decoded.size(), stdout);
    std::fflush(stdout);
    return 0;
}

int command_run(const ParsedArgs& args) {
    if (args.positional.size() < 2) throw Error("usage: cls run <model.cls> [--prompt <text>]");
    const fs::path path = path_from_utf8(args.positional[1]);
    const VerifyMode verify = args.flag("--full") ? VerifyMode::Full : VerifyMode::Header;
    LoadedModel loaded = load_model(path, verify);
    const auto& metadata = loaded.file.metadata();
    const auto chat_format = metadata.find("chat.format");
    const bool model_chat = chat_format != metadata.end() && chat_format->second == "user-assistant";
    const bool chat = args.flag("--no-chat") ? false : (args.flag("--chat") || model_chat);
    const std::string expert_name = args.get("--expert");
    const bool auto_route = expert_name == "auto";
    std::string active_expert;
    const std::uint64_t ram_budget = byte_size_arg(args, "--ram-budget", 0);
    const std::size_t max_experts = static_cast<std::size_t>(
        std::max(1, int_arg(args, "--max-experts", 2)));
    std::vector<std::string> resident_order; // least recently used first
    std::map<std::string, int> expert_hits;

    const auto find_expert = [&](std::string_view name) {
        return std::find_if(loaded.file.experts().begin(), loaded.file.experts().end(),
                            [&](const ExpertInfo& expert) { return expert.name == name; });
    };
    const auto resident_bytes = [&]() {
        std::uint64_t core_bytes = loaded.model.config().parameter_count() * sizeof(float);
        for (const auto& name : resident_order) {
            const auto info = find_expert(name);
            if (info == loaded.file.experts().end()) continue;
            if (info->param_count > (std::numeric_limits<std::uint64_t>::max() - core_bytes) / sizeof(float)) {
                throw Error("expert memory estimate overflows");
            }
            core_bytes += info->param_count * sizeof(float);
        }
        return core_bytes;
    };
    const auto touch_expert = [&](const std::string& name) {
        resident_order.erase(std::remove(resident_order.begin(), resident_order.end(), name),
                             resident_order.end());
        resident_order.push_back(name);
    };
    const auto deactivate_expert = [&]() {
        loaded.model.set_active_experts({});
        active_expert.clear();
    };
    const auto activate_expert = [&](std::string_view name) {
        const auto info = find_expert(name);
        if (info == loaded.file.experts().end()) throw Error("expert not found: " + std::string(name));
        const std::string key(name);
        const auto resident = std::find(resident_order.begin(), resident_order.end(), key);
        if (resident != resident_order.end()) {
            loaded.model.set_active_experts({key});
            touch_expert(key);
            active_expert = key;
            const int hits = ++expert_hits[key];
            log_info("Expert:Reuse", "{} hits={}", key, hits);
            return;
        }
        const std::uint64_t extra = info->param_count * sizeof(float);
        const std::uint64_t candidate_bytes = resident_bytes() + extra;
        if (ram_budget > 0 && candidate_bytes > ram_budget) {
            throw Error("Core plus resident experts require at least " +
                        std::to_string(candidate_bytes) + " bytes, exceeding --ram-budget " +
                        std::to_string(ram_budget));
        }
        while (resident_order.size() >= max_experts) {
            const std::string victim = resident_order.front();
            resident_order.erase(resident_order.begin());
            loaded.model.unload_lora_expert(victim);
            log_info("Expert:Unload", "{} reason=max-experts", victim);
        }
        loaded.model.load_lora_expert(loaded.file, key);
        loaded.model.set_active_experts({key});
        active_expert = key;
        touch_expert(key);
    };
    if (!expert_name.empty() && expert_name != "none" && expert_name != "auto") {
        activate_expert(expert_name);
    }
    const auto route_for_turn = [&](std::string_view turn) {
        if (!auto_route) return;
        const RouteDecision decision = route_prompt(turn);
        log_info("Router:Classify", "domain={} confidence={:.2f} source=rules reason={}",
                 decision.domain ? *decision.domain : "chat_or_core", decision.confidence,
                 decision.reason);
        if (!decision.domain) {
            if (!active_expert.empty()) deactivate_expert();
            return;
        }
        if (*decision.domain == active_expert) return;
        try {
            activate_expert(*decision.domain);
        } catch (const Error& error) {
            if (!active_expert.empty()) deactivate_expert();
            log_warn("Session:Fallback", "expert={} reason={} using=core", *decision.domain, error.what());
        }
    };
    const BackendKind backend = Runtime::get().resolve_backend(args.get("--backend", "auto"));
    const std::uint32_t model_context = loaded.model.config().context;
    const std::uint32_t requested_context = u32_arg(args, "--ctx", 0);
    const int context_limit = static_cast<int>(requested_context == 0
                                                   ? model_context
                                                   : std::min(requested_context, model_context));
    const std::string system_prompt = args.get("--system");
    if (!system_prompt.empty() && !chat) {
        throw Error("--system requires chat mode; use --chat or a chat-enabled model");
    }
    std::vector<int> system_ids;
    if (!system_prompt.empty()) {
        system_ids = to_int_ids(loaded.tokenizer.encode("System: " + system_prompt + "\n"));
    }
    if (requested_context > model_context) {
        log_warn("Core:Session", "requested context {} exceeds the model limit {}; using {}",
                 requested_context, model_context, model_context);
    }
    log_info("Core:Session", "context={} backend={} mode={} expert_policy={} ram_budget={}",
             context_limit, backend_name(backend), chat ? "chat" : "raw",
             expert_name.empty() ? "none" : expert_name,
             ram_budget == 0 ? "unlimited" : format_bytes(ram_budget));
    std::unique_ptr<GpuBackend> gpu_backend;
    if (backend == BackendKind::Gpu) {
        gpu_backend = std::make_unique<GpuBackend>();
        std::string error;
        if (!gpu_backend->initialize(error)) {
            log_warn("GPU:Backend", "initialization failed ({}); running on CPU", error);
            gpu_backend.reset();
        } else if (!loaded.model.attach_gpu_backend(gpu_backend.get())) {
            log_warn("GPU:Backend", "no resident matrices uploaded; running on CPU");
            gpu_backend.reset();
        } else {
            log_info("GPU:Backend", "adapter={} resident_matrices={} attention=cpu",
                     gpu_backend->adapter_name(), loaded.model.gpu_matrix_count());
        }
    }

    SamplerConfig sampler_config;
    sampler_config.temperature = float_arg(args, "--temp", sampler_config.temperature);
    sampler_config.top_k = int_arg(args, "--top-k", sampler_config.top_k);
    sampler_config.top_p = float_arg(args, "--top-p", sampler_config.top_p);
    sampler_config.min_p = float_arg(args, "--min-p", sampler_config.min_p);
    sampler_config.repetition_penalty = float_arg(args, "--repetition-penalty", sampler_config.repetition_penalty);
    sampler_config.seed = u64_arg(args, "--seed", sampler_config.seed);
    const int max_tokens = std::max(1, int_arg(args, "--max-tokens", 256));
    const bool stream = !args.flag("--no-stream");

    if (args.values.count("--prompt")) {
        route_for_turn(args.get("--prompt"));
        std::vector<int> history;
        history.push_back(static_cast<int>(BpeTokenizer::kBosId));
        history.insert(history.end(), system_ids.begin(), system_ids.end());
        const std::string prompt = chat ? ("User: " + args.get("--prompt") + "\nAssistant: ")
                                        : args.get("--prompt");
        const auto prompt_ids = to_int_ids(loaded.tokenizer.encode(prompt));
        history.insert(history.end(), prompt_ids.begin(), prompt_ids.end());
        if (chat && static_cast<int>(history.size()) >= context_limit) {
            throw Error("system prompt and user turn leave no room for generation in the context");
        }
        const int generation_limit =
            chat ? std::min(max_tokens, context_limit - static_cast<int>(history.size())) : max_tokens;
        const GenerateStats stats = generate(loaded, history, generation_limit, context_limit, sampler_config,
                                             stream, chat ? "\nUser:" : "");
        std::printf("\n");
        log_info("Session:Generate", "generated={} time={} tok/s={:.2f}{}", stats.tokens,
                 format_duration(stats.seconds), stats.tokens_per_second,
                 stats.stopped_on_eos ? " stop=eos" : "");
        return 0;
    }

    const bool interactive = CLS_ISATTY != 0;
    std::printf("CLS %s | model=%s | vocab=%u context=%u | mode=%s\n", kVersion, path_to_utf8(path).c_str(),
                loaded.model.config().vocab, loaded.model.config().context, chat ? "chat" : "raw");
    std::printf("Type /help for commands, /exit to quit.\n");
    const std::vector<int> conversation_prefix = [&] {
        std::vector<int> prefix{static_cast<int>(BpeTokenizer::kBosId)};
        prefix.insert(prefix.end(), system_ids.begin(), system_ids.end());
        return prefix;
    }();
    std::vector<std::vector<int>> completed_turns;
    std::vector<int> history = conversation_prefix;
    std::string line;
    while (true) {
        if (interactive) {
            std::printf("> ");
            std::fflush(stdout);
        }
        if (!std::getline(std::cin, line)) break;
        if (line == "/exit" || line == "/quit") break;
        if (line == "/help") {
            std::printf("/reset  clear context\n/exit   quit\n/tokens show current context size\n");
            continue;
        }
        if (line == "/reset") {
            completed_turns.clear();
            history = conversation_prefix;
            log_info("Session:Reset", "context cleared");
            continue;
        }
        if (line == "/tokens") {
            std::printf("context tokens: %zu\n", history.size());
            continue;
        }
        if (line.empty()) continue;
        route_for_turn(line);
        std::string prompt = line;
        if (chat) prompt = "User: " + line + "\nAssistant: ";
        const auto prompt_ids = to_int_ids(loaded.tokenizer.encode(prompt));
        if (chat) {
            std::size_t existing_tokens = conversation_prefix.size() + prompt_ids.size();
            for (const auto& turn : completed_turns) existing_tokens += turn.size();
            while (existing_tokens + 1 > static_cast<std::size_t>(context_limit) &&
                   !completed_turns.empty()) {
                existing_tokens -= completed_turns.front().size();
                completed_turns.erase(completed_turns.begin());
                log_info("Chat:Context", "dropped oldest complete turn to fit context");
            }
            if (existing_tokens + 1 > static_cast<std::size_t>(context_limit)) {
                throw Error("system prompt and user turn exceed the model context");
            }
            history = conversation_prefix;
            for (const auto& turn : completed_turns) {
                history.insert(history.end(), turn.begin(), turn.end());
            }
        }
        const std::size_t prompt_start = history.size();
        history.insert(history.end(), prompt_ids.begin(), prompt_ids.end());
        const int generation_limit =
            chat ? std::min(max_tokens, context_limit - static_cast<int>(history.size())) : max_tokens;
        const GenerateStats stats = generate(loaded, history, generation_limit, context_limit, sampler_config,
                                             stream, chat ? "\nUser:" : "");
        if (chat) {
            std::vector<int> turn(prompt_ids);
            if (history.size() > prompt_start + prompt_ids.size()) {
                turn.insert(turn.end(),
                            history.begin() + static_cast<std::ptrdiff_t>(prompt_start + prompt_ids.size()),
                            history.end());
            }
            const auto newline_ids = to_int_ids(loaded.tokenizer.encode("\n"));
            turn.insert(turn.end(), newline_ids.begin(), newline_ids.end());
            completed_turns.push_back(std::move(turn));
        }
        std::printf("\n");
        log_info("Session:Generate", "generated={} time={} tok/s={:.2f}", stats.tokens,
                 format_duration(stats.seconds), stats.tokens_per_second);
    }
    return 0;
}

int command_train(const ParsedArgs& args) {
    if (args.positional.size() < 2) throw Error("usage: cls train <dataset> --output <model.cls>");
    const fs::path dataset_path = path_from_utf8(args.positional[1]);
    const fs::path output_path = path_from_utf8(args.require("--output"));
    const bool expert_training = args.values.count("--expert") != 0;
    const bool update_existing_expert = args.flag("--update-expert");
    const std::string expert_name = args.get("--expert");
    if (update_existing_expert && !expert_training) {
        throw Error("--update-expert requires --expert <name>");
    }
    if (expert_training) {
        if (expert_name.empty() || expert_name == "auto" || expert_name == "none") {
            throw Error("expert training requires a concrete --expert name");
        }
        if (!args.values.count("--resume")) throw Error("expert training requires --resume <core-model.cls>");
        if (args.get("--adapter") != "lora") throw Error("expert training requires --adapter lora");
        if (!args.flag("--freeze-core")) throw Error("expert training requires --freeze-core");
        if (args.values.count("--chat-format")) {
            throw Error("expert training uses plain domain text; --chat-format is not supported");
        }
    } else {
        if (args.values.count("--adapter") && args.get("--adapter") != "lora") {
            throw Error("unsupported adapter type (this build supports lora)");
        }
        if (args.values.count("--adapter") || args.values.count("--rank") ||
            args.flag("--freeze-core")) {
            throw Error("--adapter, --rank and --freeze-core require --expert");
        }
    }
    std::uint32_t expert_rank =
        expert_training ? std::max<std::uint32_t>(1, u32_arg(args, "--rank", 8)) : 0;
    if (expert_training && args.values.count("--rank") && u32_arg(args, "--rank", 8) == 0) {
        throw Error("--rank must be positive");
    }

    std::unique_ptr<LoadedModel> resume;
    TransformerConfig config;
    BpeTokenizer tokenizer;
    if (args.values.count("--resume")) {
        resume = std::make_unique<LoadedModel>(load_model(path_from_utf8(args.get("--resume")), VerifyMode::Full));
        config = resume->model.config();
        tokenizer = resume->tokenizer;
        if (expert_training) {
            const auto existing = std::find_if(
                resume->file.experts().begin(), resume->file.experts().end(),
                [&](const ExpertInfo& info) { return info.name == expert_name; });
            if (existing != resume->file.experts().end()) {
                if (!update_existing_expert) {
                    throw Error("expert already exists in the resume model; use --update-expert to fine-tune it: " +
                                expert_name);
                }
                if (args.values.count("--rank") && u32_arg(args, "--rank", existing->rank) != existing->rank) {
                    throw Error("updating an expert must keep its existing LoRA rank");
                }
                expert_rank = existing->rank;
            } else if (update_existing_expert) {
                throw Error("--update-expert requested but the resume model has no expert named: " + expert_name);
            }
        }
        log_info("Train:Resume", "resuming from {} (vocab={} context={})", args.get("--resume"),
                 config.vocab, config.context);
    } else {
        const std::uint32_t vocab = std::max<std::uint32_t>(260, u32_arg(args, "--vocab", 4096));
        const std::uint32_t context = std::max<std::uint32_t>(8, u32_arg(args, "--context", 256));
        config.vocab = vocab;
        config.context = context;
        config.embd = std::max<std::uint32_t>(8, u32_arg(args, "--embd", 256));
        config.heads = std::max<std::uint32_t>(1, u32_arg(args, "--heads", 4));
        config.layers = std::max<std::uint32_t>(1, u32_arg(args, "--layers", 4));
        config.ffn = std::max<std::uint32_t>(8, u32_arg(args, "--ffn", config.embd * 4));
        config.validate();
    }

    const std::string arch = args.get("--arch", "transformer");
    if (arch != "transformer") throw Error("unsupported architecture '" + arch + "' (this build supports transformer)");
    if (args.values.count("--chat-format") && args.get("--chat-format") != "user-assistant") {
        throw Error("unsupported chat format '" + args.get("--chat-format") +
                    "' (this build supports user-assistant)");
    }

    DatasetText dataset = read_dataset(dataset_path);
    if (dataset.text.empty()) throw Error("dataset is empty");
    const float eval_split = std::min(0.5f, std::max(0.0f, float_arg(args, "--eval-split", 0.05f)));
    const std::uint64_t seed = u64_arg(args, "--seed", 42);
    const bool chat_training = args.values.count("--chat-format") != 0;
    const DatasetFileSplit file_split =
        split_dataset_files(dataset.files, chat_training ? 0.0f : eval_split, seed);
    std::vector<std::string> chat_train_examples;
    std::vector<std::string> chat_eval_examples;
    if (chat_training) {
        auto examples = read_chat_examples(dataset.files);
        if (examples.empty()) throw Error("chat dataset has no examples");
        if (eval_split > 0.0f && examples.size() > 1) {
            std::vector<std::size_t> order(examples.size());
            for (std::size_t i = 0; i < order.size(); ++i) order[i] = i;
            std::mt19937_64 split_rng(seed ^ 0x9e3779b97f4a7c15ull);
            std::shuffle(order.begin(), order.end(), split_rng);
            const std::size_t eval_count = std::min(
                examples.size() - 1,
                std::max<std::size_t>(1, static_cast<std::size_t>(examples.size() * eval_split)));
            std::vector<bool> is_eval(examples.size(), false);
            for (std::size_t i = 0; i < eval_count; ++i) is_eval[order[i]] = true;
            for (std::size_t i = 0; i < examples.size(); ++i) {
                (is_eval[i] ? chat_eval_examples : chat_train_examples).push_back(std::move(examples[i]));
            }
        } else {
            chat_train_examples = std::move(examples);
            if (eval_split > 0.0f) {
                log_warn("Train:Data", "chat evaluation requires at least two examples; eval is disabled");
            }
        }
    }
    if (!chat_training && eval_split > 0.0f && dataset.files.size() < 2) {
        log_warn("Train:Data", "file-level evaluation requires at least two files; eval is disabled");
    }

    if (!resume) {
        const auto tokenizer_begin = std::chrono::steady_clock::now();
        log_info("Tokenizer:Train", "learning byte-level BPE (target vocab={})", config.vocab);
        std::string tokenizer_corpus;
        if (chat_training) {
            for (const auto& example : chat_train_examples) {
                tokenizer_corpus += example;
                tokenizer_corpus += "\n\n";
            }
        } else {
            tokenizer_corpus = join_dataset_files(file_split.train);
        }
        tokenizer = BpeTokenizer::train(tokenizer_corpus, config.vocab,
                                        u32_arg(args, "--min-frequency", 2));
        config.vocab = tokenizer.vocab_size();
        config.validate();
        log_info("Tokenizer:Train", "vocab={} merges={} time={}", tokenizer.vocab_size(), tokenizer.merges(),
                 format_duration(std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                                               tokenizer_begin).count()));
    }

    std::vector<int> all_ids;
    for (const auto& file : dataset.files) {
        all_ids.push_back(static_cast<int>(BpeTokenizer::kBosId));
        const std::string text = read_text_file(file);
        const auto ids = to_int_ids(tokenizer.encode(text));
        all_ids.insert(all_ids.end(), ids.begin(), ids.end());
        all_ids.push_back(static_cast<int>(BpeTokenizer::kEosId));
    }
    log_info("Train:Data", "tokens={}", all_ids.size());

    std::vector<std::vector<int>> train_windows;
    std::vector<std::vector<int>> eval_windows;
    if (chat_training) {
        train_windows = build_example_windows(chat_train_examples, tokenizer, config.context);
        eval_windows = build_example_windows(chat_eval_examples, tokenizer, config.context);
        log_info("Train:Data", "chat examples={} train={} eval={}",
                 chat_train_examples.size() + chat_eval_examples.size(),
                 chat_train_examples.size(), chat_eval_examples.size());
    } else {
        log_info("Train:Data", "files train={} eval={}", file_split.train.size(), file_split.eval.size());

        const std::size_t context = config.context;
        const std::size_t stride = std::max<std::size_t>(
            1, u32_arg(args, "--stride", static_cast<std::uint32_t>(std::max<std::size_t>(1, context / 2))));
        train_windows = build_file_windows(file_split.train, tokenizer, context, stride);
        eval_windows = build_file_windows(file_split.eval, tokenizer, context, context);
    }
    if (train_windows.empty()) throw Error("dataset is too small to build a training window");
    const auto count_target_tokens = [](const std::vector<std::vector<int>>& windows) {
        std::uint64_t total = 0;
        for (const auto& window : windows) {
            if (window.size() > 1) total += window.size() - 1;
        }
        return total;
    };
    const std::uint64_t train_target_tokens = count_target_tokens(train_windows);
    const std::uint64_t eval_target_tokens = count_target_tokens(eval_windows);
    const std::string eval_strategy =
        eval_windows.empty() ? "none" : (chat_training ? "chat-example" : "file");
    log_info("Train:Data", "target_tokens train={} eval={} eval_strategy={}",
             train_target_tokens, eval_target_tokens, eval_strategy);

    const int epochs = std::max(1, int_arg(args, "--epochs", 10));
    const int batch_size = std::max(1, int_arg(args, "--batch", 8));
    const float base_lr = float_arg(args, "--lr", 3e-4f);
    if (!(base_lr > 0.0f)) throw Error("--lr must be positive");
    const float weight_decay = float_arg(args, "--weight-decay", 0.01f);
    const float grad_clip = float_arg(args, "--grad-clip", 1.0f);
    const std::string name = args.get("--name", path_to_utf8(output_path.stem()));
    const std::uint64_t estimated_memory = estimate_training_memory(config);
    const std::uint64_t memory_limit = byte_size_arg(args, "--memory-limit", 0);
    if (memory_limit > 0 && estimated_memory > memory_limit) {
        throw Error("estimated training working set " + format_bytes(estimated_memory) +
                    " exceeds --memory-limit " + format_bytes(memory_limit) +
                    "; reduce dimensions/context or increase the limit");
    }
    log_info("Train:Memory", "estimated_working_set={} params={} optimizer=f32 AdamW",
             format_bytes(estimated_memory), config.parameter_count());
    const int checkpoint_every = std::max(0, int_arg(args, "--checkpoint-every", 1));
    const fs::path checkpoint_dir = args.values.count("--checkpoint-dir")
                                        ? path_from_utf8(args.get("--checkpoint-dir"))
                                        : fs::path{};

    const int steps_per_epoch = static_cast<int>((train_windows.size() + batch_size - 1) / batch_size);
    const int total_steps = epochs * steps_per_epoch;
    const int warmup_steps = std::max(1, total_steps / 20);

    if (args.flag("--print-config")) {
        std::printf("{\"arch\":\"transformer\",\"vocab\":%u,\"context\":%u,\"embd\":%u,\"heads\":%u,"
                    "\"layers\":%u,\"ffn\":%u,\"parameters\":%llu,\"estimated_train_bytes\":%llu,"
                    "\"epochs\":%d,\"batch\":%d,\"lr\":%g,\"weight_decay\":%g,"
                    "\"grad_clip\":%g,\"eval_split\":%g,\"seed\":%llu,\"windows\":%zu,\"steps\":%d}\n",
                    config.vocab, config.context, config.embd, config.heads, config.layers, config.ffn,
                    static_cast<unsigned long long>(config.parameter_count()),
                    static_cast<unsigned long long>(estimated_memory),
                    epochs, batch_size, base_lr, weight_decay, grad_clip, eval_split,
                    static_cast<unsigned long long>(seed), train_windows.size(), total_steps);
    }

    Transformer model = resume ? std::move(resume->model) : Transformer(config, seed);
    if (resume) {
        for (const auto& expert : resume->file.experts()) {
            if (expert.type != static_cast<std::uint32_t>(ExpertType::LoRA)) continue;
            model.load_lora_expert(resume->file, expert.name);
        }
        model.set_active_experts({});
    }
    if (expert_training) {
        if (update_existing_expert) {
            model.set_training_expert(expert_name);
        } else {
            model.create_lora_expert(expert_name, expert_rank, seed);
        }
    }
    const int requested_threads = int_arg(args, "--threads", 1);
    if (requested_threads > 1) {
        log_info("Train:Start", "matrix operations use {} worker threads", requested_threads);
    }
    log_info("Train:Start", "mode={} epochs={} batch={} windows={} steps={} lr={}",
             expert_training ? (update_existing_expert ? "expert-lora-update" : "expert-lora-create")
                             : (chat_training ? "chat" : "base"),
             epochs, batch_size, train_windows.size(), total_steps, base_lr);

    std::mt19937_64 rng(seed);
    std::vector<std::size_t> order(train_windows.size());
    for (std::size_t i = 0; i < order.size(); ++i) order[i] = i;

    int step = 0;
    const auto train_begin = std::chrono::steady_clock::now();
    std::uint64_t trained_tokens = 0;
    float last_loss = 0.0f;
    float eval_loss = 0.0f;
    for (int epoch = 1; epoch <= epochs; ++epoch) {
        std::shuffle(order.begin(), order.end(), rng);
        double epoch_loss_sum = 0.0;
        std::uint64_t epoch_target_tokens = 0;
        for (std::size_t offset = 0; offset < order.size(); offset += static_cast<std::size_t>(batch_size)) {
            std::vector<std::vector<int>> batch;
            batch.reserve(static_cast<std::size_t>(batch_size));
            std::uint64_t batch_target_tokens = 0;
            for (std::size_t j = offset; j < order.size() && j < offset + static_cast<std::size_t>(batch_size); ++j) {
                batch.push_back(train_windows[order[j]]);
                const std::size_t targets = train_windows[order[j]].size() - 1;
                batch_target_tokens += targets;
                trained_tokens += targets;
            }
            ++step;
            const float lr = learning_rate_at(step, total_steps, warmup_steps, base_lr);
            last_loss = model.train_batch(batch, lr, step, grad_clip, weight_decay);
            epoch_loss_sum += static_cast<double>(last_loss) * batch_target_tokens;
            epoch_target_tokens += batch_target_tokens;
            if (step == 1 || step % 10 == 0 || step == total_steps) {
                const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - train_begin).count();
                log_info("Train:Step", "epoch={} step={}/{} loss={:.4f} lr={:.6g} tok/s={:.1f}", epoch, step,
                         total_steps, last_loss, lr, elapsed > 0.0 ? trained_tokens / elapsed : 0.0);
            }
        }
        const float mean_loss = epoch_target_tokens
                                    ? static_cast<float>(epoch_loss_sum / epoch_target_tokens)
                                    : 0.0f;
        if (!eval_windows.empty()) {
            eval_loss = model.evaluate(eval_windows);
            log_info("Train:Epoch", "epoch={}/{} loss={:.4f} eval_loss={:.4f}", epoch, epochs, mean_loss, eval_loss);
        } else {
            log_info("Train:Epoch", "epoch={}/{} loss={:.4f}", epoch, epochs, mean_loss);
        }

        if (!checkpoint_dir.empty() && checkpoint_every > 0 && epoch % checkpoint_every == 0) {
            fs::create_directories(checkpoint_dir);
            std::map<std::string, std::string> checkpoint_metadata = {
                {"name", name + "-epoch-" + std::to_string(epoch)},
                {"training.epoch", std::to_string(epoch)},
                {"training.step", std::to_string(step)},
                {"training.loss", std::to_string(last_loss)},
                {"training.eval_loss", std::to_string(eval_loss)},
            };
            save_model(checkpoint_dir / ("epoch-" + std::to_string(epoch) + ".cls"), model, tokenizer,
                       checkpoint_metadata);
            save_model(checkpoint_dir / "last.cls", model, tokenizer, checkpoint_metadata);
        }
    }

    const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - train_begin).count();
    std::map<std::string, std::string> metadata;
    if (resume) {
        for (const auto& [key, value] : resume->file.metadata()) {
            if (!key.starts_with("training.") && key != "name" && key != "created.unix") {
                metadata.emplace(key, value);
            }
        }
    }
    metadata.insert({
        {"name", name},
        {"training.files", std::to_string(dataset.files.size())},
        {"training.bytes", std::to_string(dataset.bytes)},
        {"training.tokens", std::to_string(all_ids.size())},
        {"training.train_targets", std::to_string(train_target_tokens)},
        {"training.eval_targets", std::to_string(eval_target_tokens)},
        {"training.eval_strategy", eval_strategy},
        {"training.train_files", std::to_string(chat_training ? dataset.files.size()
                                                               : file_split.train.size())},
        {"training.eval_files", std::to_string(chat_training ? 0 : file_split.eval.size())},
        {"training.train_windows", std::to_string(train_windows.size())},
        {"training.eval_windows", std::to_string(eval_windows.size())},
        {"training.train_examples", std::to_string(chat_train_examples.size())},
        {"training.eval_examples", std::to_string(chat_eval_examples.size())},
        {"training.epochs", std::to_string(epochs)},
        {"training.batch", std::to_string(batch_size)},
        {"training.lr", std::to_string(base_lr)},
        {"training.weight_decay", std::to_string(weight_decay)},
        {"training.grad_clip", std::to_string(grad_clip)},
        {"training.seed", std::to_string(seed)},
        {"training.loss", std::to_string(last_loss)},
        {"training.eval_loss", std::to_string(eval_loss)},
        {"training.seconds", std::to_string(elapsed)},
        {"created.unix", std::to_string(static_cast<long long>(std::time(nullptr)))},
    });
    if (expert_training) {
        metadata["training.mode"] = "expert";
        metadata["training.expert"] = expert_name;
        metadata["training.adapter"] = "lora";
        metadata["training.rank"] = std::to_string(expert_rank);
        metadata["training.freeze_core"] = "true";
    } else if (args.values.count("--chat-format")) {
        metadata["chat.format"] = args.get("--chat-format");
        metadata["training.mode"] = "chat";
    } else {
        metadata["training.mode"] = "base";
    }
    save_model(output_path, model, tokenizer, std::move(metadata));
    log_info("Train:Done", "output={} tokens={} time={} tok/s={:.1f}", path_to_utf8(output_path),
             trained_tokens, format_duration(elapsed), elapsed > 0.0 ? trained_tokens / elapsed : 0.0);
    return 0;
}

struct BenchMetrics {
    int prefill_tokens = 0;
    double prefill_seconds = 0.0;
    double prefill_rate = 0.0;
    int decode_tokens = 0;
    double decode_seconds = 0.0;
    double decode_rate = 0.0;
};

BenchMetrics measure_inference(LoadedModel& loaded, int requested_prefill, int requested_decode) {
    BenchMetrics metrics;
    const int context = static_cast<int>(loaded.model.config().context);
    metrics.prefill_tokens = std::max(1, std::min(requested_prefill, context));
    metrics.decode_tokens =
        std::min(std::max(1, requested_decode),
                 std::max(0, context - metrics.prefill_tokens));
    std::mt19937_64 rng(1234);
    std::uniform_int_distribution<int> distribution(
        4, static_cast<int>(loaded.tokenizer.vocab_size()) - 1);
    std::vector<int> history;
    history.reserve(static_cast<std::size_t>(metrics.prefill_tokens + metrics.decode_tokens + 1));
    for (int i = 0; i < metrics.prefill_tokens; ++i) history.push_back(distribution(rng));

    const auto prefill_begin = std::chrono::steady_clock::now();
    std::vector<float> logits = loaded.model.prefill(history);
    const auto prefill_end = std::chrono::steady_clock::now();
    metrics.prefill_seconds =
        std::chrono::duration<double>(prefill_end - prefill_begin).count();

    SamplerConfig sampler_config;
    sampler_config.temperature = 0.01f;
    sampler_config.top_k = 1;
    sampler_config.top_p = 1.0f;
    sampler_config.repetition_penalty = 1.0f;
    Sampler sampler(sampler_config);
    const auto decode_begin = std::chrono::steady_clock::now();
    for (int i = 0; i < metrics.decode_tokens; ++i) {
        const int token = sampler.pick(logits, history);
        history.push_back(token);
        logits = loaded.model.decode_token(token);
    }
    const auto decode_end = std::chrono::steady_clock::now();
    metrics.decode_seconds = std::chrono::duration<double>(decode_end - decode_begin).count();
    metrics.prefill_rate =
        metrics.prefill_seconds > 0.0 ? metrics.prefill_tokens / metrics.prefill_seconds : 0.0;
    metrics.decode_rate =
        metrics.decode_seconds > 0.0 ? metrics.decode_tokens / metrics.decode_seconds : 0.0;
    return metrics;
}

bool attach_benchmark_gpu(LoadedModel& loaded, std::unique_ptr<GpuBackend>& gpu) {
    gpu = std::make_unique<GpuBackend>();
    std::string error;
    if (!gpu->initialize(error)) {
        log_warn("GPU:Backend", "initialization failed ({}); using CPU", error);
        gpu.reset();
        return false;
    }
    if (!loaded.model.attach_gpu_backend(gpu.get())) {
        log_warn("GPU:Backend", "no resident matrices uploaded; using CPU");
        gpu.reset();
        return false;
    }
    log_info("GPU:Backend", "adapter={} resident_matrices={} attention=cpu",
             gpu->adapter_name(), loaded.model.gpu_matrix_count());
    return true;
}

int command_bench(const ParsedArgs& args) {
    if (args.positional.size() < 2) throw Error("usage: cls bench <model.cls> [--prefill N] [--decode N]");
    const fs::path path = path_from_utf8(args.positional[1]);
    LoadedModel loaded = load_model(path, VerifyMode::Header);
    const BackendKind backend = Runtime::get().resolve_backend(args.get("--backend", "cpu"));
    std::unique_ptr<GpuBackend> inference_gpu;
    std::string backend_label = "cpu";
    if (backend == BackendKind::Gpu && !args.flag("--inference")) {
        GpuBackend gpu;
        std::string error;
        if (!gpu.initialize(error)) throw Error("GPU initialization failed: " + error);
        constexpr int m = 512;
        constexpr int n = 512;
        constexpr int k = 2048;
        std::vector<float> a(static_cast<std::size_t>(m) * k, 0.01f);
        std::vector<float> b(static_cast<std::size_t>(n) * k, 0.02f);
        std::vector<float> c(static_cast<std::size_t>(m) * n, 0.0f);
        if (!gpu.matmul(a.data(), b.data(), c.data(), m, n, k, error)) {
            throw Error("GPU warmup failed: " + error);
        }
        constexpr int iterations = 10;
        const auto begin = std::chrono::steady_clock::now();
        for (int i = 0; i < iterations; ++i) {
            if (!gpu.matmul(a.data(), b.data(), c.data(), m, n, k, error)) {
                throw Error("GPU matmul failed: " + error);
            }
        }
        const auto end = std::chrono::steady_clock::now();
        const double seconds = std::chrono::duration<double>(end - begin).count() / iterations;
        const double gflops = (2.0 * m * n * k) / seconds / 1e9;
        if (args.flag("--json")) {
            std::printf("{\"backend\":\"d3d12\",\"adapter\":%s,\"rows\":%d,\"cols\":%d,"
                        "\"inner\":%d,\"matmul_seconds\":%.6f,\"gflops\":%.3f}\n",
                        json_string(gpu.adapter_name()).c_str(), m, n, k, seconds, gflops);
            return 0;
        }
        std::printf("Backend        : d3d12\n");
        std::printf("Adapter        : %s\n", gpu.adapter_name().c_str());
        std::printf("Matmul         : %dx%dx%d in %s (%.2f GFLOP/s)\n", m, n, k,
                    format_duration(seconds).c_str(), gflops);
        return 0;
    }
    if (backend == BackendKind::Gpu) {
        if (attach_benchmark_gpu(loaded, inference_gpu)) backend_label = "gpu";
    }
    const BenchMetrics metrics = measure_inference(
        loaded, int_arg(args, "--prefill", 128), int_arg(args, "--decode", 64));

    if (args.flag("--json")) {
        std::printf("{\"backend\":\"%s\",\"threads\":%d,\"prefill_tokens\":%d,"
                    "\"prefill_seconds\":%.6f,\"prefill_tokens_per_second\":%.3f,"
                    "\"decode_tokens\":%d,\"decode_seconds\":%.6f,"
                    "\"decode_tokens_per_second\":%.3f,\"time_to_first_token_seconds\":%.6f}\n",
                    backend_label.c_str(), ops::thread_count(), metrics.prefill_tokens,
                    metrics.prefill_seconds, metrics.prefill_rate, metrics.decode_tokens,
                    metrics.decode_seconds, metrics.decode_rate, metrics.prefill_seconds);
        return 0;
    }
    std::printf("Backend        : %s\n", backend_label.c_str());
    std::printf("Threads        : %d\n", ops::thread_count());
    std::printf("Prefill        : %d tokens in %s (%.2f tok/s)\n", metrics.prefill_tokens,
                format_duration(metrics.prefill_seconds).c_str(), metrics.prefill_rate);
    std::printf("Decode         : %d tokens in %s (%.2f tok/s)\n", metrics.decode_tokens,
                format_duration(metrics.decode_seconds).c_str(), metrics.decode_rate);
    std::printf("Time to first  : %s\n", format_duration(metrics.prefill_seconds).c_str());
    return 0;
}

int command_eval(const ParsedArgs& args) {
    if (args.positional.size() < 3) {
        throw Error("usage: cls eval <model.cls> <dataset> [--chat-format user-assistant] [--batch N]");
    }
    const fs::path model_path = path_from_utf8(args.positional[1]);
    const fs::path dataset_path = path_from_utf8(args.positional[2]);
    const VerifyMode verify = args.flag("--full") ? VerifyMode::Full : VerifyMode::Header;
    LoadedModel loaded = load_model(model_path, verify);
    std::unique_ptr<GpuBackend> gpu_backend;
    std::string backend_label = "cpu";
    if (Runtime::get().resolve_backend(args.get("--backend", "cpu")) == BackendKind::Gpu) {
        gpu_backend = std::make_unique<GpuBackend>();
        std::string error;
        if (!gpu_backend->initialize(error)) {
            log_warn("GPU:Backend", "initialization failed ({}); using CPU", error);
            gpu_backend.reset();
        } else if (!loaded.model.attach_gpu_backend(gpu_backend.get())) {
            log_warn("GPU:Backend", "no resident matrices uploaded; using CPU");
            gpu_backend.reset();
        } else {
            backend_label = "gpu";
        }
    }
    const DatasetText dataset = read_dataset(dataset_path);
    std::vector<std::vector<int>> windows;
    if (args.get("--chat-format") == "user-assistant") {
        windows = build_example_windows(read_chat_examples(dataset.files), loaded.tokenizer,
                                        loaded.model.config().context);
    } else {
        windows = build_file_windows(dataset.files, loaded.tokenizer, loaded.model.config().context,
                                     loaded.model.config().context);
    }
    const std::size_t max_windows = static_cast<std::size_t>(
        std::max(0, int_arg(args, "--max-windows", 0)));
    if (max_windows > 0 && windows.size() > max_windows) windows.resize(max_windows);
    if (windows.empty()) throw Error("dataset produced no evaluation windows");
    const std::size_t batch_size = static_cast<std::size_t>(std::max(1, int_arg(args, "--batch", 8)));
    double weighted_loss = 0.0;
    std::uint64_t target_count = 0;
    const auto begin = std::chrono::steady_clock::now();
    for (std::size_t offset = 0; offset < windows.size(); offset += batch_size) {
        const std::size_t end = std::min(windows.size(), offset + batch_size);
        std::vector<std::vector<int>> batch(windows.begin() + static_cast<std::ptrdiff_t>(offset),
                                            windows.begin() + static_cast<std::ptrdiff_t>(end));
        std::uint64_t batch_targets = 0;
        for (const auto& window : batch) {
            if (window.size() > 1) batch_targets += window.size() - 1;
        }
        if (batch_targets == 0) continue;
        const float loss = loaded.model.evaluate(batch);
        weighted_loss += static_cast<double>(loss) * static_cast<double>(batch_targets);
        target_count += batch_targets;
    }
    if (target_count == 0) throw Error("evaluation windows contain no target tokens");
    const double loss = weighted_loss / static_cast<double>(target_count);
    const double perplexity = loss < 700.0 ? std::exp(loss) : std::numeric_limits<double>::infinity();
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
    const double tokens_per_second = seconds > 0.0 ? static_cast<double>(target_count) / seconds : 0.0;
    if (args.flag("--json")) {
        std::printf("{\"backend\":\"%s\",\"model\":%s,\"dataset\":%s,\"windows\":%zu,"
                    "\"target_tokens\":%llu,\"loss\":%.6f,\"perplexity\":%.6f,\"seconds\":%.6f,"
                    "\"target_tokens_per_second\":%.3f}\n",
                    backend_label.c_str(), json_string(path_to_utf8(model_path)).c_str(),
                    json_string(path_to_utf8(dataset_path)).c_str(), windows.size(),
                    static_cast<unsigned long long>(target_count), loss, perplexity, seconds,
                    tokens_per_second);
        return 0;
    }
    std::printf("Backend        : %s\n", backend_label.c_str());
    std::printf("Model          : %s\n", path_to_utf8(model_path).c_str());
    std::printf("Dataset        : %s\n", path_to_utf8(dataset_path).c_str());
    std::printf("Windows        : %zu\n", windows.size());
    std::printf("Target tokens  : %llu\n", static_cast<unsigned long long>(target_count));
    std::printf("Loss           : %.6f\n", loss);
    std::printf("Perplexity     : %.6f\n", perplexity);
    std::printf("Throughput     : %.2f target tok/s\n", tokens_per_second);
    return 0;
}

struct QualityReport {
    std::size_t windows = 0;
    std::uint64_t tokens = 0;
    double loss = 0.0;
};

QualityReport measure_quality(const fs::path& model_path, const fs::path& dataset_path,
                              std::size_t max_windows, std::string_view expert = {},
                              bool chat_format = false) {
    LoadedModel loaded = load_model(model_path, VerifyMode::Header);
    if (!expert.empty()) loaded.model.load_lora_expert(loaded.file, expert);
    DatasetText dataset = read_dataset(dataset_path);
    auto windows = chat_format
                       ? build_example_windows(read_chat_examples(dataset.files), loaded.tokenizer,
                                               loaded.model.config().context)
                       : build_file_windows(dataset.files, loaded.tokenizer,
                                            loaded.model.config().context,
                                            loaded.model.config().context);
    if (max_windows > 0 && windows.size() > max_windows) windows.resize(max_windows);
    if (windows.empty()) throw Error("quality check produced no evaluation windows");
    QualityReport report;
    report.windows = windows.size();
    constexpr std::size_t kBatch = 8;
    double weighted = 0.0;
    for (std::size_t offset = 0; offset < windows.size(); offset += kBatch) {
        const std::size_t end = std::min(windows.size(), offset + kBatch);
        std::vector<std::vector<int>> batch;
        batch.reserve(end - offset);
        std::uint64_t batch_tokens = 0;
        for (std::size_t i = offset; i < end; ++i) {
            if (windows[i].size() > 1) batch_tokens += windows[i].size() - 1;
            batch.push_back(std::move(windows[i]));
        }
        if (batch_tokens == 0) continue;
        weighted += static_cast<double>(loaded.model.evaluate(batch)) *
                    static_cast<double>(batch_tokens);
        report.tokens += batch_tokens;
    }
    if (report.tokens == 0) throw Error("quality check found no target tokens");
    report.loss = weighted / static_cast<double>(report.tokens);
    return report;
}

int command_learn(const ParsedArgs& args) {
    if (args.positional.size() < 3) {
        throw Error("usage: cls learn <core-model.cls> <dataset> --expert <name> --output <model.cls>");
    }
    const fs::path core_path = path_from_utf8(args.positional[1]);
    const fs::path dataset_path = path_from_utf8(args.positional[2]);
    const std::string expert = args.require("--expert");
    if (expert.empty() || expert == "auto" || expert == "none") {
        throw Error("learn requires a concrete --expert name");
    }
    const fs::path output_path = path_from_utf8(args.require("--output"));
    const fs::path eval_path = args.values.count("--eval-data")
                                   ? path_from_utf8(args.get("--eval-data"))
                                   : dataset_path;

    ModelFile base = ModelFile::open(core_path, VerifyMode::Header);
    const bool expert_exists =
        std::any_of(base.experts().begin(), base.experts().end(),
                    [&](const ExpertInfo& info) { return info.name == expert; });
    log_info("Learn:Start", "expert={} mode={} core={} dataset={} eval={}", expert,
             expert_exists ? "update" : "create", path_to_utf8(core_path),
             path_to_utf8(dataset_path), path_to_utf8(eval_path));

    const std::size_t max_windows = static_cast<std::size_t>(
        std::max(0, int_arg(args, "--max-windows", 64)));
    const QualityReport before =
        measure_quality(core_path, eval_path, max_windows, expert_exists ? expert : "");

    ParsedArgs train_args;
    train_args.positional = {"train", path_to_utf8(dataset_path)};
    train_args.values["--output"] = path_to_utf8(output_path);
    train_args.values["--expert"] = expert;
    train_args.values["--adapter"] = "lora";
    train_args.values["--resume"] = path_to_utf8(core_path);
    train_args.values["--epochs"] = args.get("--epochs", "2");
    train_args.flags.insert("--freeze-core");
    if (expert_exists) {
        train_args.flags.insert("--update-expert");
    } else if (args.values.count("--rank")) {
        train_args.values["--rank"] = args.get("--rank");
    }
    for (const char* option : {"--lr", "--seed", "--batch", "--weight-decay", "--grad-clip",
                               "--min-frequency", "--checkpoint-dir", "--checkpoint-every"}) {
        if (args.values.count(option)) train_args.values[option] = args.get(option);
    }
    const int train_status = command_train(train_args);
    if (train_status != 0) return train_status;

    const QualityReport after = measure_quality(output_path, eval_path, max_windows, expert);
    const double delta = before.loss > 0.0 ? (after.loss - before.loss) / before.loss : 0.0;
    const double perplexity = after.loss < 700.0
                                  ? std::exp(after.loss)
                                  : std::numeric_limits<double>::infinity();
    log_info("Learn:Quality",
             "dataset={} windows={} tokens={} before={:.6f} after={:.6f} delta={:+.2f}% perplexity={:.3f}",
             path_to_utf8(eval_path), after.windows,
             static_cast<unsigned long long>(after.tokens), before.loss, after.loss, delta * 100.0,
             perplexity);
    log_info("Learn:Done", "expert={} output={}", expert, path_to_utf8(output_path));
    if (args.flag("--require-improvement") && after.loss >= before.loss) {
        log_error("Learn:Gate", "quality did not improve ({:.6f} -> {:.6f}); keeping output for inspection",
                  before.loss, after.loss);
        return 1;
    }
    return 0;
}

int command_benchmark(const ParsedArgs& args) {
    if (args.positional.size() < 2) {
        throw Error("usage: cls benchmark <model.cls> [--dataset <path>] [--prefill N] [--decode N]");
    }
    const fs::path model_path = path_from_utf8(args.positional[1]);
    LoadedModel loaded = load_model(model_path, VerifyMode::Header);
    const TransformerConfig config = loaded.model.config();
    std::uint64_t file_bytes = 0;
    try {
        file_bytes = fs::file_size(model_path);
    } catch (const std::exception&) {
        file_bytes = 0;
    }
    const std::uint64_t weight_bytes =
        static_cast<std::uint64_t>(config.parameter_count()) * sizeof(float);
    const std::uint64_t training_bytes = estimate_training_memory(config);

    const std::string backend_choice = args.get("--backend", "both");
    if (backend_choice != "cpu" && backend_choice != "gpu" && backend_choice != "both") {
        throw Error("benchmark --backend expects cpu, gpu or both");
    }
    const int requested_prefill = int_arg(args, "--prefill", 128);
    const int requested_decode = int_arg(args, "--decode", 64);

    BenchMetrics cpu_metrics;
    bool have_cpu = backend_choice != "gpu";
    if (have_cpu) cpu_metrics = measure_inference(loaded, requested_prefill, requested_decode);

    BenchMetrics gpu_metrics;
    bool have_gpu = false;
    std::string gpu_error;
    if (backend_choice != "cpu") {
        std::unique_ptr<GpuBackend> gpu;
        if (attach_benchmark_gpu(loaded, gpu)) {
            gpu_metrics = measure_inference(loaded, requested_prefill, requested_decode);
            have_gpu = true;
            loaded.model.detach_gpu_backend();
            gpu.reset();
        } else {
            gpu_error = "no usable D3D12 adapter or upload failed";
        }
    }
    if (backend_choice == "gpu" && !have_gpu) {
        // The suite still needs numbers, so fall back to the CPU path.
        cpu_metrics = measure_inference(loaded, requested_prefill, requested_decode);
        have_cpu = true;
    }

    bool have_quality = false;
    QualityReport quality;
    fs::path dataset_path;
    if (args.values.count("--dataset") != 0) {
        dataset_path = path_from_utf8(args.get("--dataset"));
        const std::size_t max_windows = static_cast<std::size_t>(
            std::max(0, int_arg(args, "--max-windows", 0)));
        quality = measure_quality(model_path, dataset_path, max_windows, "",
                                  args.get("--chat-format") == "user-assistant");
        have_quality = true;
    }

    auto metrics_json = [](const BenchMetrics& m) {
        char buffer[256];
        std::snprintf(buffer, sizeof(buffer),
                      "{\"prefill_tokens\":%d,\"prefill_seconds\":%.6f,"
                      "\"prefill_tokens_per_second\":%.3f,\"decode_tokens\":%d,"
                      "\"decode_seconds\":%.6f,\"decode_tokens_per_second\":%.3f}",
                      m.prefill_tokens, m.prefill_seconds, m.prefill_rate, m.decode_tokens,
                      m.decode_seconds, m.decode_rate);
        return std::string(buffer);
    };
    auto metrics_line = [](const char* label, const BenchMetrics& m) {
        char buffer[256];
        std::snprintf(buffer, sizeof(buffer),
                      "%-14s : prefill %d tok in %s (%.2f tok/s), decode %d tok in %s (%.2f tok/s)",
                      label, m.prefill_tokens, format_duration(m.prefill_seconds).c_str(),
                      m.prefill_rate, m.decode_tokens, format_duration(m.decode_seconds).c_str(),
                      m.decode_rate);
        return std::string(buffer);
    };

    if (args.flag("--json")) {
        std::printf("{\"model\":%s,\"params\":%d,\"file_bytes\":%llu,\"weight_bytes\":%llu,"
                    "\"training_memory_bytes\":%llu,\"threads\":%d,\"cpu\":%s,\"gpu\":%s,"
                    "\"quality\":",
                    json_string(path_to_utf8(model_path)).c_str(),
                    static_cast<int>(config.parameter_count()),
                    static_cast<unsigned long long>(file_bytes),
                    static_cast<unsigned long long>(weight_bytes),
                    static_cast<unsigned long long>(training_bytes), ops::thread_count(),
                    have_cpu ? metrics_json(cpu_metrics).c_str() : "null",
                    have_gpu ? metrics_json(gpu_metrics).c_str() : "null");
        if (have_quality) {
            const double perplexity = quality.loss < 700.0
                                          ? std::exp(quality.loss)
                                          : std::numeric_limits<double>::infinity();
            std::printf("{\"dataset\":%s,\"windows\":%zu,\"target_tokens\":%llu,"
                        "\"loss\":%.6f,\"perplexity\":%.6f}}\n",
                        json_string(path_to_utf8(dataset_path)).c_str(), quality.windows,
                        static_cast<unsigned long long>(quality.tokens), quality.loss,
                        perplexity);
        } else {
            std::printf("null}\n");
        }
        return 0;
    }

    std::printf("Model          : %s\n", path_to_utf8(model_path).c_str());
    std::printf("Parameters     : %d\n", static_cast<int>(config.parameter_count()));
    std::printf("File size      : %s\n", format_bytes(file_bytes).c_str());
    std::printf("Weights (F32)  : %s\n", format_bytes(weight_bytes).c_str());
    std::printf("Training memory: %s\n", format_bytes(training_bytes).c_str());
    std::printf("Threads        : %d\n", ops::thread_count());
    if (have_quality) {
        const double perplexity = quality.loss < 700.0
                                      ? std::exp(quality.loss)
                                      : std::numeric_limits<double>::infinity();
        std::printf("Dataset        : %s\n", path_to_utf8(dataset_path).c_str());
        std::printf("Quality        : loss %.6f, perplexity %.6f (%zu windows, %llu targets)\n",
                    quality.loss, perplexity, quality.windows,
                    static_cast<unsigned long long>(quality.tokens));
    }
    if (have_cpu) std::printf("%s\n", metrics_line("CPU", cpu_metrics).c_str());
    if (have_gpu) {
        std::printf("%s\n", metrics_line("GPU", gpu_metrics).c_str());
    } else {
        std::printf("GPU            : unavailable (%s)\n", gpu_error.c_str());
    }
    return 0;
}

std::uint16_t float_to_half_bits(float value) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const std::uint32_t sign = (bits >> 16) & 0x8000u;
    const std::int32_t exponent = static_cast<std::int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
    std::uint32_t mantissa = bits & 0x7FFFFFu;
    if (exponent <= 0) {
        if (exponent < -10) return static_cast<std::uint16_t>(sign);
        mantissa |= 0x800000u;
        const int shift = 14 - exponent;
        std::uint32_t rounded = mantissa >> shift;
        const std::uint32_t remainder = mantissa & ((1u << shift) - 1u);
        if (remainder > (1u << (shift - 1))) ++rounded;
        return static_cast<std::uint16_t>(sign | rounded);
    }
    if (exponent >= 31) return static_cast<std::uint16_t>(sign | 0x7C00u);
    std::uint32_t rounded = mantissa >> 13;
    const std::uint32_t remainder = mantissa & 0x1FFFu;
    if (remainder > 0x1000u) ++rounded;
    if (rounded == 0x400u) {
        rounded = 0;
        if (exponent + 1 >= 31) return static_cast<std::uint16_t>(sign | 0x7C00u);
        return static_cast<std::uint16_t>(sign | (static_cast<std::uint32_t>(exponent + 1) << 10));
    }
    return static_cast<std::uint16_t>(sign | (static_cast<std::uint32_t>(exponent) << 10) | rounded);
}

std::vector<std::uint8_t> quantize_tensor(const std::vector<float>& values, DType dtype) {
    const std::size_t blocks = (values.size() + 31) / 32;
    const std::size_t block_bytes = dtype == DType::Q8_0 ? 34 : 18;
    std::vector<std::uint8_t> output(blocks * block_bytes, 0);
    for (std::size_t block = 0; block < blocks; ++block) {
        const std::size_t start = block * 32;
        const std::size_t end = std::min(start + 32, values.size());
        float max_abs = 0.0f;
        for (std::size_t i = start; i < end; ++i) max_abs = std::max(max_abs, std::abs(values[i]));
        const float divisor = dtype == DType::Q8_0 ? 127.0f : 7.0f;
        const float scale = max_abs > 0.0f ? max_abs / divisor : 0.0f;
        const std::uint16_t scale_bits = float_to_half_bits(scale);
        std::uint8_t* block_data = output.data() + block * block_bytes;
        std::memcpy(block_data, &scale_bits, sizeof(scale_bits));
        if (dtype == DType::Q8_0) {
            auto* q = reinterpret_cast<std::int8_t*>(block_data + sizeof(scale_bits));
            for (std::size_t i = start; i < end; ++i) {
                const long quantized = scale > 0.0f ? std::lround(values[i] / scale) : 0;
                q[i - start] = static_cast<std::int8_t>(std::clamp<long>(quantized, -127, 127));
            }
        } else {
            for (std::size_t i = start; i < end; i += 2) {
                const auto pack = [&](std::size_t index) -> std::uint8_t {
                    if (index >= end) return 0;
                    const long quantized = scale > 0.0f ? std::lround(values[index] / scale) : 0;
                    const long clamped = std::clamp<long>(quantized, -8, 7);
                    return static_cast<std::uint8_t>(clamped & 0x0F);
                };
                block_data[2 + (i - start) / 2] =
                    static_cast<std::uint8_t>(pack(i) | (pack(i + 1) << 4));
            }
        }
    }
    return output;
}

int command_quantize(const ParsedArgs& args) {
    if (args.positional.size() < 2) {
        throw Error("usage: cls quantize <input.cls> --output <output.cls> [--dtype q8_0|q4_0]");
    }
    const fs::path input_path = path_from_utf8(args.positional[1]);
    const fs::path output_path = path_from_utf8(args.require("--output"));
    const std::string dtype_text = args.get("--dtype", "q8_0");
    DType target_dtype;
    if (!dtype_from_name(dtype_text.c_str(), target_dtype) ||
        (target_dtype != DType::Q8_0 && target_dtype != DType::Q4_0)) {
        throw Error("--dtype must be q8_0 or q4_0");
    }
    const std::uint64_t min_elements = u64_arg(args, "--min-elements", 64);
    ModelFile model = ModelFile::open(input_path, VerifyMode::Full);
    ModelWriter writer;
    writer.set_metadata(model.metadata());
    writer.set_tokenizer(model.tokenizer_section());
    std::uint64_t quantized_count = 0;
    std::uint64_t original_bytes = 0;
    std::uint64_t quantized_bytes = 0;
    for (const auto& tensor : model.tensors()) {
        original_bytes += tensor.size;
        if (tensor.shape.size() >= 2 && tensor.element_count() >= min_elements) {
            const std::vector<float> values = model.tensor_as_f32(tensor.name);
            const std::vector<std::uint8_t> bytes = quantize_tensor(values, target_dtype);
            writer.add_tensor(tensor.name, target_dtype, tensor.shape, bytes.data(), bytes.size());
            quantized_bytes += bytes.size();
            ++quantized_count;
        } else {
            writer.add_tensor(tensor.name, tensor.dtype, tensor.shape, tensor.data, tensor.size);
            quantized_bytes += tensor.size;
        }
    }
    for (const auto& expert : model.experts()) writer.add_expert(expert);
    std::map<std::string, std::string> metadata = model.metadata();
    metadata["quantization.dtype"] = dtype_name(target_dtype);
    metadata["quantization.source"] = path_to_utf8(input_path);
    writer.set_metadata(std::move(metadata));
    if (!output_path.parent_path().empty()) fs::create_directories(output_path.parent_path());
    writer.save(output_path);
    log_info("Quantize:Done", "tensors={} dtype={} original={} quantized={} output={}",
             quantized_count, dtype_name(target_dtype), format_bytes(original_bytes),
             format_bytes(quantized_bytes), path_to_utf8(output_path));
    return 0;
}

int command_registry(const ParsedArgs& args) {
    if (args.positional.size() < 2) {
        throw Error("usage: cls registry <list|add|remove> [model.cls] [--alias <name>] [--registry <file>]");
    }
    const std::string action = args.positional[1];
    const fs::path registry_path = path_from_utf8(args.get("--registry", "models/registry.tsv"));
    using Entry = std::pair<std::string, std::string>;
    std::vector<Entry> entries;
    if (fs::exists(registry_path)) {
        std::ifstream input(registry_path, std::ios::binary);
        if (!input) throw Error("cannot read registry: " + path_to_utf8(registry_path));
        std::string line;
        while (std::getline(input, line)) {
            if (line.empty()) continue;
            const auto separator = line.find('\t');
            if (separator == std::string::npos) throw Error("invalid model registry entry");
            entries.emplace_back(line.substr(0, separator), line.substr(separator + 1));
        }
    }
    if (action == "list") {
        if (entries.empty()) {
            std::printf("No models registered in %s\n", path_to_utf8(registry_path).c_str());
            return 0;
        }
        for (const auto& [alias, stored_path] : entries) {
            const fs::path model_path = path_from_utf8(stored_path);
            std::error_code ec;
            const auto bytes = fs::file_size(model_path, ec);
            std::printf("%-20s %-8s %s\n", alias.c_str(),
                        ec ? "missing" : format_bytes(bytes).c_str(), stored_path.c_str());
        }
        return 0;
    }
    if (action == "add") {
        if (args.positional.size() < 3) throw Error("usage: cls registry add <model.cls> --alias <name>");
        const std::string alias = args.require("--alias");
        if (alias.empty() || alias.find_first_of("\t\r\n") != std::string::npos) {
            throw Error("registry alias must be non-empty and contain no tabs or newlines");
        }
        const fs::path model_path = fs::absolute(path_from_utf8(args.positional[2])).lexically_normal();
        ModelFile checked = ModelFile::open(model_path, VerifyMode::Full);
        (void)checked;
        const auto existing = std::find_if(entries.begin(), entries.end(),
                                           [&](const Entry& entry) { return entry.first == alias; });
        if (existing != entries.end()) throw Error("registry alias already exists: " + alias);
        entries.emplace_back(alias, path_to_utf8(model_path));
    } else if (action == "remove") {
        const std::string alias = args.require("--alias");
        const auto old_size = entries.size();
        entries.erase(std::remove_if(entries.begin(), entries.end(),
                                     [&](const Entry& entry) { return entry.first == alias; }),
                      entries.end());
        if (entries.size() == old_size) throw Error("registry alias not found: " + alias);
    } else {
        throw Error("unknown registry action '" + action + "' (expected list, add or remove)");
    }
    if (!registry_path.parent_path().empty()) fs::create_directories(registry_path.parent_path());
    std::ofstream output(registry_path, std::ios::binary | std::ios::trunc);
    if (!output) throw Error("cannot write registry: " + path_to_utf8(registry_path));
    for (const auto& [alias, stored_path] : entries) output << alias << '\t' << stored_path << '\n';
    if (!output) throw Error("failed while writing registry");
    std::printf("Registry updated: %s (%zu model(s))\n",
                path_to_utf8(registry_path).c_str(), entries.size());
    return 0;
}

int command_diff(const ParsedArgs& args) {
    if (args.positional.size() < 3) throw Error("usage: cls diff <old.cls> <new.cls>");
    ModelFile old_model = ModelFile::open(path_from_utf8(args.positional[1]), VerifyMode::Full);
    ModelFile new_model = ModelFile::open(path_from_utf8(args.positional[2]), VerifyMode::Full);

    int differences = 0;
    for (const auto& [key, value] : old_model.metadata()) {
        const auto it = new_model.metadata().find(key);
        if (it == new_model.metadata().end() || it->second != value) {
            std::printf("metadata  %-24s %s -> %s\n", key.c_str(), value.c_str(),
                        it == new_model.metadata().end() ? "<missing>" : it->second.c_str());
            ++differences;
        }
    }
    for (const auto& [key, value] : new_model.metadata()) {
        if (!old_model.metadata().count(key)) {
            std::printf("metadata  %-24s <missing> -> %s\n", key.c_str(), value.c_str());
            ++differences;
        }
    }
    for (const auto& old_tensor : old_model.tensors()) {
        const TensorInfo* new_tensor = new_model.find_tensor(old_tensor.name);
        if (!new_tensor) {
            std::printf("tensor    %-24s removed\n", old_tensor.name.c_str());
            ++differences;
        } else if (new_tensor->hash != old_tensor.hash || new_tensor->shape != old_tensor.shape) {
            std::printf("tensor    %-24s %s -> %s\n", old_tensor.name.c_str(),
                        hex_u64(old_tensor.hash).c_str(), hex_u64(new_tensor->hash).c_str());
            ++differences;
        }
    }
    for (const auto& new_tensor : new_model.tensors()) {
        if (!old_model.find_tensor(new_tensor.name)) {
            std::printf("tensor    %-24s added\n", new_tensor.name.c_str());
            ++differences;
        }
    }
    if (differences == 0) {
        std::printf("models are identical\n");
    } else {
        std::printf("%d difference(s)\n", differences);
    }
    return differences == 0 ? 0 : 1;
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::vector<std::string> raw_args;
        for (int i = 1; i < argc; ++i) raw_args.emplace_back(argv[i]);
        ParsedArgs args = parse_args(raw_args);
        Runtime::get().configure_from_environment();
        apply_global_options(args);
        if (args.flag("--version")) {
            print_version();
            return 0;
        }
        if (args.flag("--help") || args.positional.empty()) {
            print_help();
            return args.positional.empty() && !args.flag("--help") ? 2 : 0;
        }
        const std::string command = args.positional[0];
        log_info(kRuntimeService, "CLS {} ({})", kVersion,
#if defined(NDEBUG)
                 "release"
#else
                 "debug"
#endif
        );
        if (command == "doctor") return command_doctor(args);
        if (command == "inspect") return command_inspect(args);
        if (command == "tokenize") return command_tokenize(args);
        if (command == "detokenize") return command_detokenize(args);
        if (command == "run") return command_run(args);
        if (command == "train") return command_train(args);
        if (command == "learn") return command_learn(args);
        if (command == "benchmark") return command_benchmark(args);
        if (command == "bench") return command_bench(args);
        if (command == "eval") return command_eval(args);
        if (command == "quantize") return command_quantize(args);
        if (command == "registry") return command_registry(args);
        if (command == "diff") return command_diff(args);
        throw Error("unknown command '" + command + "' (run 'cls --help')");
    } catch (const std::exception& error) {
        log_error("Core:Error", "{}", error.what());
        return 1;
    }
}
