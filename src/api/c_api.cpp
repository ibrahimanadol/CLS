#include "cls/libcls.h"

#include "cls/bpe.hpp"
#include "cls/cls3.hpp"
#include "cls/log.hpp"
#include "cls/runtime.hpp"
#include "cls/sampler.hpp"
#include "cls/transformer.hpp"
#include "cls/util.hpp"
#include "cls/version.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <set>
#include <string>
#include <vector>

namespace fs = std::filesystem;

using namespace cls;

struct cls_runtime {
    std::mutex mutex;
    cls_log_callback callback = nullptr;
    void* user = nullptr;
    std::vector<std::string> services;
};

struct cls_model {
    cls_runtime* runtime = nullptr;
    std::string path;
    ModelFile file;
    BpeTokenizer tokenizer;
    Transformer transformer;
    std::mutex mutex;
};

struct cls_context {
    cls_model* model = nullptr;
    std::uint32_t context_length = 0;
};

struct cls_session {
    cls_context* context = nullptr;
    SamplerConfig sampler;
    std::vector<int> history;
    std::atomic<bool> cancelled{false};
};

struct cls_trainer {
    cls_runtime* runtime = nullptr;
    std::string dataset;
    std::string output;
    std::string arch;
    std::string name;
    std::string resume;
    std::string checkpoint_dir;
    std::uint32_t vocab = 4096;
    std::uint32_t context = 256;
    std::uint32_t embd = 256;
    std::uint32_t heads = 4;
    std::uint32_t layers = 4;
    std::uint32_t ffn = 1024;
    int epochs = 10;
    int batch = 8;
    float learning_rate = 3e-4f;
    float weight_decay = 0.01f;
    float grad_clip = 1.0f;
    float eval_split = 0.05f;
    std::uint64_t seed = 42;
    std::uint32_t min_frequency = 2;
    std::uint32_t stride = 0;
    int checkpoint_every = 1;
    int threads = 1;
    BpeTokenizer tokenizer;
    Transformer model;
    bool has_model = false;
};

namespace {

std::mutex g_runtime_mutex;
std::vector<cls_runtime*> g_runtimes;
std::once_flag g_sink_once;

void set_error(char* error, std::size_t capacity, const std::string& message) {
    if (!error || capacity == 0) return;
    std::snprintf(error, capacity, "%s", message.c_str());
}

int fail(char* error, std::size_t capacity, int status, const std::string& message) {
    set_error(error, capacity, message);
    return status;
}

template <typename T>
bool valid_struct(const T* value) {
    return value && value->struct_size >= sizeof(T);
}

void copy_cstr(char* target, std::size_t capacity, const std::string& value) {
    if (!target || capacity == 0) return;
    std::snprintf(target, capacity, "%s", value.c_str());
}

void install_log_sink() {
    std::call_once(g_sink_once, [] {
        Log::get().add_sink([](const LogRecord& record) {
            std::lock_guard<std::mutex> lock(g_runtime_mutex);
            for (cls_runtime* runtime : g_runtimes) {
                if (!runtime->callback) continue;
                cls_log_record c_record{};
                c_record.struct_size = sizeof(c_record);
                c_record.level = static_cast<int>(record.level);
                c_record.service = record.service.c_str();
                c_record.message = record.message.c_str();
                runtime->callback(&c_record, runtime->user);
            }
        });
    });
}

std::vector<std::string> collect_dataset_files(const fs::path& path) {
    static const std::set<std::string> kExtensions = {".txt", ".md", ".markdown", ".jsonl", ".json", ".csv"};
    std::vector<std::string> files;
    std::error_code ec;
    if (fs::is_regular_file(path, ec)) {
        files.push_back(path_to_utf8(path));
    } else if (fs::is_directory(path, ec)) {
        for (fs::recursive_directory_iterator it(path, fs::directory_options::skip_permission_denied, ec), end;
             it != end; it.increment(ec)) {
            if (ec) break;
            if (!it->is_regular_file(ec)) continue;
            if (kExtensions.count(to_lower(path_to_utf8(it->path().extension())))) {
                files.push_back(path_to_utf8(it->path()));
            }
        }
    } else {
        throw Error("dataset path does not exist: " + path_to_utf8(path));
    }
    std::sort(files.begin(), files.end());
    return files;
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

std::vector<std::vector<int>> build_file_windows(const std::vector<std::string>& files,
                                                 const BpeTokenizer& tokenizer,
                                                 std::size_t context, std::size_t stride) {
    std::vector<std::vector<int>> windows;
    for (const auto& file : files) {
        std::vector<int> ids;
        ids.push_back(static_cast<int>(BpeTokenizer::kBosId));
        const auto encoded = to_int_ids(tokenizer.encode(read_text_file(path_from_utf8(file))));
        ids.insert(ids.end(), encoded.begin(), encoded.end());
        ids.push_back(static_cast<int>(BpeTokenizer::kEosId));
        auto file_windows = build_windows(ids, context, stride);
        windows.insert(windows.end(), std::make_move_iterator(file_windows.begin()),
                       std::make_move_iterator(file_windows.end()));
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
    return base * (0.1f + 0.9f * 0.5f * (1.0f + std::cos(3.14159265358979323846f * progress)));
}

std::string option_string(const char* value, const std::string& fallback = {}) {
    return value ? std::string(value) : fallback;
}

void save_model_file(const fs::path& path, const Transformer& model, const BpeTokenizer& tokenizer,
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

} // namespace

extern "C" {

const char* cls_version(void) { return kVersion; }
std::uint32_t cls_abi_version(void) { return kAbiVersion; }

const char* cls_status_string(int status) {
    switch (status) {
    case CLS_OK: return "ok";
    case CLS_ERR_INVALID: return "invalid argument";
    case CLS_ERR_IO: return "io error";
    case CLS_ERR_FORMAT: return "format error";
    case CLS_ERR_STATE: return "invalid state";
    case CLS_ERR_CANCELLED: return "cancelled";
    case CLS_ERR_INTERNAL: return "internal error";
    default: return "unknown status";
    }
}

cls_runtime* cls_runtime_create(const cls_runtime_options* options, char* error, std::size_t error_capacity) {
    try {
        install_log_sink();
        if (options && options->struct_size < sizeof(cls_runtime_options)) {
            set_error(error, error_capacity, "invalid cls_runtime_options.struct_size");
            return nullptr;
        }
        auto runtime = std::make_unique<cls_runtime>();
        LogLevel level = LogLevel::Info;
        bool json = false;
        if (options) {
            if (options->log_level >= 0 && options->log_level <= 4) {
                level = static_cast<LogLevel>(options->log_level);
            }
            json = options->json_logs != 0;
        }
        Runtime::get().configure_logging(level, json);
        {
            std::lock_guard<std::mutex> lock(g_runtime_mutex);
            g_runtimes.push_back(runtime.get());
        }
        return runtime.release();
    } catch (const std::exception& error_value) {
        set_error(error, error_capacity, error_value.what());
        return nullptr;
    }
}

void cls_runtime_destroy(cls_runtime* runtime) {
    if (!runtime) return;
    {
        std::lock_guard<std::mutex> lock(g_runtime_mutex);
        g_runtimes.erase(std::remove(g_runtimes.begin(), g_runtimes.end(), runtime), g_runtimes.end());
    }
    for (const auto& service : runtime->services) Runtime::get().services().unsubscribe(service);
    delete runtime;
}

int cls_runtime_capabilities(cls_runtime* runtime, cls_capabilities* capabilities) {
    if (!runtime || !valid_struct(capabilities)) return CLS_ERR_INVALID;
    try {
        const Capabilities& caps = Runtime::get().capabilities();
        std::memset(capabilities, 0, sizeof(*capabilities));
        capabilities->struct_size = sizeof(*capabilities);
        copy_cstr(capabilities->platform, sizeof(capabilities->platform), caps.platform);
        copy_cstr(capabilities->compiler, sizeof(capabilities->compiler), caps.compiler);
        copy_cstr(capabilities->cpu_brand, sizeof(capabilities->cpu_brand), caps.cpu.brand);
        copy_cstr(capabilities->gpu_name, sizeof(capabilities->gpu_name), caps.gpu.name);
        copy_cstr(capabilities->gpu_backend, sizeof(capabilities->gpu_backend), caps.gpu.backend);
        capabilities->logical_cores = caps.cpu.logical_cores;
        capabilities->sse2 = caps.cpu.sse2;
        capabilities->avx = caps.cpu.avx;
        capabilities->avx2 = caps.cpu.avx2;
        capabilities->fma = caps.cpu.fma;
        capabilities->avx512f = caps.cpu.avx512f;
        capabilities->gpu_available = caps.gpu.available;
        capabilities->vram_bytes = caps.gpu.vram_bytes;
        return CLS_OK;
    } catch (const std::exception& error) {
        return fail(nullptr, 0, CLS_ERR_INTERNAL, error.what());
    }
}

void cls_runtime_set_log_callback(cls_runtime* runtime, cls_log_callback callback, void* user) {
    if (!runtime) return;
    std::lock_guard<std::mutex> lock(runtime->mutex);
    runtime->callback = callback;
    runtime->user = user;
}

int cls_runtime_register_service(cls_runtime* runtime, const char* name,
                                 cls_service_callback callback, void* user) {
    if (!runtime || !name || !*name || !callback) return CLS_ERR_INVALID;
    try {
        const std::string channel(name);
        Runtime::get().services().subscribe(channel, [callback, user](std::string_view service,
                                                                      std::string_view payload) {
            const std::string service_text(service);
            const std::string payload_text(payload);
            callback(service_text.c_str(), payload_text.c_str(), user);
        });
        std::lock_guard<std::mutex> lock(runtime->mutex);
        runtime->services.push_back(channel);
        return CLS_OK;
    } catch (const std::exception& error) {
        return fail(nullptr, 0, CLS_ERR_INTERNAL, error.what());
    }
}

cls_model* cls_model_load(cls_runtime* runtime, const char* path, const cls_load_options* options,
                          char* error, std::size_t error_capacity) {
    if (!runtime || !path || !*path) {
        set_error(error, error_capacity, "runtime and path are required");
        return nullptr;
    }
    try {
        if (options && options->struct_size < sizeof(cls_load_options)) {
            set_error(error, error_capacity, "invalid cls_load_options.struct_size");
            return nullptr;
        }
        VerifyMode verify = VerifyMode::Header;
        if (options) {
            if (options->verify_mode == CLS_VERIFY_NONE) verify = VerifyMode::None;
            else if (options->verify_mode == CLS_VERIFY_HEADER) verify = VerifyMode::Header;
            else if (options->verify_mode == CLS_VERIFY_FULL) verify = VerifyMode::Full;
            else {
                set_error(error, error_capacity, "invalid verify mode");
                return nullptr;
            }
            if (options->backend == CLS_BACKEND_GPU) {
                set_error(error, error_capacity,
                          "GPU model execution is not available in this build; use CLS_BACKEND_CPU "
                          "or CLS_BACKEND_AUTO");
                return nullptr;
            }
            if (options->backend != CLS_BACKEND_AUTO && options->backend != CLS_BACKEND_CPU) {
                set_error(error, error_capacity, "invalid backend value");
                return nullptr;
            }
        }
        auto model = std::make_unique<cls_model>();
        model->runtime = runtime;
        model->path = path;
        log_info("Core:Loader", "loading {}", model->path);
        model->file = ModelFile::open(path_from_utf8(model->path), verify);
        const std::string arch = model->file.metadata_value("arch");
        if (arch != "transformer") {
            throw Error("model is not a transformer model (arch=" + (arch.empty() ? "<missing>" : arch) + ")");
        }
        if (model->file.tokenizer_section().empty()) throw Error("model does not contain a tokenizer");
        model->tokenizer = BpeTokenizer::deserialize(model->file.tokenizer_section().data(),
                                                     model->file.tokenizer_section().size());
        model->transformer = Transformer::load(model->file);
        return model.release();
    } catch (const std::exception& error_value) {
        set_error(error, error_capacity, error_value.what());
        return nullptr;
    }
}

void cls_model_destroy(cls_model* model) { delete model; }

int cls_model_info_get(cls_model* model, cls_model_info* info) {
    if (!model || !valid_struct(info)) return CLS_ERR_INVALID;
    std::memset(info, 0, sizeof(*info));
    info->struct_size = sizeof(*info);
    copy_cstr(info->path, sizeof(info->path), model->path);
    copy_cstr(info->arch, sizeof(info->arch), model->file.metadata_value("arch"));
    copy_cstr(info->tokenizer, sizeof(info->tokenizer), model->file.metadata_value("tokenizer"));
    const auto& config = model->transformer.config();
    info->vocab = config.vocab;
    info->context = config.context;
    info->embd = config.embd;
    info->heads = config.heads;
    info->layers = config.layers;
    info->ffn = config.ffn;
    info->parameters = config.parameter_count();
    info->tensors = model->file.tensors().size();
    info->experts = model->file.experts().size();
    info->file_size = model->file.file_size();
    return CLS_OK;
}

int cls_model_tokenize(cls_model* model, const char* text, int32_t* ids, std::size_t capacity,
                       std::size_t* out_count, char* error, std::size_t error_capacity) {
    if (!model || !text || !out_count) return fail(error, error_capacity, CLS_ERR_INVALID, "invalid arguments");
    try {
        const auto encoded = model->tokenizer.encode(text);
        *out_count = encoded.size();
        if (!ids) return CLS_OK;
        if (capacity < encoded.size()) {
            return fail(error, error_capacity, CLS_ERR_INVALID, "token output buffer is too small");
        }
        for (std::size_t i = 0; i < encoded.size(); ++i) {
            if (encoded[i] > 0x7FFFFFFFu) throw Error("token id exceeds int32 range");
            ids[i] = static_cast<int32_t>(encoded[i]);
        }
        return CLS_OK;
    } catch (const std::exception& error_value) {
        return fail(error, error_capacity, CLS_ERR_INTERNAL, error_value.what());
    }
}

int cls_model_detokenize(cls_model* model, const int32_t* ids, std::size_t count,
                         char* out, std::size_t capacity, std::size_t* out_size,
                         char* error, std::size_t error_capacity) {
    if (!model || !out_size) return fail(error, error_capacity, CLS_ERR_INVALID, "invalid arguments");
    try {
        std::vector<std::uint32_t> token_ids;
        token_ids.reserve(count);
        for (std::size_t i = 0; i < count; ++i) {
            if (ids[i] < 0 || static_cast<std::uint32_t>(ids[i]) >= model->tokenizer.vocab_size()) {
                return fail(error, error_capacity, CLS_ERR_INVALID, "token id out of range");
            }
            token_ids.push_back(static_cast<std::uint32_t>(ids[i]));
        }
        const std::string text = model->tokenizer.decode(token_ids);
        *out_size = text.size();
        if (!out) return CLS_OK;
        if (capacity < text.size()) {
            return fail(error, error_capacity, CLS_ERR_INVALID, "text output buffer is too small");
        }
        std::memcpy(out, text.data(), text.size());
        return CLS_OK;
    } catch (const std::exception& error_value) {
        return fail(error, error_capacity, CLS_ERR_INTERNAL, error_value.what());
    }
}

cls_context* cls_context_create(cls_model* model, const cls_context_options* options,
                                char* error, std::size_t error_capacity) {
    if (!model) {
        set_error(error, error_capacity, "model is required");
        return nullptr;
    }
    if (options && options->struct_size < sizeof(cls_context_options)) {
        set_error(error, error_capacity, "invalid cls_context_options.struct_size");
        return nullptr;
    }
    auto context = std::make_unique<cls_context>();
    context->model = model;
    const std::uint32_t model_context = model->transformer.config().context;
    context->context_length = options && options->max_context > 0 ? options->max_context : model_context;
    if (context->context_length == 0) context->context_length = model_context;
    if (context->context_length > model_context) context->context_length = model_context;
    log_debug("Core:Context", "max_context={} model_context={}", context->context_length, model_context);
    return context.release();
}

void cls_context_destroy(cls_context* context) { delete context; }
std::uint32_t cls_context_length(cls_context* context) { return context ? context->context_length : 0; }

cls_session* cls_session_create(cls_context* context, const cls_session_options* options,
                                char* error, std::size_t error_capacity) {
    if (!context) {
        set_error(error, error_capacity, "context is required");
        return nullptr;
    }
    if (options && options->struct_size < sizeof(cls_session_options)) {
        set_error(error, error_capacity, "invalid cls_session_options.struct_size");
        return nullptr;
    }
    auto session = std::make_unique<cls_session>();
    session->context = context;
    if (options) {
        if (options->temperature > 0.0f) session->sampler.temperature = options->temperature;
        if (options->top_k != 0) session->sampler.top_k = options->top_k;
        if (options->top_p > 0.0f) session->sampler.top_p = options->top_p;
        if (options->min_p > 0.0f) session->sampler.min_p = options->min_p;
        if (options->repetition_penalty > 0.0f) session->sampler.repetition_penalty = options->repetition_penalty;
        if (options->seed != 0) session->sampler.seed = options->seed;
    }
    session->history.push_back(static_cast<int>(BpeTokenizer::kBosId));
    return session.release();
}

void cls_session_destroy(cls_session* session) { delete session; }

int cls_session_reset(cls_session* session, char* error, std::size_t error_capacity) {
    if (!session) return fail(error, error_capacity, CLS_ERR_INVALID, "session is required");
    session->history.assign(1, static_cast<int>(BpeTokenizer::kBosId));
    session->cancelled = false;
    return CLS_OK;
}

int cls_session_cancel(cls_session* session) {
    if (!session) return CLS_ERR_INVALID;
    session->cancelled = true;
    return CLS_OK;
}

std::size_t cls_session_token_count(cls_session* session) { return session ? session->history.size() : 0; }

int cls_session_generate(cls_session* session, const cls_generate_options* options,
                         cls_token_callback callback, void* user,
                         char* error, std::size_t error_capacity) {
    if (!session) return fail(error, error_capacity, CLS_ERR_INVALID, "session is required");
    if (options && options->struct_size < sizeof(cls_generate_options)) {
        return fail(error, error_capacity, CLS_ERR_INVALID, "invalid cls_generate_options.struct_size");
    }
    try {
        cls_context* context = session->context;
        cls_model* model = context->model;
        SamplerConfig sampler_config = session->sampler;
        int max_tokens = 256;
        if (options) {
            if (options->temperature > 0.0f) sampler_config.temperature = options->temperature;
            if (options->top_k != 0) sampler_config.top_k = options->top_k;
            if (options->top_p > 0.0f) sampler_config.top_p = options->top_p;
            if (options->min_p > 0.0f) sampler_config.min_p = options->min_p;
            if (options->repetition_penalty > 0.0f) sampler_config.repetition_penalty = options->repetition_penalty;
            if (options->seed != 0) sampler_config.seed = options->seed;
            if (options->max_tokens > 0) max_tokens = options->max_tokens;
        }

        session->cancelled = false;
        if (options && options->prompt) {
            session->history.assign(1, static_cast<int>(BpeTokenizer::kBosId));
            const auto prompt_ids = model->tokenizer.encode(options->prompt);
            for (const auto token : prompt_ids) session->history.push_back(static_cast<int>(token));
        }
        if (session->history.empty()) session->history.push_back(static_cast<int>(BpeTokenizer::kBosId));

        Sampler sampler(sampler_config);
        const int context_length = static_cast<int>(context->context_length);
        const int eos = static_cast<int>(BpeTokenizer::kEosId);
        int generated = 0;
        bool cancelled = false;
        for (int i = 0; i < max_tokens; ++i) {
            if (session->cancelled) {
                cancelled = true;
                break;
            }
            if (static_cast<int>(session->history.size()) > context_length) {
                session->history.erase(session->history.begin(),
                                       session->history.begin() +
                                           (static_cast<int>(session->history.size()) - context_length));
            }
            std::vector<float> logits;
            {
                std::lock_guard<std::mutex> lock(model->mutex);
                logits = model->transformer.logits(session->history);
            }
            const int token = sampler.pick(logits, session->history);
            if (token == eos) break;
            session->history.push_back(token);
            ++generated;
            if (callback) {
                const std::string text = model->tokenizer.token_text(static_cast<std::uint32_t>(token));
                cls_token_callback_info info{};
                info.struct_size = sizeof(info);
                info.bytes = text.data();
                info.length = text.size();
                info.token_id = token;
                info.flags = model->tokenizer.is_special(static_cast<std::uint32_t>(token)) ? 1 : 0;
                callback(&info, user);
            }
        }
        if (callback) {
            cls_token_callback_info info{};
            info.struct_size = sizeof(info);
            info.bytes = nullptr;
            info.length = 0;
            info.token_id = -1;
            info.flags = 2 | (cancelled ? 4 : 0);
            callback(&info, user);
        }
        if (cancelled) return CLS_ERR_CANCELLED;
        return generated;
    } catch (const std::exception& error_value) {
        return fail(error, error_capacity, CLS_ERR_INTERNAL, error_value.what());
    }
}

cls_trainer* cls_trainer_create(cls_runtime* runtime, const cls_train_options* options,
                                char* error, std::size_t error_capacity) {
    if (!runtime || !valid_struct(options)) {
        set_error(error, error_capacity, "runtime and valid cls_train_options are required");
        return nullptr;
    }
    try {
        auto trainer = std::make_unique<cls_trainer>();
        trainer->runtime = runtime;
        trainer->dataset = option_string(options->dataset);
        trainer->output = option_string(options->output);
        trainer->arch = option_string(options->arch, "transformer");
        trainer->name = option_string(options->name);
        trainer->resume = option_string(options->resume);
        trainer->checkpoint_dir = option_string(options->checkpoint_dir);
        if (trainer->dataset.empty()) throw Error("training dataset is required");
        if (trainer->output.empty()) throw Error("training output path is required");
        if (trainer->arch != "transformer") throw Error("unsupported architecture: " + trainer->arch);
        if (options->vocab > 0) trainer->vocab = std::max<std::uint32_t>(260, options->vocab);
        if (options->context > 0) trainer->context = std::max<std::uint32_t>(8, options->context);
        if (options->embd > 0) trainer->embd = options->embd;
        if (options->heads > 0) trainer->heads = options->heads;
        if (options->layers > 0) trainer->layers = options->layers;
        if (options->ffn > 0) trainer->ffn = options->ffn;
        else trainer->ffn = trainer->embd * 4;
        if (options->epochs > 0) trainer->epochs = options->epochs;
        if (options->batch > 0) trainer->batch = options->batch;
        if (options->learning_rate > 0.0f) trainer->learning_rate = options->learning_rate;
        if (options->weight_decay >= 0.0f) trainer->weight_decay = options->weight_decay;
        if (options->grad_clip >= 0.0f) trainer->grad_clip = options->grad_clip;
        if (options->eval_split >= 0.0f) trainer->eval_split = std::min(0.5f, options->eval_split);
        if (options->seed != 0) trainer->seed = options->seed;
        if (options->min_frequency > 0) trainer->min_frequency = options->min_frequency;
        trainer->stride = options->stride;
        if (options->checkpoint_every > 0) trainer->checkpoint_every = options->checkpoint_every;
        if (options->threads > 0) trainer->threads = options->threads;

        if (!trainer->resume.empty()) {
            ModelFile model_file = ModelFile::open(path_from_utf8(trainer->resume), VerifyMode::Full);
            if (model_file.metadata_value("arch") != "transformer") throw Error("resume model is not a transformer");
            if (model_file.tokenizer_section().empty()) throw Error("resume model has no tokenizer");
            trainer->tokenizer = BpeTokenizer::deserialize(model_file.tokenizer_section().data(),
                                                           model_file.tokenizer_section().size());
            trainer->model = Transformer::load(model_file);
            trainer->has_model = true;
        }
        return trainer.release();
    } catch (const std::exception& error_value) {
        set_error(error, error_capacity, error_value.what());
        return nullptr;
    }
}

void cls_trainer_destroy(cls_trainer* trainer) { delete trainer; }

int cls_trainer_run(cls_trainer* trainer, cls_train_callback callback, void* user,
                    char* error, std::size_t error_capacity) {
    if (!trainer) return fail(error, error_capacity, CLS_ERR_INVALID, "trainer is required");
    try {
        const fs::path dataset_path = path_from_utf8(trainer->dataset);
        const auto files = collect_dataset_files(dataset_path);
        if (files.empty()) throw Error("no training files found under " + trainer->dataset);
        std::vector<std::size_t> file_order(files.size());
        for (std::size_t i = 0; i < file_order.size(); ++i) file_order[i] = i;
        std::vector<bool> is_eval_file(files.size(), false);
        if (trainer->eval_split > 0.0f && files.size() > 1) {
            std::mt19937_64 split_rng(trainer->seed ^ 0x6a09e667f3bcc909ull);
            std::shuffle(file_order.begin(), file_order.end(), split_rng);
            const std::size_t eval_count = std::min(
                files.size() - 1,
                std::max<std::size_t>(1, static_cast<std::size_t>(files.size() * trainer->eval_split)));
            for (std::size_t i = 0; i < eval_count; ++i) is_eval_file[file_order[i]] = true;
        } else if (trainer->eval_split > 0.0f) {
            log_warn("Train:Data", "file-level evaluation requires at least two files; eval is disabled");
        }

        std::string corpus;
        std::uint64_t bytes = 0;
        for (std::size_t i = 0; i < files.size(); ++i) {
            const std::string text = read_text_file(path_from_utf8(files[i]));
            bytes += text.size();
            if (!is_eval_file[i]) {
                corpus += text;
                if (!text.empty() && text.back() != '\n') corpus += '\n';
            }
        }
        if (corpus.empty()) throw Error("training split is empty");
        if (!trainer->has_model) {
            trainer->tokenizer = BpeTokenizer::train(corpus, trainer->vocab, trainer->min_frequency);
            TransformerConfig config;
            config.vocab = trainer->tokenizer.vocab_size();
            config.context = trainer->context;
            config.embd = trainer->embd;
            config.heads = trainer->heads;
            config.layers = trainer->layers;
            config.ffn = trainer->ffn;
            config.validate();
            trainer->model = Transformer(config, trainer->seed);
            trainer->has_model = true;
        }
        std::vector<int> all_ids;
        std::vector<std::string> train_files;
        std::vector<std::string> eval_files;
        std::size_t train_file_count = 0;
        std::size_t eval_file_count = 0;
        for (std::size_t i = 0; i < files.size(); ++i) {
            const auto ids = to_int_ids(
                trainer->tokenizer.encode(read_text_file(path_from_utf8(files[i]))));
            all_ids.push_back(static_cast<int>(BpeTokenizer::kBosId));
            all_ids.insert(all_ids.end(), ids.begin(), ids.end());
            all_ids.push_back(static_cast<int>(BpeTokenizer::kEosId));
            (is_eval_file[i] ? eval_files : train_files).push_back(files[i]);
            if (is_eval_file[i]) ++eval_file_count;
            else ++train_file_count;
        }
        log_info("Train:Data", "files train={} eval={}", train_file_count, eval_file_count);
        const std::size_t stride = trainer->stride == 0
                                       ? std::max<std::size_t>(1, trainer->model.config().context / 2)
                                       : trainer->stride;
        auto train_windows = build_file_windows(train_files, trainer->tokenizer,
                                                trainer->model.config().context, stride);
        auto eval_windows = build_file_windows(eval_files, trainer->tokenizer,
                                               trainer->model.config().context,
                                               trainer->model.config().context);
        if (train_windows.empty()) throw Error("dataset is too small to build a training window");
        const auto target_count = [](const std::vector<std::vector<int>>& windows) {
            std::uint64_t count = 0;
            for (const auto& window : windows) {
                if (window.size() > 1) count += window.size() - 1;
            }
            return count;
        };
        const std::uint64_t train_target_tokens = target_count(train_windows);
        const std::uint64_t eval_target_tokens = target_count(eval_windows);
        log_info("Train:Data", "target_tokens train={} eval={} eval_strategy={}",
                 train_target_tokens, eval_target_tokens,
                 eval_windows.empty() ? "none" : "file");
        const int steps_per_epoch =
            static_cast<int>((train_windows.size() + static_cast<std::size_t>(trainer->batch) - 1) /
                             static_cast<std::size_t>(trainer->batch));
        const int total_steps = trainer->epochs * steps_per_epoch;
        const int warmup_steps = std::max(1, total_steps / 20);
        std::mt19937_64 rng(trainer->seed);
        std::vector<std::size_t> order(train_windows.size());
        for (std::size_t i = 0; i < order.size(); ++i) order[i] = i;
        int step = 0;
        std::uint64_t trained_tokens = 0;
        float last_loss = 0.0f;
        float eval_loss = 0.0f;
        for (int epoch = 1; epoch <= trainer->epochs; ++epoch) {
            std::shuffle(order.begin(), order.end(), rng);
            double epoch_loss_sum = 0.0;
            std::uint64_t epoch_target_tokens = 0;
            for (std::size_t offset = 0; offset < order.size();
                 offset += static_cast<std::size_t>(trainer->batch)) {
                std::vector<std::vector<int>> batch;
                std::uint64_t batch_target_tokens = 0;
                for (std::size_t j = offset;
                     j < order.size() && j < offset + static_cast<std::size_t>(trainer->batch); ++j) {
                    const auto& sequence = train_windows[order[j]];
                    batch.push_back(sequence);
                    const std::size_t targets = sequence.size() - 1;
                    batch_target_tokens += targets;
                    trained_tokens += targets;
                }
                ++step;
                const float lr = learning_rate_at(step, total_steps, warmup_steps, trainer->learning_rate);
                last_loss = trainer->model.train_batch(batch, lr, step, trainer->grad_clip,
                                                       trainer->weight_decay);
                epoch_loss_sum += static_cast<double>(last_loss) * batch_target_tokens;
                epoch_target_tokens += batch_target_tokens;
                if (callback) {
                    cls_train_progress progress{};
                    progress.struct_size = sizeof(progress);
                    progress.epoch = epoch;
                    progress.step = step;
                    progress.total_steps = total_steps;
                    progress.loss = last_loss;
                    progress.learning_rate = lr;
                    progress.tokens = trained_tokens;
                    callback(&progress, user);
                }
            }
            const float mean_loss = epoch_target_tokens
                                        ? static_cast<float>(epoch_loss_sum / epoch_target_tokens)
                                        : 0.0f;
            if (!eval_windows.empty()) eval_loss = trainer->model.evaluate(eval_windows);
            log_info("Train:Epoch", "epoch={}/{} loss={:.4f} eval_loss={:.4f}", epoch, trainer->epochs,
                     mean_loss, eval_loss);
            if (!trainer->checkpoint_dir.empty() && trainer->checkpoint_every > 0 &&
                epoch % trainer->checkpoint_every == 0) {
                const fs::path directory = path_from_utf8(trainer->checkpoint_dir);
                fs::create_directories(directory);
                const std::string checkpoint_name = trainer->name.empty()
                                                        ? path_to_utf8(path_from_utf8(trainer->output).stem())
                                                        : trainer->name;
                std::map<std::string, std::string> metadata = {
                    {"name", checkpoint_name + "-epoch-" + std::to_string(epoch)},
                    {"training.epoch", std::to_string(epoch)},
                    {"training.step", std::to_string(step)},
                    {"training.loss", std::to_string(last_loss)},
                    {"training.eval_loss", std::to_string(eval_loss)},
                };
                save_model_file(directory / ("epoch-" + std::to_string(epoch) + ".cls"), trainer->model,
                                trainer->tokenizer, std::move(metadata));
                save_model_file(directory / "last.cls", trainer->model, trainer->tokenizer,
                                {{"name", checkpoint_name + "-last"}, {"training.step", std::to_string(step)}});
            }
        }
        std::map<std::string, std::string> metadata = {
            {"name", trainer->name.empty() ? path_to_utf8(path_from_utf8(trainer->output).stem()) : trainer->name},
            {"training.files", std::to_string(files.size())},
            {"training.bytes", std::to_string(bytes)},
            {"training.tokens", std::to_string(all_ids.size())},
            {"training.train_targets", std::to_string(train_target_tokens)},
            {"training.eval_targets", std::to_string(eval_target_tokens)},
            {"training.eval_strategy", eval_windows.empty() ? "none" : "file"},
            {"training.train_files", std::to_string(train_file_count)},
            {"training.eval_files", std::to_string(eval_file_count)},
            {"training.train_windows", std::to_string(train_windows.size())},
            {"training.eval_windows", std::to_string(eval_windows.size())},
            {"training.epochs", std::to_string(trainer->epochs)},
            {"training.batch", std::to_string(trainer->batch)},
            {"training.lr", std::to_string(trainer->learning_rate)},
            {"training.seed", std::to_string(trainer->seed)},
            {"training.loss", std::to_string(last_loss)},
            {"training.eval_loss", std::to_string(eval_loss)},
            {"training.tokens_processed", std::to_string(trained_tokens)},
        };
        save_model_file(path_from_utf8(trainer->output), trainer->model, trainer->tokenizer,
                        std::move(metadata));
        return CLS_OK;
    } catch (const std::exception& error_value) {
        return fail(error, error_capacity, CLS_ERR_INTERNAL, error_value.what());
    }
}

int cls_trainer_save(cls_trainer* trainer, const char* path, char* error, std::size_t error_capacity) {
    if (!trainer || !trainer->has_model) return fail(error, error_capacity, CLS_ERR_STATE, "trainer has no model");
    try {
        const std::string target = path && *path ? path : trainer->output;
        if (target.empty()) return fail(error, error_capacity, CLS_ERR_INVALID, "output path is required");
        save_model_file(path_from_utf8(target), trainer->model, trainer->tokenizer,
                        {{"name", trainer->name.empty() ? path_to_utf8(path_from_utf8(target).stem()) : trainer->name}});
        return CLS_OK;
    } catch (const std::exception& error_value) {
        return fail(error, error_capacity, CLS_ERR_INTERNAL, error_value.what());
    }
}

} // extern "C"
