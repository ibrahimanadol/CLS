#ifndef CLS_LIBCLS_H
#define CLS_LIBCLS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(CLS_STATIC)
#  define CLS_API
#elif defined(_WIN32)
#  if defined(CLS_SDK_BUILD)
#    define CLS_API __declspec(dllexport)
#  else
#    define CLS_API __declspec(dllimport)
#  endif
#else
#  if defined(CLS_SDK_BUILD)
#    define CLS_API __attribute__((visibility("default")))
#  else
#    define CLS_API
#  endif
#endif

#define CLS_ABI_VERSION 1u

typedef enum cls_status {
    CLS_OK = 0,
    CLS_ERR_INVALID = -1,
    CLS_ERR_IO = -2,
    CLS_ERR_FORMAT = -3,
    CLS_ERR_STATE = -4,
    CLS_ERR_CANCELLED = -5,
    CLS_ERR_INTERNAL = -6
} cls_status;

typedef enum cls_log_level {
    CLS_LOG_ERROR = 0,
    CLS_LOG_WARN = 1,
    CLS_LOG_INFO = 2,
    CLS_LOG_DEBUG = 3,
    CLS_LOG_TRACE = 4
} cls_log_level;

typedef enum cls_verify_mode {
    CLS_VERIFY_NONE = 0,
    CLS_VERIFY_HEADER = 1,
    CLS_VERIFY_FULL = 2
} cls_verify_mode;

typedef enum cls_backend {
    CLS_BACKEND_AUTO = 0,
    CLS_BACKEND_CPU = 1,
    CLS_BACKEND_GPU = 2
} cls_backend;

typedef struct cls_log_record {
    size_t struct_size;
    int level;
    const char* service;
    const char* message;
} cls_log_record;

typedef void (*cls_log_callback)(const cls_log_record* record, void* user);
typedef void (*cls_service_callback)(const char* service, const char* payload, void* user);

typedef struct cls_token_callback_info {
    size_t struct_size;
    const char* bytes;
    size_t length;
    int32_t token_id;
    int32_t flags; /* bit 0: special token, bit 1: final callback, bit 2: cancelled */
} cls_token_callback_info;

typedef void (*cls_token_callback)(const cls_token_callback_info* info, void* user);

typedef struct cls_runtime_options {
    size_t struct_size;
    int log_level;
    int json_logs;
    int reserved;
} cls_runtime_options;

typedef struct cls_capabilities {
    size_t struct_size;
    char platform[32];
    char compiler[32];
    char cpu_brand[128];
    char gpu_name[256];
    char gpu_backend[32];
    int32_t logical_cores;
    int32_t sse2;
    int32_t avx;
    int32_t avx2;
    int32_t fma;
    int32_t avx512f;
    int32_t gpu_available;
    int32_t reserved;
    uint64_t vram_bytes;
} cls_capabilities;

typedef struct cls_load_options {
    size_t struct_size;
    int verify_mode;
    int backend;
    int reserved;
} cls_load_options;

typedef struct cls_model_info {
    size_t struct_size;
    char path[512];
    char arch[32];
    char tokenizer[32];
    uint32_t vocab;
    uint32_t context;
    uint32_t embd;
    uint32_t heads;
    uint32_t layers;
    uint32_t ffn;
    uint64_t parameters;
    uint64_t tensors;
    uint64_t experts;
    uint64_t file_size;
} cls_model_info;

typedef struct cls_context_options {
    size_t struct_size;
    uint32_t max_context;
    uint32_t reserved;
} cls_context_options;

typedef struct cls_session_options {
    size_t struct_size;
    float temperature;
    int32_t top_k;
    float top_p;
    float min_p;
    float repetition_penalty;
    uint64_t seed;
    int32_t reserved;
} cls_session_options;

typedef struct cls_generate_options {
    size_t struct_size;
    const char* prompt;      /* NULL continues the current session context */
    int32_t max_tokens;
    float temperature;
    int32_t top_k;
    float top_p;
    float min_p;
    float repetition_penalty;
    uint64_t seed;
    int32_t reserved;
} cls_generate_options;

typedef struct cls_train_options {
    size_t struct_size;
    const char* dataset;
    const char* output;
    const char* arch;
    const char* name;
    const char* resume;
    const char* checkpoint_dir;
    uint32_t vocab;
    uint32_t context;
    uint32_t embd;
    uint32_t heads;
    uint32_t layers;
    uint32_t ffn;
    int32_t epochs;
    int32_t batch;
    float learning_rate;
    float weight_decay;
    float grad_clip;
    float eval_split;
    uint64_t seed;
    uint32_t min_frequency;
    uint32_t stride;
    int32_t checkpoint_every;
    int32_t threads;
} cls_train_options;

typedef struct cls_train_progress {
    size_t struct_size;
    int32_t epoch;
    int32_t step;
    int32_t total_steps;
    float loss;
    float eval_loss;
    float learning_rate;
    uint64_t tokens;
} cls_train_progress;

typedef void (*cls_train_callback)(const cls_train_progress* progress, void* user);

typedef struct cls_runtime cls_runtime;
typedef struct cls_model cls_model;
typedef struct cls_context cls_context;
typedef struct cls_session cls_session;
typedef struct cls_trainer cls_trainer;

CLS_API const char* cls_version(void);
CLS_API uint32_t cls_abi_version(void);
CLS_API const char* cls_status_string(int status);

CLS_API cls_runtime* cls_runtime_create(const cls_runtime_options* options, char* error, size_t error_capacity);
CLS_API void cls_runtime_destroy(cls_runtime* runtime);
CLS_API int cls_runtime_capabilities(cls_runtime* runtime, cls_capabilities* capabilities);
CLS_API void cls_runtime_set_log_callback(cls_runtime* runtime, cls_log_callback callback, void* user);
CLS_API int cls_runtime_register_service(cls_runtime* runtime, const char* name,
                                         cls_service_callback callback, void* user);

CLS_API cls_model* cls_model_load(cls_runtime* runtime, const char* path,
                                  const cls_load_options* options, char* error, size_t error_capacity);
CLS_API void cls_model_destroy(cls_model* model);
CLS_API int cls_model_info_get(cls_model* model, cls_model_info* info);
CLS_API int cls_model_tokenize(cls_model* model, const char* text, int32_t* ids, size_t capacity,
                               size_t* out_count, char* error, size_t error_capacity);
CLS_API int cls_model_detokenize(cls_model* model, const int32_t* ids, size_t count,
                                 char* out, size_t capacity, size_t* out_size,
                                 char* error, size_t error_capacity);

CLS_API cls_context* cls_context_create(cls_model* model, const cls_context_options* options,
                                        char* error, size_t error_capacity);
CLS_API void cls_context_destroy(cls_context* context);
CLS_API uint32_t cls_context_length(cls_context* context);

CLS_API cls_session* cls_session_create(cls_context* context, const cls_session_options* options,
                                        char* error, size_t error_capacity);
CLS_API void cls_session_destroy(cls_session* session);
CLS_API int cls_session_reset(cls_session* session, char* error, size_t error_capacity);
CLS_API int cls_session_cancel(cls_session* session);
CLS_API size_t cls_session_token_count(cls_session* session);

CLS_API int cls_session_generate(cls_session* session, const cls_generate_options* options,
                                 cls_token_callback callback, void* user,
                                 char* error, size_t error_capacity);

CLS_API cls_trainer* cls_trainer_create(cls_runtime* runtime, const cls_train_options* options,
                                        char* error, size_t error_capacity);
CLS_API void cls_trainer_destroy(cls_trainer* trainer);
CLS_API int cls_trainer_run(cls_trainer* trainer, cls_train_callback callback, void* user,
                            char* error, size_t error_capacity);
CLS_API int cls_trainer_save(cls_trainer* trainer, const char* path, char* error, size_t error_capacity);

#ifdef __cplusplus
}
#endif

#endif /* CLS_LIBCLS_H */
