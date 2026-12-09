#pragma once

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32) && defined(CLS_SDK_BUILD)
#define CLS_API __declspec(dllexport)
#elif defined(_WIN32)
#define CLS_API __declspec(dllimport)
#elif defined(__GNUC__) || defined(__clang__)
#define CLS_API __attribute__((visibility("default")))
#else
#define CLS_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct cls_session cls_session;

typedef struct cls_generate_options {
    uint32_t struct_size;
    uint32_t max_tokens;
    uint32_t seed;
    uint32_t top_k;
    float temperature;
    int greedy;
    int thinking;
    const char* backend; /* auto, cpu, gpu */
} cls_generate_options;

/* Callback text is UTF-8 and arrives one model token at a time.
   Return nonzero to continue, or zero to stop generation. */
typedef int (*cls_token_callback)(const char* utf8, size_t length, void* user_data);

CLS_API const char* cls_version(void);
CLS_API int cls_train_from_config(const char* config_path, char* error, size_t error_capacity);
CLS_API int cls_session_load(const char* model_path, const char* backend,
                             cls_session** out_session, char* error, size_t error_capacity);
CLS_API int cls_session_generate(cls_session* session, const char* prompt,
                                 const cls_generate_options* options,
                                 cls_token_callback on_token, void* user_data,
                                 char* error, size_t error_capacity);
CLS_API void cls_session_close(cls_session* session);

#ifdef __cplusplus
}
#endif
