/* Minimal CLS SDK example. Build with CMake (target: cls_c_example) or:
 *
 *   cc sdk_example.c -I../../include -L../../build -lcls -o sdk_example
 *
 * Usage:
 *   sdk_example <model.cls> [prompt]
 */
#include "cls/libcls.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void on_log(const cls_log_record* record, void* user) {
    (void)user;
    fprintf(stderr, "sdk[%d] %s: %s\n", record->level, record->service, record->message);
}

static void on_token(const cls_token_callback_info* info, void* user) {
    (void)user;
    if (info->flags & 2) return;
    if (info->bytes && info->length) fwrite(info->bytes, 1, info->length, stdout);
    fflush(stdout);
}

int main(int argc, char** argv) {
    char error[512] = {0};
    if (argc < 2) {
        fprintf(stderr, "usage: %s <model.cls> [prompt]\n", argv[0]);
        return 2;
    }

    cls_runtime_options runtime_options = {0};
    runtime_options.struct_size = sizeof(runtime_options);
    runtime_options.log_level = CLS_LOG_WARN;
    cls_runtime* runtime = cls_runtime_create(&runtime_options, error, sizeof(error));
    if (!runtime) {
        fprintf(stderr, "runtime: %s\n", error);
        return 1;
    }
    cls_runtime_set_log_callback(runtime, on_log, NULL);

    cls_load_options load_options = {0};
    load_options.struct_size = sizeof(load_options);
    load_options.verify_mode = CLS_VERIFY_HEADER;
    load_options.backend = CLS_BACKEND_AUTO;
    cls_model* model = cls_model_load(runtime, argv[1], &load_options, error, sizeof(error));
    if (!model) {
        fprintf(stderr, "model: %s\n", error);
        cls_runtime_destroy(runtime);
        return 1;
    }

    cls_model_info info = {0};
    info.struct_size = sizeof(info);
    if (cls_model_info_get(model, &info) == CLS_OK) {
        fprintf(stderr, "model: %s arch=%s vocab=%u context=%u params=%llu\n", info.path,
                info.arch, info.vocab, info.context, (unsigned long long)info.parameters);
    }

    cls_context_options context_options = {0};
    context_options.struct_size = sizeof(context_options);
    cls_context* context = cls_context_create(model, &context_options, error, sizeof(error));
    if (!context) {
        fprintf(stderr, "context: %s\n", error);
        cls_model_destroy(model);
        cls_runtime_destroy(runtime);
        return 1;
    }

    cls_session_options session_options = {0};
    session_options.struct_size = sizeof(session_options);
    session_options.temperature = 0.8f;
    session_options.top_k = 40;
    session_options.top_p = 0.95f;
    session_options.seed = 7;
    cls_session* session = cls_session_create(context, &session_options, error, sizeof(error));
    if (!session) {
        fprintf(stderr, "session: %s\n", error);
        cls_context_destroy(context);
        cls_model_destroy(model);
        cls_runtime_destroy(runtime);
        return 1;
    }

    cls_generate_options generate_options = {0};
    generate_options.struct_size = sizeof(generate_options);
    generate_options.prompt = argc > 2 ? argv[2] : "Once upon a time";
    generate_options.max_tokens = 128;

    const int generated = cls_session_generate(session, &generate_options, on_token, NULL,
                                               error, sizeof(error));
    printf("\n");
    if (generated < 0) fprintf(stderr, "generate: %s\n", error);

    cls_session_destroy(session);
    cls_context_destroy(context);
    cls_model_destroy(model);
    cls_runtime_destroy(runtime);
    return generated < 0 ? 1 : 0;
}
