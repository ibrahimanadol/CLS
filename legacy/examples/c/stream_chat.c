#include "cls/libcls.h"

#include <stdio.h>
#include <string.h>

static int print_token(const char* utf8, size_t length, void* user_data) {
    (void)user_data;
    fwrite(utf8, 1, length, stdout);
    fflush(stdout);
    return 1;
}

int main(int argc, char** argv) {
    if (argc > 1 && strcmp(argv[1], "--train") == 0) {
        char error[512] = {0};
        const int status = cls_train_from_config(argc > 2 ? argv[2] : "n0lanv3.train.toml", error, sizeof(error));
        if (status != 0) fprintf(stderr, "Training failed: %s\n", error);
        return status;
    }
    const char* model_path = argc > 1 ? argv[1] : "n0lanv3.cls";
    cls_session* session = NULL;
    char error[512] = {0};
    if (cls_session_load(model_path, "auto", &session, error, sizeof(error)) != 0) {
        fprintf(stderr, "Model load failed: %s\n", error);
        return 1;
    }

    cls_generate_options options = {0};
    options.struct_size = sizeof(options);
    options.max_tokens = 256;
    options.seed = 42;
    options.top_k = 40;
    options.temperature = 0.8f;
    options.backend = "auto";
    options.thinking = 0;
    char prompt[2048];
    while (fputs("You> ", stdout), fflush(stdout), fgets(prompt, sizeof(prompt), stdin)) {
        prompt[strcspn(prompt, "\r\n")] = '\0';
        if (strcmp(prompt, "/quit") == 0) break;
        if (strcmp(prompt, "/think") == 0) {
            options.thinking = !options.thinking;
            printf("Thinking mode: %s\n", options.thinking ? "on" : "off");
            continue;
        }
        fputs("n0lanv3> ", stdout);
        if (cls_session_generate(session, prompt, &options, print_token, NULL, error, sizeof(error)) != 0)
            fprintf(stderr, "\nGeneration failed: %s\n", error);
        putchar('\n');
    }
    cls_session_close(session);
    return 0;
}
