# CLS C SDK

`include/cls/libcls.h` is the public, stable C interface to the CLS engine. It
is a plain C header with no C++ types, intended for C, C++ and any other
language with a C FFI.

Two library forms are built:

| File | Kind | Notes |
| ---- | ---- | ----- |
| `cls.dll` (Windows) / `libcls.so` (Linux) | shared | import library generated alongside it |
| `libcls.a` (MinGW/MSVC `.lib`) | static | define `CLS_STATIC` before including the header |

`CLS_API` expands to the correct import/export decoration. Consumers of the
shared library must not define `CLS_SDK_BUILD`; that macro is for building the
library itself.

## Versioning

```c
const char* cls_version(void);      /* "1.0.0" */
uint32_t    cls_abi_version(void);  /* 1 */
```

The product version follows semantic versioning. The ABI version changes only
when the binary interface breaks. An application can compare
`cls_abi_version()` with the `CLS_ABI_VERSION` constant it compiled against and
refuse to run on a mismatch.

## Error handling

Functions that can fail either return `cls_status` or a pointer. They accept an
optional `char* error` buffer plus its capacity, and write a human-readable
message into it on failure. Passing `NULL`/`0` is allowed when the message is
not needed.

| Status | Meaning |
| ------ | ------- |
| `CLS_OK` (0) | success |
| `CLS_ERR_INVALID` (-1) | invalid argument, buffer too small, out of range |
| `CLS_ERR_IO` (-2) | file or system I/O failure |
| `CLS_ERR_FORMAT` (-3) | malformed or corrupt model container |
| `CLS_ERR_STATE` (-4) | operation is not valid in the current state |
| `CLS_ERR_CANCELLED` (-5) | generation cancelled by the caller |
| `CLS_ERR_INTERNAL` (-6) | unexpected internal failure |

`cls_status_string(int)` returns a stable English name for any status value.
Any other negative value should be treated as an error.

## Struct rules

Every input and output struct starts with `size_t struct_size`. Set it to
`sizeof(struct)` before the call:

```c
cls_load_options options = {0};
options.struct_size = sizeof(options);
```

The library checks `struct_size` and rejects a struct smaller than the version
it was built with. Fields appended in future versions can therefore be detected
by a newer library when an older caller passes an older size. Always zero-init
structs first; a zero numeric field usually means "use the default".

Pointers to strings are borrowed for the duration of the call and are not
retained. The library copies what it needs.

## Lifecycle

```
cls_runtime
  └── cls_model                 (loaded container + weights)
        └── cls_context         (context length, model binding)
              └── cls_session   (history + sampler + cancellation)

cls_runtime
  └── cls_trainer               (config, tokenizer, model, optimizer loop)
```

Objects are independent handles. Destroy them in reverse order of creation.
Destroying a parent while a child still exists is undefined behaviour; keep
ownership explicit in the host.

### Runtime

```c
cls_runtime* cls_runtime_create(const cls_runtime_options* options,
                                char* error, size_t error_capacity);
void         cls_runtime_destroy(cls_runtime* runtime);
```

`cls_runtime_options`:

| Field | Meaning |
| ----- | ------- |
| `log_level` | `CLS_LOG_ERROR` … `CLS_LOG_TRACE`; default `CLS_LOG_INFO` |
| `json_logs` | non-zero emits one JSON object per log line |

The runtime initializes logging and lazily probes CPU/GPU capabilities.

```c
int  cls_runtime_capabilities(cls_runtime* runtime, cls_capabilities* caps);
void cls_runtime_set_log_callback(cls_runtime* runtime,
                                  cls_log_callback callback, void* user);
int  cls_runtime_register_service(cls_runtime* runtime, const char* name,
                                  cls_service_callback callback, void* user);
```

`cls_capabilities` reports platform, compiler, CPU brand, logical cores, SIMD
flags, GPU name/backend and VRAM. `cls_runtime_capabilities` returns `CLS_OK`
and fills the struct.

The log callback receives `cls_log_record { struct_size, level, service,
message }`. `service` is the `Service:Subservice` tag, for example
`Core:Loader` or `Session:Generate`. The strings are only valid for the
duration of the callback; copy them if you keep them.

`cls_runtime_register_service` subscribes to a named service channel. The
callback receives the service name and a payload string. This is the extension
point for host-defined diagnostics; it does not change model behaviour.

### Model

```c
cls_model* cls_model_load(cls_runtime* runtime, const char* path,
                          const cls_load_options* options,
                          char* error, size_t error_capacity);
void       cls_model_destroy(cls_model* model);
```

`cls_load_options`:

| Field | Meaning |
| ----- | ------- |
| `verify_mode` | `CLS_VERIFY_NONE`, `CLS_VERIFY_HEADER` (default), `CLS_VERIFY_FULL` |
| `backend` | `CLS_BACKEND_AUTO` or `CLS_BACKEND_CPU` |

`CLS_BACKEND_GPU` is rejected because full GPU model execution is not available
in this build. Use `AUTO`; it resolves to CPU. The rejection is explicit rather
than a silent fallback so a host cannot believe it is running on the GPU when it
is not.

```c
int cls_model_info_get(cls_model* model, cls_model_info* info);
```

Fills path, architecture, tokenizer name, vocab, context, embd, heads, layers,
ffn, parameter count, tensor count, expert count and file size.

```c
int cls_model_tokenize(cls_model* model, const char* text,
                       int32_t* ids, size_t capacity,
                       size_t* out_count, char* error, size_t error_capacity);
int cls_model_detokenize(cls_model* model, const int32_t* ids, size_t count,
                         char* out, size_t capacity, size_t* out_size,
                         char* error, size_t error_capacity);
```

Both follow a size-query pattern: pass `ids == NULL` (or `out == NULL`) to get
the required count in `*out_count` / `*out_size`, then call again with a buffer.
A buffer that is too small returns `CLS_ERR_INVALID` and leaves the count set
to the required size. Detokenize does not append a NUL terminator; the output is
raw bytes.

### Context

```c
cls_context* cls_context_create(cls_model* model,
                                const cls_context_options* options,
                                char* error, size_t error_capacity);
void         cls_context_destroy(cls_context* context);
uint32_t     cls_context_length(cls_context* context);
```

`cls_context_options.max_context` is clamped to the model's trained context
limit. Zero means "use the model value". The context owns the maximum history
length; it does not own model weights.

### Session

```c
cls_session* cls_session_create(cls_context* context,
                                const cls_session_options* options,
                                char* error, size_t error_capacity);
void         cls_session_destroy(cls_session* session);
int          cls_session_reset(cls_session* session, char* error, size_t error_capacity);
int          cls_session_cancel(cls_session* session);
size_t       cls_session_token_count(cls_session* session);
```

`cls_session_options` sets the default sampler: `temperature`, `top_k`, `top_p`,
`min_p`, `repetition_penalty` and `seed`. A zero value keeps the engine default;
`seed == 0` also means default. A new session starts with `<bos>` in its history.

`cls_session_reset` clears history back to `<bos>` and clears cancellation.
`cls_session_cancel` is safe to call from another thread while
`cls_session_generate` is running; the next token boundary returns
`CLS_ERR_CANCELLED`.

#### Generation

```c
int cls_session_generate(cls_session* session,
                         const cls_generate_options* options,
                         cls_token_callback callback, void* user,
                         char* error, size_t error_capacity);
```

`cls_generate_options`:

| Field | Meaning |
| ----- | ------- |
| `prompt` | if non-NULL, reset history to `<bos>` + prompt; if NULL, continue the current session |
| `max_tokens` | upper bound; `<= 0` means 256 |
| `temperature`, `top_k`, `top_p`, `min_p`, `repetition_penalty`, `seed` | per-call sampler overrides; zero keeps the session value |

Return value: the number of generated tokens on success, or a negative
`cls_status` on failure (`CLS_ERR_CANCELLED` when cancelled). Generation stops
early on `<eos>`.

`cls_token_callback` receives `cls_token_callback_info`:

| Field | Meaning |
| ----- | ------- |
| `bytes`, `length` | raw token bytes (not NUL-terminated) |
| `token_id` | token id, or `-1` for the final callback |
| `flags` | bit 0 = special token, bit 1 = final callback, bit 2 = cancelled |

The final callback always fires once when generation returns, with
`token_id == -1`, empty bytes, bit 1 set, and bit 2 set if generation was
cancelled. The `bytes` pointer is valid only for the duration of the callback.

### Trainer

```c
cls_trainer* cls_trainer_create(cls_runtime* runtime,
                                const cls_train_options* options,
                                char* error, size_t error_capacity);
void         cls_trainer_destroy(cls_trainer* trainer);
int          cls_trainer_run(cls_trainer* trainer, cls_train_callback callback,
                             void* user, char* error, size_t error_capacity);
int          cls_trainer_save(cls_trainer* trainer, const char* path,
                              char* error, size_t error_capacity);
```

`cls_train_options` mirrors the CLI flags:

| Field | Meaning |
| ----- | ------- |
| `dataset` | file or directory tree (required) |
| `output` | output `.cls` path (required) |
| `arch` | `"transformer"` (default) |
| `name` | metadata name; defaults to the output stem |
| `resume` | existing model to continue from; architecture and tokenizer are reused |
| `checkpoint_dir` | directory for per-epoch checkpoints; optional |
| `vocab` | target BPE vocabulary (minimum 260) |
| `context` | training context length |
| `embd`, `heads`, `layers`, `ffn` | transformer shape |
| `epochs`, `batch` | optimization schedule |
| `learning_rate`, `weight_decay`, `grad_clip` | optimizer settings |
| `eval_split` | held-out file fraction, `0.0` … `0.5`; requires at least two files |
| `seed` | initialization and shuffling seed |
| `min_frequency` | minimum BPE merge frequency |
| `stride` | window stride; `0` means half the context |
| `checkpoint_every` | epochs between checkpoints |
| `threads` | accepted; parallel training is not implemented yet |

`cls_trainer_run` trains and writes the output model atomically. The progress
callback receives `cls_train_progress` with epoch, step, total steps, loss,
eval loss, learning rate and cumulative token count. It is called during the
run; do not block for long inside it.

`cls_trainer_save` writes the current in-memory model (useful after a partial or
custom loop).

## Complete example

```c
#include "cls/libcls.h"
#include <stdio.h>
#include <string.h>

static void on_token(const cls_token_callback_info* info, void* user) {
    (void)user;
    if (info->length && info->bytes) fwrite(info->bytes, 1, info->length, stdout);
    if (info->flags & 2) fputc('\n', stdout);
}

static void on_log(const cls_log_record* record, void* user) {
    (void)user;
    fprintf(stderr, "[%s] %s\n", record->service, record->message);
}

int main(void) {
    char error[512] = {0};
    cls_runtime_options runtime_options = {0};
    runtime_options.struct_size = sizeof(runtime_options);
    runtime_options.log_level = CLS_LOG_INFO;

    cls_runtime* runtime = cls_runtime_create(&runtime_options, error, sizeof(error));
    if (!runtime) { fprintf(stderr, "runtime: %s\n", error); return 1; }
    cls_runtime_set_log_callback(runtime, on_log, NULL);

    cls_model* model = cls_model_load(runtime, "model.cls", NULL, error, sizeof(error));
    if (!model) { fprintf(stderr, "load: %s\n", error); return 1; }

    cls_context* context = cls_context_create(model, NULL, error, sizeof(error));
    if (!context) { fprintf(stderr, "context: %s\n", error); return 1; }

    cls_session* session = cls_session_create(context, NULL, error, sizeof(error));
    if (!session) { fprintf(stderr, "session: %s\n", error); return 1; }

    cls_generate_options generate = {0};
    generate.struct_size = sizeof(generate);
    generate.prompt = "The runtime";
    generate.max_tokens = 64;

    int generated = cls_session_generate(session, &generate, on_token, NULL,
                                         error, sizeof(error));
    if (generated < 0) fprintf(stderr, "generate: %s\n", cls_status_string(generated));

    cls_session_destroy(session);
    cls_context_destroy(context);
    cls_model_destroy(model);
    cls_runtime_destroy(runtime);
    return generated < 0 ? 1 : 0;
}
```

Build against the shared library on Windows/MinGW:

```sh
gcc example.c -Iinclude -Lbuild -lcls -o example.exe
```

Against the static library:

```sh
gcc example.c -Iinclude -DCLS_STATIC build/libcls_core.a build/libcls.a -lstdc++ -o example.exe
```

On MSVC, link the import library `cls.lib` or the static library and define
`CLS_STATIC` for the static form.

## Threading and ownership

- A `cls_model` is internally guarded; inference calls from multiple sessions
  are serialized per model. Trainers do not share a model with sessions.
- A `cls_session` is not thread-safe for concurrent generation. Use one thread
  per session and `cls_session_cancel` from another thread if needed.
- Callbacks run on the calling thread. Keep them fast and re-entrant-safe.
- Do not destroy an object while another thread is inside a call that uses it.

## Logging services

Messages are tagged as `[Service:Subservice]`. The CLI and SDK use the same
tags, including `Core:Runtime`, `Core:Loader`, `Core:Model`, `Core:Session`,
`Model:Init`, `Model:Load`, `Model:Forward`, `Session:Generate`, `Train:Step`,
`Train:Epoch`, `Tokenizer:Train`, `GPU:D3D12` and `Sampler:Pick`. Debug and trace
levels add backend resolution, capability probes, tensor statistics, forward
shapes, GPU residency and sampler decisions.

JSON logging is opt-in (`json_logs`). Each record becomes one object with
`level`, `service` and `message` fields. The C header does not require a JSON
parser; host code may treat the message as opaque text.
