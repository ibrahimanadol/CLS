# CLS — language model runtime, trainer and SDK

CLS is a native C/C++ language-model runtime. It loads a self-describing model
container (`.cls`), runs a decoder-only Transformer on the CPU, trains the same
model from a text dataset, and exposes the whole lifecycle through a stable C
ABI that can be consumed from C, C++ and other languages.

## Author and research

CLS is a research and experimentation project by **İbrahim Anadol**
(`@ibrahimanadol`).

- Website: <https://ibrahimanadol.rf.gd>
- GitHub: <https://github.com/ibrahimanadol/CLS>
- Copyright: © 2026 İbrahim Anadol

The software is distributed under the MIT License. Model weights and training
data are separate research artifacts; check their accompanying documentation
before redistribution.

The project keeps the original "continual learning / expert blocks" idea in the
model format: the CLS3 expert table can describe named parameter blocks before
the training code that uses them is complete. Everything else in this
repository — CLI, logs, errors, comments and documentation — is English.

```
runtime → model → context → session → generate
```

## Status

| Area | State |
| --- | --- |
| CLS3 container (metadata, tokenizer, tensors, experts, checksums) | Implemented |
| Byte-level BPE tokenizer with training | Implemented |
| CPU Transformer (RMSNorm, RoPE, causal MHA, GELU MLP) | Implemented |
| Explicit forward/backward, AdamW, clipping, checkpoints | Implemented |
| Sampler (temperature, top-k, top-p, min-p, repetition penalty) | Implemented |
| AVX2/FMA and AVX-512 kernels with runtime dispatch | Implemented |
| Persistent D3D12 compute backend (matmul + self-test) | Implemented |
| C ABI shared library and static library | Implemented |
| CPU model inference in the SDK | Implemented |
| LoRA experts, router, LRU expert manager | Implemented |
| Incremental KV cache (prefill + decode) | Implemented |
| Q8_0/Q4_0 weight storage and `cls quantize` | Implemented; loader dequantizes to F32 |
| Multithreaded matrix kernels (`--threads N`) | Implemented; batch/decode parallelism is future work |
| Resident-weight GPU linear layers (`--backend gpu`) | Implemented; attention and KV cache stay on CPU |
| Continuous learning (`cls learn`) | Implemented with a before/after quality gate |
| Model registry and held-out evaluation | Implemented (`cls registry`, `cls eval`, `cls benchmark`) |

The D3D12 backend is verified by `cls doctor --gpu-test`. Inference offload
uploads the attention/FFN/LM-head weight matrices once and runs those matmuls on
the GPU; attention, normalization and sampling remain on the CPU. It is not a
full GPU graph executor yet. Without a usable device the CLI falls back to CPU.

## Requirements

- CMake 3.20+
- A C++20 compiler with `<format>` support (tested with GCC 16.2 and MinGW;
  MSVC 19.30+ is expected to work)
- Windows: D3D12/DXGI headers for the GPU backend (Windows SDK). Set
  `-DCLS_ENABLE_D3D12=OFF` to build without it.
- No third-party runtime dependencies.

## Build

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

Windows with MinGW:

```powershell
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release `
  -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++
cmake --build build -j 8
```

Run the tests:

```sh
ctest --test-dir build --output-on-failure
```

GitHub Actions builds and tests Windows and Linux on every push to `main` and
pull request. Push a matching `vX.Y.Z` tag to build platform packages and publish
a GitHub Release. See [docs/release.md](docs/release.md).

Build products:

- `build/cls.exe` — command-line runtime and trainer
- `build/cls.dll` + import library — shared SDK (`libcls.h`)
- `libcls.a` — static SDK (define `CLS_STATIC` when linking)
- `libcls_core.a` — internal engine archive

CMake options:

| Option | Default | Meaning |
| --- | --- | --- |
| `CLS_BUILD_TESTS` | `ON` | Build `cls_tests` and `cls_api_tests` |
| `CLS_BUILD_EXAMPLES` | `ON` | Build the C SDK example |
| `CLS_ENABLE_AVX2` | `ON` | Build AVX2/FMA kernels as a separate object |
| `CLS_ENABLE_AVX512` | `OFF` | Build AVX-512 kernels as a separate object |
| `CLS_ENABLE_D3D12` | `ON` | Build the D3D12 backend on Windows |

There are no default model names, no hidden config files and no magic
environment variables required. Every training parameter is passed explicitly.

## Quick start

Train a tokenizer and a small Transformer from a text directory:

```sh
cls train examples/data --output build/demo.cls \
  --vocab 512 --context 64 --embd 64 --heads 4 --layers 2 --ffn 128 \
  --epochs 200 --batch 8 --lr 0.001
```

Generate text:

```sh
cls run build/demo.cls --prompt "The runtime" --max-tokens 64 --temp 0.7 --top-k 40
```

Inspect the model container:

```sh
cls inspect build/demo.cls
cls inspect build/demo.cls --json
cls tokenize build/demo.cls --text "the runtime" --json
cls detokenize build/demo.cls --ids 4,5,6
```

Measure throughput:

```sh
cls bench build/demo.cls --prefill 64 --decode 64
cls bench build/demo.cls --backend gpu --json
```

Probe the machine and verify the GPU path:

```sh
cls doctor
cls doctor --gpu-test
```

Use debug or trace logging when something is wrong:

```sh
cls --debug run build/demo.cls --prompt "hello"
cls --trace bench build/demo.cls
cls --json-logs train examples/data --output build/demo.cls --epochs 1
```

Logs go to stderr with a `[Service:Subservice]` tag; generated text and JSON
results go to stdout. See [docs/cli.md](docs/cli.md) for the full command
reference.

## Training

`cls train <dataset>` accepts a single file or a directory tree. Supported
extensions are `.txt`, `.md`, `.markdown`, `.jsonl`, `.json` and `.csv`; files
are read as UTF-8 text. The tokenizer is trained first, then the model.

Training pipeline:

1. Learn byte-level BPE merges until the target vocabulary size is reached.
2. Encode every file, prepending BOS and appending EOS.
3. Hold out whole files for Core evaluation, or whole chat examples for
   dialogue evaluation, unless `--eval-split 0`.
4. Build windows of `--context` tokens with `--stride` (default half context).
5. Shuffle windows each epoch, run batches, clip gradients and update AdamW.
6. Decay the learning rate with a short warmup and a cosine schedule.
7. Optionally save per-epoch checkpoints with `--checkpoint-dir`.
8. Write the final model atomically (temporary file + rename).

`--resume <model.cls>` continues with the architecture and tokenizer stored in
an existing model. Only model weights are restored; optimizer moments restart
at zero in this version.

Training is single-process. `--threads > 1` enables row-parallel matrix
kernels (see `ops::set_threads`); small models are often fastest with one
thread, so measure before committing to a full schedule.

Small datasets overfit quickly. The included `examples/data/sample.txt` is a
smoke-test corpus, not a quality benchmark. Evaluation loss is token-weighted;
the held-out split is deterministic for a fixed seed but remains a loss metric,
not a guarantee of answer quality.

### Dialogue fine-tuning

Keep knowledge data as plain prose. Teach the question/answer behaviour in a
second pass with a small dialogue set and `--chat-format user-assistant`:

```text
User: What is the capital of France?
Assistant: The capital of France is Paris.
```

Examples are separated by blank lines. Each one is encoded with its own BOS/EOS
and is not merged with neighbouring examples. The output model records
`chat.format=user-assistant`, so `cls run` wraps prompts as `User: ...` /
`Assistant: ...` automatically and stops when the model starts a new user turn.
Use `--chat` or `--no-chat` to override the stored mode.

```sh
powershell -ExecutionPolicy Bypass -File TrainingSet/train.ps1 -ValidateOnly
powershell -ExecutionPolicy Bypass -File TrainingSet/train.ps1
```

The prepared two-stage run uses the current Core + Wikipedia corpus and then
fine-tunes on Chat. See [TrainingSet/README.md](TrainingSet/README.md) for the
profile, checkpoints, logs and CPU/GPU limitations.

## Model format

CLS3 is a self-describing, 64-byte-aligned, mmap-friendly container:

- fixed header and footer with magic, version and file checksum
- section directory: metadata, tokenizer, tensor table, tensor data, experts
- per-section and per-tensor FNV-1a 64 checksums
- little-endian integers, bounded ranks and counts, no trust in file sizes
- tensor names, dtype, shape, offset, size and hash in the table
- BPE tokenizer serialized as its own versioned section
- expert table for continual-learning blocks (core / LoRA-style records)

`VerifyMode::Header` validates structure and the footer/header checksum;
`VerifyMode::Full` re-hashes the directory, every section and every tensor.
See [docs/format.md](docs/format.md) for the byte-level layout.

## SDK

The SDK is available as a shared library (`cls.dll` / `libcls.so`) and as a
static library. The header is [`include/cls/libcls.h`](include/cls/libcls.h).

```c
#include "cls/libcls.h"

char error[512];
cls_runtime_options options = {0};
options.struct_size = sizeof(options);
options.log_level = CLS_LOG_INFO;

cls_runtime* runtime = cls_runtime_create(&options, error, sizeof(error));
cls_model* model = cls_model_load(runtime, "model.cls", NULL, error, sizeof(error));

cls_context* context = cls_context_create(model, NULL, error, sizeof(error));
cls_session* session = cls_session_create(context, NULL, error, sizeof(error));

cls_generate_options generate = {0};
generate.struct_size = sizeof(generate);
generate.prompt = "Once upon a time";
generate.max_tokens = 64;
int generated = cls_session_generate(session, &generate, on_token, NULL, error, sizeof(error));

cls_session_destroy(session);
cls_context_destroy(context);
cls_model_destroy(model);
cls_runtime_destroy(runtime);
```

Key properties:

- C ABI, `extern "C"`, no C++ types in the header
- `struct_size` on every input/output struct for forward compatibility
- explicit error buffer on operations that can fail
- log callback with level, service tag and message
- service-bus registration for host-defined channels
- streaming token callback with token id, bytes and flags
- session cancellation and reset
- deterministic sampler seed

See [docs/sdk.md](docs/sdk.md) and [`examples/c/sdk_example.c`](examples/c/sdk_example.c).

## Logging

Every message is tagged as `[Service:Subservice]`:

```
[Core:Loader] loading build/demo.cls
[Core:Loader] format=CLS3 version=1 size=522.7 KiB tensors=19 experts=0
[Model:Load] loaded transformer weights (131392 parameters)
[Core:Session] context=64 backend=cpu
[Session:Generate] generated=64 time=23.1 ms tok/s=2770.56
```

Levels: `error`, `warn`, `info`, `debug`, `trace`. `--debug` adds backend
resolution, capability probes, tensor/weight statistics and GPU residency.
`--trace` adds per-forward shapes and sampler decisions. `--json-logs` emits one
JSON object per line on stderr.

## Performance

- Matmul, backward-input and backward-weight kernels have AVX2/FMA paths;
  `CLS_ENABLE_AVX512` adds AVX-512F matmul/vector paths. Selection is gated by
  CPUID and XCR0, not by build-time assumptions.
- The D3D12 backend creates device, queue, allocator, command list, fence, root
  signature, pipeline state and buffers once, then reuses them for every
  dispatch. `cls bench --backend gpu` reports a 512×512×2048 matmul benchmark.
- Inference currently recomputes the full prefix for each generated token; a KV
  cache is the next major CPU performance step.
- Example numbers on an Intel i7-14650HX (release build, demo 131k-parameter
  model): about 2.7k generated tokens/s at 64-token context, and about 5.5
  GFLOP/s on the integrated UHD GPU for the 512×512×2048 matmul. These are
  observations, not guarantees.

## Repository layout

```
include/cls/        public engine and SDK headers
src/runtime/        logging, service bus, utilities, capability probe
src/model/          CLS3 reader/writer, checksums, mmap
src/tokenizer/      byte-level BPE
src/engine/         ops, sampler, transformer forward/backward/training
src/backends/cpu/   AVX2 / AVX-512 kernels, GPU stub
src/backends/d3d12/ persistent D3D12 compute backend
src/api/            C ABI implementation
src/cli/            command-line interface
tests/              engine and SDK tests
examples/           C SDK example and sample corpus
TrainingSet/        English corpus: Core, Chat and attributed Wikipedia supplement
models/             locally trained model artifacts (not committed)
docs/               CLI, format, SDK and next-phase planning documentation
legacy/             pre-rewrite sources kept for reference only
```

`legacy/` is not part of the build. It is kept so that old models and
experiments can be studied or converted later.

## Roadmap

- M2: KV cache, batched prefill, multi-threaded matmul, Q8/Q4 storage. **Done.**
- M3: resident GPU weight cache and linear-layer offload. **Partial:** attention
  and the KV cache are still CPU-side.
- M4: ABI hardening, packaging, more language bindings, streaming API polish.
- M5: continual-learning expert training, routing and checkpoint merging.
  **Partial:** `cls learn` updates one expert at a time with a quality gate;
  checkpoint merging is future work.

The detailed next-generation plan (core-resident model, on-demand experts,
chat/system-prompt layer, and the parameter/context/vocabulary/hardware
upgrades) is in [`docs/plan.md`](docs/plan.md).

## Limitations and risks

- The model is intentionally small. Quality depends on data, model size and
  compute; this is a runtime project, not a pretrained model distribution.
- Decode still scales with context length because attention reads the KV cache
  linearly; the cache removes recomputation, not the linear attention cost.
- GPU offload covers linear projections only. Attention, normalization and
  sampling run on the CPU, and per-call upload/readback latency makes tiny
  models faster on the CPU.
- Q8/Q4 models are dequantized to F32 before compute, so quantization reduces
  file size and storage bandwidth, not peak runtime RAM.
- Multithreading parallelizes rows of large matrix operations; it does not run
  several training samples or decode steps concurrently.
- Training state (Adam moments, optimizer step, RNG) is not serialized.
- FNV-1a is a fast integrity check, not a cryptographic signature.
- The format and ABI are versioned, but the project is still pre-2.0; breaking
  container changes will bump the CLS3 version.

## License

MIT. See [LICENSE](LICENSE).
