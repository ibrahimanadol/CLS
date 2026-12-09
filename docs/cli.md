# CLS command line

`cls` is a thin command-line layer over the same engine and C ABI used by
external programs. It loads models, trains them, inspects containers, measures
throughput and probes the machine.

```
cls <command> [options]
```

Logs go to **stderr** with a `[Service:Subservice]` tag. Generated text, JSON
results and reports go to **stdout**, so they can be piped or redirected without
mixing in diagnostics.

## Global options

Global options may appear before or after the command.

| Option | Meaning |
| ------ | ------- |
| `--log-level <level>` | `error`, `warn`, `info` (default), `debug`, `trace` |
| `--debug` | shorthand for `--log-level debug` |
| `--trace` | shorthand for `--log-level trace` |
| `--quiet` | errors only |
| `--json-logs` | one JSON object per log line on stderr |
| `--help`, `-h` | print usage |
| `--version` | print version and exit |

Environment is applied first, then command line flags override it:

| Variable | Effect |
| -------- | ------ |
| `CLS_LOG_LEVEL` | `error`, `warn`, `info`, `debug` or `trace` |
| `CLS_DEBUG` | enable debug when `CLS_LOG_LEVEL` is unset (`1`/`true`/`yes`/`on`) |
| `CLS_TRACE` | enable trace when `CLS_LOG_LEVEL` is unset |
| `CLS_LOG_JSON` | enable JSON log lines |

No other environment variables are required, and no configuration file is read.

Debug output adds backend resolution, CPU/GPU capability probes, tensor and
weight statistics, forward-pass shapes and GPU buffer residency. Trace output
adds per-forward detail and sampler decisions. For example:

```sh
cls --debug run model.cls --prompt "hello"
cls --trace bench model.cls
cls --json-logs train data --output model.cls --epochs 1
```

---

## `cls train`

Train a byte-level BPE tokenizer and a decoder-only Transformer from a text
dataset, then write a CLS3 model.

```sh
cls train <dataset> --output <model.cls> [options]
```

`<dataset>` is a single file or a directory tree. Supported extensions:
`.txt`, `.md`, `.markdown`, `.jsonl`, `.json`, `.csv`. Files are read as UTF-8.

### Model options

| Option | Default | Meaning |
| ------ | ------- | ------- |
| `--output <path>` | required | output model path |
| `--arch <name>` | `transformer` | architecture; only `transformer` is supported |
| `--name <text>` | output stem | metadata model name |
| `--vocab <n>` | `4096` | target BPE vocabulary, minimum 260 |
| `--context <n>` | `256` | context length, minimum 8 |
| `--embd <n>` | `256` | embedding width |
| `--heads <n>` | `4` | attention heads; `embd` must divide by it |
| `--layers <n>` | `4` | transformer blocks |
| `--ffn <n>` | `4 × embd` | feed-forward width |

### Training options

| Option | Default | Meaning |
| ------ | ------- | ------- |
| `--epochs <n>` | `10` | passes over the training windows |
| `--batch <n>` | `8` | windows per optimizer step |
| `--lr <float>` | `3e-4` | peak learning rate |
| `--weight-decay <float>` | `0.01` | AdamW decoupled weight decay |
| `--grad-clip <float>` | `1.0` | global gradient norm clip; `0` disables |
| `--eval-split <float>` | `0.05` | held-out fraction, clamped to 0–0.5; Core splits whole files, Chat splits whole examples |
| `--stride <n>` | `context / 2` | window stride |
| `--min-frequency <n>` | `2` | minimum BPE merge frequency |
| `--seed <n>` | `42` | initialization and shuffle seed |
| `--threads <n>` | `1` | accepted, but parallel training is not implemented; warns and ignores |
| `--checkpoint-dir <dir>` | none | directory for per-epoch checkpoints |
| `--checkpoint-every <n>` | `1` | epochs between checkpoints |
| `--resume <model.cls>` | none | continue from an existing model |
| `--chat-format <name>` | none | train dialogue examples one by one; only `user-assistant` is supported |
| `--expert <name>` | none | train a named LoRA expert; requires `--resume`, `--adapter lora` and `--freeze-core` |
| `--adapter <name>` | none | adapter type; currently only `lora` |
| `--rank <n>` | `8` | LoRA rank when training an expert |
| `--freeze-core` | off | require and freeze Core weights during expert training |
| `--print-config` | off | print the resolved configuration as JSON to stdout |

Core evaluation holds out whole files; Chat evaluation holds out whole
`User:`/`Assistant:` examples. Both splits are deterministic for a given seed,
and the tokenizer is learned only from the training split. Reported loss is
weighted by the number of predicted target tokens, rather than by the number of
windows. A single-file Core dataset cannot provide a file-level eval split.

The learning rate follows a short warmup (about 5% of steps) and a cosine decay
to 10% of the base rate. Gradients are clipped before the AdamW update.

`--resume` reuses the architecture and tokenizer stored in the model and starts
from its weights. Optimizer moments and RNG state are not restored in this
version; the run restarts them.

### LoRA expert training

Train a domain adapter from a Core checkpoint without changing Core weights.
The checkpoint tokenizer and architecture are reused. Existing LoRA experts in
the checkpoint are preserved in the output package but deactivated while the
new expert trains.

```sh
cls train TrainingSet/Core/Mathematics --resume models/n0lanv3.cls \
  --output build/n0lanv3-mathematics.cls \
  --expert mathematics --adapter lora --rank 8 --freeze-core \
  --epochs 10 --batch 8 --lr 0.0001
```

Each eligible attention/FFN/output linear matrix receives LoRA A/B tensors.
Expert weights are saved under `expert.<name>.*` in the same CLS3 package.
The runtime can explicitly activate the named expert or route to it with
`--expert auto`. A one-file domain dataset cannot provide a file-level eval
split.

### Chat fine-tuning

Base training reads files as continuous prose. Dialogue behaviour is taught in a
second pass with `--chat-format user-assistant`. In this mode each example is
separated by a blank line and must use the two role prefixes:

```text
User: What color is the sky?
Assistant: The sky is blue during the day.
```

Every example is encoded on its own with BOS/EOS, then split only if it is
longer than the context. The resulting model stores `chat.format=user-assistant`
and `training.mode=chat` in its metadata, so `cls run` switches to dialogue mode
automatically.

Examples:

```sh
cls train examples/data --output build/demo.cls \
  --vocab 512 --context 64 --embd 64 --heads 4 --layers 2 --ffn 128 \
  --epochs 200 --batch 8 --lr 0.001

cls train data --output build/run.cls --checkpoint-dir build/checkpoints --checkpoint-every 5

cls train data --output build/more.cls --resume build/run.cls --epochs 10

cls train TrainingSet/Chat --output build/chat.cls --resume build/base.cls \
  --chat-format user-assistant --epochs 20 --batch 8 --lr 0.00005
```

During training the CLI logs `Train:Step`, `Train:Epoch` and finally
`Train:Done` with duration and tokens per second. The model is written
atomically: a temporary file is created and renamed, so an interrupted run never
leaves a partially written model at the output path.

---

## `cls run`

Load a model and generate text. With `--prompt`, generate once and exit. Without
it, start an interactive loop on stdin/stdout.

```sh
cls run <model.cls> [--prompt <text>] [options]
```

| Option | Default | Meaning |
| ------ | ------- | ------- |
| `--prompt <text>` | interactive | prompt text; BOS is prepended automatically |
| `--max-tokens <n>` | `256` | maximum tokens to generate |
| `--temp <float>` | `0.8` | sampling temperature |
| `--top-k <n>` | `40` | keep the top-k candidates; `0` disables |
| `--top-p <float>` | `0.95` | nucleus sampling threshold |
| `--min-p <float>` | `0.0` | minimum relative probability |
| `--repetition-penalty <float>` | `1.1` | penalize recent tokens |
| `--seed <n>` | `42` | sampler seed |
| `--ctx <n>` | model context | per-run context limit, clamped to the model value |
| `--backend <auto|cpu|gpu>` | `auto` | `auto` resolves to CPU; `gpu` warns and runs on CPU |
| `--stream` / `--no-stream` | stream | print tokens as they are produced or collect them |
| `--chat` / `--no-chat` | from metadata | force or disable `User:`/`Assistant:` prompting |
| `--expert <name|none|auto>` | `none` | explicitly activate an embedded LoRA expert or use deterministic keyword routing |
| `--ram-budget <size>` | unlimited | reject expert activation if Core + adapter F32 weights exceed the budget; accepts bytes, KB/MB/GB or KiB/MiB/GiB |
| `--system <text>` | none | prepend a system instruction; requires chat mode |
| `--full` | off | full checksum verification before loading |

Interactive commands: `/help`, `/reset`, `/tokens`, `/exit` (or `/quit`).

Generation stops on the EOS token. In chat mode the prompt is wrapped as
`User: <text>` followed by `Assistant:`, generation stops when the model starts a
new `User:` turn, and the visible answer is kept in context for follow-up turns.
Interactive chat removes old turns as complete units to fit the context; the
system instruction is retained.
The CLI logs `Session:Generate` with token count, duration and tokens per second.

```sh
cls run build/demo.cls --prompt "The runtime" --max-tokens 64 --temp 0.7 --top-k 40
cls run build/chat.cls --prompt "Hello" --max-tokens 96
cls run build/chat.cls --prompt "Hello" --system "Answer in concise English."
cls run build/model.cls --prompt "What is 12 times 8?" --expert mathematics
cls --debug run build/demo.cls --prompt "hello" --full
```

An explicitly selected LoRA expert must be embedded in the same CLS3 file as
the Core model. Only that expert's tensors are copied into memory. `auto` uses
a deterministic keyword router, activates at most one expert, and falls back to
Core when the routed expert is unavailable. A learned router and
RAM-budgeted multi-expert caching are not implemented yet. The current
`--ram-budget` check covers only Core and adapter weight storage; it is a lower
bound, not a hard process-RSS limit, because activations and runtime overhead
are not included.

`--backend gpu` is accepted but does not perform GPU inference in this build.
The CLI says so explicitly and continues on the CPU.

---

## `cls inspect`

Print the container header, metadata, tensor table and expert table.

```sh
cls inspect <model.cls> [--json] [--full]
```

| Option | Meaning |
| ------ | ------- |
| `--json` | machine-readable output |
| `--full` | verify the file, section and tensor checksums |

```sh
cls inspect build/demo.cls
cls inspect build/demo.cls --json
```

---

## `cls tokenize`

Encode text with the tokenizer stored in a model.

```sh
cls tokenize <model.cls> --text <text> [--json] [--ids-only]
```

| Option | Meaning |
| ------ | ------- |
| `--text <text>` | text to encode (required; may be empty) |
| `--json` | array of `{id, text}` objects |
| `--ids-only` | space-separated token ids, suitable for `detokenize` |

```sh
cls tokenize build/demo.cls --text "the runtime" --json
cls tokenize build/demo.cls --text "the runtime" --ids-only
```

The human-readable form prints the token count, byte count and each token with
its id and a display escape for special bytes (`\n`, `\t`, and so on).

---

## `cls detokenize`

Decode token ids with the model tokenizer.

```sh
cls detokenize <model.cls> --ids <id,id,...>
```

Ids are comma-separated decimal integers. Out-of-range ids are rejected. The
decoded bytes are written raw to stdout with no added newline.

```sh
cls detokenize build/demo.cls --ids 1,4,5,6
```

---

## `cls bench`

Measure throughput. Two modes:

### CPU prefill / decode

```sh
cls bench <model.cls> [--prefill N] [--decode N] [--json]
```

| Option | Default | Meaning |
| ------ | ------- | ------- |
| `--prefill <n>` | `128` | tokens fed in the first forward pass |
| `--decode <n>` | `64` | tokens generated one step at a time |
| `--json` | off | JSON result |

The benchmark uses the model context limit and a deterministic token stream.

```sh
cls bench build/demo.cls --prefill 64 --decode 64
cls bench build/demo.cls --prefill 128 --decode 64 --json
```

JSON fields: `backend`, `prefill_tokens`, `prefill_seconds`,
`prefill_tokens_per_second`, `decode_tokens`, `decode_seconds`,
`decode_tokens_per_second`, `time_to_first_token_seconds`.

### GPU matmul

```sh
cls bench <model.cls> --backend gpu [--json]
```

Loads the model (to validate the path and initialize the runtime), then runs a
512×512×2048 D3D12 matmul benchmark after a warmup. This measures the compute
backend, not model inference.

JSON fields: `backend`, `adapter`, `rows`, `cols`, `inner`, `matmul_seconds`,
`gflops`.

```sh
cls bench build/demo.cls --backend gpu --json
```

If no D3D12 adapter is present, the command fails with an error instead of
silently benchmarking the CPU.

---

## `cls doctor`

Report platform, compiler, CPU features, GPU and available backends.

```sh
cls doctor [--json] [--gpu-test]
```

| Option | Meaning |
| ------ | ------- |
| `--json` | JSON report |
| `--gpu-test` | initialize D3D12 and run a reference matmul self-test |

```sh
cls doctor
cls doctor --json
cls doctor --gpu-test
```

The self-test compares a small GPU matmul against a CPU reference. A passing
result prints `GPU test : ok (...)`; a failing result prints the reason and exits
non-zero.

---

## `cls diff`

Compare two model containers structurally.

```sh
cls diff <old.cls> <new.cls>
```

Both files are fully verified first. The command reports metadata keys that were
added, removed or changed, tensors that were added, removed, resized or had a
different payload hash, and experts that differ. It exits `0` when the models
match structurally and `1` when differences were found.

```sh
cls diff build/checkpoints/epoch-10.cls build/demo.cls
```

---

## Exit codes

| Code | Meaning |
| ---- | ------- |
| `0` | success |
| `1` | command failure, invalid usage, or structural differences from `diff` |

Errors are printed as `[Core:Error] message` on stderr. Use `--debug` for more
context.

## Recommended workflow

```sh
# 1. Check the machine.
cls doctor --gpu-test

# 2. Train a small model.
cls train examples/data --output build/demo.cls \
  --vocab 512 --context 64 --embd 64 --heads 4 --layers 2 --ffn 128 \
  --epochs 200 --batch 8 --lr 0.001

# 3. Inspect and generate.
cls inspect build/demo.cls
cls run build/demo.cls --prompt "The runtime" --max-tokens 64

# 4. Measure.
cls bench build/demo.cls --prefill 64 --decode 64
cls bench build/demo.cls --backend gpu --json
```
