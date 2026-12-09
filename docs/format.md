# CLS3 model format

CLS3 is the on-disk container produced by `cls train` and read by the runtime,
the CLI and the SDK. It is self-describing, little-endian, 64-byte aligned and
designed to be memory-mapped and validated without trusting any size or offset
found in the file.

This document describes format version **1**. A container declares its version
in both the header and the footer; a reader that does not understand a version
must reject the file.

## Design rules

- All integers are little-endian.
- Every section starts on a 64-byte boundary.
- The header and footer carry the same file checksum.
- Every section and every tensor carries an FNV-1a 64 checksum.
- Counts, ranks, offsets and sizes are bounds-checked with overflow-safe
  arithmetic. A malformed file is rejected, never partially trusted.
- Metadata is a small `key=value` text block, so it can be read with `strings`
  when a hex editor is not at hand.
- Checksums are integrity checks, **not** a cryptographic signature. They
  detect corruption and accidental edits; they do not authenticate a publisher.

## High-level layout

```
+----------------------------+  offset 0
| FileHeader (48 bytes)      |
+----------------------------+
| SectionEntry[5]            |  section directory
+----------------------------+
| padding to 64 bytes        |
| Metadata section           |
| padding to 64 bytes        |
| Tokenizer section          |
| padding to 64 bytes        |
| TensorTable section        |
| padding to 64 bytes        |
| TensorData section         |
| padding to 64 bytes        |
| ExpertTable section        |
| padding to 64 bytes        |
| FileFooter (32 bytes)      |  end of file
+----------------------------+
```

The writer always emits the five section kinds in the order shown. The reader
looks sections up by type, so future versions may add sections or reorder them
without breaking this reader, as long as the version stays compatible.

## FileHeader (48 bytes)

| Offset | Size | Field           | Meaning |
| ------ | ---- | --------------- | ------- |
| 0      | 4    | `magic`         | `"CLS3"` |
| 4      | 2    | `version`       | format version, currently `1` |
| 6      | 2    | `header_size`   | `sizeof(FileHeader)`, currently `48` |
| 8      | 4    | `flags`         | reserved, `0` |
| 12     | 4    | `section_count` | number of directory entries, currently `5` |
| 16     | 4    | `reserved`      | `0` |
| 20     | 8    | `file_size`     | total file length in bytes |
| 28     | 8    | `file_hash`     | FNV-1a 64 over `[48, file_size - 32)` |
| 36     | 8    | `reserved2`     | `0` |
| 44     | 4    | `reserved3`     | `0` |

The file checksum covers the section directory and all section bytes, but not
the header itself or the footer. The footer repeats the checksum so a truncated
or extended file is detectable from either end.

## FileFooter (32 bytes)

| Offset | Size | Field           | Meaning |
| ------ | ---- | --------------- | ------- |
| 0      | 4    | `magic`         | `"FIM3"` |
| 4      | 4    | `version`       | format version |
| 8      | 4    | `section_count` | must equal the header value |
| 12     | 8    | `file_hash`     | must equal the header value |
| 20     | 8    | `reserved`      | `0` |
| 28     | 4    | `reserved2`     | `0` |

## SectionEntry (32 bytes)

Immediately after the header, `section_count` entries follow.

| Offset | Size | Field   | Meaning |
| ------ | ---- | ------- | ------- |
| 0      | 4    | `type`  | section type, see below |
| 4      | 4    | `flags` | reserved, `0` |
| 8      | 8    | `offset`| absolute file offset, 64-byte aligned |
| 16     | 8    | `size`  | section byte length |
| 24     | 8    | `hash`  | FNV-1a 64 of the section bytes |

Section types:

| Value | Name          | Contents |
| ----- | ------------- | -------- |
| 1     | `Metadata`    | UTF-8 `key=value` lines |
| 2     | `Tokenizer`   | serialized BPE tokenizer |
| 3     | `TensorTable` | array of `TensorEntry` |
| 4     | `TensorData`  | concatenated, 64-byte-aligned tensor payloads |
| 5     | `ExpertTable` | array of `ExpertEntryRecord` |

The reader validates that sections do not overlap, stay inside the file, are
aligned, and (in full verification mode) match their checksums. The metadata
section is required. The tokenizer, tensor table/data and expert table are
optional at the container level; a transformer model requires its tensors and
tokenizer to be present, which the transformer loader enforces.

## Metadata section

A sequence of UTF-8 lines:

```
key=value\n
```

Keys and values may not contain a newline; keys may not contain `=`. Blank
lines and lines starting with `#` are ignored by the reader. The writer always
adds:

| Key                    | Example       | Meaning |
| ---------------------- | ------------- | ------- |
| `format`               | `cls3`        | container family |
| `format.version`       | `1`           | container version |
| `arch`                 | `transformer` | model architecture |
| `name`                 | `demo`        | human-readable model name |
| `cls.version`          | `1.0.0`       | writer version |
| `created.unix`         | `1796838187`  | creation time, seconds since epoch |
| `tokenizer`            | `bpe`         | tokenizer family |
| `tokenizer.vocab`      | `512`         | vocabulary size |
| `tokenizer.merges`     | `252`         | number of learned merges |
| `transformer.vocab`    | `512`         | vocabulary size |
| `transformer.context`  | `64`          | maximum context length |
| `transformer.embd`     | `64`          | embedding width |
| `transformer.heads`    | `4`           | attention heads |
| `transformer.layers`   | `2`           | transformer blocks |
| `transformer.ffn`      | `128`         | feed-forward width |
| `transformer.params`   | `131392`      | parameter count |
| `transformer.rms_eps`  | `0.000010`    | RMSNorm epsilon |
| `transformer.rope_base`| `10000.0`     | RoPE base frequency |
| `training.*`           | varies        | epochs, batch, lr, losses, tokens, bytes, seed, duration |

Checkpoints use `training.epoch` and `training.step` keys in addition to the
run-wide `training.*` values.

Unknown keys must be preserved and ignored.

## Tokenizer section

A versioned byte-level BPE tokenizer:

| Offset | Size | Field | Meaning |
| ------ | ---- | ----- | ------- |
| 0      | 4    | `version` | `1` |
| 4      | 4    | `vocab`   | token count |
| 8      | 4    | `merges`  | merge count |
| 12     | 4    | `reserved`| `0` |
| 16     | ...  | tokens    | `vocab` entries: `uint32 length` + bytes |
| ...    | ...  | merges    | `merges` entries: `left`, `right`, `result` (3 × `uint32`) |

Token ids:

| Range     | Meaning |
| --------- | ------- |
| 0         | `<pad>` |
| 1         | `<bos>` |
| 2         | `<eos>` |
| 3         | `<unk>` (reserved; byte-level encoding never needs it) |
| 4..259    | the 256 raw byte symbols |
| 260..     | learned merge tokens |

Because every byte is representable, any UTF-8 input can be encoded and decoded
without an unknown token. Invalid UTF-8 is treated as raw bytes.

## TensorTable and TensorData

The tensor table is a packed array of `TensorEntry` records, 128 bytes each:

| Offset | Size | Field    | Meaning |
| ------ | ---- | -------- | ------- |
| 0      | 64   | `name`   | NUL-padded ASCII name |
| 64     | 4    | `dtype`  | dtype enum |
| 68     | 4    | `rank`   | number of dimensions, at most 4 |
| 72     | 32   | `dims`   | 4 × `uint64`; unused entries are `0` |
| 104    | 8    | `offset` | relative to the tensor-data section, 64-byte aligned |
| 112    | 8    | `size`   | payload byte length |
| 120    | 8    | `hash`   | FNV-1a 64 of the payload |

Dtypes:

| Value | Name  | Status |
| ----- | ----- | ------ |
| 0     | `f32` | written and read |
| 1     | `f16` | read, converted to f32 |
| 2     | `bf16`| read, converted to f32 |
| 3     | `q8_0`| reserved, rejected |
| 4     | `q4_0`| reserved, rejected |

The writer currently emits `f32` only. Tensor payloads are stored consecutively
inside the tensor-data section, each starting on a 64-byte boundary. Empty
tensors have a zero size and still get an aligned offset.

### Transformer tensor names

Matrices are stored as `[out, in]` with row-major layout; activation sequences
are `[tokens, dim]`.

| Name                       | Shape          |
| -------------------------- | -------------- |
| `tok_emb.weight`           | `[vocab, embd]` |
| `layer.{l}.attn_norm.weight` | `[embd]` |
| `layer.{l}.wq.weight`      | `[embd, embd]` |
| `layer.{l}.wk.weight`      | `[embd, embd]` |
| `layer.{l}.wv.weight`      | `[embd, embd]` |
| `layer.{l}.wo.weight`      | `[embd, embd]` |
| `layer.{l}.ffn_norm.weight`| `[embd]` |
| `layer.{l}.w1.weight`      | `[ffn, embd]` |
| `layer.{l}.w2.weight`      | `[embd, ffn]` |
| `final_norm.weight`        | `[embd]` |
| `lm_head.weight`           | `[vocab, embd]` |

`{l}` is the zero-based layer index.

## ExpertTable

Reserved for the continual-learning / expert-block identity of the project. The
table is a packed array of `ExpertEntryRecord`, 80 bytes each:

| Offset | Size | Field          | Meaning |
| ------ | ---- | -------------- | ------- |
| 0      | 48   | `name`         | NUL-padded expert name |
| 48     | 4    | `type`         | `0` = core, `1` = LoRA-style |
| 52     | 4    | `rank`         | low-rank dimension, `0` for dense blocks |
| 56     | 8    | `param_offset` | start of the parameter range |
| 64     | 8    | `param_count`  | number of parameters |
| 72     | 4    | `weight`       | blend or routing weight |
| 76     | 4    | `reserved`     | `0` |

Expert names are unique within a model. Type `0` is reserved for the Core
record and must have rank `0`; type `1` identifies a LoRA adapter and must have
a positive rank. Weights must be finite. Unsupported types, duplicate names,
invalid ranks and overflowing parameter ranges are rejected by both the reader
and writer.

LoRA tensor association uses the following name convention:

```text
expert.<expert-name>.<target-parameter>.lora_a
expert.<expert-name>.<target-parameter>.lora_b
```

The A matrix has shape `[input_width, rank]`; the B matrix has shape
`[rank, output_width]`. Expert records remain optional, so existing Core-only
CLS3 files are unchanged. The CLI can validate, load and explicitly activate a
named LoRA expert from the same CLS3 file. The trainer does not yet create LoRA
adapters; automatic routing and budgeted caching remain later milestones.

## Verification modes

`cls::VerifyMode` controls how much work the loader performs:

| Mode     | What is checked |
| -------- | --------------- |
| `None`   | magic, version and structural bounds only |
| `Header` | `None` plus header/footer agreement, section directory, alignment, section bounds |
| `Full`   | `Header` plus file checksum, every section checksum and every tensor checksum |

`cls inspect <model> --full` and `cls diff` use `Full`. Normal loading uses
`Header` so startup stays cheap; the default SDK load uses `Header` unless the
caller asks for `CLS_VERIFY_FULL`.

## Writing a model

`cls::ModelWriter` accepts metadata, a serialized tokenizer, tensors and
experts, then writes the file atomically (temporary file + rename). It validates
names, ranks, sizes and dtype support before writing, computes all checksums,
and lays out sections in the canonical order. A failed write never leaves a
half-written model at the destination path.

## Compatibility policy

- Adding metadata keys is compatible.
- Adding sections is compatible if the version stays the same and readers look
  sections up by type.
- Changing any fixed struct, enum value or checksum rule requires a CLS3 version
  bump and a new reader path.
- The ABI version (`CLS_ABI_VERSION`) is independent of the container version.
