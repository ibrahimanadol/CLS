# Next-phase plan: core-resident, expert-on-demand, chat-orchestrated

Status: implementation in progress
Target: the model generation after the current `N0lanV3` baseline
Scope: model architecture, dataset split, router, runtime, SDK, CLI, hardware

## Implementation progress

- **M0 - measurement baseline:** implemented token-weighted train/eval loss,
  deterministic file-level Core holdout, chat-example holdout, and tokenizer
  training on the training split. CLI and C SDK training share these semantics.
- **M1 - expert package/load path:** CLS3 validates typed expert records;
  named LoRA tensors can be loaded, activated, and unloaded explicitly. Core
  checkpoints with legacy transposed FFN/output-head shape metadata remain
  loadable.
- **M2 - first router:** deterministic keyword routing is available with
  `--expert auto`. `route_prompt()` reports a confidence and reason, and the CLI
  logs both; low-confidence turns fall back to Core. A learned classifier is
  still future work.
- **M3 - resident runtime:** Core remains loaded while LoRA experts are loaded
  on demand. `--max-experts` keeps an LRU cache of adapters, `--ram-budget`
  applies a weights-only lower-bound check (not a hard process-RSS limit), and
  chat accepts an explicit system prompt and trims complete turns.
- **M4 - expert training and learning:** `cls train` creates or updates LoRA
  experts with frozen Core, and `cls learn` wraps an update with a before/after
  held-out quality gate. Optimizer state is still not serialized.
- **M5 - runtime performance:** incremental KV cache (prefill + decode),
  row-parallel matrix kernels (`--threads`), Q8_0/Q4_0 storage with `cls
  quantize`, resident-weight GPU linear layers (`--backend gpu`), `cls eval`,
  `cls benchmark`, `cls bench`, and `cls registry` are implemented.
- **Remaining:** process-level RAM accounting, learned routing and calibration,
  SDK expert controls, full GPU attention/KV offload, learning-rate/training
  state serialization, and the larger parameter/context/vocabulary profiles.

## 1. Goal

Keep the CLS design principle: a small local runtime that knows what it has
loaded and why. The next generation changes the deployment shape, not the
project identity.

The target behaviour is:

1. **Core is always resident.** A small general model is loaded once into RAM.
   It provides language, grammar, basic reasoning, safety policy and the
   conversation loop.
2. **Experts are loaded on demand.** Each domain (mathematics, health,
   daily life, world, social, safety, thinking) is a separate adapter or
   parameter block. The router selects only the expert needed for the current
   question.
3. **Chat is the orchestration layer.** Chat is not the knowledge store. It is
   the conversation policy and system-prompt layer that formats turns, selects
   an expert, injects instructions, keeps short-term context and decides when to
   fall back to Core.
4. **Memory is bounded.** Experts are cached with an LRU policy and a hard RAM
   budget. Loading is explicit, observable and reversible.
5. **Everything remains local.** No cloud dependency, no hidden model download,
   no runtime account. The same CLS3 container, C ABI and log protocol remain.

This is the same "continual learning / expert blocks" idea already reserved in
the CLS3 expert table, now made real in the runtime.

## 2. Current baseline

What exists today:

| Item | Current value |
| ---- | ------------- |
| Model | `N0lanV3` |
| Architecture | decoder-only Transformer |
| Parameters | about 1.115M |
| Vocabulary | 2048 byte-level BPE |
| Context | 128 tokens |
| Embedding / heads / layers / FFN | 128 / 4 / 4 / 320 |
| Norm / position / activation | RMSNorm / RoPE / GELU |
| Training | single process, row-parallel matrix kernels via `--threads`, AdamW, cosine schedule |
| Data | `TrainingSet/Core` and `TrainingSet/Chat` |
| Inference | CPU with incremental KV cache (prefill plus decode); `--backend gpu` offloads linear layers only |
| Expert table | present in CLS3, but the trainer writes zero experts |

The current model is one dense checkpoint. All knowledge and all dialogue
behaviour share the same weights. That is the limitation this plan removes.

### 2.1 Observed response instability

The current checkpoints are experimental and do not yet produce reliable
answers. The observed instability is a model/data/training limitation, not
evidence of unstable CPU or hardware behaviour.

Main causes and measurements:

- **Limited capacity:** the model has 1,115,264 parameters, a 2048-token
  vocabulary and a context length of 128 tokens. The embedding and output
  vocabulary layers alone use a substantial part of this small parameter
  budget.
- **Very small corpus:** the Core run contains about 35.6K tokenizer tokens.
  The Chat set contains 627 examples and about 23.6K tokenizer tokens. This is
  far too little varied text to establish broad English fluency.
- **Chat distribution is narrow:** 488 of the 627 Chat examples are short
  question/answer pairs. Their repeated `User:` / `Assistant:` structure can
  teach surface patterns without teaching robust answer generation.
- **Weak and limited evaluation:** the Chat evaluation split contains only 31
  examples. Its loss is not a reliable estimate of generalization or answer
  quality. The 30-epoch fine-tune reached an evaluation loss of about 3.09
  (per-token perplexity about 22), yet direct prompt tests still produced
  repetitive and incoherent responses.
- **Core starts undertrained:** after the 15-epoch base run, evaluation loss
  was about 6.15. A separate higher-learning-rate continuation reduced
  training loss while evaluation loss first improved and then regressed,
  indicating overfitting.

Therefore, falling training or evaluation loss alone does not prove that the
model answers correctly. Improving reliability requires more varied English
data, a larger model, a context length appropriate to the task, and a separate
representative held-out test set. Chat should remain a conversation and
system-instruction layer, not a substitute for Core knowledge. Until those
changes are evaluated successfully, these checkpoints must be described as
experimental rather than reliable assistants.

## 3. Target runtime shape

```text
process start
  |
  +-- load tokenizer and Core weights            (always)
  +-- load router lexicon / classifier           (always, small)
  +-- load chat policy and system prompt         (always, small)
  |
user turn
  |
  +-- Chat layer normalises the turn
  +-- Router scores domains
  +-- Expert cache: hit -> reuse, miss -> load
  +-- Build prompt: system + domain + recent turns + user
  +-- Generate with Core + selected expert
  +-- Update conversation state
  +-- Unload least-recently-used expert if over budget
```

### 3.1 Core

Core is the resident base model. It owns:

- English language and grammar
- basic reasoning and instruction following
- safety policy and refusal behaviour
- the conversation loop and identity
- the router head or router feature extractor

Core must stay useful on its own. If an expert is missing or the router is not
confident, the session answers from Core and says less, rather than failing.

### 3.2 Experts

An expert is additional capacity for one domain. Two implementations are
possible:

| Option | Description | RAM per expert | Switch cost | Recommendation |
| ------ | ----------- | -------------- | ----------- | -------------- |
| Dense expert | full separate checkpoint per domain | high | high | only for domains that diverge heavily |
| LoRA adapter | low-rank A/B matrices applied to Core projections | low | low | default for the next stage |
| MoE inside the block | routed feed-forward experts | medium | medium | later, after the adapter path works |

The CLS3 `ExpertEntryRecord` already has `type`, `rank`, `param_offset`,
`param_count` and `weight`, which is enough for LoRA-style records. The next
stage should use LoRA adapters first, because they keep Core resident and make
expert switching cheap.

Planned expert domains:

- `mathematics`
- `health`
- `daily_life`
- `world`
- `social`
- `safety`
- `thinking`
- `english`

The exact split is listed in section 5.

### 3.3 Chat

Chat is a policy layer with four jobs:

1. format the conversation as `System:`, `User:` and `Assistant:` turns;
2. decide whether the turn is small talk, identity, a knowledge question, a
   task or an emergency;
3. ask the router for a domain and inject a short domain directive;
4. keep a bounded recent-turn window and trim it before the context limit.

Chat may be implemented as a small adapter plus a prompt template. It must not
be a second full model. The system prompt is a first-class runtime object, not a
hard-coded string in the CLI.

Example prompt built by the chat layer:

```text
System: You are N0lanV3. Answer in English. Be brief and accurate.
Domain: mathematics
User: What is 12 times 8?
Assistant:
```

## 4. Router

The router is the only component allowed to decide which expert is loaded. It
must be deterministic enough to test and cheap enough to run on every turn.

### 4.1 Stage 1: rules

- lowercase the prompt
- match domain lexicons and aliases
- detect explicit directives such as `[math]`, `[health]`, `[think]`
- detect emergency vocabulary first, so safety wins over other domains
- detect greetings and identity questions for the chat layer

### 4.2 Stage 2: learned classifier

- a small linear or embedding classifier trained on prompt/domain pairs
- input: token ids or a pooled Core embedding
- output: domain scores and a confidence value
- stored as a small tensor block in the Core package
- trained from `TrainingSet/Router/`

### 4.3 Selection policy

```text
if emergency:             safety expert, high priority
elif greeting/identity:   chat layer only, no knowledge expert
elif best_score >= high:  load best expert
elif best_score >= low:   load best expert and keep Core active
else:                     Core only
```

Rules:

- never load more than `--max-experts` (default 2)
- blend at most two experts, with weights from the router
- unload by LRU when the RAM budget is exceeded
- log every decision

Required logs:

```text
[Router:Classify] domain=mathematics confidence=0.91 source=rules
[Expert:Load] mathematics type=lora rank=8 bytes=393216
[Expert:Reuse] mathematics hits=4
[Expert:Unload] world reason=ram-budget
[Session:Fallback] reason=low-confidence
```

## 5. Dataset split for the next stage

The current `Core` contains both general language and all domain knowledge.
The next stage separates them.

```text
TrainingSet/
  All/                  aggregate folder for one-shot experiments only
  Core/                 resident model data
    English/            language, grammar, reading, writing
    Thinking/           logic, instructions, study, problem solving
    Safety/             policy, refusal, emergency routing rules
    Chat/               conversation behaviour and system-prompt examples
  Experts/
    Mathematics/
    Health/
    DailyLife/
    World/
    Social/
    SafetyDetails/
    ThinkingTools/
  Router/
    router.txt          prompt <TAB> domain
    aliases.txt         domain aliases and negative keywords
  Chat/
    system_prompts.txt  identity, tone, boundaries
    conversation.txt    multi-turn dialogue
    instructions.txt    short user/assistant pairs
```

`All/` stays in the tree as the aggregate view. It is not the production
training target, because mixing prose and dialogue in one pass would blur the
Core/Expert/Chat separation.

## 6. Next-stage upgrades: parameters, context, vocabulary, hardware

These are the four dimensions explicitly scheduled for the next update. The
numbers below are proposed profiles, not final commitments.

### 6.1 Parameters

| Profile | Core | Expert | Total resident | Use |
| ------- | ---- | ------ | -------------- | --- |
| Embedded | 2M | 0.25M LoRA | < 32 MB | small devices, fast demos |
| Desktop | 8M | 1M LoRA | < 256 MB | default next target |
| Workstation | 30M | 4M LoRA | < 1 GB | quality-focused local use |

Recommended next target: **Desktop profile**. It is large enough to improve
grammar and reasoning visibly, but still trains on one CPU in a reasonable
time and runs comfortably in RAM.

Rules:

- Core stays dense and always loaded.
- Experts are LoRA adapters by default.
- A dense expert is allowed only when an adapter cannot represent the domain.
- The parameter budget is part of the model metadata and is checked at load.

### 6.2 Context

| Stage | Context | Notes |
| ----- | ------- | ----- |
| Current | 128 | baseline |
| Next | 256 | Core default; fits most facts and short dialogues |
| Later | 512 | chat and multi-turn sessions, RoPE scaling if needed |

Requirements:

- train Core at the target context, not only at 128
- reserve part of the context for the system prompt and recent turns
- trim conversation state by whole turns, never mid-token
- log the context budget at session start
- test long-prompt behaviour separately from short Q&A

### 6.3 Vocabulary

| Stage | Vocabulary | Notes |
| ----- | ---------- | ----- |
| Current | 2048 | baseline |
| Next | 4096 | better English coverage at modest cost |
| Later | 8192 | only if data and evaluation justify it |

Requirements:

- retrain byte-level BPE on Core plus expert text, not on Chat alone
- keep byte fallback so there is never an unknown token
- reserve ids for `PAD`, `BOS`, `EOS`, `UNK`
- optionally add role tokens for `system`, `user`, `assistant`; keep the text
  prefixes as a fallback so old models still load
- store the tokenizer in every Core checkpoint and reuse it for experts

### 6.4 Hardware and memory

| Area | Next-stage target |
| ---- | ----------------- |
| CPU | AVX2 + FMA baseline, optional AVX-512 path |
| RAM | hard budget flag, default 256 MB for Desktop profile |
| Loading | mmap Core, explicit expert read/attach, LRU cache |
| Quantization | f32 baseline, f16/q8 for expert adapters, q4 later |
| GPU | D3D12 matmul for loaded experts, CPU fallback |
| Metrics | peak RSS, load latency, switch latency, tok/s |

Requirements:

- `--ram-budget <bytes>` is enforced before an expert is attached
- `--max-experts <n>` limits the cache
- expert load is atomic: a failed load leaves the session on Core
- the runtime reports what is loaded through `cls_session_stats`
- no expert is loaded at process start

## 7. Training plan

```text
1. Core base
   train Core from scratch with the next parameter/context/vocab profile

2. Expert adapters
   for each domain:
     resume Core
     freeze Core weights
     train a LoRA adapter on TrainingSet/Experts/<domain>

3. Chat adapter
   resume Core
   train the chat/system-prompt adapter on TrainingSet/Chat

4. Router
   train or calibrate the router on TrainingSet/Router

5. Package
   write Core + expert records into CLS3
   verify checksums, inspect the expert table, run the acceptance suite
```

Training rules:

- Core is trained once; experts do not rewrite it.
- Each expert has its own train/eval split.
- Chat is trained after Core, before packaging.
- Router accuracy is measured on held-out prompts, not on the training set.
- A missing or broken expert must not break Core inference.

## 8. CLI and SDK changes

### CLI

```sh
# inspect the package and list experts
cls inspect models/N0lanV4.cls
cls experts list models/N0lanV4.cls

# normal run: router chooses the expert
cls run models/N0lanV4.cls --prompt "What is 12 times 8?"

# force one expert or disable routing
cls run models/N0lanV4.cls --prompt "..." --expert mathematics
cls run models/N0lanV4.cls --prompt "..." --expert none

# memory policy
cls run models/N0lanV4.cls --ram-budget 256MB --max-experts 2

# explicit system prompt
cls run models/N0lanV4.cls --system "Answer in English. Be brief."
```

New training flags:

```text
--expert <name>          train one expert adapter
--adapter lora           adapter type
--rank <n>               LoRA rank
--freeze-core            keep Core weights fixed
--router-data <path>     router training data
```

### C SDK

Add to the session options:

```c
const char* core_path;
const char* experts_path;
uint64_t ram_budget;
uint32_t max_experts;
const char* system_prompt;
int expert_policy;   /* auto, fixed, none */
```

Add calls:

```c
cls_session_set_system_prompt(...);
cls_session_set_expert(...);
cls_session_list_experts(...);
cls_session_stats(...);   /* resident bytes, loaded experts, cache hits */
```

The ABI stays additive. Existing sessions that pass only a model path keep
working in Core-only mode.

## 9. Milestones and acceptance criteria

| Milestone | Deliverable | Acceptance |
| --------- | ----------- | ---------- |
| M0 | this plan and baseline freeze | documents agree with code |
| M1 | expert read/write in CLS3 | `inspect` shows real expert records |
| M2 | rule router and `--expert` | correct domain on the router test set |
| M3 | Core-resident runtime + LRU | no expert loaded at start; RAM budget enforced |
| M4 | larger Core profile | training and inference complete within target time |
| M5 | expert adapters | each domain improves its held-out loss |
| M6 | chat/system-prompt layer | multi-turn English dialogue, stops on new `User:` |
| M7 | quantization and GPU matmul | quality within tolerance, lower RAM |
| M8 | packaging and docs | one-command run, reproducible build |

Definition of done for the next generation:

- process start loads Core only
- a mathematics prompt loads only the mathematics expert
- a greeting does not load a knowledge expert
- an emergency prompt prefers the safety expert
- a missing expert falls back to Core with a clear log line
- peak RSS stays under the configured budget
- all existing CLI, C SDK and CTest checks still pass

## 10. Risks

| Risk | Mitigation |
| ---- | ---------- |
| Router picks the wrong expert | rules first, confidence threshold, Core fallback, per-domain tests |
| Experts interfere with Core | freeze Core, low-rank adapters, small learning rate |
| Catastrophic forgetting | never fine-tune Core on one domain only; keep a replay sample |
| RAM blow-up | hard budget, LRU, quantization, max-expert cap |
| Slow expert switching | mmap, cached adapters, measure switch latency |
| Context growth hurts quality | train at the target context, evaluate long prompts separately |
| Small data overfits | early stopping on held-out loss, report eval not train loss |
| Format churn breaks old models | additive CLS3 fields, version checks, keep Core-only path |

## 11. Non-goals

- competing with large hosted models on general intelligence
- web browsing, tool use, vision or audio in this phase
- persistent user memory or personal profiles
- training a huge mixture-of-experts network
- changing the log protocol or the C ABI in a breaking way

## 12. Open decisions

1. Single CLS3 package with expert records, or separate expert files?
   Recommendation: single package for distribution, separate files for training.
2. LoRA-only experts, or dense experts for selected domains?
   Recommendation: LoRA first, revisit only if a domain fails.
3. Should chat be a trained adapter or prompt-only?
   Recommendation: prompt template first, small adapter second.
4. Is `All/` a build product or a hand-maintained folder?
   Recommendation: hand-maintained aggregate folder for experiments, not the
   production training target.
5. Which profile is the default: Embedded, Desktop or Workstation?
   Recommendation: Desktop, with Embedded kept as a smoke-test profile.
