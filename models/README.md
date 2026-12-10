# Model artifacts

This directory documents locally trained CLS3 model artifacts. Binary `*.cls`
files are intentionally ignored by Git and are not distributed in this source
repository.

## N0lanV3 status

The current experimental baseline uses a decoder-only Transformer with
1,115,264 parameters, a 2048-token byte-level BPE vocabulary, and context length
128. A 15-epoch Core run and a 10-epoch Chat fine-tuning run have completed.
The Chat run contains 627 examples and reached an evaluation loss of 4.1097.

These loss numbers do not establish answer quality. Prompt tests have shown
that the current model does not yet produce reliable answers; further training
and evaluation are in progress. Do not treat this checkpoint as a production
assistant.

The intended final artifact name is `n0lanv3.cls`. Before distributing a model,
record its exact training parameters, evaluation results, and data provenance
here. Model artifacts are research outputs and may have separate redistribution
terms from the CLS software license.

## N0lanV4

`TrainingSet/train.ps1` produced the local N0lanV4 checkpoint from the expanded
Core/Wikipedia corpus and the Chat set: about 1.71 million parameters,
vocabulary 4096, context 256, eight Core epochs and 15 Chat epochs. The tokenizer
and model are stored in `models/N0lanV4.cls`.

Held-out measurements with the current CLI:

```text
cls eval models/N0lanV4.cls TrainingSet/Core/Mathematics --max-windows 8
  loss 5.250965  perplexity 190.750276

cls eval models/N0lanV4.cls TrainingSet/Chat --chat-format user-assistant --max-windows 8
  loss 3.588048  perplexity 36.163415

cls bench models/N0lanV4.cls --prefill 128 --decode 64
  about 7-8k prefill tok/s and 6-7k decode tok/s on the tested i7-14650HX
```

Decode uses the incremental KV cache. `--threads N` and
`--backend gpu` (resident linear-layer offload) can be used for further
benchmarking; on this small model the serial CPU path remains competitive.
`cls benchmark models/N0lanV4.cls --dataset <held-out> --backend both` produces
the profile, quality and CPU/GPU throughput in one report. Answer quality is
still experimental, so treat these numbers as regression baselines, not proof of
a usable assistant. Manual quality prompts are in
`TrainingSet/Evaluation/README.md`.
