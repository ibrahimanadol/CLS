# Model artifacts

This directory documents locally trained CLS3 model artifacts. Binary `*.cls`
files are intentionally ignored by Git and are not distributed in this source
repository.

## N0lanV4 status

The previous experimental baseline used a decoder-only Transformer with
1,715,088 parameters, a 4096-token byte-level BPE vocabulary, and context length
256. A 15-epoch Chat fine-tuning run was completed from the expanded Core and
Chat corpus. Its loss numbers do not establish answer quality; the model was
small and mostly incoherent on manual prompts.

## N0lanV5 (in progress)

The current training profile is `vocab 6144`, `context 384`, `embd 192`,
`heads 6`, `layers 5`, `ffn 512`, which gives about 4.1 million parameters.
It is trained with eight Core epochs and 15 Chat epochs on the expanded corpus
(151 curated Wikipedia articles plus the instructional Core files and the
expanded Chat dialogue set). Use:

```powershell
powershell -ExecutionPolicy Bypass -File TrainingSet/train.ps1 -ModelName N0lanV5 `
  -Vocab 6144 -Context 384 -Embedding 192 -Heads 6 -Layers 5 -FeedForward 512 `
  -CoreEpochs 8 -ChatEpochs 15 -Threads 8
```

After training, measure quality on the held-out data:

```text
cls eval models/N0lanV5.cls TrainingSet/Evaluation/heldout_core.txt --max-windows 4
cls eval models/N0lanV5.cls TrainingSet/Evaluation/heldout_chat.txt --chat-format user-assistant --max-windows 8
```

Before distributing a model, record its exact training parameters, evaluation
results, and data provenance here. Model artifacts are research outputs and may
have separate redistribution terms from the CLS software license.
