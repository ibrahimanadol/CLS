# TrainingSet

English training corpus for the N0lan model family. It is split into two
independent stages so that knowledge and dialogue behaviour are not mixed.

## Core - base knowledge

`Core/` is plain explanatory English: definitions, facts, worked examples and
short paragraphs. There are no `Question:` or `Answer:` labels here. The model
learns language and world knowledge from this text.

```
Core/
  English/        Alphabet, Grammar, ReadingWriting, Vocabulary
  Mathematics/    Numbers, Arithmetic, Geometry, Measurement,
                  Fractions, WordProblems
  Health/         Body, Nutrition, FirstAid
  DailyLife/      Time, Home, Food, Travel, Money
  World/          Family, Community, Geography, Nature, Science, Technology
  Social/         Manners, Emotions, Relationships, Culture
  Safety/         Home, Road, Digital, Emergency, Ethics
  Thinking/       Instructions, Logic, Classification, Study, ProblemSolving
```

Files are UTF-8 `.txt`. The trainer reads every file in the tree, so new files
or subdirectories are picked up automatically.

### Wikipedia supplement

`Core/Wikipedia/` adds 74 curated English Wikipedia article extracts across
science, mathematics, health, technology, geography, history, society and
English. The text is cleaned into plain prose and shortened for training;
it supplements rather than replaces the concise instructional material above.
The source manifest, article history links, license notes and refresh script
are in `Wikipedia/`. Review [Wikipedia/SOURCES.md](Wikipedia/SOURCES.md) before
redistributing the corpus.

## Chat - dialogue behaviour

`Chat/` is a small instruction set. Examples are separated by a blank line and
use exactly two role prefixes:

```text
User: What color is the sky?
Assistant: The sky is blue during the day.
```

Files:

- `conversation_greetings.txt` - greetings, identity and small talk
- `conversation_everyday.txt` - restaurant, shop, travel, phone and emergency turns
- `instructions.txt` - short question/answer pairs drawn from the core topics

Every example is a single `User:` / `Assistant:` pair so it fits the context
window without being cut in the middle of a turn.

## Training preparation

`train.ps1` validates UTF-8, file counts, Wikipedia provenance, every Chat
example, and the expert catalog before training. `All/manifest.json` references
the canonical datasets and maps expert domains to source directories; it does
not duplicate corpus files.

Build the CLI, validate the data without training, then start the full run in a
PowerShell terminal:

```powershell
cmake --build build --config Release
powershell -ExecutionPolicy Bypass -File TrainingSet/train.ps1 -ValidateOnly
powershell -ExecutionPolicy Bypass -File TrainingSet/train.ps1
powershell -ExecutionPolicy Bypass -File TrainingSet/train.ps1 -Target Expert -ExpertName mathematics
```

Targets are `All` (Core then Chat), `Core`, `Chat`, or `Expert`. Chat accepts
`-ResumeModel`; expert training defaults to the Chat model and writes
`models/experts/<domain>.cls`. Experts train with a frozen Core and their
category's catalogued text. To continue an existing adapter, provide its
containing model and explicitly opt in:

```powershell
.\TrainingSet\train.ps1 -Target Expert -ExpertName mathematics `
  -ResumeModel models/experts/mathematics.cls -UpdateExpert
```

Updates preserve the model's other experts and Core weights. They use fresh
optimizer state (the current checkpoint format does not save optimizer moments).
Keep the old checkpoint and compare held-out loss and manual regression prompts
before promoting the updated file. For a one-command update with a built-in
before/after quality gate, use `cls learn <model> <dataset> --expert <name>
--output <path> --eval-data <held-out>` instead of the script.

The default profile is 4096 vocabulary, 256 context, width 128, four layers,
and about 1.71 million parameters. Defaults are 8 Core epochs and 15 Chat
epochs; override them with `-CoreEpochs` and `-ChatEpochs`. `-Force` is required
to overwrite existing N0lanV4 artifacts. `-Threads N` enables row-parallel matrix
kernels during training (default `1`; measure first, since tiny models are often
faster serial). The D3D12 backend can offload inference linear layers with
`cls run ... --backend gpu`; training remains on the CPU.

The script exposes `-Vocab`, `-Context`, `-Embedding`, `-Heads`, `-Layers` and
`-FeedForward` for larger Core experiments. Start with a short run and check
the CLI's estimated working-set log against available RAM before committing to
a full schedule; this estimate is conservative but is not an OS memory limit.

Training duration depends on thermals and CPU clock. On the tested i7-14650HX,
the interrupted first run measured about 500 training tokens/second; budget
multiple hours for the default schedule and keep the machine ventilated. The
script saves complete-epoch checkpoints so a user can inspect progress, but
optimizer state is not restored when resuming.

`-Force` is required to overwrite the selected output model.

The Chat pass must use `--chat-format user-assistant`; otherwise the role
prefixes are treated as ordinary prose. The resulting model stores the chat
format in its metadata and `cls run` uses dialogue prompting automatically.

After training, use the fixed manual prompt suite in
[`Evaluation/README.md`](Evaluation/README.md). The suite is intentionally
outside both training directories and should remain held out.
