# TrainingSet

Hand-written English corpus for the `N0lanV3` model. It is split into two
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

## Training order

```sh
# 1. Base knowledge
cls train TrainingSet/Core --output models/N0lanV3-base.cls \
  --vocab 2048 --context 128 --embd 128 --heads 4 --layers 4 --ffn 320 \
  --epochs 80 --batch 8 --lr 0.0004 --stride 64

# 2. Dialogue fine-tune
cls train TrainingSet/Chat --output models/N0lanV3.cls \
  --resume models/N0lanV3-base.cls --chat-format user-assistant \
  --epochs 20 --batch 8 --lr 0.00005
```

The `All/` folder is retained as a reserved aggregate location. Train from
`Core/` for knowledge or `Chat/` for dialogue; do not copy the same files into
`All/`, since training the parent tree would then duplicate examples.

The Chat pass must use `--chat-format user-assistant`; otherwise the role
prefixes are treated as ordinary prose. The resulting model stores the chat
format in its metadata and `cls run` uses dialogue prompting automatically.
