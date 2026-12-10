# Evaluation

This directory holds held-out data that must not be used for training.

## heldout_core.txt

Plain explanatory text about mechanisms and cycles: bicycles, compasses,
refrigerators, microwaves, batteries, seed growth, the carbon cycle and related
scientific questions. It is outside the Core training tree.

## heldout_chat.txt

User/Assistant dialogue pairs that were not part of the Chat training corpus.
They cover levers, pulleys, compound machines, bicycles, compasses,
refrigerators and seed growth.

## README.md (this file)

Run the held-out evaluation with the CLI:

```sh
cls eval models/N0lanV5.cls TrainingSet/Evaluation/heldout_core.txt --max-windows 4
cls eval models/N0lanV5.cls TrainingSet/Evaluation/heldout_chat.txt --chat-format user-assistant --max-windows 8
```

Use a whole file for Core data and `--chat-format user-assistant` for dialogue
data. Manual prompts (for example, "What is a lever?" or "Explain how a
refrigerator works") are better for answer-level checks because the loss numbers
only measure prediction quality.
