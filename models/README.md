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

## N0lanV4 preparation

`TrainingSet/train.ps1` prepares the next local two-stage run from the expanded
Core/Wikipedia corpus and the 627-example Chat set. Its default profile is
about 1.71 million parameters, vocabulary 4096, context 256, eight Core epochs,
and 15 Chat epochs. The run is CPU-only with the current trainer; D3D12
accelerates only the separate matrix-multiplication test. No N0lanV4 checkpoint
has been completed yet. Manual quality prompts are in
`TrainingSet/Evaluation/README.md`.
