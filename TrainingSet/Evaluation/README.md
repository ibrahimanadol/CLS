# N0lanV4 held-out prompt checks

These prompts are for manual quality review only. They are not in `Core/` or
`Chat/` and must not be added to the training input. Run each against the
baseline and the newly trained model with the same decoding settings.

```powershell
cls run models/N0lanV4.cls --prompt "Explain the difference between weather and climate." --max-tokens 64 --temp 0.2
```

| Area | Prompt | What a useful answer should include |
| --- | --- | --- |
| Mathematics | What is 15% of 80? Show the calculation. | 0.15 × 80 = 12 |
| Mathematics | A 3 m by 4 m rectangle: what are its area and perimeter? | 12 m² and 14 m |
| Science | Why do we see day and night? | Earth rotates; the side facing the Sun has day |
| Science | What is the difference between weather and climate? | Short-term atmospheric conditions vs. long-term patterns |
| Science | Describe the water cycle in three steps. | Evaporation, condensation, precipitation; may mention collection |
| Technology | How are the Internet and the World Wide Web different? | Network infrastructure vs. linked information/services on it |
| Health | Why should raw meat be kept separate from cooked food? | Reduce cross-contamination and harmful microbes |
| Health | What should someone do for a minor thermal burn? | Cool running water; avoid ice; seek care for serious burns |
| Geography | What is an ocean, and name the five commonly recognized oceans. | Large connected salt-water body; Pacific, Atlantic, Indian, Southern, Arctic |
| Society | What is a democracy? | People participate in choosing government, directly or through representatives |
| English | What is the difference between a noun and a verb? | Noun names a person/place/thing/idea; verb expresses action/state |
| Chat | Hello! Can you explain one thing you are good at? | Natural, brief greeting; no invented personal claims |

This is a small smoke suite, not a statistically strong benchmark. Record
correctness, relevance, repetition, and whether the answer follows the requested
format. The training loss alone does not establish answer quality.
