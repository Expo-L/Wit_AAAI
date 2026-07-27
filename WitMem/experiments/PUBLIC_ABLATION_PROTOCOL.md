# Main-table-aligned ablation protocol

The primary ablation uses exactly the main-table axes. The older M7 natural
ablation remains a supplementary mechanism analysis, not the primary ablation
table.

| Axis | Main table | Ablation |
|---|---|---|
| Datasets | StrategyQA, GSM8K, ARC-C | identical |
| Models | DeepSeek, GPT relay, Qwen-local, OpenRouter | identical |
| Conditions | clean, contaminated | identical |
| Seeds | 0, 1, 2 | identical |
| Primary metrics | clean accuracy, contaminated accuracy, harm gap | identical |

The ablation rows are only WitMem variants: full WitMem, without re-validation,
without lineage, and without candidate control. External baselines are not
repeated in the ablation rows because their purpose is comparison, not module
attribution. The primary ablation table contains only the three main-table
metrics; stale exposure, provenance probes, and other mechanism counts belong
to a supplementary diagnostic table.

Recommended layout: 16 rows (4 models x 4 WitMem variants), with columns
`Model`, `Variant`, and three dataset groups. Each dataset group contains
`Clean Acc.`, `Contam. Acc.`, and `Harm Gap`, giving 11 columns in total.
For readability, the camera-ready version can split this into four model
panels, each with four rows and the same 11-column header.

For every cell, report the score and the change from Full WitMem:

`variant score (variant - full, percentage points)`.

Thus the table directly answers how much each removed module lowers clean
accuracy, contaminated accuracy, and the harm gap on each of the three main
datasets.
