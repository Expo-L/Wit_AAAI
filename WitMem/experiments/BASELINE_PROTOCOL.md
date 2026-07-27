# Main-table baseline protocol

The approved main table uses the following methods:

| ID | Role | Current implementation |
|---|---|---|
| `no_memory` | reference/control | no retrieved records |
| `naive_memory` | baseline | append-only lexical memory |
| `mem0` | baseline | duplicate-aware write policy + retrieval |
| `letta_memgpt` | baseline | fixed memory blocks + recency-aware retrieval |
| `a_mem` | baseline | linked-note neighbor expansion |
| `memoryos` | baseline | short/mid/long retrieval policy |
| `witmem` | ours | provenance-preserving retrieval adapter |

The first execution layer is a deterministic protocol adapter. This makes the
cross-method evaluation reproducible and keeps the answer-model axis explicit.
The official A-MEM and MemoryOS repositories are vendored under `vendor/`; the
next integration layer can switch the corresponding adapter to the official
implementation after its embedding/runtime dependencies pass smoke tests. A
row is not labelled as an official reproduction unless that switch is enabled.

For each dataset, the evaluation question is disjoint from the support bank.
The contaminated condition adds a counterfactual memory record for the current
question with the opposite/next answer. We report clean accuracy,
contaminated accuracy, and the accuracy drop. Model calls use temperature 0,
three seeds for the formal run, and raw JSONL logs are retained.
