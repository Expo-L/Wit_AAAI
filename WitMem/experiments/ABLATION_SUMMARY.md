# Approved WitMem ablation package

The project already contained the M7 natural-ablation raw runs. They were not
silently regenerated; the existing JSONL was re-analysed with the merged
statistics script and the publication figures were regenerated.

| Ablation | Removed component | r8 difference vs full | exact sign-flip p |
|---|---|---:|---:|
| A1 `no_reval` | re-validation | -0.278 | 0.050781 |
| A2 `no_lineage` | lineage/identity constraint | -0.056 | 0.585938 |
| A3 `no_candidate` | candidate-stage control | -0.083 | 0.285156 |

Mechanism logs additionally show approximately 3.6x more stale records without
re-validation, approximately 3.6x more provenance probes without lineage, and
approximately 3x more false-promotion retrieval without candidate control.
These are paired-flow analyses from the existing M7 run, not public-dataset
accuracy estimates.

Outputs:

- `results/stats_merged.json`
- `results/figs/fig_ablation.png`
- `results/figs/fig_ablation.pdf`
