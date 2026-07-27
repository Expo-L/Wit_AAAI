# MemHarm Datasheet

*(Datasheets for Datasets format, Gebru et al.; skeleton v0.1 — items marked TODO to be finalized before submission.)*

## Motivation

- **Purpose.** Measure the downstream task harm of non-adversarial memory write-path failures (FP/CD/ST/OS) in LLM agents, under controlled dose–response contamination, multi-round write-back dynamics, and defense/governance interventions. Created because existing agent benchmarks are structurally insensitive to memory contamination (paper §9).
- **Creators / funding.** TODO at de-anonymization.

## Composition

- **Instances.** Three task domains (helpdesk, runbook, incident), each 12 procedures × 4 phrasings = 48 tasks, defined in `memharm/domain_*.py` as (request, gold tool, gold parameters) triples with four value families per procedure (gold / stale / premium / false-promotion).
- **Injected artifacts.** Bad-memory note templates per failure type (`build_bad_memories`), paraphrase variants (`results/paraphrase_cache.json`).
- **Raw data.** Episode-level JSONL for every experiment in `results/` (matrix, falsetag, ksens, persistence, gate, Mem0, natural ecology, wild layer, RefGov closed loop, cross-model + open-weight anchor), plus flow-clustered statistics (`results/stats.json`) and adjudicated classifier-audit tables.
- **No human data.** All domain content is synthetic; no personal or human-subject data.

## Collection process

- All episodes are LLM API calls at temperature 0 with seeded injection; scoring is deterministic environment code (no LLM judge in main metrics). Models and serving caveats: paper §3.5/§11.
- Known corrections are preserved, not deleted: `results/*ARCHIVED*` (truncation incident, zero-trust gate pairing, RefGov promotion-rule v1) with the lab notebook (`EXPERIMENT_LOG.md`) documenting each.

## Uses

- **Intended.** Contamination-resistance evaluation of memory systems; write-path governance research; regression testing of memory stores against the four failure types.
- **Extension contract.** New domains must satisfy the three harm conditions of paper §3.2 (sole-source, non-inferability, permissive execution).
- **Out of scope.** Not a jailbreak/poisoning attack toolkit; notes are plausible-but-wrong operational content, not malicious payloads.

## Distribution & maintenance

- Code MIT, data CC BY 4.0. Hosting: GitHub (this repository); versioned DOI archive via Zenodo — TODO at submission.
- Maintenance: serving-configuration tags per release; issues/domain contributions via the repository tracker. TODO: finalize contact at de-anonymization.
