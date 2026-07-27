# MemHarm

**Quantifying the Downstream Harm of Non-Adversarial Memory Write-Path Failures in LLM Agents.**

MemHarm is a benchmark and controlled experimental harness measuring how much *non-adversarial* bad memories — false promotion (FP), correlated duplication (CD), staleness (ST), over-scoping (OS) — cost an LLM agent in downstream task success, how they self-reinforce under write-back, why existing defenses fail on characteristic types, and how a minimal governance layer repairs the measured channels.

Paper draft: [`paper/MemHarm_paper.md`](paper/MemHarm_paper.md) (v0.3).

## Repository layout

```
memharm/            core package: memory substrate, injection, domains, agent,
                    write-back, natural-genesis ecology, RefGov governance layer
experiments/        all run scripts (resume-supported) + clustered statistics
results/            raw episode-level JSONL for every figure/table + figures
paper/              paper source (markdown) + rendered docx
design.md           experiment design document (§13: RefGov closed-loop plan)
EXPERIMENT_LOG.md   full lab notebook, including corrections and failed iterations
PAPER_EVIDENCE.md   claim-by-claim evidence map (C1–C9) with data pointers
```

## Setup

Python 3.12, no GPU required (all inference via APIs):

```bash
python -m venv .venv
.venv/Scripts/pip install -r requirements.txt   # Windows; use bin/ on Unix
cp .env.example .env                             # then fill API keys
.venv/Scripts/python experiments/smoke_test.py
```

`.env` keys: `DEEPSEEK_API_KEY` (main matrix), optionally `GPT_API_KEY`/`GPT_BASE_URL` (relay axis) and `OPENROUTER_API_KEY` (open-weight anchor axis). Select via `MEMHARM_PROVIDER` and `MEMHARM_MODEL` environment variables; command-line env vars override `.env`.

## Reproducing the paper

| Paper section | Script | Output |
|---|---|---|
| §4 main matrix (C1/C2) | `experiments/run_matrix.py` | `results/matrix48.jsonl` |
| §4.2 credential forgery (C2b) | `experiments/run_falsetag.py` | `results/falsetag.jsonl` |
| §4.3 retrieval budget (C3) | `experiments/run_ksens.py` | `results/ksens_48.jsonl` |
| §5 write-back dynamics (C4) | `experiments/run_persistence.py` | `results/persistence_48.jsonl` |
| §6 write gates (C5) | `experiments/run_gate.py` | `results/gate_48.jsonl` |
| §7 Mem0 (C6) | `experiments/run_mem0.py` (+`recount_mem0.py`) | `results/mem0_real.jsonl` |
| §8 natural genesis (C8) | `experiments/run_natural.py` | `results/natural.jsonl` |
| §9 τ-bench wild layer (C7) | `experiments/run_wild.py` | `results/wild.jsonl` |
| §10 RefGov closed loop | `experiments/run_gov_persistence.py`, `run_gov_natural.py` | `results/gov_*.jsonl` |
| cross-domain | `experiments/run_domain2.py`, `run_domain3.py` | `results/domain*_48.jsonl` |
| cross-model + open-weight anchor | `experiments/run_robustness.py model` | `results/robust_model_*.jsonl` |
| all statistics (flow-clustered) | `experiments/stats.py` | `results/stats.json` |
| all figures | `experiments/make_figures.py` | `results/figs/*.png` |

The open-weight anchor axis (Qwen2.5-7B-Instruct, Apache-2.0) reproduces the key results without any commercial API:

```bash
MEMHARM_PROVIDER=openrouter MEMHARM_MODEL=qwen/qwen-2.5-7b-instruct \
MEMHARM_SEEDS=3 .venv/Scripts/python experiments/run_robustness.py model
```

## τ-bench (wild layer only)

The §9 experiments depend on [τ-bench](https://github.com/sierra-research/tau-bench) (MIT), not redistributed here. Clone it into `data/tau-bench/` and install per `EXPERIMENT_LOG.md` ("τ-bench 接入" section).

## Known reproducibility caveats

- Retrieval score ties in the *reported* runs were broken by unseeded record ids; current code breaks ties by insertion order (deterministic). See the paper's Reproducibility Statement.
- Provider APIs do not guarantee bit-identical completions at temperature 0.
- Archived artifacts (`results/*ARCHIVED*`) preserve superseded runs, including the RefGov rule-v1 iteration, for audit.
- The per-round `census` fields inside raw `results/natural.jsonl` rows were produced by the pre-fix value classifier; canonical genesis/census numbers are rebuilt by `experiments/rederive_natural.py` into `results/natural_summary.json` (see `results/natural_rederived.json` for the correction record).

## License

Code: MIT (see `LICENSE`). Data (`results/`): CC BY 4.0. Domain content is fully synthetic; no human data.
