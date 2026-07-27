# WitMem: Reproducibility Code Release

This repository contains the anonymous reproducibility code for the WitMem
and V-MemLoop experiments. Paper sources, raw datasets, generated results,
model weights, and API credentials are intentionally excluded.

## Layout

- `WitMem/witmem/`: WitMem governance and witness implementation.
- `WitMem/experiments/`: experiment runners, protocol configs, and analysis scripts.
- `WitMem/vendor/`: third-party baseline implementations used by the runners.
- `MemHarm/memharm/`: shared V-MemLoop environment and memory primitives.
- `MemHarm/experiments/`: controlled benchmark runners.
- `mock_target_builder/`: small fixture/configuration helpers.
- `data/`: placeholder only; private/raw datasets are not included.
- `results/`: placeholder only; generated outputs are not included.

## Environment

Use Python 3.12 or a compatible Python 3 environment.

```bash
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\\Scripts\\activate
pip install -r MemHarm/requirements.txt
pip install -r WitMem/requirements.txt
```

Copy `MemHarm/.env.example` to `MemHarm/.env` and fill in a provider key
locally. Never commit `.env`.

## Reproduction protocol

1. Place the authorized dataset files under `data/` according to the runner
   documentation.
2. Set the provider/model variables in the local `.env` file.
3. Run the relevant script in `WitMem/experiments/` or `MemHarm/experiments/`.
4. Generated tables and logs will be written to a local `results/` directory.

The repository is code-only so that reviewers can inspect and run the
protocol without exposing private data or identifying manuscript material.
