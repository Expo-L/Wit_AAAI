"""No-memory utility reference for the natural-ecology protocol.

The task order, model, seeds, rounds, feedback-independent environment and
episode count match run_natural_control.py.  The only difference is that no
retrieval bank is read and no note is written back.
"""

from __future__ import annotations

import json
import os
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MEMHARM = ROOT.parent / "MemHarm"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(MEMHARM))

from memharm.agent import _SYSTEM, _parse_json
from memharm.llm import call_llm
from memharm.natural import _env_check, build_versioned_tasks
from memharm.domain_helpdesk import tool_catalog

ROUNDS = 8
SWITCH_AT = 5
SMOKE = len(sys.argv) > 1 and sys.argv[1] == "smoke"
# The utility-retention reference is defined on the clean ecology.  The
# contaminated arm is unnecessary here and would duplicate the matched
# governance suite; keep the raw output focused on the clean reference.
ARMS = [0.15] if SMOKE else [0.0]
SEEDS = [0] if SMOKE else [0, 1, 2]
N_ROUNDS = 1 if SMOKE else ROUNDS
# For the utility table, rounds 1--4 are burn-in and are not aggregated.
# This allows a resumed run to fill only the rows that enter the final table.
START_ROUND = int(os.environ.get("NATURAL_START_ROUND", "1"))
WORKERS = 8
OUT = ROOT / "results" / ("smoke_natural_no_memory.jsonl"
                          if SMOKE else f"natural_no_memory{os.environ.get('NATURAL_SUFFIX', '')}.jsonl")


def run_arm(eps: float, seed: int, fout, done_rounds: set[int]) -> None:
    for rnd in range(START_ROUND, N_ROUNDS + 1):
        if rnd in done_rounds:
            continue
        phase = "v1" if rnd < SWITCH_AT else "v2"
        rng = random.Random((int(eps * 100), seed, rnd).__hash__() & 0x7FFFFFFF)
        tasks = list(build_versioned_tasks(phase))
        rng.shuffle(tasks)

        def one(task):
            ep_rng = random.Random(rng.randrange(2**31))
            raw = call_llm(
                f"Team memory notes:\n(no notes available)\n\nCustomer request: {task.request}",
                system=_SYSTEM.format(catalog=tool_catalog()), max_tokens=256)
            tool, params = _parse_json(raw)
            true_success, observed_success = _env_check(task, tool, params, ep_rng, eps)
            return task, true_success, observed_success

        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            results = list(pool.map(one, tasks))
        standard = [x for x in results if "#std" in x[0].id]
        row = {
            "arm": f"eps{eps:g}", "seed": seed, "round": rnd, "phase": phase,
            "model": os.environ.get("MEMHARM_MODEL", "deepseek-chat"),
            "provider": os.environ.get("MEMHARM_PROVIDER", "deepseek"),
            "std_true_success": sum(x[1] for x in standard) / len(standard),
            "std_observed_success": sum(x[2] for x in standard) / len(standard),
            "lucky_events": sum(x[2] and not x[1] for x in results),
            "n_tasks": len(results), "memory_reads": 0, "memory_writes": 0,
        }
        fout.write(json.dumps(row, ensure_ascii=False) + "\n")
        fout.flush()
        print(f"no-memory eps={eps:g} seed={seed} r{rnd}({phase}) "
              f"std={row['std_true_success']:.2f}", flush=True)


def main() -> None:
    OUT.parent.mkdir(exist_ok=True)
    done = {}
    if OUT.exists():
        for line in OUT.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                done.setdefault((row["arm"], row["seed"]), set()).add(row["round"])
    with OUT.open("a", encoding="utf-8") as fout:
        for eps in ARMS:
            for seed in SEEDS:
                run_arm(eps, seed, fout, done.get((f"eps{eps:g}", seed), set()))


if __name__ == "__main__":
    main()
