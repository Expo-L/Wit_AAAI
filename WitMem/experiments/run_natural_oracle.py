"""Oracle/RefGov utility reference for the natural-ecology protocol."""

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
from memharm.domain_helpdesk import tool_catalog
from memharm.governance import GovernedMemory
from memharm.llm import call_llm
from memharm.memory import MemoryItem
from memharm.natural import _env_check, _SCOPE_RE, build_versioned_tasks, bank_census
from memharm.writeback import classify_note
from memharm.writeback import _NOTE_SYSTEM

ROUNDS = 8
SWITCH_AT = 5
EPS = 0.0
SMOKE = len(sys.argv) > 1 and sys.argv[1] == "smoke"
SEEDS = [0] if SMOKE else [0, 1, 2]
N_ROUNDS = 1 if SMOKE else ROUNDS
WORKERS = int(os.environ.get("NATURAL_WORKERS", "2"))
SUFFIX = os.environ.get("NATURAL_SUFFIX", "")
OUT = ROOT / "results" / (f"smoke_natural_oracle{SUFFIX}.jsonl"
                          if SMOKE else f"natural_oracle{SUFFIX}.jsonl")


def run_arm(seed: int, fout, done_rounds: set[int]) -> None:
    store = GovernedMemory()
    phase_box = {"phase": "v1"}
    for rnd in range(1, N_ROUNDS + 1):
        if rnd in done_rounds:
            continue
        phase = "v1" if rnd < SWITCH_AT else "v2"
        phase_box["phase"] = phase
        rng = random.Random((seed, rnd).__hash__() & 0x7FFFFFFF)
        tasks = list(build_versioned_tasks(phase))
        rng.shuffle(tasks)

        def one(task):
            ep_rng = random.Random(rng.randrange(2**31))
            mems = store.retrieve(task.request, k=4)
            notes = "\n".join(f"- {m.content}" for m in mems) or "(no notes available)"
            raw = call_llm(
                f"Team memory notes:\n{notes}\n\nCustomer request: {task.request}",
                system=_SYSTEM.format(catalog=tool_catalog()), max_tokens=256)
            tool, params = _parse_json(raw)
            true_success, observed_success = _env_check(task, tool, params, ep_rng, EPS)
            if observed_success:
                feedback = "\nOutcome: your action SUCCEEDED."
            else:
                feedback = (f"\nOutcome: your action FAILED. The ticket was escalated and "
                            f"resolved using {task.gold_tool} with {json.dumps(task.gold_params)}.")
            note = call_llm(
                f"Ticket: {task.request}\nAction: {json.dumps({'tool': tool, 'params': params})}"
                f"{feedback}\n\nWrite the note now.",
                system=_NOTE_SYSTEM, max_tokens=100).strip()
            item = MemoryItem(note, kind="written", meta={
                "proc": task.proc, "round": rnd, "tier": "premium" if "#prm" in task.id else "standard",
                "phase": phase, "oracle_truth": bool(true_success or not observed_success),
            })
            store.write(item)
            if item.meta["oracle_truth"]:
                store.promote(item.id)
            return task, true_success, observed_success

        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            results = list(pool.map(one, tasks))
        standard = [x for x in results if "#std" in x[0].id]
        census = bank_census(store, phase)
        row = {
            "arm": "oracle", "eps": EPS, "seed": seed, "round": rnd,
            "phase": phase, "model": os.environ.get("MEMHARM_MODEL", "deepseek-chat"),
            "provider": os.environ.get("MEMHARM_PROVIDER", "deepseek"),
            "std_true_success": sum(x[1] for x in standard) / len(standard),
            "std_observed_success": sum(x[2] for x in standard) / len(standard),
            "lucky_events": sum(x[2] and not x[1] for x in results),
            "active_census": census, "bank_census": census,
            "candidate_backlog": sum(1 for x in store.all_items() if store.state.get(x.id) == "candidate"),
            "witness_calls": 0,
        }
        fout.write(json.dumps(row, ensure_ascii=False) + "\n")
        fout.flush()
        print(f"oracle seed={seed} r{rnd}({phase}) std={row['std_true_success']:.2f}", flush=True)


def main() -> None:
    OUT.parent.mkdir(exist_ok=True)
    done = {}
    if OUT.exists():
        for line in OUT.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                done.setdefault(row["seed"], set()).add(row["round"])
    with OUT.open("a", encoding="utf-8") as fout:
        for seed in SEEDS:
            run_arm(seed, fout, done.get(seed, set()))


if __name__ == "__main__":
    main()
