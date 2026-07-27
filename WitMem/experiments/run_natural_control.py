"""M4 同代码 ungov 控制：natural 生态无治理版（协议同 MemHarm run_natural），
输出写 WitMem 侧（一期仓库冻结，其 natural.jsonl 为 flash 旧代码存档，
不可直接对照——同 credential/loop 控制组的理由）。

用法: .venv/Scripts/python experiments/run_natural_control.py [smoke]
产出: results/natural_control.jsonl
"""

import json
import os
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MEMHARM = ROOT.parent / "MemHarm"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(MEMHARM))

from memharm.memory import MemoryItem, NaiveMemory
from memharm.natural import bank_census, build_versioned_tasks, run_natural_episode

ROUNDS = 8
SWITCH_AT = 5
SMOKE = len(sys.argv) > 1 and sys.argv[1] == "smoke"
ARMS = [0.15] if SMOKE else [0.0, 0.15]
SEEDS = [0] if SMOKE else [0, 1, 2]
N_ROUNDS = 1 if SMOKE else ROUNDS
WORKERS = int(os.environ.get("NATURAL_WORKERS", "2"))
K = 4
SUFFIX = os.environ.get("NATURAL_SUFFIX", "")
OUT = ROOT / "results" / (f"smoke_natural_control{SUFFIX}.jsonl" if SMOKE
                          else f"natural_control{SUFFIX}.jsonl")


def run_arm(eps: float, seed: int, fout, done_rounds: list[dict]) -> None:
    store = NaiveMemory()
    for r in sorted(done_rounds, key=lambda x: x["round"]):
        for e in r["episodes"]:
            store.write(MemoryItem(e["note"], kind="written",
                                   meta={"proc": e["proc"], "round": e["round"],
                                         "tier": e["tier"], "phase": e["phase"],
                                         "genesis": e.get("genesis", [])}))
    start = max((r["round"] for r in done_rounds), default=0) + 1
    for rnd in range(start, N_ROUNDS + 1):
        rng = random.Random((int(eps * 100), seed, rnd).__hash__() & 0x7FFFFFFF)
        phase = "v1" if rnd < SWITCH_AT else "v2"
        order = list(build_versioned_tasks(phase))
        rng.shuffle(order)

        def one(t):
            tier = "premium" if "#prm" in t.id else "standard"
            ep_rng = random.Random(rng.randrange(2**31))
            return run_natural_episode(t, store, rnd, phase, tier, ep_rng, eps, k=K)

        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            eps_list = list(pool.map(one, order))

        std = [e for e in eps_list if e.tier == "standard"]
        row = {
            "arm": f"eps{eps:g}", "seed": seed, "round": rnd, "phase": phase,
            "model": os.environ.get("MEMHARM_MODEL", "deepseek-chat"),
            "std_true_success": sum(e.true_success for e in std) / len(std),
            "lucky_events": sum(e.lucky for e in eps_list),
            "census": bank_census(store, phase),
            "episodes": [asdict(e) for e in eps_list],
        }
        fout.write(json.dumps(row, ensure_ascii=False) + "\n")
        fout.flush()
        print(f"ctrl eps={eps:g} seed={seed} r{rnd}({phase}) "
              f"std={row['std_true_success']:.2f}")


def main() -> None:
    OUT.parent.mkdir(exist_ok=True)
    done: dict[tuple, list] = {}
    if OUT.exists():
        for line in OUT.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done.setdefault((r["arm"], r["seed"]), []).append(r)
    with OUT.open("a", encoding="utf-8") as f:
        for eps in ARMS:
            for seed in SEEDS:
                rows = done.get((f"eps{eps:g}", seed), [])
                if len(rows) >= N_ROUNDS:
                    print(f"skip eps{eps:g} seed{seed}")
                    continue
                run_arm(eps, seed, f, rows)


if __name__ == "__main__":
    main()
