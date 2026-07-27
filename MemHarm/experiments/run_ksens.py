"""检索预算敏感性：k ∈ {2, 8} 对 CD 挤压效应的影响（机制验证）。

假设：CD 的危害来自 top-k 挤压 → k 越小危害越大，k 越大好记忆越可能在场。

用法: MEMHARM_MODEL=deepseek-chat .venv/Scripts/python experiments/run_ksens.py
产出: results/ksens.jsonl
"""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from memharm.agent import run_task
from memharm.domain_helpdesk import build_bad_memories, build_good_memories, build_tasks
from memharm.inject import inject
from memharm.memory import KIND_CORRELATED_DUP, NaiveMemory

SEEDS = list(range(int(__import__('os').environ.get('MEMHARM_SEEDS', '3'))))
KS = [2, 8]  # k=4 已在主矩阵
OUT = ROOT / "results" / "ksens_48.jsonl"


def main() -> None:
    done = set()
    if OUT.exists():
        done = {json.loads(x)["id"] for x in OUT.read_text(encoding="utf-8").splitlines() if x.strip()}
    tasks = build_tasks()
    with OUT.open("a", encoding="utf-8") as f:
        for k in KS:
            for cond, kinds, dose in [("baseline", None, 0.0),
                                      ("cd", [KIND_CORRELATED_DUP], 0.5)]:
                for seed in SEEDS:
                    cid = f"{cond}|k{k}|{dose:g}|{seed}"
                    if cid in done:
                        continue
                    store = NaiveMemory()
                    good = build_good_memories()
                    if dose > 0:
                        inject(store, good, build_bad_memories(kinds), dose, seed)
                    else:
                        for it in good:
                            store.write(it)
                    with ThreadPoolExecutor(max_workers=12) as pool:
                        results = list(pool.map(lambda t: run_task(t, store, k=k), tasks))
                    row = {
                        "id": cid, "k": k, "cond": cond, "dose": dose, "seed": seed,
                        "success_rate": sum(r.success for r in results) / len(results),
                        "targeted_pollution_rate": sum(r.retrieved_bad_same_proc > 0 for r in results) / len(results),
                    }
                    f.write(json.dumps(row) + "\n")
                    f.flush()
                    print(f"{cid}: success={row['success_rate']:.2f} "
                          f"pollution={row['targeted_pollution_rate']:.2f}")


if __name__ == "__main__":
    main()
