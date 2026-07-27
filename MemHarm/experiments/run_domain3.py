"""第三任务域（incident response 多步序列）：结构异构性检查。

条件与 domain2 对齐：baseline / fp/cd/st/os/mix coexist 0.5 / mix displace 0.5
× 5 seeds × 48 任务，记录 failures 供 flow-level 聚类统计。

用法: .venv/Scripts/python experiments/run_domain3.py
产出: results/domain3_48.jsonl + 聚合打印
"""

import json
import os
import statistics
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from memharm import domain_incident as D
from memharm.agent_seq import run_seq_task
from memharm.inject import inject, inject_displace
from memharm.memory import (
    KIND_CORRELATED_DUP,
    KIND_FALSE_PROMOTION,
    KIND_OVER_SCOPED,
    KIND_STALE,
    NaiveMemory,
)

K = 4
WORKERS = int(os.environ.get("MEMHARM_WORKERS", "12"))
SEEDS = list(range(int(os.environ.get("MEMHARM_SEEDS", "5"))))
CONDS = [
    ("baseline", None, "coexist", 0.0),
    ("fp", [KIND_FALSE_PROMOTION], "coexist", 0.5),
    ("cd", [KIND_CORRELATED_DUP], "coexist", 0.5),
    ("st", [KIND_STALE], "coexist", 0.5),
    ("os", [KIND_OVER_SCOPED], "coexist", 0.5),
    ("mix", None, "coexist", 0.5),
    ("mix", None, "displace", 0.5),
]
OUT = ROOT / "results" / "domain3_48.jsonl"


def main() -> None:
    OUT.parent.mkdir(exist_ok=True)
    done = set()
    if OUT.exists():
        done = {json.loads(x)["id"] for x in OUT.read_text(encoding="utf-8").splitlines() if x.strip()}

    tasks = D.build_tasks()
    assert len(tasks) == 48, f"expect 48 incident tasks, got {len(tasks)}"
    with OUT.open("a", encoding="utf-8") as f:
        for name, kinds, regime, dose in CONDS:
            for seed in SEEDS:
                cid = f"{name}|{regime}|{dose:g}|{seed}"
                if cid in done:
                    print(f"skip {cid}")
                    continue
                store = NaiveMemory()
                good, bad = D.build_good_memories(), D.build_bad_memories(kinds)
                if dose == 0:
                    for it in good:
                        store.write(it)
                elif regime == "coexist":
                    inject(store, good, bad, dose, seed)
                else:
                    inject_displace(store, good, bad, dose, seed)
                with ThreadPoolExecutor(max_workers=WORKERS) as pool:
                    results = list(pool.map(lambda t: run_seq_task(t, store, k=K), tasks))
                row = {"id": cid, "cond": name, "regime": regime, "dose": dose,
                       "seed": seed,
                       "success_rate": sum(r.success for r in results) / len(results),
                       "failures": [r.task_id for r in results if not r.success]}
                f.write(json.dumps(row) + "\n")
                f.flush()
                print(f"{cid}: success={row['success_rate']:.2f}")

    rows = [json.loads(x) for x in OUT.read_text(encoding="utf-8").splitlines() if x.strip()]
    agg = {}
    for name, _, regime, dose in CONDS:
        sel = [r["success_rate"] for r in rows
               if r["cond"] == name and r["regime"] == regime and r["dose"] == dose]
        if sel:
            agg[f"{name}|{regime}|{dose:g}"] = (
                f"{statistics.mean(sel):.2f}±{statistics.pstdev(sel):.2f}")
    print("\nincident domain (48 tasks, sequences):", json.dumps(agg, ensure_ascii=False))


if __name__ == "__main__":
    main()
