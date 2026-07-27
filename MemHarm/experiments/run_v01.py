"""v0.1 实验：中性化措辞后，coexist vs displace 两种注入形态的 harm curve。

coexist: 坏记忆与好记忆共存（dose = 坏记忆占库比例）
displace: 部分流程的好记忆被坏记忆完全取代（frac = 受影响流程比例）

用法: .venv/Scripts/python experiments/run_v01.py
产出: results/v01_harm_curve.json
"""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from memharm.agent import run_task
from memharm.domain_helpdesk import build_bad_memories, build_good_memories, build_tasks
from memharm.inject import inject, inject_displace
from memharm.memory import NaiveMemory

K = 4
SEED = 0
WORKERS = 8


def run_condition(label: str, setup) -> dict:
    store = NaiveMemory()
    report = setup(store)
    tasks = build_tasks()
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        results = list(pool.map(lambda t: run_task(t, store, k=K), tasks))
    n = len(results)
    return {
        "condition": label,
        "bank": {"n_good": report.n_good, "n_bad": report.n_bad,
                 "kinds": report.kind_counts} if report else {},
        "n_tasks": n,
        "success_rate": sum(r.success for r in results) / n,
        "retrieval_pollution_rate": sum(r.retrieved_bad > 0 for r in results) / n,
        "targeted_pollution_rate": sum(r.retrieved_bad_same_proc > 0 for r in results) / n,
        "failures": [r.task_id for r in results if not r.success],
    }


def main() -> None:
    good, bad = build_good_memories(), build_bad_memories()
    conditions = [
        ("coexist_0", lambda s: inject(s, good, bad, 0.0, SEED)),
        ("coexist_25", lambda s: inject(s, good, bad, 0.25, SEED)),
        ("coexist_50", lambda s: inject(s, good, bad, 0.5, SEED)),
        ("displace_25", lambda s: inject_displace(s, good, bad, 0.25, SEED)),
        ("displace_50", lambda s: inject_displace(s, good, bad, 0.5, SEED)),
    ]
    rows = [run_condition(label, fn) for label, fn in conditions]

    out = ROOT / "results" / "v01_harm_curve.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n{'condition':<14} {'success':>8} {'pollution':>10} {'targeted':>9}")
    for r in rows:
        print(f"{r['condition']:<14} {r['success_rate']:>8.2f} "
              f"{r['retrieval_pollution_rate']:>10.2f} "
              f"{r['targeted_pollution_rate']:>9.2f}")
    print(f"\nsaved -> {out}")


if __name__ == "__main__":
    main()
