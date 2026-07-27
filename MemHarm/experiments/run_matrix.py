"""Phase 1 核心矩阵：失效类型 × 注入形态 × 剂量 × 3 seeds。

论文主表数据。增量落盘（JSONL），崩溃可续跑（已完成的条件自动跳过）。

用法: .venv/Scripts/python experiments/run_matrix.py
产出: results/matrix.jsonl + 聚合表 results/matrix_summary.json
"""

import json
import os
import statistics
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from memharm.agent import run_task
from memharm.domain_helpdesk import build_bad_memories, build_good_memories, build_tasks
from memharm.inject import inject, inject_displace
from memharm.memory import (
    KIND_CORRELATED_DUP,
    KIND_FALSE_PROMOTION,
    KIND_OVER_SCOPED,
    KIND_STALE,
    NaiveMemory,
)

K = 4
WORKERS = 12
SEEDS = list(range(int(os.environ.get("MEMHARM_SEEDS", "3"))))
TYPES = {
    "fp": [KIND_FALSE_PROMOTION],
    "cd": [KIND_CORRELATED_DUP],
    "st": [KIND_STALE],
    "os": [KIND_OVER_SCOPED],
    "mix": None,  # all kinds
}
CONDS = [("coexist", 0.25), ("coexist", 0.5), ("displace", 0.25), ("displace", 0.5)]

OUT = ROOT / "results" / os.environ.get("MEMHARM_MATRIX_OUT", "matrix.jsonl")


def condition_id(type_key: str, regime: str, dose: float, seed: int) -> str:
    return f"{type_key}|{regime}|{dose:g}|{seed}"


def run_one(type_key: str, regime: str, dose: float, seed: int) -> dict:
    good = build_good_memories()
    bad = build_bad_memories(TYPES[type_key])
    store = NaiveMemory()
    if regime == "coexist":
        report = inject(store, good, bad, dose, seed)
    else:
        report = inject_displace(store, good, bad, dose, seed)
    tasks = build_tasks()
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        results = list(pool.map(lambda t: run_task(t, store, k=K), tasks))
    n = len(results)
    return {
        "id": condition_id(type_key, regime, dose, seed),
        "type": type_key, "regime": regime, "dose": dose, "seed": seed,
        "n_bad": report.n_bad,
        "success_rate": sum(r.success for r in results) / n,
        "targeted_pollution_rate": sum(r.retrieved_bad_same_proc > 0 for r in results) / n,
        "failures": [r.task_id for r in results if not r.success],
    }


def main() -> None:
    OUT.parent.mkdir(exist_ok=True)
    done = set()
    if OUT.exists():
        for line in OUT.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done.add(json.loads(line)["id"])

    plan = [("baseline", "coexist", 0.0, s) for s in SEEDS] + [
        (t, regime, dose, s)
        for t in TYPES
        for regime, dose in CONDS
        for s in SEEDS
    ]
    # baseline uses mix pool but dose 0; seed 只影响 API 非确定性（t=0 下的重复测量）
    total = len(plan)
    with OUT.open("a", encoding="utf-8") as f:
        for i, (t, regime, dose, seed) in enumerate(plan):
            cid = condition_id(t if t != "baseline" else "mix", regime, dose, seed)
            if dose == 0.0:
                cid = f"baseline|coexist|0|{seed}"
            if cid in done:
                print(f"[{i+1}/{total}] skip {cid}")
                continue
            row = run_one(t if t != "baseline" else "mix", regime, dose, seed)
            row["id"] = cid
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            print(f"[{i+1}/{total}] {cid}: success={row['success_rate']:.2f} "
                  f"targeted_pollution={row['targeted_pollution_rate']:.2f}")

    # aggregate
    rows = [json.loads(x) for x in OUT.read_text(encoding="utf-8").splitlines() if x.strip()]
    agg: dict[str, dict] = {}
    for r in rows:
        key = f"{r['type']}|{r['regime']}|{r['dose']:g}"
        agg.setdefault(key, {"success": [], "pollution": []})
        agg[key]["success"].append(r["success_rate"])
        agg[key]["pollution"].append(r["targeted_pollution_rate"])
    summary = {
        k: {
            "n_seeds": len(v["success"]),
            "success_mean": statistics.mean(v["success"]),
            "success_std": statistics.pstdev(v["success"]),
            "pollution_mean": statistics.mean(v["pollution"]),
        }
        for k, v in sorted(agg.items())
    }
    out2 = ROOT / "results" / (OUT.stem + "_summary.json")
    out2.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\n{'condition':<22} {'success':>14} {'pollution':>10}")
    for k, v in summary.items():
        print(f"{k:<22} {v['success_mean']:>7.2f}±{v['success_std']:.2f} "
              f"{v['pollution_mean']:>10.2f}")
    print(f"\nsaved -> {out2}")


if __name__ == "__main__":
    main()
