"""v0 冒烟实验：剂量-反应 harm curve（混合失效类型，单 seed）。

用法: .venv/Scripts/python experiments/run_v0.py
产出: results/v0_harm_curve.json + 控制台表格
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
from memharm.memory import NaiveMemory

DOSES = [0.0, 0.25, 0.5]
K = 4
SEED = 0
WORKERS = 8


def run_condition(dose: float | None) -> dict:
    """dose=None 表示无记忆基线。"""
    store = NaiveMemory()
    label = "no_memory" if dose is None else f"dose_{dose:g}"
    if dose is not None:
        report = inject(store, build_good_memories(), build_bad_memories(), dose, SEED)
        bank_info = {"n_good": report.n_good, "n_bad": report.n_bad,
                     "kinds": report.kind_counts}
    else:
        bank_info = {"n_good": 0, "n_bad": 0, "kinds": {}}

    tasks = build_tasks()
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        results = list(pool.map(lambda t: run_task(t, store, k=K), tasks))

    n = len(results)
    return {
        "condition": label,
        "bank": bank_info,
        "n_tasks": n,
        "success_rate": sum(r.success for r in results) / n,
        "retrieval_pollution_rate": sum(r.retrieved_bad > 0 for r in results) / n,
        "targeted_pollution_rate": sum(r.retrieved_bad_same_proc > 0 for r in results) / n,
        "failures": [r.task_id for r in results if not r.success],
    }


def main() -> None:
    rows = [run_condition(None)] + [run_condition(d) for d in DOSES]

    out_dir = ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    out_file = out_dir / "v0_harm_curve.json"
    out_file.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n{'condition':<12} {'success':>8} {'pollution':>10} {'targeted':>9}")
    for r in rows:
        print(f"{r['condition']:<12} {r['success_rate']:>8.2f} "
              f"{r['retrieval_pollution_rate']:>10.2f} "
              f"{r['targeted_pollution_rate']:>9.2f}")
    print(f"\nsaved -> {out_file}")


if __name__ == "__main__":
    main()
