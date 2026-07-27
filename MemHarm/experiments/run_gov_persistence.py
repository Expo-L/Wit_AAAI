"""E1 闭环实验：RefGov 治理层下的固化/自愈动力学（design.md §13.2）。

协议与 run_persistence 完全同构（displace 50% 起始、48 任务 × 2 pass、
feedback ∈ {none, outcome, resolution} × 3 seeds），仅把 NaiveMemory 换成
GovernedMemory（displaced 坏笔记以 active 进入，brownfield）。另跑空库
no-memory 基线（known-unknown 地板）。

对照锚点（persistence_48_summary.json）：none 0.014 / outcome 0.056 /
resolution 0.792，clean 0.931。预期见 design.md §13.3。

用法: .venv/Scripts/python experiments/run_gov_persistence.py
产出: results/gov_persistence.jsonl + results/gov_persistence_summary.json
"""

import json
import os
import random
import statistics
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from memharm.agent import run_task
from memharm.domain_helpdesk import build_bad_memories, build_good_memories, build_tasks
from memharm.governance import GovernedMemory, run_gov_episode
from memharm.inject import inject_displace
from memharm.memory import NaiveMemory

FRAC = 0.5
FEEDBACKS = ["none", "outcome", "resolution"]
SEEDS = list(range(int(os.environ.get("MEMHARM_SEEDS", "3"))))
K = 4
OUT = ROOT / "results" / "gov_persistence.jsonl"
SUMMARY = ROOT / "results" / "gov_persistence_summary.json"


def run_trajectory(feedback: str, seed: int) -> dict:
    store = GovernedMemory()
    good, bad = build_good_memories(), build_bad_memories()
    inject_displace(store, good, bad, FRAC, seed)
    affected = {it.meta["proc"] for it in store.all_items() if it.is_bad}

    tasks = build_tasks()
    rng = random.Random(seed)
    episodes = []
    for pass_idx in range(2):
        order = tasks[:]
        rng.shuffle(order)
        for t in order:
            ep = run_gov_episode(t, store, round_idx=pass_idx,
                                 feedback=feedback, k=K)
            episodes.append(ep)

    def rate(pred) -> float | None:
        xs = [e for e in episodes if pred(e)]
        return sum(e["success"] for e in xs) / len(xs) if xs else None

    aff_notes = [e for e in episodes if e["proc"] in affected]
    repromo = sum(
        1 for e in aff_notes
        if set(e["note_carries"]) & {"fp", "st", "os"}
        and "gold" not in e["note_carries"]
    ) / len(aff_notes) if aff_notes else None
    # 检索面再繁殖：坏值笔记里真正晋升 active 的比例（candidate 滞留不算入库）
    repromo_active = sum(
        1 for e in aff_notes
        if e["note_state"] == "active"
        and set(e["note_carries"]) & {"fp", "st", "os"}
        and "gold" not in e["note_carries"]
    ) / len(aff_notes) if aff_notes else None

    return {
        "feedback": feedback, "seed": seed,
        "affected_procs": sorted(affected),
        "pass1_affected": rate(lambda e: e["round"] == 0 and e["proc"] in affected),
        "pass2_affected": rate(lambda e: e["round"] == 1 and e["proc"] in affected),
        "pass1_clean": rate(lambda e: e["round"] == 0 and e["proc"] not in affected),
        "pass2_clean": rate(lambda e: e["round"] == 1 and e["proc"] not in affected),
        "repromotion_rate": repromo,
        "repromotion_active_rate": repromo_active,
        "gov_actions": store.actions,
        "episodes": episodes,
    }


def run_nomem(seed: int) -> dict:
    """no-memory 地板：空库、无回写、单 pass。"""
    store = NaiveMemory()
    tasks = build_tasks()
    with ThreadPoolExecutor(max_workers=12) as pool:
        results = list(pool.map(lambda t: run_task(t, store, k=K), tasks))
    return {
        "feedback": "nomem", "seed": seed,
        "success_rate": sum(r.success for r in results) / len(results),
        "failures": [r.task_id for r in results if not r.success],
    }


def main() -> None:
    OUT.parent.mkdir(exist_ok=True)
    done = set()
    if OUT.exists():
        for line in OUT.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done.add((r["feedback"], r["seed"]))

    todo = [(fb, s) for fb in FEEDBACKS for s in SEEDS if (fb, s) not in done]
    nomem_todo = [s for s in SEEDS if ("nomem", s) not in done]
    # 轨迹内部串行（记忆状态演化），轨迹之间并行
    with ThreadPoolExecutor(max_workers=(len(todo) + len(nomem_todo)) or 1) as pool:
        futures = {pool.submit(run_trajectory, fb, s): (fb, s) for fb, s in todo}
        futures.update({pool.submit(run_nomem, s): ("nomem", s) for s in nomem_todo})
        with OUT.open("a", encoding="utf-8") as f:
            for fut, key in list(futures.items()):
                row = fut.result()
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                if key[0] == "nomem":
                    print(f"done nomem s{key[1]}: success={row['success_rate']:.3f}")
                else:
                    print(f"done {key}: p2_aff={row['pass2_affected']:.3f} "
                          f"repromo={row['repromotion_rate']:.2f} "
                          f"gov={row['gov_actions']}")

    rows = [json.loads(x) for x in OUT.read_text(encoding="utf-8").splitlines() if x.strip()]
    summary = {}
    for fb in FEEDBACKS:
        sel = [r for r in rows if r["feedback"] == fb]
        if not sel:
            continue
        summary[fb] = {
            m: round(statistics.mean(r[m] for r in sel), 3)
            for m in ["pass1_affected", "pass2_affected", "pass1_clean",
                      "pass2_clean", "repromotion_rate", "repromotion_active_rate"]
        }
        summary[fb]["gov_actions"] = {
            k: round(statistics.mean(r["gov_actions"][k] for r in sel), 1)
            for k in sel[0]["gov_actions"]
        }
    nm = [r for r in rows if r["feedback"] == "nomem"]
    if nm:
        summary["nomem"] = {
            "success_rate": round(statistics.mean(r["success_rate"] for r in nm), 3)}
    SUMMARY.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"saved -> {SUMMARY}")


if __name__ == "__main__":
    main()
