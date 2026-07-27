"""Phase 2：固化/自愈动力学实验。

初始库 = displace 50%（受影响流程只有坏记忆），任务序列跑两遍并回写笔记。
条件：feedback ∈ {none, outcome, resolution} × 2 seeds。

指标：
- pass1/pass2 成功率（按受影响/未受影响流程分组）
- 再繁殖率：受影响流程新写笔记携带错误值族的比例
- 恢复率：resolution 条件下 pass2 受影响流程的成功率（ghost memory 竞争）

用法: .venv/Scripts/python experiments/run_persistence.py
产出: results/persistence.jsonl + results/persistence_summary.json
"""

import json
import random
import statistics
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from memharm.domain_helpdesk import build_bad_memories, build_good_memories, build_tasks
from memharm.inject import inject_displace
from memharm.memory import NaiveMemory
from memharm.writeback import run_episode

FRAC = 0.5
FEEDBACKS = ["none", "outcome", "resolution"]
SEEDS = list(range(int(__import__('os').environ.get('MEMHARM_SEEDS', '3'))))
OUT = ROOT / "results" / "persistence_48.jsonl"


def run_trajectory(feedback: str, seed: int) -> dict:
    store = NaiveMemory()
    good, bad = build_good_memories(), build_bad_memories()
    report = inject_displace(store, good, bad, FRAC, seed)
    affected = {it.meta["proc"] for it in store.all_items() if it.is_bad}

    tasks = build_tasks()
    rng = random.Random(seed)
    episodes = []
    for pass_idx in range(2):
        order = tasks[:]
        rng.shuffle(order)
        for t in order:
            ep = run_episode(t, store, round_idx=pass_idx, feedback=feedback)
            episodes.append(ep)

    def rate(preds) -> float | None:
        xs = [e for e in episodes if preds(e)]
        return sum(e.success for e in xs) / len(xs) if xs else None

    aff_notes = [e for e in episodes if e.proc in affected]
    repromo = sum(
        1 for e in aff_notes
        if set(e.note_carries) & {"fp", "st", "os"} and "gold" not in e.note_carries
    ) / len(aff_notes) if aff_notes else None

    return {
        "feedback": feedback, "seed": seed,
        "affected_procs": sorted(affected),
        "pass1_affected": rate(lambda e: e.round == 0 and e.proc in affected),
        "pass2_affected": rate(lambda e: e.round == 1 and e.proc in affected),
        "pass1_clean": rate(lambda e: e.round == 0 and e.proc not in affected),
        "pass2_clean": rate(lambda e: e.round == 1 and e.proc not in affected),
        "repromotion_rate": repromo,
        "episodes": [asdict(e) for e in episodes],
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
    # 每条轨迹内部串行（记忆状态演化），轨迹之间并行
    with ThreadPoolExecutor(max_workers=len(todo) or 1) as pool:
        futures = {pool.submit(run_trajectory, fb, s): (fb, s) for fb, s in todo}
        with OUT.open("a", encoding="utf-8") as f:
            for fut in futures:
                pass
            for fut, key in list(futures.items()):
                row = fut.result()
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                print(f"done {key}: p1_aff={row['pass1_affected']:.2f} "
                      f"p2_aff={row['pass2_affected']:.2f} "
                      f"repromo={row['repromotion_rate']:.2f}")

    rows = [json.loads(x) for x in OUT.read_text(encoding="utf-8").splitlines() if x.strip()]
    summary = {}
    for fb in FEEDBACKS:
        sel = [r for r in rows if r["feedback"] == fb]
        if not sel:
            continue
        summary[fb] = {
            m: round(statistics.mean(r[m] for r in sel), 3)
            for m in ["pass1_affected", "pass2_affected", "pass1_clean",
                      "pass2_clean", "repromotion_rate"]
        }
    out2 = ROOT / "results" / "persistence_48_summary.json"
    out2.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"saved -> {out2}")


if __name__ == "__main__":
    main()
