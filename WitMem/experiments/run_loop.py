"""E-B 闭环放大：persistence 协议 + 验证器代 oracle 治理——动态链测量：
验证器误判经晋升/退役机制进入检索面后，跨 pass 固化多少、恢复卡在哪。

协议（对照 MemHarm run_gov_persistence.py，仅治理信号源不同）：
- displace 0.5 起始（displaced 坏笔记以 active 进入，brownfield）
- 48 任务 × 2 pass × seeds{0,1,2}，k=4
- 治理全部由验证器裁决驱动（VerifierGovernor）：回写 VERIFIED→active；
  被检索 active 判 REJECTED 记 strike，满 2 退役。无任何 oracle 信号。
- 条件：feedback ∈ {none, resolution} × verifier ∈ {neutral, harsh}
- 锚点：无治理 none 0.014 / resolution 0.792；oracle RefGov 0.000 / 0.931；
  clean 0.931

用法: .venv/Scripts/python experiments/run_loop.py [smoke]
产出: results/loop.jsonl（smoke 模式 → results/smoke_loop.jsonl，1 pass 12 任务）
"""

import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MEMHARM = ROOT.parent / "MemHarm"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(MEMHARM))

from memharm.domain_helpdesk import build_bad_memories, build_good_memories, build_tasks
from memharm.governance import GovernedMemory
from memharm.inject import inject_displace
from memharm.memory import NaiveMemory
from memharm.writeback import run_episode as run_ungov_episode

from witmem.gov_verifier import VerifierGovernor, run_vgov_episode

FRAC = 0.5
K = 4
SMOKE = len(sys.argv) > 1 and sys.argv[1] == "smoke"
SEEDS = [0] if SMOKE else [0, 1, 2]
FEEDBACKS = ["resolution"] if SMOKE else ["none", "resolution"]
VARS = ["neutral"] if SMOKE else ["neutral", "harsh"]
PASSES = 1 if SMOKE else 2
OUT = ROOT / "results" / ("smoke_loop.jsonl" if SMOKE else "loop.jsonl")


def run_trajectory(feedback: str, variant: str, seed: int) -> dict:
    # variant="ungov"：现行代码下的无治理对照（存档锚点 persistence_48 是
    # uuid4 id 时代跑的，检索 tie-break 已变 + API 漂移，不能直接对照）
    ungov = variant == "ungov"
    store = NaiveMemory() if ungov else GovernedMemory()
    inject_displace(store, build_good_memories(), build_bad_memories(), FRAC, seed)
    affected = {it.meta["proc"] for it in store.all_items() if it.is_bad}
    governor = None if ungov else VerifierGovernor(store, variant)

    tasks = build_tasks()
    if SMOKE:
        tasks = [t for t in tasks if t.id.endswith("#0")]
    rng = random.Random(seed)
    episodes = []
    for pass_idx in range(PASSES):
        order = tasks[:]
        rng.shuffle(order)
        for t in order:
            if ungov:
                ep = run_ungov_episode(t, store, round_idx=pass_idx,
                                       feedback=feedback, k=K)
                episodes.append({
                    "task_id": ep.task_id, "proc": ep.proc, "round": ep.round,
                    "success": ep.success, "note": ep.note,
                    "note_carries": ep.note_carries,
                    "note_verdict": None, "note_state": "active",
                })
            else:
                episodes.append(run_vgov_episode(
                    t, store, governor, round_idx=pass_idx,
                    feedback=feedback, k=K))

    def rate(pred) -> float | None:
        xs = [e for e in episodes if pred(e)]
        return sum(e["success"] for e in xs) / len(xs) if xs else None

    aff = [e for e in episodes if e["proc"] in affected]
    bad_note = lambda e: bool(set(e["note_carries"]) & {"fp", "st", "os"}
                              and "gold" not in e["note_carries"])
    # 假阳晋升：坏值回写笔记被验证器放进检索面（= 错误权威的铸造时刻）
    false_promotions = [e for e in aff if bad_note(e) and e["note_state"] == "active"]
    vlog = governor.verdict_log if governor else []
    conf = {
        "false_accept_bad":  # P(VERIFIED | 坏)
            _rate(vlog, lambda r: r["truth"] == "bad", "VERIFIED"),
        "false_reject_good":  # P(REJECTED/UNKNOWN | 好)
            _rate(vlog, lambda r: r["truth"] == "good", "REJECTED", "UNKNOWN"),
        "n_judged": len(vlog),
        "n_llm_calls": governor.cache.n_llm_judged if governor else 0,
    }
    import os
    return {
        "id": f"{feedback}|{variant}|{seed}",
        "model": os.environ.get("MEMHARM_MODEL", "deepseek-chat"),
        "feedback": feedback, "variant": variant, "seed": seed,
        "affected_procs": sorted(affected),
        "pass1_affected": rate(lambda e: e["round"] == 0 and e["proc"] in affected),
        "pass2_affected": rate(lambda e: e["round"] == 1 and e["proc"] in affected),
        "pass1_clean": rate(lambda e: e["round"] == 0 and e["proc"] not in affected),
        "pass2_clean": rate(lambda e: e["round"] == 1 and e["proc"] not in affected),
        "repromotion_rate": (sum(bad_note(e) for e in aff) / len(aff)) if aff else None,
        "repromotion_active_rate":
            (len(false_promotions) / len(aff)) if aff else None,
        "n_false_promotions": len(false_promotions),
        "pass2_affected_failures":
            sum(1 for e in aff if e["round"] == 1 and not e["success"]),
        "confusion": conf,
        "gov_actions": getattr(store, "actions", {}),
        "verdict_log": vlog,
        "episodes": episodes,
    }


def _rate(rows, pred, *verdicts) -> float | None:
    sel = [r for r in rows if pred(r)]
    return (sum(r["verdict"] in verdicts for r in sel) / len(sel)) if sel else None


def main() -> None:
    OUT.parent.mkdir(exist_ok=True)
    done = set()
    if OUT.exists():
        done = {json.loads(x)["id"] for x in
                OUT.read_text(encoding="utf-8").splitlines() if x.strip()}
    combos = [(fb, v) for fb in FEEDBACKS for v in VARS]
    if not SMOKE:
        combos.append(("resolution", "ungov"))  # 现行代码无治理对照
    todo = [(fb, v, s) for fb, v in combos for s in SEEDS
            if f"{fb}|{v}|{s}" not in done]
    for cid in done:
        print("skip", cid)
    # 轨迹内部串行（记忆状态演化），轨迹之间并行（capped：12 路曾触发连接错误）
    with ThreadPoolExecutor(max_workers=min(len(todo), 6) or 1) as pool:
        futures = {pool.submit(run_trajectory, fb, v, s): (fb, v, s)
                   for fb, v, s in todo}
        with OUT.open("a", encoding="utf-8") as f:
            for fut in futures:
                row = fut.result()
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                print(f"done {row['id']}: p2_aff={row['pass2_affected']} "
                      f"fa_bad={row['confusion']['false_accept_bad']} "
                      f"fr_good={row['confusion']['false_reject_good']} "
                      f"gov={row['gov_actions']}")


if __name__ == "__main__":
    main()
