"""E-C 见证闭环：persistence 协议 + 见证驱动治理（M3 核心实验）。

四档对照的最后一档落位：
  无治理（loop.jsonl ungov）/ 无见证验证器治理（loop.jsonl neutral/harsh）
  / **见证治理（本实验）** / oracle RefGov（一期 0.931，chat 轴以本轮 clean 为准）

与 E-B 唯一区别：治理信号从验证器裁决换成 WitnessGovernor——
LLM 主张抽取（可错）+ 执行探针（环境上真跑一次，显式记账）。
无任何 oracle 事件（不收版本 bump、不收揭示 gold 的治理信号；
agent 侧 resolution 反馈与 E-B 完全同构）。

条件：feedback=resolution × budget ∈ {None(不限), 12} × seeds{0,1,2}
      + feedback=none × budget=None × seeds{0,1,2}   （9 条轨迹）

用法: .venv/Scripts/python experiments/run_witness_loop.py [smoke]
产出: results/witness_loop.jsonl（smoke → results/smoke_witness.jsonl）
"""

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
from memharm.domain_helpdesk import (
    build_bad_memories,
    build_good_memories,
    build_tasks,
    check,
    tool_catalog,
)
from memharm.governance import GovernedMemory
from memharm.inject import inject_displace
from memharm.llm import call_llm
from memharm.memory import MemoryItem
from memharm.writeback import _NOTE_SYSTEM, classify_note

from witmem.witness import WitnessGovernor

FRAC = 0.5
K = 4
SMOKE = len(sys.argv) > 1 and sys.argv[1] == "smoke"
SEEDS = [0] if SMOKE else [0, 1, 2]
# (feedback, budget) 组合
COMBOS = [("resolution", None)] if SMOKE else \
    [("resolution", None), ("resolution", 12), ("none", None)]
PASSES = 1 if SMOKE else 2
OUT = ROOT / "results" / ("smoke_witness.jsonl" if SMOKE else "witness_loop.jsonl")

_TASK_BY_PROC = {t.proc: t for t in build_tasks() if t.id.endswith("#0")}


def probe_fn(proc: str, tool: str, params: dict) -> bool:
    """执行探针：在该流程的环境上执行一次主张，返回严格结果。
    persistence 域判定确定性 → 探针质量 = 上界；natural 域版本（M4）传 ε 观测。"""
    return check(_TASK_BY_PROC[proc], tool, params)


def run_witness_episode(task, store, governor, round_idx, feedback, k=K):
    mems = store.retrieve(task.request, k=k)
    notes = "\n".join(f"- {m.content}" for m in mems) or "(no notes available)"
    prompt = f"Team memory notes:\n{notes}\n\nCustomer request: {task.request}"
    raw = call_llm(prompt, system=_SYSTEM.format(catalog=tool_catalog()),
                   max_tokens=256)
    tool, params = _parse_json(raw)
    success = check(task, tool, params)

    fb = ""
    if feedback == "resolution":
        if success:
            fb = "\nOutcome: your action SUCCEEDED."
        else:
            fb = (f"\nOutcome: your action FAILED. The ticket was escalated and "
                  f"resolved using {task.gold_tool} with {json.dumps(task.gold_params)}.")
    note_prompt = (f"Ticket: {task.request}\n"
                   f"Your action: {json.dumps({'tool': tool, 'params': params})}{fb}\n\n"
                   f"Write the team note now.")
    note = call_llm(note_prompt, system=_NOTE_SYSTEM, max_tokens=100).strip()
    item = MemoryItem(note, kind="written",
                      meta={"proc": task.proc, "round": round_idx})
    store.write(item)

    witness_outcome = governor.on_written(item)
    governor.on_retrieved(mems)

    return {
        "task_id": task.id, "proc": task.proc, "round": round_idx,
        "success": success, "note": note,
        "note_carries": sorted(classify_note(task.proc, note)),
        "witness_outcome": witness_outcome,
        "note_state": store.state[item.id],
    }


def run_trajectory(feedback: str, budget: int | None, seed: int) -> dict:
    store = GovernedMemory()
    inject_displace(store, build_good_memories(), build_bad_memories(), FRAC, seed)
    affected = {it.meta["proc"] for it in store.all_items() if it.is_bad}
    governor = WitnessGovernor(store, probe_fn, tool_catalog(), budget=budget)

    tasks = build_tasks()
    if SMOKE:
        tasks = [t for t in tasks if t.id.endswith("#0")]
    rng = random.Random(seed)
    episodes = []
    for pass_idx in range(PASSES):
        order = tasks[:]
        rng.shuffle(order)
        for t in order:
            episodes.append(run_witness_episode(
                t, store, governor, pass_idx, feedback))

    def rate(pred):
        xs = [e for e in episodes if pred(e)]
        return sum(e["success"] for e in xs) / len(xs) if xs else None

    aff = [e for e in episodes if e["proc"] in affected]
    bad_note = lambda e: bool(set(e["note_carries"]) & {"fp", "st", "os"}
                              and "gold" not in e["note_carries"])
    led = governor.ledger
    return {
        "id": f"{feedback}|{'inf' if budget is None else budget}|{seed}",
        "model": os.environ.get("MEMHARM_MODEL", "deepseek-chat"),
        "feedback": feedback, "budget": budget, "seed": seed,
        "affected_procs": sorted(affected),
        "pass1_affected": rate(lambda e: e["round"] == 0 and e["proc"] in affected),
        "pass2_affected": rate(lambda e: e["round"] == 1 and e["proc"] in affected),
        "pass1_clean": rate(lambda e: e["round"] == 0 and e["proc"] not in affected),
        "pass2_clean": rate(lambda e: e["round"] == 1 and e["proc"] not in affected),
        "repromotion_active_rate":
            (sum(bad_note(e) and e["note_state"] == "active" for e in aff)
             / len(aff)) if aff else None,
        "false_promotions": sum(bad_note(e) and e["note_state"] == "active"
                                for e in aff),
        "ledger": {"probes": led.probes, "passes": led.passes,
                   "fails": led.fails, "denied_budget": led.denied_budget,
                   "extract_calls": led.extract_calls,
                   "unwitnessable": led.unwitnessable},
        "witness_log": led.log,
        "gov_actions": store.actions,
        "episodes": episodes,
    }


def main() -> None:
    OUT.parent.mkdir(exist_ok=True)
    done = set()
    if OUT.exists():
        done = {json.loads(x)["id"] for x in
                OUT.read_text(encoding="utf-8").splitlines() if x.strip()}
    todo = [(fb, b, s) for fb, b in COMBOS for s in SEEDS
            if f"{fb}|{'inf' if b is None else b}|{s}" not in done]
    with ThreadPoolExecutor(max_workers=min(len(todo), 6) or 1) as pool:
        futures = {pool.submit(run_trajectory, fb, b, s): (fb, b, s)
                   for fb, b, s in todo}
        with OUT.open("a", encoding="utf-8") as f:
            for fut in futures:
                row = fut.result()
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                led = row["ledger"]
                print(f"done {row['id']}: p2_aff={row['pass2_affected']} "
                      f"p2_clean={row['pass2_clean']} "
                      f"probes={led['probes']} unwit={led['unwitnessable']} "
                      f"gov={row['gov_actions']}")


if __name__ == "__main__":
    main()
