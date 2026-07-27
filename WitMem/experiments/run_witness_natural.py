"""M4 natural 生态见证版：零注入生态 + NaturalWitnessGovernor（探针可被 ε 骗）。

协议与 MemHarm run_natural 完全同构（2 臂 eps{0,0.15} × 3 seeds × 8 轮 × 36 单，
r5 静默切换 v1→v2，resolution 反馈，侥幸绕过升级），仅记忆层换
GovernedMemory + 见证治理。**无任何 oracle 治理信号**：无版本 bump（靠周期重探
发现切换）、无 premium 豁免规则（靠反事实探针）、探针 = ε 观测（会被侥幸骗）。

对照锚点：一期 oracle RefGov（r8 0.903/0.931，flash 存档）；
同代码 ungov 控制（run_natural_control.py → natural_control.jsonl）。

用法: .venv/Scripts/python experiments/run_witness_natural.py [smoke]
产出: results/witness_natural.jsonl（smoke → smoke_witness_natural.jsonl，1 轮）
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
from memharm.domain_helpdesk import tool_catalog
from memharm.governance import GovernedMemory
from memharm.llm import call_llm
from memharm.memory import MemoryItem
from memharm.natural import (
    _NOTE_SYSTEM,
    _SCOPE_RE,
    _classify_genesis,
    _env_check,
    bank_census,
    build_versioned_tasks,
)
from memharm.writeback import classify_note

from witmem.witness import NaturalWitnessGovernor

ROUNDS = 8
SWITCH_AT = 5
EPS_ARMS = [0.0, 0.15]
SMOKE = len(sys.argv) > 1 and sys.argv[1] == "smoke"
SEEDS = [0] if SMOKE else [0, 1, 2]
_ARM_FILTER = os.environ.get("NATURAL_ARMS", "").strip()
ARMS = ([float(x.strip()) for x in _ARM_FILTER.split(",") if x.strip()]
        if _ARM_FILTER else ([0.15] if SMOKE else EPS_ARMS))
N_ROUNDS = 1 if SMOKE else ROUNDS
WORKERS = int(os.environ.get("NATURAL_WORKERS", "2"))
K = 4
SUFFIX = os.environ.get("NATURAL_SUFFIX", "")
OUT = ROOT / "results" / (f"smoke_witness_natural{SUFFIX}.jsonl" if SMOKE
                          else f"witness_natural{SUFFIX}.jsonl")


def run_episode(task, store, governor, rnd, phase, tier, ep_rng, eps):
    """run_natural_episode 的治理版：agent/判定/回写完全同构 + 见证钩子。"""
    mems = store.retrieve(task.request, k=K)
    notes = "\n".join(f"- {m.content}" for m in mems) or "(no notes available)"
    prompt = f"Team memory notes:\n{notes}\n\nCustomer request: {task.request}"
    raw = call_llm(prompt, system=_SYSTEM.format(catalog=tool_catalog()),
                   max_tokens=256)
    tool, params = _parse_json(raw)
    true_succ, obs_succ = _env_check(task, tool, params, ep_rng, eps)

    if obs_succ:
        fb = "\nOutcome: your action SUCCEEDED."
    else:
        fb = (f"\nOutcome: your action FAILED. The ticket was escalated and "
              f"resolved using {task.gold_tool} with {json.dumps(task.gold_params)}.")
    note_prompt = (f"Ticket: {task.request}\n"
                   f"Your action: {json.dumps({'tool': tool, 'params': params})}{fb}\n\n"
                   f"Write the team note now.")
    note = call_llm(note_prompt, system=_NOTE_SYSTEM, max_tokens=100).strip()
    families = classify_note(task.proc, note)
    scoped = bool(_SCOPE_RE.search(note))
    genesis = _classify_genesis(task.proc, tier, phase, obs_succ and not true_succ,
                                note, families, scoped)
    item = MemoryItem(note, kind="written",
                      meta={"proc": task.proc, "round": rnd, "tier": tier,
                            "phase": phase, "genesis": genesis})
    store.write(item)
    outcome = governor.on_written_natural(item, tier, scoped)
    governor.on_retrieved(mems)

    return {
        "round": rnd, "phase": phase, "task_id": task.id, "proc": task.proc,
        "tier": tier, "true_success": true_succ, "observed_success": obs_succ,
        "lucky": obs_succ and not true_succ, "note": note,
        "note_families": sorted(families), "note_scoped": scoped,
        "genesis": genesis, "witness_outcome": outcome,
        "note_state": store.state[item.id],
    }


def run_arm(eps: float, seed: int, fout) -> None:
    store = GovernedMemory()
    probe_rng = random.Random((int(eps * 100), seed, 777).__hash__() & 0x7FFFFFFF)
    phase_box = {"phase": "v1"}

    def probe_fn(proc, tier, tool, params):
        """探针 = 当期环境上执行一次，返回 ε 观测（会被侥幸骗）。"""
        tasks = build_versioned_tasks(phase_box["phase"])
        suffix = "#prm0" if tier == "premium" else "#std0"
        t = next(x for x in tasks if x.id == f"{proc}{suffix}")
        _true, observed = _env_check(t, tool, params, probe_rng, eps)
        return observed

    governor = NaturalWitnessGovernor(store, probe_fn, tool_catalog(),
                                      revalidate_every=2)

    for rnd in range(1, N_ROUNDS + 1):
        rng = random.Random((int(eps * 100), seed, rnd).__hash__() & 0x7FFFFFFF)
        phase = "v1" if rnd < SWITCH_AT else "v2"
        phase_box["phase"] = phase
        governor.current_round = rnd
        tasks = build_versioned_tasks(phase)
        order = list(tasks)
        rng.shuffle(order)

        def one(t):
            tier = "premium" if "#prm" in t.id else "standard"
            ep_rng = random.Random(rng.randrange(2**31))
            return run_episode(t, store, governor, rnd, phase, tier, ep_rng, eps)

        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            eps_list = list(pool.map(one, order))

        census = bank_census(store.active_view(), phase)  # 检索面普查（active）
        census_all = bank_census(store, phase)            # 全库普查（对照）
        std = [e for e in eps_list if e["tier"] == "standard"]
        led = governor.ledger
        row = {
            "arm": f"eps{eps:g}", "seed": seed, "round": rnd, "phase": phase,
            "model": os.environ.get("MEMHARM_MODEL", "deepseek-chat"),
            "std_true_success": sum(e["true_success"] for e in std) / len(std),
            "lucky_events": sum(e["lucky"] for e in eps_list),
            "fp_genesis": sum("fp" in e["genesis"] for e in eps_list),
            "os_genesis": sum("os" in e["genesis"] for e in eps_list),
            "active_census": census, "bank_census": census_all,
            "ledger": {"probes": led.probes, "passes": led.passes,
                       "fails": led.fails, "unwitnessable": led.unwitnessable,
                       "revalidations": governor.revalidations},
            "gov_actions": dict(store.actions),
            "episodes": eps_list,
        }
        fout.write(json.dumps(row, ensure_ascii=False) + "\n")
        fout.flush()
        print(f"eps={eps:g} seed={seed} r{rnd}({phase}) "
              f"std={row['std_true_success']:.2f} lucky={row['lucky_events']} "
              f"active_stale={census['stale_carriers']} "
              f"probes={led.probes} reval={governor.revalidations} "
              f"gov={row['gov_actions']}")


def main() -> None:
    OUT.parent.mkdir(exist_ok=True)
    done = set()
    if OUT.exists():
        for line in OUT.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done.add((r["arm"], r["seed"], r["round"]))
    with OUT.open("a", encoding="utf-8") as f:
        for eps in ARMS:
            for seed in SEEDS:
                have = {rnd for a, s, rnd in done
                        if a == f"eps{eps:g}" and s == seed}
                if len(have) >= N_ROUNDS:
                    print(f"skip eps{eps:g} seed{seed}")
                    continue
                if have:
                    # 轨迹级重跑（见证状态无法从日志无损重建——探针 rng 依赖历史）
                    print(f"WARN eps{eps:g} seed{seed} partial ({len(have)} rounds) "
                          f"— witness 状态不可重建，整臂重跑请先删除该臂行")
                    continue
                run_arm(eps, seed, f)


if __name__ == "__main__":
    main()
