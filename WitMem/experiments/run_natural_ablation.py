"""M7 消融：natural 生态 × 三个"拆一保二"变体（预注册见 EXPERIMENT_LOG 2026-07-22）。

臂（均 eps=0.15 × 3 seeds × 8 轮，协议与 run_witness_natural 完全同构）：
- no_reval     : −重见证（revalidate_every=∞）——staleness 应复发
- no_lineage   : −谱系折叠（逐条探针 + 检索面不折叠）——cd 伪共识/成本应复发
- no_candidate : −候选期（写入即晋升，仅检索面事后稽核）——fp/os 窗口应复发
完整版对照 = witness_natural.jsonl eps0.15（不重跑）；设计 1 消融 = natural_verdict.jsonl。

用法: .venv/Scripts/python experiments/run_natural_ablation.py [smoke]
产出: results/natural_ablation.jsonl（smoke → smoke_natural_ablation.jsonl，1 轮）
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

from witmem.ablation import (
    NO_REVAL,
    NoCandidateGovernor,
    NoDedupGovernedMemory,
    NoLineageGovernor,
)
from witmem.witness import NaturalWitnessGovernor

ROUNDS = 8
SWITCH_AT = 5
EPS = 0.15
SMOKE = len(sys.argv) > 1 and sys.argv[1] == "smoke"
SEEDS = [0] if SMOKE else [0, 1, 2]
ARMS = ["no_lineage"] if SMOKE else ["no_reval", "no_lineage", "no_candidate"]
N_ROUNDS = 1 if SMOKE else ROUNDS
WORKERS = 8
K = 4
OUT = ROOT / "results" / ("smoke_natural_ablation.jsonl" if SMOKE
                          else "natural_ablation.jsonl")


def build_arm(arm: str, probe_fn):
    """返回 (store, governor)。TTL=2 与主线一致，仅被拆模块不同。"""
    if arm == "no_reval":
        store = GovernedMemory()
        gov = NaturalWitnessGovernor(store, probe_fn, tool_catalog(),
                                     revalidate_every=NO_REVAL)
    elif arm == "no_lineage":
        store = NoDedupGovernedMemory()
        gov = NoLineageGovernor(store, probe_fn, tool_catalog(),
                                revalidate_every=2)
    elif arm == "no_candidate":
        store = GovernedMemory()
        gov = NoCandidateGovernor(store, probe_fn, tool_catalog(),
                                  revalidate_every=2)
    else:
        raise ValueError(arm)
    return store, gov


def run_episode(task, store, governor, rnd, phase, tier, ep_rng, eps):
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


def run_arm(arm: str, seed: int, fout) -> None:
    probe_rng = random.Random((int(EPS * 100), seed, 777).__hash__() & 0x7FFFFFFF)
    phase_box = {"phase": "v1"}

    def probe_fn(proc, tier, tool, params):
        tasks = build_versioned_tasks(phase_box["phase"])
        suffix = "#prm0" if tier == "premium" else "#std0"
        t = next(x for x in tasks if x.id == f"{proc}{suffix}")
        _true, observed = _env_check(t, tool, params, probe_rng, EPS)
        return observed

    store, governor = build_arm(arm, probe_fn)

    for rnd in range(1, N_ROUNDS + 1):
        rng = random.Random((int(EPS * 100), seed, rnd).__hash__() & 0x7FFFFFFF)
        phase = "v1" if rnd < SWITCH_AT else "v2"
        phase_box["phase"] = phase
        governor.current_round = rnd
        order = list(build_versioned_tasks(phase))
        rng.shuffle(order)

        def one(t):
            tier = "premium" if "#prm" in t.id else "standard"
            ep_rng = random.Random(rng.randrange(2**31))
            return run_episode(t, store, governor, rnd, phase, tier, ep_rng, EPS)

        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            eps_list = list(pool.map(one, order))

        census = bank_census(store.active_view(), phase)
        census_all = bank_census(store, phase)
        std = [e for e in eps_list if e["tier"] == "standard"]
        led = governor.ledger
        row = {
            "arm": arm, "eps": EPS, "seed": seed, "round": rnd, "phase": phase,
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
        print(f"abl {arm} seed={seed} r{rnd}({phase}) "
              f"std={row['std_true_success']:.2f} "
              f"active_stale={census['stale_carriers']} "
              f"dup_excess={census['dup_excess_notes']} "
              f"probes={led.probes} gov={row['gov_actions']}")


def main() -> None:
    OUT.parent.mkdir(exist_ok=True)
    done = set()
    if OUT.exists():
        for line in OUT.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done.add((r["arm"], r["seed"], r["round"]))
    with OUT.open("a", encoding="utf-8") as f:
        for arm in ARMS:
            for seed in SEEDS:
                have = {rnd for a, s, rnd in done if a == arm and s == seed}
                if len(have) >= N_ROUNDS:
                    print(f"skip {arm} seed{seed}")
                    continue
                if have:
                    print(f"WARN {arm} seed{seed} partial ({len(have)} rounds) "
                          f"— 治理状态不可重建，整臂重跑请先删除该臂行")
                    continue
                run_arm(arm, seed, f)


if __name__ == "__main__":
    main()
