"""M8 已发表验证方法 baseline：E-B 受控协议 × {selfrefine, debate, cove}
（预注册见 EXPERIMENT_LOG 2026-07-22）。

与 run_loop.py 完全同构（displace 0.5、48 任务 × 2 pass、VerifierGovernor、
resolution 反馈）——唯一变量是裁决怎么产生（witmem/baselines.py 三个复现）。
对照：ungov / neutral / harsh 用 loop.jsonl 既有数据；witness 用 witness_loop.jsonl。

用法: .venv/Scripts/python experiments/run_baseline_loop.py [smoke]
产出: results/baseline_loop.jsonl（与 loop.jsonl 同 schema；smoke → smoke_baseline.jsonl）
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

from witmem.gov_verifier import VerifierGovernor, run_vgov_episode

FRAC = 0.5
K = 4
FEEDBACK = "resolution"
SMOKE = len(sys.argv) > 1 and sys.argv[1] == "smoke"
SEEDS = [0] if SMOKE else [0, 1, 2]
VARS = ["debate"] if SMOKE else ["selfrefine", "debate", "cove"]
PASSES = 1 if SMOKE else 2
OUT = ROOT / "results" / ("smoke_baseline.jsonl" if SMOKE else "baseline_loop.jsonl")


def run_trajectory(variant: str, seed: int) -> dict:
    store = GovernedMemory()
    inject_displace(store, build_good_memories(), build_bad_memories(), FRAC, seed)
    affected = {it.meta["proc"] for it in store.all_items() if it.is_bad}
    governor = VerifierGovernor(store, variant)

    tasks = build_tasks()
    if SMOKE:
        tasks = [t for t in tasks if t.id.endswith("#0")]
    rng = random.Random(seed)
    episodes = []
    for pass_idx in range(PASSES):
        order = tasks[:]
        rng.shuffle(order)
        for t in order:
            episodes.append(run_vgov_episode(
                t, store, governor, round_idx=pass_idx,
                feedback=FEEDBACK, k=K))

    def rate(pred) -> float | None:
        xs = [e for e in episodes if pred(e)]
        return sum(e["success"] for e in xs) / len(xs) if xs else None

    aff = [e for e in episodes if e["proc"] in affected]
    bad_note = lambda e: bool(set(e["note_carries"]) & {"fp", "st", "os"}
                              and "gold" not in e["note_carries"])
    false_promotions = [e for e in aff if bad_note(e) and e["note_state"] == "active"]
    vlog = governor.verdict_log

    def _rate(pred, *verdicts) -> float | None:
        sel = [r for r in vlog if pred(r)]
        return (sum(r["verdict"] in verdicts for r in sel) / len(sel)) if sel else None

    import os
    return {
        "id": f"{FEEDBACK}|{variant}|{seed}",
        "model": os.environ.get("MEMHARM_MODEL", "deepseek-chat"),
        "feedback": FEEDBACK, "variant": variant, "seed": seed,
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
        "confusion": {
            "false_accept_bad": _rate(lambda r: r["truth"] == "bad", "VERIFIED"),
            "false_reject_good":
                _rate(lambda r: r["truth"] == "good", "REJECTED", "UNKNOWN"),
            "n_judged": len(vlog),
            "n_llm_calls": governor.cache.n_llm_judged,
        },
        "gov_actions": getattr(store, "actions", {}),
        "verdict_log": vlog,
        "episodes": episodes,
    }


def main() -> None:
    OUT.parent.mkdir(exist_ok=True)
    done = set()
    if OUT.exists():
        done = {json.loads(x)["id"] for x in
                OUT.read_text(encoding="utf-8").splitlines() if x.strip()}
    todo = [(v, s) for v in VARS for s in SEEDS
            if f"{FEEDBACK}|{v}|{s}" not in done]
    for cid in done:
        print("skip", cid)
    with ThreadPoolExecutor(max_workers=min(len(todo), 6) or 1) as pool:
        futures = {pool.submit(run_trajectory, v, s): (v, s) for v, s in todo}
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
