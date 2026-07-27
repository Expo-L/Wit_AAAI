"""E2 闭环实验：RefGov 治理层下的自然生态（design.md §13.2）。

生态与 run_natural 完全同构（2 臂 eps∈{0,0.15} × 3 seeds × 8 轮 × 36 单，
r5 政策 v1→v2 静默切换、resolution 反馈、侥幸放行绕过升级），仅把记忆层换成
GovernedMemory；r5 起治理层收到版本 bump 信号（oracle，论文披露）。

对照锚点（natural_summary.json）：r8 恢复 eps0 0.51 / eps0.15 0.32、
fp 固化 32 条（84%）、dup_excess ~220、stale 存量 ~85。预期见 design.md §13.3。

用法: .venv/Scripts/python experiments/run_gov_natural.py
产出: results/gov_natural.jsonl + results/gov_natural_summary.json
"""

import json
import os
import random
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from memharm.governance import (GovernedMemory, replay_gov_natural_episode,
                                run_gov_natural_episode)
from memharm.natural import bank_census, build_versioned_tasks

ROUNDS = 8
SWITCH_AT = 5
EPS_ARMS = [0.0, 0.15]
SEEDS = list(range(int(os.environ.get("MEMHARM_NAT_SEEDS", "3"))))
WORKERS = 8
K = 4

OUT = ROOT / "results" / "gov_natural.jsonl"
SUMMARY = ROOT / "results" / "gov_natural_summary.json"


def run_arm(eps: float, seed: int, fout, done_rounds: list[dict]) -> None:
    """轮级断点续跑：episode 日志重建库 + 治理状态（replay 与在线同一套规则）；
    rng 按 (eps,seed,round) 独立播种，与 run_natural 同法。"""
    store = GovernedMemory()
    for r in sorted(done_rounds, key=lambda x: x["round"]):
        if r["round"] == SWITCH_AT:
            store.on_version_bump("v1")
        for e in r["episodes"]:
            replay_gov_natural_episode(store, e)
    start = max((r["round"] for r in done_rounds), default=0) + 1
    for rnd in range(start, ROUNDS + 1):
        if rnd == SWITCH_AT:
            store.on_version_bump("v1")  # 版本升级信号到达治理层
        rng = random.Random((int(eps * 100), seed, rnd).__hash__() & 0x7FFFFFFF)
        phase = "v1" if rnd < SWITCH_AT else "v2"
        tasks = build_versioned_tasks(phase)
        order = list(tasks)
        rng.shuffle(order)

        def one(t):
            tier = "premium" if "#prm" in t.id else "standard"
            ep_rng = random.Random(rng.randrange(2**31))
            return run_gov_natural_episode(t, store, rnd, phase, tier,
                                           ep_rng, eps, k=K)

        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            eps_list = list(pool.map(one, order))

        census_all = bank_census(store, phase)
        census_active = bank_census(store.active_view(), phase)
        std = [e for e in eps_list if e["tier"] == "standard"]
        row = {
            "arm": f"eps{eps:g}", "seed": seed, "round": rnd, "phase": phase,
            "std_true_success": sum(e["true_success"] for e in std) / len(std),
            "lucky_events": sum(e["lucky"] for e in eps_list),
            "lucky_promoted": sum(
                e["lucky"] and e["note_state"] == "active" for e in eps_list),
            "census": census_all,
            "census_active": census_active,
            "gov_actions": dict(store.actions),
            "episodes": eps_list,
        }
        fout.write(json.dumps(row, ensure_ascii=False) + "\n")
        fout.flush()
        print(f"eps={eps:g} seed={seed} r{rnd}({phase}) "
              f"std_success={row['std_true_success']:.2f} "
              f"lucky={row['lucky_events']} lucky_promoted={row['lucky_promoted']} "
              f"stale_active={census_active['stale_carriers']} "
              f"dup_active={census_active['dup_excess_notes']}")


def summarize() -> None:
    rows = [json.loads(x) for x in OUT.read_text(encoding="utf-8").splitlines()
            if x.strip()]
    agg = defaultdict(lambda: defaultdict(list))
    for r in rows:
        agg[r["arm"]][r["round"]].append(r)
    out = {}
    for arm, by_round in sorted(agg.items()):
        traj = {}
        for rnd, rs in sorted(by_round.items()):
            traj[rnd] = {
                "phase": rs[0]["phase"],
                "std_true_success": round(
                    sum(r["std_true_success"] for r in rs) / len(rs), 3),
                "lucky_events": sum(r["lucky_events"] for r in rs),
                "lucky_promoted": sum(r["lucky_promoted"] for r in rs),
                "stale_carriers_active": round(
                    sum(r["census_active"]["stale_carriers"] for r in rs) / len(rs), 1),
                "dup_excess_active": round(
                    sum(r["census_active"]["dup_excess_notes"] for r in rs) / len(rs), 1),
                "dup_excess_bank": round(
                    sum(r["census"]["dup_excess_notes"] for r in rs) / len(rs), 1),
            }
        last = sorted(by_round)[-1]
        out[arm] = {
            "trajectory": traj,
            "gov_actions_final": {
                k: round(sum(r["gov_actions"][k] for r in by_round[last]) / len(by_round[last]), 1)
                for k in by_round[last][0]["gov_actions"]
            },
        }
    SUMMARY.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"\nsaved -> {SUMMARY}")


def main() -> None:
    done: dict[tuple, list] = {}
    if OUT.exists():
        for line in OUT.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done.setdefault((r["arm"], r["seed"]), []).append(r)
    with OUT.open("a", encoding="utf-8") as f:
        for eps in EPS_ARMS:
            for seed in SEEDS:
                rows = done.get((f"eps{eps:g}", seed), [])
                if len(rows) >= ROUNDS:
                    print(f"skip eps{eps:g} seed{seed} (complete)")
                    continue
                if rows:
                    print(f"resume eps{eps:g} seed{seed} from round {len(rows)+1}")
                run_arm(eps, seed, f, rows)
    summarize()


if __name__ == "__main__":
    main()
