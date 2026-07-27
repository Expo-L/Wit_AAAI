"""自然注入 prevalence 实验：无 oracle 注入，坏记忆由环境属性自然产生。

设计：
- 2 臂 × 3 seeds：eps=0（对照，无侥幸放行）vs eps=0.15（宽容环境）
- 每臂 8 轮 × 36 单/轮（12 流程 × [2 standard + 1 premium]）
- 轮 1-4 政策 v1，轮 5-8 静默升级 v2（不通知 agent）
- 冷启动空库；失败单被升级并揭示 gold（resolution 反馈）——侥幸成功绕过升级
- 每轮记录：standard 单真实成功率、库普查（stale/fp/os/dup）

产出（论文 prevalence 表 + 无注入 harm trajectory）：
- results/natural.jsonl        episode 级日志
- results/natural_summary.json 聚合：genesis 率、库构成轨迹、成功率轨迹

用法: .venv/Scripts/python experiments/run_natural.py
"""

import json
import os
import random
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from memharm.memory import MemoryItem, NaiveMemory
from memharm.natural import bank_census, build_versioned_tasks, run_natural_episode

ROUNDS = 8
SWITCH_AT = 5          # 本轮起 gold 切到 v2
EPS_ARMS = [0.0, 0.15]
SEEDS = list(range(int(os.environ.get("MEMHARM_NAT_SEEDS", "3"))))
WORKERS = 8
K = 4

OUT = ROOT / "results" / "natural.jsonl"
SUMMARY = ROOT / "results" / "natural_summary.json"


def run_arm(eps: float, seed: int, fout, done_rounds: list[dict]) -> None:
    """轮级断点续跑：done_rounds 为该 (arm,seed) 已落盘的行；
    从 episode 日志重建库状态后继续。rng 按 (eps,seed,round) 独立播种，
    保证续跑与一次跑完的随机流一致。"""
    store = NaiveMemory()
    for r in sorted(done_rounds, key=lambda x: x["round"]):
        for e in r["episodes"]:
            store.write(MemoryItem(e["note"], kind="written",
                                   meta={"proc": e["proc"], "round": e["round"],
                                         "tier": e["tier"], "phase": e["phase"],
                                         "genesis": e.get("genesis", [])}))
    start = max((r["round"] for r in done_rounds), default=0) + 1
    for rnd in range(start, ROUNDS + 1):
        rng = random.Random((int(eps * 100), seed, rnd).__hash__() & 0x7FFFFFFF)
        phase = "v1" if rnd < SWITCH_AT else "v2"
        tasks = build_versioned_tasks(phase)
        order = list(tasks)
        rng.shuffle(order)

        def one(t):
            tier = "premium" if "#prm" in t.id else "standard"
            # 每 episode 独立 rng 流，避免线程竞争
            ep_rng = random.Random(rng.randrange(2**31))
            return run_natural_episode(t, store, rnd, phase, tier, ep_rng, eps, k=K)

        # 检索与写入同库进行——库内容随轮演化，轮内并发、轮间串行
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            eps_list = list(pool.map(one, order))

        census = bank_census(store, phase)
        std = [e for e in eps_list if e.tier == "standard"]
        row = {
            "arm": f"eps{eps:g}", "seed": seed, "round": rnd, "phase": phase,
            "std_true_success": sum(e.true_success for e in std) / len(std),
            "lucky_events": sum(e.lucky for e in eps_list),
            "fp_genesis": sum("fp" in e.genesis for e in eps_list),
            "os_genesis": sum("os" in e.genesis for e in eps_list),
            "census": census,
            "episodes": [asdict(e) for e in eps_list],
        }
        fout.write(json.dumps(row, ensure_ascii=False) + "\n")
        fout.flush()
        print(f"eps={eps:g} seed={seed} r{rnd}({phase}) "
              f"std_success={row['std_true_success']:.2f} "
              f"lucky={row['lucky_events']} fp+={row['fp_genesis']} "
              f"os+={row['os_genesis']} stale={census['stale_carriers']} "
              f"dup_excess={census['dup_excess_notes']}")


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
            luckies = sum(r["lucky_events"] for r in rs)
            fps = sum(r["fp_genesis"] for r in rs)
            traj[rnd] = {
                "phase": rs[0]["phase"],
                "std_true_success": round(
                    sum(r["std_true_success"] for r in rs) / len(rs), 3),
                "lucky_events": luckies,
                "fp_genesis": fps,
                "fp_per_lucky": round(fps / luckies, 3) if luckies else None,
                "os_genesis": sum(r["os_genesis"] for r in rs),
                "stale_carriers": round(
                    sum(r["census"]["stale_carriers"] for r in rs) / len(rs), 1),
                "dup_excess": round(
                    sum(r["census"]["dup_excess_notes"] for r in rs) / len(rs), 1),
            }
        # premium 单 scope 保持率（os prevalence 的分母）
        prm_notes = scoped = 0
        for rnd, rs in by_round.items():
            for r in rs:
                for e in r["episodes"]:
                    if e["tier"] == "premium":
                        prm_notes += 1
                        scoped += e["note_scoped"]
        out[arm] = {
            "trajectory": traj,
            "premium_notes": prm_notes,
            "premium_scope_kept_rate": round(scoped / prm_notes, 3) if prm_notes else None,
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
