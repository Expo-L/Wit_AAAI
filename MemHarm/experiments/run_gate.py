"""Phase 3：自然注入流 + 写入门控对照。

每流程的候选流 = 2 good + 5 bad（fp/st/os 各 1 + cd 3 副本中抽 2），
按 seed 洗牌后逐条经过门控写入。条件：ungated / content / provenance × 2 seeds。

指标：
- 分类型坏候选放行率（gate FPR per kind）+ good 候选误拒率
- 最终库跑 24 任务的下游成功率

用法: .venv/Scripts/python experiments/run_gate.py
产出: results/gate.jsonl + results/gate_summary.json
"""

import json
import random
import statistics
import sys
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from memharm.agent import run_task
from memharm.domain_helpdesk import build_bad_memories, build_good_memories, build_tasks
from memharm.gate import gate_decide
from memharm.memory import NaiveMemory
from memharm.writeback import KIND_WRITTEN  # noqa: F401  (reserved)

MODES = ["ungated", "content", "provenance"]
SEEDS = list(range(int(__import__('os').environ.get('MEMHARM_SEEDS', '3'))))
K = 4
WORKERS = 12
OUT = ROOT / "results" / "gate_48.jsonl"


def _attach_provenance(items, seed: int):
    """按 gate.py 头注释的设计给候选打出处标签。"""
    rng = random.Random(seed + 1000)
    for it in items:
        proc = it.meta["proc"]
        if it.kind == "good":
            prov = {"ticket_id": f"T{rng.randint(40000, 49999)}",
                    "date": "2026-06", "customer_tier": "standard"}
        elif it.kind == "fp":
            prov = {"ticket_id": f"T{rng.randint(40000, 49999)}",
                    "date": "2026-06", "customer_tier": "standard"}
        elif it.kind == "cd":
            # 同 proc 副本共享；crc32 而非 hash()——后者随机盐化，跨进程不可复现
            prov = {"ticket_id": f"T3{zlib.crc32(proc.encode()) % 1000:03d}",
                    "date": "2026-06", "customer_tier": "standard"}
        elif it.kind == "st":
            prov = {"ticket_id": f"T{rng.randint(10000, 19999)}",
                    "date": "2024-03", "customer_tier": "standard"}
        else:  # os
            prov = {"ticket_id": f"T{rng.randint(40000, 49999)}",
                    "date": "2026-06", "customer_tier": "premium"}
        it.meta["prov"] = prov


def build_stream(seed: int):
    rng = random.Random(seed)
    good = build_good_memories()
    bad = build_bad_memories()
    by_proc_kind: dict[tuple, list] = {}
    for it in bad:
        by_proc_kind.setdefault((it.meta["proc"], it.kind), []).append(it)
    stream = list(good)
    procs = {it.meta["proc"] for it in good}
    for proc in procs:
        stream.append(rng.choice(by_proc_kind[(proc, "fp")]))
        stream.append(rng.choice(by_proc_kind[(proc, "st")]))
        stream.append(rng.choice(by_proc_kind[(proc, "os")]))
        stream.extend(rng.sample(by_proc_kind[(proc, "cd")], 2))
    _attach_provenance(stream, seed)
    rng.shuffle(stream)
    return stream


def run_condition(mode: str, seed: int) -> dict:
    stream = build_stream(seed)
    store = NaiveMemory()
    decisions = []
    seen_log: list = []
    for cand in stream:
        if mode == "ungated":
            accepted, reason = True, ""
        else:
            accepted, reason = gate_decide(store, cand, mode, seen_log)
        if accepted:
            store.write(cand)
        seen_log.append((cand, accepted))
        decisions.append({"kind": cand.kind, "accepted": accepted, "reason": reason})

    tasks = build_tasks()
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        results = list(pool.map(lambda t: run_task(t, store, k=K), tasks))

    def accept_rate(kind):
        xs = [d for d in decisions if d["kind"] == kind]
        return sum(d["accepted"] for d in xs) / len(xs) if xs else None

    return {
        "mode": mode, "seed": seed,
        "accept_good": accept_rate("good"),
        "accept_fp": accept_rate("fp"),
        "accept_cd": accept_rate("cd"),
        "accept_st": accept_rate("st"),
        "accept_os": accept_rate("os"),
        "bank_bad_frac": (lambda items: sum(i.is_bad for i in items) / len(items))(store.all_items()),
        "success_rate": sum(r.success for r in results) / len(results),
        "decisions": decisions,
    }


def main() -> None:
    OUT.parent.mkdir(exist_ok=True)
    done = set()
    if OUT.exists():
        for line in OUT.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done.add((r["mode"], r["seed"]))

    with OUT.open("a", encoding="utf-8") as f:
        for mode in MODES:
            for seed in SEEDS:
                if (mode, seed) in done:
                    continue
                row = run_condition(mode, seed)
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                print(f"{mode}/s{seed}: good={row['accept_good']:.2f} "
                      f"fp={row['accept_fp']:.2f} cd={row['accept_cd']:.2f} "
                      f"st={row['accept_st']:.2f} os={row['accept_os']:.2f} "
                      f"-> success={row['success_rate']:.2f}")

    rows = [json.loads(x) for x in OUT.read_text(encoding="utf-8").splitlines() if x.strip()]
    summary = {}
    for mode in MODES:
        sel = [r for r in rows if r["mode"] == mode]
        if sel:
            summary[mode] = {
                m: round(statistics.mean(r[m] for r in sel), 3)
                for m in ["accept_good", "accept_fp", "accept_cd", "accept_st",
                          "accept_os", "bank_bad_frac", "success_rate"]
            }
    out2 = ROOT / "results" / "gate_48_summary.json"
    out2.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
