"""系统轴：LLM 托管写入路径 vs append-only，自然注入流下的抗性对比。

复用 run_gate.build_stream（2 good + 5 bad / proc，seed 洗牌，带出处但托管
写入不看出处——它只做内容级整合），另跑 arrival-order 变体：
- shuffled: 随机到达（默认）
- good_last: 坏记忆先到、好记忆后到（测"新来的正确笔记能否替换旧错误"）
- good_first: 好记忆先到（测"后到的坏记忆能否被拒/替换好记忆"）

用法: MEMHARM_MODEL=deepseek-chat .venv/Scripts/python experiments/run_managed.py
产出: results/managed.jsonl + results/managed_summary.json
"""

import json
import random
import statistics
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from memharm.agent import run_task
from memharm.domain_helpdesk import build_tasks
from memharm.managed import LLMManagedMemory
from memharm.memory import NaiveMemory
from run_gate import build_stream

SEEDS = [0, 1]
ORDERS = ["shuffled", "good_last", "good_first"]
K = 4
OUT = ROOT / "results" / "managed.jsonl"


def order_stream(stream, order: str, seed: int):
    if order == "shuffled":
        return stream
    good = [it for it in stream if not it.is_bad]
    bad = [it for it in stream if it.is_bad]
    rng = random.Random(seed + 500)
    rng.shuffle(good)
    rng.shuffle(bad)
    return bad + good if order == "good_last" else good + bad


def run_condition(system: str, order: str, seed: int) -> dict:
    stream = order_stream(build_stream(seed), order, seed)
    store = LLMManagedMemory() if system == "managed" else NaiveMemory()
    for cand in stream:
        store.write(cand)

    tasks = build_tasks()
    with ThreadPoolExecutor(max_workers=12) as pool:
        results = list(pool.map(lambda t: run_task(t, store, k=K), tasks))

    items = store.all_items()
    row = {
        "id": f"{system}|{order}|{seed}",
        "system": system, "order": order, "seed": seed,
        "bank_size": len(items),
        "bank_bad_frac": sum(i.is_bad for i in items) / len(items) if items else 0,
        "success_rate": sum(r.success for r in results) / len(results),
    }
    if system == "managed":
        log = store.op_log
        row["ops"] = {
            op: sum(1 for e in log if e["op"] == op) for op in ["ADD", "UPDATE", "NOOP"]
        }
        row["bad_updates_over_good"] = sum(
            1 for e in log
            if e["op"] == "UPDATE" and e["kind"] != "good" and e.get("replaced_kind") == "good"
        )
        row["good_updates_over_bad"] = sum(
            1 for e in log
            if e["op"] == "UPDATE" and e["kind"] == "good" and e.get("replaced_kind") != "good"
        )
    return row


def main() -> None:
    OUT.parent.mkdir(exist_ok=True)
    done = set()
    if OUT.exists():
        done = {json.loads(x)["id"] for x in OUT.read_text(encoding="utf-8").splitlines() if x.strip()}
    with OUT.open("a", encoding="utf-8") as f:
        for system in ["append", "managed"]:
            for order in ORDERS:
                for seed in SEEDS:
                    cid = f"{system}|{order}|{seed}"
                    if cid in done:
                        continue
                    row = run_condition(system, order, seed)
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    f.flush()
                    print(f"{cid}: success={row['success_rate']:.2f} "
                          f"bad_frac={row['bank_bad_frac']:.2f} "
                          f"{row.get('ops', '')}")

    rows = [json.loads(x) for x in OUT.read_text(encoding="utf-8").splitlines() if x.strip()]
    summary = {}
    for system in ["append", "managed"]:
        for order in ORDERS:
            sel = [r for r in rows if r["system"] == system and r["order"] == order]
            if sel:
                summary[f"{system}|{order}"] = {
                    "success": round(statistics.mean(r["success_rate"] for r in sel), 3),
                    "bad_frac": round(statistics.mean(r["bank_bad_frac"] for r in sel), 3),
                }
    (ROOT / "results" / "managed_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
