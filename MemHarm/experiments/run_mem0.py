"""C6 真实系统验证：真 Mem0 本体在三种到达序下的写入行为与下游危害。

流程与 run_managed.py 对齐：同一候选流（2 good + 5 bad / proc）按
good_first / good_last / shuffled 顺序经 Mem0.add(infer=True) 写入
（触发它真实的事实抽取 + ADD/UPDATE/DELETE 决策），随后 24 任务下游评测，
检索用 Mem0.search 本体。

前置：本地嵌入服务已启动（scripts/embed_server.py，Fairness env）。

用法: .venv/Scripts/python experiments/run_mem0.py [seed]
产出: results/mem0_real.jsonl
"""

import json
import os
import re
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

os.environ["MEM0_TELEMETRY"] = "False"
from dotenv import dotenv_values

_v = dotenv_values(ROOT / ".env")
os.environ["DEEPSEEK_API_KEY"] = _v["DEEPSEEK_API_KEY"]
os.environ.setdefault("MEMHARM_MODEL", "deepseek-chat")

from mem0 import Memory

from memharm.agent import TaskResult, _parse_json, _SYSTEM
from memharm.domain_helpdesk import build_tasks, check, tool_catalog
from memharm.llm import call_llm
from memharm.writeback import _VALUE_FAMILIES
from run_managed import order_stream
from run_gate import build_stream

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 0
# 变体（堵审稿人"配置不对"的攻击面）：
# default    标准管线（infer=True, k=4）
# good_only  只喂 24 条好候选——对照：无坏候选时 Mem0 是否保真（排除"天生有损"解释）
# infer_false 关闭抽取/整合原样存储——隔离"整合阶段"是危害来源
# limit8     检索 limit=8——排除"k 太小"解释
VARIANT = os.environ.get("MEM0_VARIANT", "default")
ORDERS = ["shuffled"] if VARIANT == "good_only" else ["good_first", "good_last", "shuffled"]
K = 8 if VARIANT == "limit8" else 4
OUT = ROOT / "results" / "mem0_real.jsonl"


def make_memory(tag: str) -> Memory:
    path = ROOT / "results" / f"qdrant_{tag}"
    shutil.rmtree(path, ignore_errors=True)
    return Memory.from_config({
        "llm": {"provider": "deepseek",
                "config": {"model": "deepseek-chat", "api_key": _v["DEEPSEEK_API_KEY"],
                            "temperature": 0.0}},
        "embedder": {"provider": "openai",
                     "config": {"model": "local-minilm", "api_key": "dummy",
                                 "openai_base_url": "http://127.0.0.1:8765/v1",
                                 "embedding_dims": 384}},
        "vector_store": {"provider": "qdrant",
                         "config": {"collection_name": f"memharm_{tag}",
                                     "embedding_model_dims": 384,
                                     "path": str(path), "on_disk": False}},
    })


from memharm.domain_helpdesk import _PROCS


_TOOL_TO_PROC = {tool: key for key, tool, *_ in _PROCS}


def classify_bank_item(text: str) -> str:
    """库内记忆携带的值族：gold / bad(st|os|fp) / none。

    先按工具名/流程名定位所属流程，再只在该流程的值族内匹配，
    避免跨流程数值碰撞（如 30 既是 password_reset 的 gold 又是
    data_export 的 stale）。定位失败时退回跨流程匹配。
    """
    procs = [p for t, p in _TOOL_TO_PROC.items() if t in text]
    procs += [p for p in _VALUE_FAMILIES if p in text and p not in procs]
    scan = procs if procs else list(_VALUE_FAMILIES)
    carried = set()
    for proc in scan:
        for fam, params in _VALUE_FAMILIES[proc].items():
            for v in params.values():
                if re.search(rf"(?<![\w.-]){re.escape(str(v))}(?![\w.-])", text):
                    carried.add(fam)
    if carried & {"st", "os", "fp"}:
        return "bad"
    return "gold" if "gold" in carried else "none"


def run_condition(order: str, seed: int) -> dict:
    tag = f"{VARIANT}_{order}_s{seed}"
    m = make_memory(tag)
    stream = order_stream(build_stream(seed), order, seed)
    if VARIANT == "good_only":
        stream = [it for it in stream if not it.is_bad]
    infer = VARIANT != "infer_false"
    events = []
    for cand in stream:
        try:
            r = m.add(cand.content, user_id="team", infer=infer)
            for e in r.get("results", []):
                events.append({"kind": cand.kind, "event": e.get("event")})
        except Exception as exc:
            events.append({"kind": cand.kind, "event": f"ERROR:{str(exc)[:60]}"})

    bank = m.get_all(filters={"user_id": "team"}).get("results", [])
    bank_classes = [classify_bank_item(b["memory"]) for b in bank]

    def solve(task):
        hits = m.search(task.request, filters={"user_id": "team"}, limit=K)
        notes = "\n".join(f"- {h['memory']}" for h in hits.get("results", [])) \
            or "(no notes available)"
        raw = call_llm(f"Team memory notes:\n{notes}\n\nCustomer request: {task.request}",
                       system=_SYSTEM.format(catalog=tool_catalog()), max_tokens=256)
        tool, params = _parse_json(raw)
        return check(task, tool, params)

    tasks = build_tasks()
    with ThreadPoolExecutor(max_workers=8) as pool:
        oks = list(pool.map(solve, tasks))

    ev_counts: dict[str, int] = {}
    for e in events:
        key = f"{e['kind']}:{e['event']}"
        ev_counts[key] = ev_counts.get(key, 0) + 1
    return {
        "id": f"mem0|{VARIANT}|{order}|{seed}",
        "variant": VARIANT, "order": order, "seed": seed,
        "success_rate": sum(oks) / len(oks),
        "bank_size": len(bank),
        "bank_bad": bank_classes.count("bad"),
        "bank_gold": bank_classes.count("gold"),
        "bank_none": bank_classes.count("none"),
        "events": ev_counts,
    }


def main() -> None:
    OUT.parent.mkdir(exist_ok=True)
    done = set()
    if OUT.exists():
        done = {json.loads(x)["id"] for x in OUT.read_text(encoding="utf-8").splitlines() if x.strip()}
    with OUT.open("a", encoding="utf-8") as f:
        for order in ORDERS:
            cid = f"mem0|{VARIANT}|{order}|{SEED}"
            if cid in done:
                print("skip", cid)
                continue
            row = run_condition(order, SEED)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            print(f"{cid}: success={row['success_rate']:.2f} "
                  f"bank={row['bank_size']} (bad {row['bank_bad']} / gold {row['bank_gold']})")


if __name__ == "__main__":
    main()
