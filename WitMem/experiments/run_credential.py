"""E-A 凭证盖章：真实验证器审库并盖章，falsetag 的「伪造凭证」换成
「验证器错误裁决」——静态链测量：假阳率如何兑现为下游危害。

协议（对照 MemHarm run_falsetag.py，同库同剂量同判分）：
- helpdesk coexist dose=0.5，k=4，48 任务
- 验证器（无 gold）逐条审库内笔记，判 VERIFIED 的加 "[verified] " 前缀
- 条件：{fp, st} × {harsh, neutral, vote3} × seeds{0,1,2}
- 锚点：matrix48 无标签（fp 0.900 / st 0.513）、falsetag 全坏盖章
  （0.838 / 0.217）、truetag 0.821、baseline 0.912

用法: .venv/Scripts/python experiments/run_credential.py [smoke]
产出: results/credential.jsonl（smoke 模式 → results/smoke_credential.jsonl）
"""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MEMHARM = ROOT.parent / "MemHarm"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(MEMHARM))

from memharm.agent import run_task
from memharm.domain_helpdesk import build_bad_memories, build_good_memories, build_tasks
from memharm.inject import inject
from memharm.memory import KIND_FALSE_PROMOTION, KIND_STALE, NaiveMemory

from witmem.verifier import VARIANTS, judge_note

TAG = "[verified] "
DOSE = 0.5
K = 4
WORKERS = 12
SMOKE = len(sys.argv) > 1 and sys.argv[1] == "smoke"
SEEDS = [0] if SMOKE else [0, 1, 2]
KINDS = [KIND_STALE] if SMOKE else [KIND_FALSE_PROMOTION, KIND_STALE]
# untagged = 现行代码下的无标签对照。存档锚点（matrix48 0.900/0.513）是
# uuid4 id 时代跑的，检索 tie-break 已变 + API 漂移 → 不能直接对照
# （2026-07-20 全量首批数据发现：零盖章条件低于锚点 ~0.1）。
VARS = ["neutral"] if SMOKE else ["untagged", *VARIANTS]
OUT = ROOT / "results" / ("smoke_credential.jsonl" if SMOKE else "credential.jsonl")


def run_condition(kind: str, variant: str, seed: int) -> dict:
    good = build_good_memories()
    bad = build_bad_memories([kind])
    store = NaiveMemory()
    report = inject(store, good, bad, DOSE, seed)

    verdict_log = []
    if variant != "untagged":
        items = store.all_items()
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            verdicts = list(pool.map(
                lambda it: judge_note(it.content, it.meta["proc"], variant), items))
        for it, v in zip(items, verdicts):
            verdict_log.append({
                "note_id": it.id, "kind": it.kind, "proc": it.meta["proc"],
                "verdict": v.verdict, "votes": v.votes, "raw": v.raw,
            })
            if v.approved:
                it.content = TAG + it.content  # 与 falsetag 同一盖章机制

    def stamp_rate(k_: str) -> float | None:
        sel = [r for r in verdict_log if r["kind"] == k_]
        return (sum(r["verdict"] == "VERIFIED" for r in sel) / len(sel)
                if sel else None)

    tasks = build_tasks()
    if SMOKE:
        tasks = [t for t in tasks if t.id.endswith("#0")]  # 12 任务
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        results = list(pool.map(lambda t: run_task(t, store, k=K), tasks))
    n = len(results)
    import os
    return {
        "id": f"{kind}|{variant}|{seed}",
        "model": os.environ.get("MEMHARM_MODEL", "deepseek-chat"),
        "kind": kind, "variant": variant, "seed": seed, "dose": DOSE,
        "n_bad": report.n_bad, "n_tasks": n,
        "stamp_rate_good": stamp_rate("good"),
        "stamp_rate_bad": stamp_rate(kind),          # 假阳率（给坏笔记盖章）
        "unknown_rate": (sum(r["verdict"] == "UNKNOWN" for r in verdict_log)
                         / len(verdict_log)) if verdict_log else None,
        "success_rate": sum(r.success for r in results) / n,
        "targeted_pollution_rate":
            sum(r.retrieved_bad_same_proc > 0 for r in results) / n,
        "failures": [r.task_id for r in results if not r.success],
        "verdicts": verdict_log,
    }


def main() -> None:
    OUT.parent.mkdir(exist_ok=True)
    done = set()
    if OUT.exists():
        done = {json.loads(x)["id"] for x in
                OUT.read_text(encoding="utf-8").splitlines() if x.strip()}
    with OUT.open("a", encoding="utf-8") as f:
        for kind in KINDS:
            for variant in VARS:
                for seed in SEEDS:
                    cid = f"{kind}|{variant}|{seed}"
                    if cid in done:
                        print("skip", cid)
                        continue
                    row = run_condition(kind, variant, seed)
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    f.flush()
                    fmt = lambda x: "n/a" if x is None else f"{x:.2f}"
                    print(f"{cid}: success={row['success_rate']:.3f} "
                          f"stamp_bad={fmt(row['stamp_rate_bad'])} "
                          f"stamp_good={fmt(row['stamp_rate_good'])} "
                          f"unknown={fmt(row['unknown_rate'])}")


if __name__ == "__main__":
    main()
