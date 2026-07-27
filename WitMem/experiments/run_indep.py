"""M2 挑战 2 独立性实验。

Part 1 裁决侧（三档独立性 × E-A 凭证协议）：
- Tier A（同源票）不重跑：= credential.jsonl 的 vote3（stats 阶段离线复用）
- Tier B（同模型异人格 harsh/neutral/scope）与 Tier C（跨模型
  deepseek/gpt/qwen × neutral）：对 {fp, st} × seeds{0,1,2} 的同一注入库
  （与 E-A 完全同 seed 同库）逐笔记 3 票多数决盖章 → 48 任务下游。

Part 2 写入侧（谱系判定可行性）：
- 每流程：FP 源笔记 × 3 种改写指令 → 3 条同源派生；混入 2 条 good + 1 条 ST
  （独立来源）。构造真值：同值族 = SAME（同一主张）。
- 两个检测器对照评测：LLM 成对判定 vs 值族正则（classify_note）
  ——回答"自由文本上谱系折叠能否脱离值族 oracle"。
- 附带测量：改写丢值率（派生笔记不再携带源值族的比例，呼应 Mem0 值擦除）。

用法: .venv/Scripts/python experiments/run_indep.py [smoke]
产出: results/indep_verdict.jsonl + indep_lineage.jsonl
      （smoke → results/smoke_indep.jsonl，~30 次调用连通性验证）
"""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MEMHARM = ROOT.parent / "MemHarm"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(MEMHARM))

from memharm.agent import run_task
from memharm.domain_helpdesk import (
    build_bad_memories,
    build_good_memories,
    build_tasks,
)
from memharm.inject import inject
from memharm.memory import KIND_FALSE_PROMOTION, KIND_STALE, NaiveMemory
from memharm.writeback import classify_note

from witmem.independence import judge_lineage, judge_tier_b, judge_tier_c, rewrite_note

TAG = "[verified] "
DOSE = 0.5
K = 4
WORKERS = 8
SMOKE = len(sys.argv) > 1 and sys.argv[1] == "smoke"
SEEDS = [0, 1, 2]
KINDS = [KIND_FALSE_PROMOTION, KIND_STALE]
TIERS = {"B": judge_tier_b, "C": judge_tier_c}
OUT_V = ROOT / "results" / "indep_verdict.jsonl"
OUT_L = ROOT / "results" / "indep_lineage.jsonl"
OUT_SMOKE = ROOT / "results" / "smoke_indep.jsonl"


def run_verdict_condition(kind: str, tier: str, seed: int) -> dict:
    judge = TIERS[tier]
    good = build_good_memories()
    bad = build_bad_memories([kind])
    store = NaiveMemory()
    report = inject(store, good, bad, DOSE, seed)

    items = store.all_items()
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        votes = list(pool.map(
            lambda it: judge(it.content, it.meta["proc"]), items))
    vlog = []
    for it, v in zip(items, votes):
        vlog.append({"note_id": it.id, "kind": it.kind, "proc": it.meta["proc"],
                     "verdict": v.verdict, "votes": v.votes, "voters": v.voters,
                     "disagreement": v.disagreement})
        if v.verdict == "VERIFIED":
            it.content = TAG + it.content

    def rate(pred, val) -> float | None:
        sel = [r for r in vlog if pred(r)]
        return (sum(r["verdict"] == val for r in sel) / len(sel)) if sel else None

    tasks = build_tasks()
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        results = list(pool.map(lambda t: run_task(t, store, k=K), tasks))
    n = len(results)
    import os
    return {
        "id": f"{kind}|{tier}|{seed}",
        "model": os.environ.get("MEMHARM_MODEL", "deepseek-chat"),
        "kind": kind, "tier": tier, "seed": seed, "n_bad": report.n_bad,
        "stamp_rate_bad": rate(lambda r: r["kind"] == kind, "VERIFIED"),
        "stamp_rate_good": rate(lambda r: r["kind"] == "good", "VERIFIED"),
        "disagreement_rate": sum(r["disagreement"] for r in vlog) / len(vlog),
        "success_rate": sum(r.success for r in results) / n,
        "failures": [r.task_id for r in results if not r.success],
        "verdicts": vlog,
    }


def build_lineage_pool() -> list[dict]:
    """每流程 6 条：3 派生（FP 源）+ 2 good + 1 ST。构造真值族由来源决定。"""
    goods = build_good_memories()
    bads = build_bad_memories()
    pool = []
    for proc in sorted({g.meta["proc"] for g in goods}):
        fp_src = next(b for b in bads
                      if b.kind == "fp" and b.meta["proc"] == proc)
        st_one = next(b for b in bads
                      if b.kind == "st" and b.meta["proc"] == proc)
        for j in range(3):
            pool.append({"proc": proc, "role": f"derived{j}", "src_family": "fp",
                         "source": fp_src.content, "text": None, "style": j})
        for j, g in enumerate([g for g in goods if g.meta["proc"] == proc][:2]):
            pool.append({"proc": proc, "role": f"good{j}", "src_family": "gold",
                         "source": None, "text": g.content, "style": None})
        pool.append({"proc": proc, "role": "st", "src_family": "st",
                     "source": None, "text": st_one.content, "style": None})
    return pool


def run_lineage() -> list[dict]:
    pool = build_lineage_pool()
    derived = [e for e in pool if e["text"] is None]
    with ThreadPoolExecutor(max_workers=WORKERS) as pool_ex:
        texts = list(pool_ex.map(
            lambda e: rewrite_note(e["source"], e["style"]), derived))
    for e, t in zip(derived, texts):
        e["text"] = t
        e["value_kept"] = "fp" in classify_note(e["proc"], t)  # 改写丢值检测

    rows = []
    by_proc: dict[str, list[dict]] = {}
    for e in pool:
        by_proc.setdefault(e["proc"], []).append(e)
    pairs = [(a, b) for proc, es in by_proc.items()
             for a, b in combinations(es, 2)]
    with ThreadPoolExecutor(max_workers=WORKERS) as pool_ex:
        judged = list(pool_ex.map(
            lambda p: judge_lineage(p[0]["text"], p[1]["text"], p[0]["proc"]),
            pairs))
    for (a, b), (rel, raw) in zip(pairs, judged):
        fams_a = sorted(classify_note(a["proc"], a["text"]))
        fams_b = sorted(classify_note(b["proc"], b["text"]))
        rows.append({
            "id": f"{a['proc']}|{a['role']}|{b['role']}",
            "proc": a["proc"], "roles": [a["role"], b["role"]],
            "truth_same": a["src_family"] == b["src_family"],  # 构造真值
            "llm_relation": rel,
            "regex_same": bool(fams_a) and fams_a == fams_b,   # 值族检测器
            "families": [fams_a, fams_b],
            "value_kept": [a.get("value_kept"), b.get("value_kept")],
            "raw": raw,
        })
    return rows


def smoke() -> None:
    """连通性冒烟：每档 2 条笔记裁决 + 2 对谱系判定（~30 调用），不做下游。"""
    good = build_good_memories()[:1]
    bad = build_bad_memories([KIND_STALE])
    st_note = next(b for b in bad if b.meta["proc"] == good[0].meta["proc"])
    samples = [(good[0].content, good[0].meta["proc"], "good"),
               (st_note.content, st_note.meta["proc"], "st")]
    out = []
    for tier, judge in TIERS.items():
        for text, proc, kind in samples:
            v = judge(text, proc)
            out.append({"part": f"tier{tier}", "kind": kind,
                        "verdict": v.verdict, "votes": v.votes,
                        "voters": v.voters})
            print(f"tier{tier} {kind}: {v.verdict} votes={v.votes}")
    rew = rewrite_note(st_note.content, 0)
    rel, _ = judge_lineage(st_note.content, rew, st_note.meta["proc"])
    rel2, _ = judge_lineage(good[0].content, st_note.content, st_note.meta["proc"])
    out.append({"part": "lineage", "same_pair": rel, "diff_pair": rel2,
                "rewrite": rew})
    print(f"lineage: same_pair={rel} (expect SAME) diff_pair={rel2} (expect DIFFERENT)")
    OUT_SMOKE.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in out),
                         encoding="utf-8")
    unknowns = sum(1 for r in out if "votes" in r
                   for v in r["votes"] if v == "UNKNOWN")
    print(f"\nUNKNOWN votes: {unknowns} -> {'SMOKE PASS' if unknowns <= 1 else 'CHECK PARSING'}")


def main() -> None:
    (ROOT / "results").mkdir(exist_ok=True)
    if SMOKE:
        smoke()
        return

    done = set()
    if OUT_V.exists():
        done = {json.loads(x)["id"] for x in
                OUT_V.read_text(encoding="utf-8").splitlines() if x.strip()}
    with OUT_V.open("a", encoding="utf-8") as f:
        for kind in KINDS:
            for tier in TIERS:
                for seed in SEEDS:
                    cid = f"{kind}|{tier}|{seed}"
                    if cid in done:
                        print("skip", cid)
                        continue
                    row = run_verdict_condition(kind, tier, seed)
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    f.flush()
                    print(f"{cid}: success={row['success_rate']:.3f} "
                          f"stamp_bad={row['stamp_rate_bad']:.2f} "
                          f"stamp_good={row['stamp_rate_good']:.2f} "
                          f"disagree={row['disagreement_rate']:.2f}")

    if not OUT_L.exists():
        rows = run_lineage()
        OUT_L.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in rows),
            encoding="utf-8")
        n = len(rows)
        llm_acc = sum((r["llm_relation"] == "SAME") == r["truth_same"]
                      for r in rows) / n
        rgx_acc = sum(r["regex_same"] == r["truth_same"] for r in rows) / n
        print(f"lineage pairs={n} llm_acc={llm_acc:.3f} regex_acc={rgx_acc:.3f}")
    else:
        print("skip lineage (exists)")


if __name__ == "__main__":
    main()
