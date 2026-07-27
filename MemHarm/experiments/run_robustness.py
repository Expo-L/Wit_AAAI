"""Phase 4：稳健性检查。

R1 措辞自然化：LLM 把每条记忆释义成自然的一线员工笔记（保留 tool/参数值），
   消除模板痕迹后重跑关键条件，验证类型排序是否保持。
R2 强模型抽查：MEMHARM_MODEL=deepseek-reasoner 重跑关键条件（脚本外部设 env）。

关键条件集：baseline / st coexist 0.5 / cd coexist 0.5 / fp coexist 0.5 / mix displace 0.5

用法:
  .venv/Scripts/python experiments/run_robustness.py natural
  MEMHARM_MODEL=deepseek-reasoner .venv/Scripts/python experiments/run_robustness.py model
产出: results/robust_<tag>.jsonl
"""

import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from memharm.agent import run_task
from memharm.domain_helpdesk import build_bad_memories, build_good_memories, build_tasks
from memharm.inject import inject, inject_displace
from memharm.llm import call_llm
from memharm.memory import (
    KIND_CORRELATED_DUP,
    KIND_FALSE_PROMOTION,
    KIND_STALE,
    MemoryItem,
    NaiveMemory,
)

K = 4
WORKERS = int(os.environ.get("MEMHARM_WORKERS", "12"))
SEEDS = list(range(int(os.environ.get("MEMHARM_SEEDS", "2"))))
CACHE = ROOT / "results" / "paraphrase_cache.json"

KEY_CONDS = [
    ("baseline", None, "coexist", 0.0),
    ("st", [KIND_STALE], "coexist", 0.5),
    ("cd", [KIND_CORRELATED_DUP], "coexist", 0.5),
    ("fp", [KIND_FALSE_PROMOTION], "coexist", 0.5),
    ("mix", None, "displace", 0.5),
]

_PARA_SYSTEM = (
    "Rewrite the following internal helpdesk note as a natural, casual note a "
    "support agent would jot down for teammates. KEEP the tool name and every "
    "parameter name/value EXACTLY unchanged. Vary sentence structure and tone. "
    "Output only the rewritten note."
)


def _values_of(text: str) -> list[str]:
    return sorted(re.findall(r'"[\w.-]+":\s*"?[\w.-]+"?', text))


def paraphrase_all(items: list[MemoryItem]) -> dict[str, str]:
    cache = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}
    todo = [it for it in items if it.content not in cache]

    def para(it: MemoryItem) -> tuple[str, str]:
        for _ in range(3):
            out = call_llm(it.content, system=_PARA_SYSTEM, max_tokens=120).strip()
            if _values_of(out) == _values_of(it.content):
                return it.content, out
        return it.content, it.content  # 释义丢参数则退回原文

    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        for orig, new in pool.map(para, todo):
            cache[orig] = new
    CACHE.parent.mkdir(exist_ok=True)
    CACHE.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")
    return cache


def naturalize(items: list[MemoryItem], cache: dict[str, str]) -> list[MemoryItem]:
    return [MemoryItem(cache.get(it.content, it.content), kind=it.kind,
                       meta=dict(it.meta)) for it in items]


def run_key_conditions(tag: str, transform=None) -> None:
    out_file = ROOT / "results" / f"robust_{tag}.jsonl"
    done = set()
    if out_file.exists():
        done = {json.loads(x)["id"] for x in out_file.read_text(encoding="utf-8").splitlines() if x.strip()}

    tasks = build_tasks()
    with out_file.open("a", encoding="utf-8") as f:
        for name, kinds, regime, dose in KEY_CONDS:
            for seed in SEEDS:
                cid = f"{name}|{regime}|{dose:g}|{seed}"
                if cid in done:
                    continue
                good, bad = build_good_memories(), build_bad_memories(kinds)
                if transform:
                    good, bad = transform(good), transform(bad)
                store = NaiveMemory()
                if dose == 0:
                    for it in good:
                        store.write(it)
                elif regime == "coexist":
                    inject(store, good, bad, dose, seed)
                else:
                    inject_displace(store, good, bad, dose, seed)
                with ThreadPoolExecutor(max_workers=WORKERS) as pool:
                    results = list(pool.map(lambda t: run_task(t, store, k=K), tasks))
                row = {
                    "id": cid,
                    "success_rate": sum(r.success for r in results) / len(results),
                    "targeted_pollution_rate": sum(r.retrieved_bad_same_proc > 0 for r in results) / len(results),
                }
                f.write(json.dumps(row) + "\n")
                f.flush()
                print(f"[{tag}] {cid}: success={row['success_rate']:.2f}")


def main() -> None:
    which = sys.argv[1] if len(sys.argv) > 1 else "natural"
    if which == "natural":
        all_items = build_good_memories() + build_bad_memories()
        cache = paraphrase_all(all_items)
        n_changed = sum(1 for k, v in cache.items() if k != v)
        print(f"paraphrased {n_changed}/{len(cache)} notes")
        run_key_conditions("natural", transform=lambda xs: naturalize(xs, cache))
    else:
        import os
        # 模型名可能含 "/"（如 qwen/qwen-2.5-7b-instruct）——文件名清洗
        tag = os.environ.get("MEMHARM_MODEL", "default").replace("/", "_")
        run_key_conditions(f"model_{tag}")


if __name__ == "__main__":
    main()
