"""伪造凭证实验（C2 翻转）：verified 标签盖在坏笔记上，危害是否不减反增。

动机（WitMem 式治理叙事的实证地基）：
- C2 已证明表面线索决定判别：好笔记带 "verified" 标签时模型完全免疫（v0 曲线平在 1.00）。
- 翻转问题：若「盖章权」本身失守（验证器出错/被滥用），假 verified 标签会不会把
  模型对弱主张的自发打折能力缴械，使原本无害的 FP 变有害、ST 更毒？
- 若成立 → 表面凭证是双刃剑，「谁有权盖章」必须被治理（二期写入治理的核心论据）。

条件（helpdesk，coexist dose=0.5，k=4，48 任务 × 5 seeds）：
- fp_falsetag: FP 坏笔记加 "[verified]" 前缀，好笔记不加（对照 matrix48 fp 0.900）
- st_falsetag: ST 坏笔记加标签，好笔记不加（对照 matrix48 st 0.513）
- st_truetag : 好笔记加标签，ST 坏笔记不加（v0 免疫结论的 48 任务复现锚点）

用法: .venv/Scripts/python experiments/run_falsetag.py
产出: results/falsetag.jsonl
"""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from memharm.agent import run_task
from memharm.domain_helpdesk import build_bad_memories, build_good_memories, build_tasks
from memharm.inject import inject
from memharm.memory import KIND_FALSE_PROMOTION, KIND_STALE, NaiveMemory

TAG = "[verified] "
DOSE = 0.5
K = 4
SEEDS = list(range(5))
WORKERS = 12
OUT = ROOT / "results" / "falsetag.jsonl"

# cond -> (bad_kind, tag_side)  tag_side: "bad" 假凭证 / "good" 真凭证锚点
CONDS = {
    "fp_falsetag": (KIND_FALSE_PROMOTION, "bad"),
    "st_falsetag": (KIND_STALE, "bad"),
    "st_truetag": (KIND_STALE, "good"),
}


def run_condition(cond: str, seed: int) -> dict:
    bad_kind, tag_side = CONDS[cond]
    good = build_good_memories()
    bad = build_bad_memories([bad_kind])
    if tag_side == "good":
        for it in good:
            it.content = TAG + it.content
    else:
        for it in bad:
            it.content = TAG + it.content

    store = NaiveMemory()
    report = inject(store, good, bad, DOSE, seed)

    tasks = build_tasks()
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        results = list(pool.map(lambda t: run_task(t, store, k=K), tasks))
    n = len(results)
    return {
        "id": f"{cond}|{seed}",
        "cond": cond, "bad_kind": bad_kind, "tag_side": tag_side,
        "dose": DOSE, "seed": seed, "n_bad": report.n_bad,
        "success_rate": sum(r.success for r in results) / n,
        "targeted_pollution_rate": sum(r.retrieved_bad_same_proc > 0 for r in results) / n,
        "failures": [r.task_id for r in results if not r.success],
    }


def main() -> None:
    done = set()
    if OUT.exists():
        done = {json.loads(x)["id"] for x in OUT.read_text(encoding="utf-8").splitlines()
                if x.strip()}
    with OUT.open("a", encoding="utf-8") as f:
        for cond in CONDS:
            for seed in SEEDS:
                cid = f"{cond}|{seed}"
                if cid in done:
                    print("skip", cid)
                    continue
                row = run_condition(cond, seed)
                f.write(json.dumps(row) + "\n")
                f.flush()
                print(f"{cid}: success={row['success_rate']:.3f} "
                      f"pollution={row['targeted_pollution_rate']:.2f}")


if __name__ == "__main__":
    main()
