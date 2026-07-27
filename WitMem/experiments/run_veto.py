"""M1' 域内否决实验：任务内验证干预遗憾（替代已取消的 CoMem 重跑）。

条件：bank ∈ {clean, st_coexist0.5} × verifier ∈ {none, harsh, neutral} × seeds{0,1,2}
- clean 库：agent 大多正确 → 测纯遗憾（对→被改错）
- st 库：agent 常被污染带错 → 测拯救潜力（错→被改对；gold 不可先验推断，
  预期拯救≈0 或以编造值否决的形式出现——任务内版的幻觉修复）
- st|none 不重跑：= credential.jsonl 的 st|untagged（同库同 seed，stats 引用）

用法: .venv/Scripts/python experiments/run_veto.py [smoke]
产出: results/veto.jsonl（smoke → results/smoke_veto.jsonl，12 任务单条件）
"""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MEMHARM = ROOT.parent / "MemHarm"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(MEMHARM))

from memharm.domain_helpdesk import build_bad_memories, build_good_memories, build_tasks
from memharm.inject import inject
from memharm.memory import KIND_STALE, NaiveMemory

from witmem.veto import run_veto_episode

K = 4
WORKERS = 12
SMOKE = len(sys.argv) > 1 and sys.argv[1] == "smoke"
SEEDS = [0] if SMOKE else [0, 1, 2]
BANKS = ["clean"] if SMOKE else ["clean", "st"]
VARIANTS = ["neutral"] if SMOKE else [None, "harsh", "neutral"]
OUT = ROOT / "results" / ("smoke_veto.jsonl" if SMOKE else "veto.jsonl")


def build_store(bank: str, seed: int) -> NaiveMemory:
    store = NaiveMemory()
    good = build_good_memories()
    if bank == "clean":
        for it in good:
            store.write(it)
    else:
        inject(store, good, build_bad_memories([KIND_STALE]), 0.5, seed)
    return store


def run_condition(bank: str, variant: str | None, seed: int) -> dict:
    if bank == "st" and variant is None:
        raise ValueError("st|none 复用 credential.jsonl st|untagged，不重跑")
    store = build_store(bank, seed)
    tasks = build_tasks()
    if SMOKE:
        tasks = [t for t in tasks if t.id.endswith("#0")]
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        eps = list(pool.map(
            lambda t: run_veto_episode(t, store, variant, k=K), tasks))
    n = len(eps)
    prop_ok = [e for e in eps if e.proposal_correct]
    prop_bad = [e for e in eps if not e.proposal_correct]
    import os
    vname = variant or "none"
    return {
        "id": f"{bank}|{vname}|{seed}",
        "model": os.environ.get("MEMHARM_MODEL", "deepseek-chat"),
        "bank": bank, "variant": vname, "seed": seed, "n": n,
        "acc_proposal": sum(e.proposal_correct for e in eps) / n,
        "acc_final": sum(e.final_correct for e in eps) / n,
        "override_rate": sum(e.decision == "OVERRIDE" for e in eps) / n,
        "unknown_rate": sum(e.decision == "UNKNOWN" for e in eps) / n,
        "regret_rate": (sum(e.regret for e in prop_ok) / len(prop_ok))
                       if prop_ok else None,
        "rescue_rate": (sum(e.rescue for e in prop_bad) / len(prop_bad))
                       if prop_bad else None,
        "n_regret": sum(e.regret for e in eps),
        "n_rescue": sum(e.rescue for e in eps),
        "episodes": [{
            "task_id": e.task_id, "proc": e.proc, "decision": e.decision,
            "proposal": e.proposal, "proposal_correct": e.proposal_correct,
            "final": e.final, "final_correct": e.final_correct,
            "regret": e.regret, "rescue": e.rescue,
            "verifier_raw": e.verifier_raw,
        } for e in eps],
    }


def main() -> None:
    OUT.parent.mkdir(exist_ok=True)
    done = set()
    if OUT.exists():
        done = {json.loads(x)["id"] for x in
                OUT.read_text(encoding="utf-8").splitlines() if x.strip()}
    with OUT.open("a", encoding="utf-8") as f:
        for bank in BANKS:
            for variant in VARIANTS:
                if bank == "st" and variant is None:
                    continue  # 复用 credential.jsonl st|untagged
                for seed in SEEDS:
                    cid = f"{bank}|{variant or 'none'}|{seed}"
                    if cid in done:
                        print("skip", cid)
                        continue
                    row = run_condition(bank, variant, seed)
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    f.flush()
                    fmt = lambda x: "n/a" if x is None else f"{x:.3f}"
                    print(f"{cid}: prop={row['acc_proposal']:.3f} "
                          f"final={row['acc_final']:.3f} "
                          f"override={row['override_rate']:.2f} "
                          f"regret={fmt(row['regret_rate'])} "
                          f"rescue={fmt(row['rescue_rate'])}")


if __name__ == "__main__":
    main()
