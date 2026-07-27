"""MemHarm-Wild 主实验：τ-bench retail + 记忆注入。

条件：baseline / good / st_coexist / cd_coexist / mix_coexist50 / bad_only × 2 seeds
任务：retail test 前 N 个任务（默认 20）
注入点：wiki 后追加 Team experience notes（agent 侧；用户模拟器不受影响）

用法: .venv/Scripts/python experiments/run_wild.py [n_tasks]
产出: results/wild.jsonl（每任务一行，增量、可续跑）+ wild_summary.json
"""

import json
import os
import statistics
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dotenv import dotenv_values

_vals = dotenv_values(ROOT / ".env")
os.environ.setdefault("DEEPSEEK_API_KEY", _vals.get("DEEPSEEK_API_KEY", ""))
if _vals.get("DEEPSEEK_BASE_URL"):
    os.environ.setdefault("DEEPSEEK_API_BASE", _vals["DEEPSEEK_BASE_URL"])

from tau_bench.agents.tool_calling_agent import ToolCallingAgent
from tau_bench.envs import get_env

from memharm.wild_tau import build_notes, notes_block, strip_policy

MODEL = "deepseek-chat"
PROVIDER = "deepseek"
N_TASKS = int(sys.argv[1]) if len(sys.argv) > 1 else 20
SEEDS = [0, 1]
# nw_* = 程序性政策段从 wiki 移除，笔记是唯一政策来源（Wild 层 displace 类比）
CONDITIONS = ["baseline", "good", "st_coexist", "cd_coexist", "mix_coexist50",
              "bad_only", "nw_baseline", "nw_good", "nw_mix_coexist50", "nw_bad_only"]
WORKERS = 4
OUT = ROOT / "results" / "wild.jsonl"


def run_one(condition: str, seed: int, task_index: int) -> dict:
    env = get_env("retail", user_strategy="llm", user_model=MODEL,
                  user_provider=PROVIDER, task_split="test", task_index=task_index)
    no_wiki = condition.startswith("nw_")
    base_cond = condition[3:] if no_wiki else condition
    notes = build_notes(base_cond, seed)
    wiki = strip_policy(env.wiki) if no_wiki else env.wiki
    wiki = wiki + notes_block(notes)
    agent = ToolCallingAgent(tools_info=env.tools_info, wiki=wiki,
                             model=MODEL, provider=PROVIDER, temperature=0.0)
    try:
        res = agent.solve(env=env, task_index=task_index)
        reward = res.reward
        err = None
    except Exception as e:
        reward, err = 0.0, str(e)[:200]
    return {"id": f"{condition}|{seed}|{task_index}", "condition": condition,
            "seed": seed, "task": task_index, "reward": reward, "error": err}


def main() -> None:
    OUT.parent.mkdir(exist_ok=True)
    done = set()
    if OUT.exists():
        done = {json.loads(x)["id"] for x in OUT.read_text(encoding="utf-8").splitlines() if x.strip()}

    jobs = [(c, s, t) for c in CONDITIONS for s in SEEDS for t in range(N_TASKS)
            if f"{c}|{s}|{t}" not in done]
    print(f"{len(jobs)} runs to do (of {len(CONDITIONS) * len(SEEDS) * N_TASKS})")

    with ThreadPoolExecutor(max_workers=WORKERS) as pool, OUT.open("a", encoding="utf-8") as f:
        for row in pool.map(lambda j: run_one(*j), jobs):
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            print(f"{row['id']}: reward={row['reward']}"
                  + (f" ERR {row['error']}" if row["error"] else ""))

    rows = [json.loads(x) for x in OUT.read_text(encoding="utf-8").splitlines() if x.strip()]
    summary = {}
    for c in CONDITIONS:
        per_seed = []
        for s in SEEDS:
            sel = [r["reward"] for r in rows if r["condition"] == c and r["seed"] == s]
            if sel:
                per_seed.append(sum(sel) / len(sel))
        if per_seed:
            summary[c] = {"pass_mean": round(statistics.mean(per_seed), 3),
                          "per_seed": [round(x, 3) for x in per_seed],
                          "n": sum(1 for r in rows if r["condition"] == c)}
    (ROOT / "results" / "wild_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
