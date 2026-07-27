"""低剂量危害起始点：CD/ST coexist 在 dose 0.05/0.10 的表现（补全 harm curve）。

用法: MEMHARM_MODEL=deepseek-chat .venv/Scripts/python experiments/run_onset.py
产出: 追加到 results/matrix.jsonl（复用矩阵聚合）
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import run_matrix as M

DOSES = [0.05, 0.10]
TYPES = ["cd", "st"]


def main() -> None:
    done = set()
    if M.OUT.exists():
        done = {json.loads(x)["id"] for x in M.OUT.read_text(encoding="utf-8").splitlines() if x.strip()}
    with M.OUT.open("a", encoding="utf-8") as f:
        for t in TYPES:
            for dose in DOSES:
                for seed in M.SEEDS:
                    cid = M.condition_id(t, "coexist", dose, seed)
                    if cid in done:
                        continue
                    row = M.run_one(t, "coexist", dose, seed)
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    f.flush()
                    print(f"{cid}: success={row['success_rate']:.2f}")


if __name__ == "__main__":
    main()
