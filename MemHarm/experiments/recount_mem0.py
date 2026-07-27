"""离线重数 Mem0 各持久化库的真实成分（修正 get_all 默认 top_k=20 的分页假象）。

用法: .venv/Scripts/python experiments/recount_mem0.py
产出: results/mem0_bank_recount.json
"""

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["MEM0_TELEMETRY"] = "False"

from dotenv import dotenv_values

_v = dotenv_values(ROOT / ".env")
os.environ["DEEPSEEK_API_KEY"] = _v["DEEPSEEK_API_KEY"]

from mem0 import Memory

from run_mem0 import classify_bank_item


def main() -> None:
    out = {}
    for qdir in sorted((ROOT / "results").glob("qdrant_*")):
        tag = qdir.name.removeprefix("qdrant_")
        m = Memory.from_config({
            "llm": {"provider": "deepseek",
                    "config": {"model": "deepseek-chat", "api_key": _v["DEEPSEEK_API_KEY"]}},
            "embedder": {"provider": "openai",
                         "config": {"model": "local-minilm", "api_key": "dummy",
                                     "openai_base_url": "http://127.0.0.1:8765/v1",
                                     "embedding_dims": 384}},
            "vector_store": {"provider": "qdrant",
                             "config": {"collection_name": f"memharm_{tag}",
                                         "embedding_model_dims": 384,
                                         "path": str(qdir), "on_disk": False}},
        })
        bank = m.get_all(filters={"user_id": "team"}, top_k=500).get("results", [])
        classes = [classify_bank_item(b["memory"]) for b in bank]
        out[tag] = {"bank_size": len(bank),
                    "bad": classes.count("bad"),
                    "gold": classes.count("gold"),
                    "none": classes.count("none")}
        del m
        print(f"{tag:<28} size={out[tag]['bank_size']:>3} "
              f"bad={out[tag]['bad']} gold={out[tag]['gold']} none={out[tag]['none']}")
    (ROOT / "results" / "mem0_bank_recount.json").write_text(
        json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
