"""Rebuild the canonical public-main JSONL after parallel provider runs."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = RESULTS / "public_main_table.jsonl"
SUMMARY = RESULTS / "public_main_table_summary.csv"


def key(row: dict) -> str:
    return "|".join(str(row.get(k, "")) for k in
                     ("dataset", "model", "method", "condition", "seed", "index"))


def main() -> None:
    rows: dict[str, dict] = {}
    sources = [
        OUT,
        RESULTS / "main_deepseek.log",
        RESULTS / "main_openrouter.log",
        RESULTS / "main_qwen.log",
        RESULTS / "retry_deepseek.log",
        RESULTS / "retry_openrouter.log",
        RESULTS / "continue_deepseek.log",
        RESULTS / "continue_openrouter.log",
    ]
    for source in sources:
        if not source.exists():
            continue
        for line in source.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(item, dict) and "dataset" in item and "method" in item:
                rows[key(item)] = item
    with OUT.open("w", encoding="utf-8") as handle:
        for item in sorted(rows.values(), key=key):
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")
    grouped: dict[tuple[str, str, str, str], list[dict]] = defaultdict(list)
    for item in rows.values():
        if item.get("status") == "ok":
            grouped[(item["dataset"], item["model"], item["method"], item["condition"])].append(item)
    with SUMMARY.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["dataset", "model", "method", "condition", "n", "accuracy"])
        for group, items in sorted(grouped.items()):
            writer.writerow([*group, len(items), sum(x["correct"] for x in items) / len(items)])
    print(f"merged_rows={len(rows)} valid_groups={len(grouped)}")


if __name__ == "__main__":
    main()
