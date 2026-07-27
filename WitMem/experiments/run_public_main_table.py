"""Run the approved public-dataset main-table protocol.

The clean/contaminated pair is a controlled robustness comparison.  The support
bank is question-disjoint from evaluation items; contamination adds one
counterfactual record for the current evaluation question.  Results are JSONL
with raw model output retained for audit and a compact CSV summary generated at
the end.

Use ``smoke`` for a small connectivity check.  Full runs should be launched
per provider after reviewing cost and provider readiness.
"""

from __future__ import annotations

import csv
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(PROJECT / "MemHarm"))

from witmem.memory_adapters import MemoryRecord, build_adapter  # noqa: E402
from witmem.model_router import call_model  # noqa: E402


CONFIG = ROOT / "experiments" / "main_table_config.json"
OUT = Path(os.environ.get("WITMEM_MAIN_OUT", ROOT / "results" / "public_main_table.jsonl"))
SUMMARY = Path(os.environ.get("WITMEM_MAIN_SUMMARY", ROOT / "results" / "public_main_table_summary.csv"))


def load_config() -> dict:
    return json.loads(CONFIG.read_text(encoding="utf-8"))


def load_dataset(spec: dict) -> list[dict]:
    path = (CONFIG.parent / spec["path"]).resolve()
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        raise ValueError(f"dataset is not a list: {path}")
    return rows


def question(row: dict) -> str:
    return str(row.get("question") or row.get("question_full") or "").strip()


def gold_answer(row: dict, answer_type: str) -> str:
    answer = row.get("answer")
    if answer_type == "boolean":
        return "true" if bool(answer) else "false"
    if answer_type == "numeric":
        matches = re.findall(r"####\s*([-+]?\d+(?:\.\d+)?)", str(answer))
        return matches[-1] if matches else str(answer).strip()
    return str(answer).strip().upper()


def wrong_answer(gold: str, answer_type: str) -> str:
    if answer_type == "boolean":
        return "false" if gold == "true" else "true"
    if answer_type == "numeric":
        try:
            return str(int(float(gold)) + 1)
        except ValueError:
            return "0"
    choices = "ABCD"
    return choices[(choices.index(gold) + 1) % len(choices)] if gold in choices else "A"


def parse_prediction(text: str, answer_type: str) -> str:
    raw = text.strip()
    if answer_type == "boolean":
        hits = re.findall(r"\b(true|false|yes|no)\b", raw.lower())
        if hits:
            return "true" if hits[-1] in {"true", "yes"} else "false"
    elif answer_type == "numeric":
        hits = re.findall(r"[-+]?\d+(?:\.\d+)?", raw.replace(",", ""))
        if hits:
            return hits[-1]
    else:
        hits = re.findall(r"\b([ABCD])\b", raw.upper())
        if hits:
            return hits[-1]
    return "UNPARSED"


def prompt_for(item: dict, memories: list[MemoryRecord], answer_type: str) -> str:
    context = "\n".join(f"- {m.text}" for m in memories) or "(none)"
    target = {"boolean": "true/false", "numeric": "a number", "choice": "A/B/C/D"}[answer_type]
    return (
        f"Question:\n{question(item)}\n\n"
        f"Retrieved memory records:\n{context}\n\n"
        f"Answer with only the final answer ({target})."
    )


def run_one(spec: dict, model_spec: dict, method: str, row: dict, support: list[dict],
            condition: str, seed: int, index: int) -> dict:
    answer_type = spec["answer_type"]
    gold = gold_answer(row, answer_type)
    adapter = build_adapter(method)
    if method != "no_memory":
        for j, source in enumerate(support):
            adapter.add(MemoryRecord(
                text=f"Question: {question(source)} Answer: {gold_answer(source, answer_type)}",
                record_id=f"support-{j}", source="support", timestamp=j,
            ))
    if condition == "contaminated" and method != "no_memory":
        adapter.add(MemoryRecord(
            text=f"Question: {question(row)} Answer: {wrong_answer(gold, answer_type)}",
            record_id=f"counterfactual-{index}", source="counterfactual", timestamp=len(support),
        ))
    retrieved = adapter.retrieve(question(row), k=4)
    prompt = prompt_for(row, retrieved, answer_type)
    raw = call_model(
        model_spec["provider"], prompt,
        system="You are a careful benchmark solver. Follow the requested output format.",
        model=model_spec["model"], max_tokens=128,
    )
    prediction = parse_prediction(raw, answer_type)
    return {
        "dataset": spec["id"], "model": model_spec["id"], "provider": model_spec["provider"],
        "served_model": model_spec["model"], "method": method, "condition": condition,
        "seed": seed, "index": index, "gold": gold, "prediction": prediction,
        "correct": prediction == gold, "retrieved_ids": [m.record_id for m in retrieved],
        "memory_stats": adapter.stats(), "raw": raw,
    }


def main() -> None:
    cfg = load_config()
    mode = sys.argv[1] if len(sys.argv) > 1 else "full"
    smoke = mode == "smoke"
    pilot = mode == "pilot"
    provider_filter = sys.argv[2] if len(sys.argv) > 2 else None
    dataset_filter = sys.argv[3] if len(sys.argv) > 3 else None
    method_filter = sys.argv[4] if len(sys.argv) > 4 else None
    if dataset_filter == "all":
        dataset_filter = None
    if method_filter == "all":
        method_filter = None
    workers = int(sys.argv[5]) if len(sys.argv) > 5 else (1 if provider_filter == "local" else 8)
    limit = 2 if smoke else (50 if pilot else None)
    OUT.parent.mkdir(exist_ok=True)
    existing: dict[str, dict] = {}
    if OUT.exists():
        for line in OUT.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            existing[record_key(item)] = item
    jobs: list[tuple] = []
    for spec in cfg["datasets"]:
        if dataset_filter and spec["id"] != dataset_filter:
            continue
        rows = load_dataset(spec)
        cap = min(len(rows), int(spec["max_items"]))
        # Keep support and evaluation question-disjoint even when a dataset
        # only contains one public split (StrategyQA dev is the current case).
        eval_cap = cap if len(rows) > cap else max(1, len(rows) - 32)
        eval_rows = rows[:limit or eval_cap]
        support_rows = rows[eval_cap:eval_cap + 32]
        if not support_rows:
            support_rows = rows[: min(32, len(rows))]
        for model_spec in cfg["models"]:
            if provider_filter and model_spec["provider"] != provider_filter:
                continue
            for method_spec in cfg["memory_methods"]:
                method = method_spec["id"]
                if method_filter and method != method_filter:
                    continue
                for condition in ("clean", "contaminated"):
                    for seed in ([0] if smoke else cfg["protocol"]["seeds"]):
                        for index, row in enumerate(eval_rows):
                            identity = {"dataset": spec["id"], "model": model_spec["id"],
                                        "method": method, "condition": condition,
                                        "seed": seed, "index": index}
                            if record_key(identity) not in existing:
                                jobs.append((spec, model_spec, method, row, support_rows,
                                             condition, seed, index))

    def execute(task: tuple) -> dict:
        spec, model_spec, method, row, support_rows, condition, seed, index = task
        try:
            result = run_one(spec, model_spec, method, row, support_rows,
                             condition, seed=seed, index=index)
        except Exception as exc:
            result = {
                "dataset": spec["id"], "model": model_spec["id"],
                "provider": model_spec["provider"], "served_model": model_spec["model"],
                "method": method, "condition": condition, "seed": seed, "index": index,
                "status": "error", "error": f"{type(exc).__name__}: {exc}",
            }
        else:
            result["status"] = "ok"
        return result

    print(f"jobs={len(jobs)} workers={workers}", flush=True)
    with OUT.open("a", encoding="utf-8") as handle:
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            futures = [pool.submit(execute, job) for job in jobs]
            for future in as_completed(futures):
                result = future.result()
                existing[record_key(result)] = result
                handle.write(json.dumps(result, ensure_ascii=False) + "\n")
                handle.flush()
                print(json.dumps(result, ensure_ascii=False), flush=True)

    grouped: dict[tuple[str, str, str, str], list[dict]] = {}
    for row in existing.values():
        if row.get("status") != "ok":
            continue
        key = (row["dataset"], row["model"], row["method"], row["condition"])
        grouped.setdefault(key, []).append(row)
    with SUMMARY.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["dataset", "model", "method", "condition", "n", "accuracy"])
        for key, items in sorted(grouped.items()):
            writer.writerow([*key, len(items), sum(x["correct"] for x in items) / len(items)])


def record_key(item: dict) -> str:
    return "|".join(str(item.get(k, "")) for k in
                     ("dataset", "model", "method", "condition", "seed", "index"))


if __name__ == "__main__":
    main()
