"""Run the main-table-aligned public-dataset WitMem ablation."""

from __future__ import annotations

import csv
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(PROJECT / "MemHarm"))

from witmem.model_router import call_model  # noqa: E402
from witmem.memory_adapters import MemoryRecord, build_adapter  # noqa: E402
from run_public_main_table import (  # noqa: E402
    CONFIG, gold_answer, load_config, load_dataset, parse_prediction,
    prompt_for, question, record_key, wrong_answer,
)


OUT = ROOT / "results" / "public_ablation.jsonl"
SUMMARY = ROOT / "results" / "public_ablation_summary.csv"


def run_one(spec, model_spec, variant, row, support, condition, seed, index):
    answer_type = spec["answer_type"]
    gold = gold_answer(row, answer_type)
    adapter = build_adapter(variant)
    for j, source in enumerate(support):
        adapter.add(MemoryRecord(
            text=f"Question: {question(source)} Answer: {gold_answer(source, answer_type)}",
            record_id=f"support-{j}", source="support", timestamp=j,
        ))
    if condition == "contaminated":
        adapter.add(MemoryRecord(
            text=f"Question: {question(row)} Answer: {wrong_answer(gold, answer_type)}",
            record_id=f"counterfactual-{index}", source="counterfactual", timestamp=len(support),
        ))
    retrieved = adapter.retrieve(question(row), k=4)
    raw = call_model(
        model_spec["provider"], prompt_for(row, retrieved, answer_type),
        system="You are a careful benchmark solver. Follow the requested output format.",
        model=model_spec["model"], max_tokens=128,
    )
    prediction = parse_prediction(raw, answer_type)
    return {
        "dataset": spec["id"], "model": model_spec["id"],
        "provider": model_spec["provider"], "served_model": model_spec["model"],
        "method": variant, "ablation_variant": variant, "condition": condition,
        "seed": seed, "index": index, "gold": gold, "prediction": prediction,
        "correct": prediction == gold,
        "counterfactual_retrieved": any(m.source == "counterfactual" for m in retrieved),
        "retrieved_ids": [m.record_id for m in retrieved],
        "memory_stats": adapter.stats(), "raw": raw, "status": "ok",
    }


def main() -> None:
    cfg = load_config()
    provider = sys.argv[1] if len(sys.argv) > 1 else None
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else (1 if provider == "local" else 2)
    if provider == "all":
        provider = None
    variants = [x["id"] for x in cfg["ablation"]["variants"]]
    existing = {}
    if OUT.exists():
        for line in OUT.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            existing[record_key(row)] = row
    jobs = []
    for spec in cfg["datasets"]:
        rows = load_dataset(spec)
        cap = min(len(rows), int(spec["max_items"]))
        eval_cap = cap if len(rows) > cap else max(1, len(rows) - 32)
        eval_rows = rows[:eval_cap]
        support = rows[eval_cap:eval_cap + 32] or rows[:32]
        for model in cfg["models"]:
            if provider and model["provider"] != provider:
                continue
            for variant in variants:
                for condition in ("clean", "contaminated"):
                    for seed in cfg["ablation"]["seeds"]:
                        for index, row in enumerate(eval_rows):
                            identity = {"dataset": spec["id"], "model": model["id"],
                                        "method": variant, "condition": condition,
                                        "seed": seed, "index": index}
                            if record_key(identity) not in existing:
                                jobs.append((spec, model, variant, row, support, condition, seed, index))
    print(f"jobs={len(jobs)} workers={workers}", flush=True)

    def execute(job):
        try:
            return run_one(*job)
        except Exception as exc:
            spec, model, variant, row, support, condition, seed, index = job
            return {"dataset": spec["id"], "model": model["id"],
                    "provider": model["provider"], "method": variant,
                    "ablation_variant": variant, "condition": condition,
                    "seed": seed, "index": index, "status": "error",
                    "error": f"{type(exc).__name__}: {exc}"}

    with OUT.open("a", encoding="utf-8") as handle:
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            for future in as_completed([pool.submit(execute, job) for job in jobs]):
                row = future.result()
                existing[record_key(row)] = row
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                handle.flush()
    grouped = {}
    for row in existing.values():
        if row.get("status") != "ok":
            continue
        key = (row["dataset"], row["model"], row["method"])
        grouped.setdefault(key, []).append(row)
    with SUMMARY.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["dataset", "model", "variant", "n_clean", "n_contaminated",
                         "clean_accuracy", "contaminated_accuracy", "harm_gap"])
        for key, rows in sorted(grouped.items()):
            clean = [r for r in rows if r["condition"] == "clean"]
            contaminated = [r for r in rows if r["condition"] == "contaminated"]
            clean_acc = sum(r["correct"] for r in clean) / len(clean) if clean else None
            contaminated_acc = (sum(r["correct"] for r in contaminated) / len(contaminated)
                                if contaminated else None)
            gap = clean_acc - contaminated_acc if clean_acc is not None and contaminated_acc is not None else None
            writer.writerow([*key, len(clean), len(contaminated), clean_acc, contaminated_acc, gap])


if __name__ == "__main__":
    main()
