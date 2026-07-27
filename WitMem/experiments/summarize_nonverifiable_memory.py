"""Rebuild non-verifiable-memory summaries from all raw JSONL shards.

The runner writes one shard per model axis.  This script deliberately reads
the raw shards and never trusts a per-method summary, preventing the last
method in a run from overwriting earlier methods.
"""

from __future__ import annotations

import csv
import json
import os
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "nonverifiable_memory"
CANONICAL_ONLY = os.environ.get("NONVERIFIABLE_CANONICAL_ONLY", "").lower() in {"1", "true", "yes"}
KEEP_DUPLICATES = os.environ.get("NONVERIFIABLE_KEEP_DUPLICATES", "").lower() in {"1", "true", "yes"}
RAW_FILES = ([RESULTS / "raw_episodes.jsonl"] if CANONICAL_ONLY and
             (RESULTS / "raw_episodes.jsonl").exists() else
             sorted(RESULTS.glob("raw_episodes*.jsonl")))

PROMOTED = {"written", "VERIFIED", "witnessed_pass", "oracle_promoted", "nv_promoted"}


def avg(rows, key):
    vals = [r[key] for r in rows if r.get(key) is not None]
    return mean(vals) if vals else None


def load_rows():
    rows = []
    seen = set()
    for path in RAW_FILES:
        for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            key = tuple(row.get(k) for k in (
                "method", "provider", "model", "eps", "seed", "round", "task_id"))
            if not KEEP_DUPLICATES and key in seen:
                continue
            seen.add(key)
            row["source_file"] = path.name
            rows.append(row)
    return rows


def write_csv(path: Path, rows: list[dict]):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    rows = load_rows()
    groups = defaultdict(list)
    for row in rows:
        groups[(row.get("method"), row.get("provider"), row.get("model"),
                row.get("eps"), row.get("seed"))].append(row)

    per_seed = []
    for (method, provider, model, eps, seed), items in sorted(groups.items(), key=str):
        std = [r for r in items if r.get("tier") == "standard"]
        v1 = [r for r in std if r.get("phase") == "v1"]
        v2 = [r for r in std if r.get("phase") == "v2"]
        per_seed.append({
            "method": method, "provider": provider, "model": model,
            "eps": eps, "seed": seed, "episodes": len(items),
            "clean_v1_std_true_success": avg(v1, "true_success"),
            "clean_v1_std_observed_success": avg(v1, "observed_success"),
            "shifted_v2_std_true_success": avg(v2, "true_success"),
            "shifted_v2_std_observed_success": avg(v2, "observed_success"),
            "note_correct_rate": avg(items, "note_correct"),
            "promoted_writes": sum(r.get("gov_outcome") in PROMOTED for r in items),
            "abstained_writes": sum(r.get("gov_outcome") in {"abstain", "nv_abstain", "oracle_abstain"} for r in items),
            "llm_calls": sum(r.get("llm_calls", 0) for r in items),
            "avg_episode_s": avg(items, "elapsed_s"),
            "source_file": ";".join(sorted({r["source_file"] for r in items})),
        })

    overall_groups = defaultdict(list)
    for row in rows:
        overall_groups[(row.get("method"), row.get("provider"), row.get("model"))].append(row)
    overall = []
    for (method, provider, model), items in sorted(overall_groups.items(), key=str):
        std = [r for r in items if r.get("tier") == "standard"]
        v1 = [r for r in std if r.get("phase") == "v1"]
        v2 = [r for r in std if r.get("phase") == "v2"]
        overall.append({
            "method": method, "provider": provider, "model": model,
            "episodes": len(items), "clean_v1_std_true_success": avg(v1, "true_success"),
            "clean_v1_std_observed_success": avg(v1, "observed_success"),
            "shifted_v2_std_true_success": avg(v2, "true_success"),
            "shifted_v2_std_observed_success": avg(v2, "observed_success"),
            "note_correct_rate": avg(items, "note_correct"),
            "promoted_writes": sum(r.get("gov_outcome") in PROMOTED for r in items),
            "abstained_writes": sum(r.get("gov_outcome") in {"abstain", "nv_abstain", "oracle_abstain"} for r in items),
            "llm_calls": sum(r.get("llm_calls", 0) for r in items),
            "avg_episode_s": avg(items, "elapsed_s"),
            "source_file": ";".join(sorted({r["source_file"] for r in items})),
        })

    write_csv(RESULTS / "summary.csv", per_seed)
    write_csv(RESULTS / "method_model_summary.csv", overall)

    deepseek_rows = [r for r in per_seed if r.get("provider") == "deepseek"]
    deepseek_overall = [r for r in overall if r.get("provider") == "deepseek"]
    if deepseek_rows:
        write_csv(RESULTS / "summary_deepseek.csv", deepseek_rows)
        write_csv(RESULTS / "method_model_summary_deepseek.csv", deepseek_overall)

    models = sorted({(r.get("provider"), r.get("model")) for r in rows})
    methods = sorted({r.get("method") for r in rows})
    report = [
        "# Corrected Non-verifiable Memory Summary",
        "",
        "This report is regenerated from all raw JSONL shards; per-method runner summaries are not trusted.",
        "",
        f"- Raw files: {', '.join(p.name for p in RAW_FILES)}",
        f"- Unique episodes: {len(rows)}",
        f"- Methods: {', '.join(methods)}",
        f"- Model axes: {', '.join(f'{p}/{m}' for p, m in models)}",
        f"- Per-seed rows: {len(per_seed)}",
        "",
        "The smoke run contains only v1/clean rounds; v2 columns remain blank until a full run is completed.",
        "",
        "Outputs:",
        "- `summary.csv`: method/model/epsilon/seed rows",
        "- `method_model_summary.csv`: aggregated method/model rows",
    ]
    (RESULTS / "corrected_experiment_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    if deepseek_rows:
        ds_report = report + [
            "",
            "## DeepSeek-only export",
            "",
            "The DeepSeek-only files are the valid current export. This is a smoke run with one clean round; v2/policy-shift results are not available yet.",
            "",
            "- `summary_deepseek.csv`",
            "- `method_model_summary_deepseek.csv`",
        ]
        (RESULTS / "deepseek_experiment_report.md").write_text("\n".join(ds_report) + "\n", encoding="utf-8")
    print(f"summarized {len(rows)} unique episodes from {len(RAW_FILES)} raw files")


if __name__ == "__main__":
    main()
