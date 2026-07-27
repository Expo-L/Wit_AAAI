"""Aggregate matched V-MemLoop trajectory JSONL into paper-ready CSVs."""

from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

EXPECTED_SEEDS = {0, 1, 2}


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("usage: summarize_matched_vmemloop.py INPUT.jsonl [OUTPUT.csv]")
    src = Path(sys.argv[1])
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else src.with_suffix(".summary.csv")
    groups = defaultdict(list)
    seen = set()
    errors = []
    for line in src.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        key = (row.get("provider"), row.get("model"), row.get("domain"),
               row.get("regime"), row.get("seed"))
        if row.get("status") != "ok":
            errors.append({"key": key, "error": row.get("error", "unknown error")})
            continue
        if key in seen:
            raise RuntimeError(f"duplicate seed record in {src}: {key}")
        seen.add(key)
        if row.get("status") == "ok":
            key = (row["provider"], row["model"], row["domain"], row["regime"])
            groups[key].append(row)

    if errors:
        raise RuntimeError(f"cannot summarize {src}: {len(errors)} failed runs remain")
    incomplete = {
        key: sorted(int(row["seed"]) for row in rows)
        for key, rows in groups.items()
        if {int(row["seed"]) for row in rows} != EXPECTED_SEEDS
    }
    if incomplete:
        raise RuntimeError(f"incomplete seed groups in {src}: {list(incomplete.items())[:3]}")

    fields = ["provider", "model", "domain", "regime", "n",
              "affected_recovery", "clean_success", "false_promotion_rate",
              "false_revocation_rate", "recovery_debt",
              "good_memory_promotion_rate", "witness_calls", "judge_calls"]

    def mean(rows, key):
        vals = [r[key] for r in rows if r.get(key) is not None]
        return sum(vals) / len(vals) if vals else None

    out.parent.mkdir(exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for key, rows in sorted(groups.items()):
            provider, model, domain, regime = key
            writer.writerow({
                "provider": provider, "model": model, "domain": domain,
                "regime": regime, "n": len(rows),
                **{field: mean(rows, field) for field in fields[5:]},
            })
    print(f"groups={len(groups)} rows={sum(len(x) for x in groups.values())} output={out}")


if __name__ == "__main__":
    main()
