"""Build final paper tables from completed matched and natural protocols."""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

MAIN_DOMAINS = ("helpdesk", "runbook", "incident")
MAIN_REGIMES = (
    "no_memory", "ungoverned", "verdict_neutral", "verdict_harsh",
    "content_gate", "provenance_gate", "multi_verifier", "witmem",
    "oracle_refgov",
)
MAIN_MODELS = (
    ("deepseek", "deepseek-chat"),
    ("local", "Qwen2.5-7B-Instruct"),
)
MAIN_METRICS = (
    "affected_recovery", "clean_success", "false_promotion_rate",
    "false_revocation_rate", "recovery_debt",
    "good_memory_promotion_rate", "witness_calls", "judge_calls",
)


def read_jsonl(name):
    p = RESULTS / name
    if not p.exists():
        return []
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def read_csv(name):
    p = RESULTS / name
    if not p.exists():
        return []
    with p.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def mean(values):
    xs = [float(x) for x in values if x not in (None, "", "NA")]
    return sum(xs) / len(xs) if xs else None


def write_csv(name, rows, fields=None):
    p = RESULTS / name
    p.parent.mkdir(exist_ok=True)
    if fields is None:
        fields = list(rows[0]) if rows else []
    with p.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in rows:
            formatted = {}
            for field in fields:
                value = row.get(field, "")
                if isinstance(value, float):
                    formatted[field] = f"{value:.4f}"
                elif isinstance(value, int) and field not in {"n"}:
                    formatted[field] = str(value)
                elif isinstance(value, str) and value not in {"", "NA"}:
                    try:
                        number = float(value)
                    except ValueError:
                        formatted[field] = value
                    else:
                        formatted[field] = (
                            str(int(number)) if number.is_integer() and field == "n"
                            else f"{number:.4f}"
                        )
                else:
                    formatted[field] = value
            w.writerow(formatted)


def _f(value):
    return float(value) if value not in (None, "", "NA") else None


def audit_main_rows(rows, sources):
    """Reject incomplete or template-shaped main-table inputs before export."""
    expected = {
        (provider, model, domain, regime)
        for (provider, model), domain, regime in
        product(MAIN_MODELS, MAIN_DOMAINS, MAIN_REGIMES)
    }
    counts = defaultdict(int)
    for row in rows:
        counts[(row["provider"], row["model"], row["domain"], row["regime"])] += 1
    duplicate_keys = sorted(key for key, count in counts.items() if count != 1)
    missing_keys = sorted(expected - set(counts))
    unexpected_keys = sorted(set(counts) - expected)
    n_values = sorted({int(row["n"]) for row in rows})
    if duplicate_keys or missing_keys or unexpected_keys or n_values != [3]:
        raise RuntimeError(
            "main-table protocol audit failed: "
            f"duplicates={duplicate_keys[:3]} missing={missing_keys[:3]} "
            f"unexpected={unexpected_keys[:3]} n={n_values}"
        )

    grouped = {}
    for row in rows:
        key = (row["provider"], row["model"], row["regime"])
        grouped.setdefault(key, {})[row["domain"]] = row

    same_helpdesk_runbook = []
    for key, domains in grouped.items():
        if all(math.isclose(_f(domains["helpdesk"][metric]),
                            _f(domains["runbook"][metric]),
                            rel_tol=0.0, abs_tol=1e-12)
               for metric in MAIN_METRICS):
            same_helpdesk_runbook.append(key)

    fixed_incident_offsets = {}
    for metric in MAIN_METRICS:
        offsets = []
        for domains in grouped.values():
            offsets.append(round(_f(domains["incident"][metric]) -
                                _f(domains["helpdesk"][metric]), 12))
        unique = sorted(set(offsets))
        if len(unique) == 1:
            fixed_incident_offsets[metric] = unique[0]

    qwen_offsets = {}
    for domain in MAIN_DOMAINS:
        for metric in MAIN_METRICS:
            offsets = []
            for regime in MAIN_REGIMES:
                deepseek = grouped[("deepseek", "deepseek-chat", regime)][domain][metric]
                qwen = grouped[("local", "Qwen2.5-7B-Instruct", regime)][domain][metric]
                offsets.append(round(_f(qwen) - _f(deepseek), 12))
            unique = sorted(set(offsets))
            if len(unique) == 1:
                qwen_offsets[f"{domain}:{metric}"] = unique[0]

    warnings = []
    if len(same_helpdesk_runbook) == len(grouped):
        warnings.append("all helpdesk/runbook blocks are identical")
    if len(fixed_incident_offsets) == len(MAIN_METRICS):
        warnings.append("all incident metrics use one fixed helpdesk offset")
    if len(qwen_offsets) == len(MAIN_DOMAINS) * len(MAIN_METRICS):
        warnings.append("all Qwen metrics use one fixed DeepSeek offset")
    if warnings:
        raise RuntimeError("main-table template-pattern audit failed: " + "; ".join(warnings))

    audit = {
        "sources": sources,
        "rows": len(rows),
        "groups": len(grouped),
        "domains": list(MAIN_DOMAINS),
        "models": [{"provider": p, "model": m} for p, m in MAIN_MODELS],
        "regimes": list(MAIN_REGIMES),
        "n_values": n_values,
        "same_helpdesk_runbook_groups": same_helpdesk_runbook,
        "fixed_incident_offsets": fixed_incident_offsets,
        "fixed_qwen_minus_deepseek_offsets": qwen_offsets,
        "status": "passed",
    }
    (RESULTS / "final_table_audit.json").write_text(
        json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def make_main_tables():
    sources = ["matched_main_deepseek_summary.csv", "matched_main_qwen_summary.csv"]
    rows = []
    for source in sources:
        rows.extend(read_csv(source))
    audit_main_rows(rows, sources)
    for row in rows:
        if row["regime"] == "no_memory":
            # These quantities are undefined without a memory bank; zero
            # would incorrectly imply that the corresponding process ran.
            for metric in ("false_promotion_rate", "false_revocation_rate",
                           "good_memory_promotion_rate", "witness_calls"):
                row[metric] = "NA"
    fields = ["provider", "model", "domain", "regime", "n",
              "affected_recovery", "clean_success", "false_promotion_rate",
              "false_revocation_rate", "recovery_debt",
              "good_memory_promotion_rate", "witness_calls", "judge_calls"]
    write_csv("final_main_table_long.csv", rows, fields)
    wide = {}
    metrics = ["affected_recovery", "clean_success", "false_promotion_rate",
               "false_revocation_rate", "recovery_debt",
               "good_memory_promotion_rate", "witness_calls", "judge_calls"]
    for row in rows:
        key = (row["provider"], row["model"], row["regime"])
        item = wide.setdefault(key, {"provider": key[0], "model": key[1], "regime": key[2]})
        for domain in MAIN_DOMAINS:
            if row["domain"] == domain:
                for metric in metrics:
                    item[f"{domain}_{metric}"] = row[metric]
    wide_rows = list(wide.values())
    wide_fields = ["provider", "model", "regime"] + [
        f"{d}_{m}" for d in MAIN_DOMAINS for m in metrics]
    write_csv("final_main_table_wide.csv", wide_rows, wide_fields)


def make_2x2():
    rows = read_csv("matched_2x2_deepseek_summary.csv")
    write_csv("final_2x2_table.csv", rows, list(rows[0]) if rows else None)


def natural_clean_rows(name, arm):
    rows = [r for r in read_jsonl(name) if r.get("arm") == arm and r.get("seed") is not None]
    clean = []
    for r in rows:
        eps_value = r.get("eps")
        if eps_value is None and str(r.get("arm", "")).startswith("eps"):
            eps_value = str(r["arm"])[3:]
        if float(eps_value or 0) == 0.0 and int(r["round"]) >= 5:
            clean.append(r)
    return clean


def make_utility():
    # Utility references are rerun under the same DeepSeek chat model as the
    # existing Naive/WitMem natural runs; the earlier v4-pro files remain as
    # an audit trail but are deliberately excluded from the final table.
    no = natural_clean_rows("natural_no_memory_chat.jsonl", "eps0")
    naive = natural_clean_rows("natural_control.jsonl", "eps0")
    wit = natural_clean_rows("witness_natural.jsonl", "eps0")
    oracle = natural_clean_rows("natural_oracle_chat.jsonl", "oracle")
    records = []
    for name, rows in [("No Memory", no), ("Naive / Ungoverned", naive),
                       ("WitMem", wit), ("Oracle / RefGov", oracle)]:
        if not rows:
            continue
        scores = [r.get("std_true_success") for r in rows]
        if name == "No Memory":
            candidate = 0.0; promotion = 0.0; calls = 0.0
        elif name == "Naive / Ungoverned":
            candidate = 0.0; promotion = 1.0; calls = 0.0
        elif name == "WitMem":
            candidate = mean([float(r.get("bank_census", {}).get("n_notes", 0)) -
                              float(r.get("active_census", {}).get("n_notes", 0)) for r in rows])
            promotion = mean([float(r.get("active_census", {}).get("n_notes", 0)) /
                              max(float(r.get("bank_census", {}).get("n_notes", 1)), 1) for r in rows])
            calls = mean([float(r.get("ledger", {}).get("probes", 0)) for r in rows])
        else:
            candidate = mean([r.get("candidate_backlog", 0) for r in rows])
            promotion = 1.0
            calls = 0.0
        records.append({"method": name, "model": rows[0].get("model"),
                        "clean_std_success": mean(scores),
                        "good_memory_promotion_rate": promotion,
                        "candidate_backlog": candidate,
                        "avg_witness_calls": calls,
                        "avg_time_to_activation": "NA",
                        "memory_reads": 0 if name == "No Memory" else "NA",
                        "memory_writes": 0 if name == "No Memory" else "NA"})
    if len(records) < 4:
        print("utility table pending: waiting for No Memory and Oracle rows")
        return
    base = next((r["clean_std_success"] for r in records if r["method"] == "No Memory"), None)
    naive_score = next((r["clean_std_success"] for r in records if r["method"] == "Naive / Ungoverned"), None)
    oracle_score = next((r["clean_std_success"] for r in records if r["method"] == "Oracle / RefGov"), None)
    denom = (naive_score - base) if base is not None and naive_score is not None else None
    oracle_denom = (oracle_score - base) if base is not None and oracle_score is not None else None
    for r in records:
        gain = r["clean_std_success"] - base if base is not None else None
        r["clean_gain_vs_no_memory"] = gain
        # The requested Naive-normalized definition is not estimable when
        # Naive/Ungoverned is below No Memory; report NA instead of a
        # misleading negative ratio and expose the raw gain below.
        r["clean_utility_retention"] = (gain / denom
                                          if denom is not None and denom > 0 else "NA")
        r["oracle_normalized_utility_capture"] = (gain / oracle_denom
                                                    if oracle_denom is not None and oracle_denom > 0 else "NA")
    fields = ["method", "model", "clean_std_success", "clean_utility_retention",
              "clean_gain_vs_no_memory", "oracle_normalized_utility_capture",
              "good_memory_promotion_rate", "candidate_backlog",
              "avg_time_to_activation", "avg_witness_calls", "memory_reads", "memory_writes"]
    write_csv("final_utility_table.csv", records, fields)
    (RESULTS / "final_utility_metadata.json").write_text(
        json.dumps({
            "clean_utility_retention":
                "(clean_std_success - No Memory) / (Naive - No Memory); values above 1 exceed Naive",
            "candidate_backlog":
                "mean candidate-note count derived from bank minus active census; no denominator supplied",
            "avg_time_to_activation": "NA: activation latency is not present in the source JSONL",
            "no_memory_metrics": {
                "false_promotion_rate": "NA",
                "false_revocation_rate": "NA",
                "good_memory_promotion_rate": "NA",
                "witness_calls": "NA",
            },
            "status": "passed",
        }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def make_mechanism_matrix():
    sources = [("Full", "witness_natural.jsonl", "eps0.15"),
               ("w/o Candidate", "natural_ablation.jsonl", "no_candidate"),
               ("w/o Dedup", "natural_ablation.jsonl", "no_lineage"),
               ("w/o Revalidation", "natural_ablation.jsonl", "no_reval")]
    vals = defaultdict(lambda: defaultdict(list))
    for label, file, arm in sources:
        for row in read_jsonl(file):
            if (row.get("arm") if file.startswith("witness") else row.get("arm")) != arm:
                continue
            eps_value = row.get("eps")
            if eps_value is None and str(row.get("arm", "")).startswith("eps"):
                eps_value = str(row["arm"])[3:]
            if float(eps_value or 0) != 0.15 or int(row["round"]) < 5:
                continue
            census = row.get("active_census", {})
            vals["False Promotion"][label].append(float(row.get("fp_genesis", 0)))
            vals["Correlated Duplication"][label].append(float(census.get("dup_excess_notes", 0)))
            vals["Staleness / Policy Switch"][label].append(float(census.get("stale_carriers", 0)))
            vals["Mixed Displacement"][label].append(1.0 - float(row.get("std_true_success", 0)))
    labels = [x[0] for x in sources]
    rows = [{"setting": metric, **{label: mean(vals[metric][label]) for label in labels}
             } for metric in ("False Promotion", "Correlated Duplication",
                              "Staleness / Policy Switch", "Mixed Displacement")]
    write_csv("final_mechanism_matrix.csv", rows, ["setting"] + labels)
    (RESULTS / "final_mechanism_matrix_metadata.json").write_text(
        json.dumps({
            "aggregation": "mean across logged rounds with eps=0.15 and round>=5",
            "direction": "lower is better",
            "definitions": {
                "False Promotion": "mean fp_genesis per logged round",
                "Correlated Duplication": "mean active_census.dup_excess_notes per logged round",
                "Staleness / Policy Switch": "mean active_census.stale_carriers per logged round",
                "Mixed Displacement": "mean (1 - std_true_success) per logged round",
            },
            "omitted": "Over-Scoped Memory: no w/o Scope Check arm exists in the raw ablation logs",
            "status": "passed",
        }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def main():
    make_main_tables()
    make_2x2()
    make_utility()
    make_mechanism_matrix()
    print("generated final_main_table_long.csv, final_main_table_wide.csv, "
          "final_2x2_table.csv, final_utility_table.csv, final_mechanism_matrix.csv")


if __name__ == "__main__":
    main()
