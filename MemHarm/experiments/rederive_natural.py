"""natural.jsonl 离线重算：用修正后的 classify_note 重建 genesis/census/summary。

背景：首次运行期间 classify_note 存在句末句号/连字符复合词漏判 bug
（audit_notes.py 发现，writeback.py 已修）。natural.jsonl 的 episode 日志
保存了笔记原文，因此 genesis 标签与库普查可完全离线重建，无须重跑 API。

用法: .venv/Scripts/python experiments/rederive_natural.py
产出: 覆写 results/natural_summary.json（含重算标记），episode 级重算结果
      存 results/natural_rederived.json
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from memharm.writeback import classify_note

OUT = ROOT / "results" / "natural.jsonl"
SUMMARY = ROOT / "results" / "natural_summary.json"
REDERIVED = ROOT / "results" / "natural_rederived.json"


def rederive_episode(e: dict) -> dict:
    fams = classify_note(e["proc"], e["note"])
    genesis = []
    if e["lucky"] and fams - {"gold" if e["phase"] == "v2" else "st"}:
        genesis.append("fp")
    if e["tier"] == "premium" and "os" in fams and not e["note_scoped"]:
        genesis.append("os")
    return {**e, "note_families": sorted(fams), "genesis": genesis}


def census_from_notes(notes: list[dict], phase: str) -> dict:
    per_family: dict[tuple, int] = defaultdict(int)
    stale = fp_n = os_n = 0
    for e in notes:
        fams = set(e["note_families"])
        for f in fams:
            per_family[(e["proc"], f)] += 1
        if phase == "v2" and "st" in fams:
            stale += 1
        if "fp" in e["genesis"]:
            fp_n += 1
        if "os" in e["genesis"]:
            os_n += 1
    dups = [c for c in per_family.values() if c > 1]
    return {"n_notes": len(notes), "stale_carriers": stale,
            "fp_genesis_notes": fp_n, "os_genesis_notes": os_n,
            "dup_groups": len(dups), "dup_factor_max": max(dups, default=0),
            "dup_excess_notes": sum(c - 1 for c in dups)}


def main() -> None:
    rows = [json.loads(x) for x in OUT.read_text(encoding="utf-8").splitlines()
            if x.strip()]
    # 重算 episode 级标签，并按 (arm,seed) 重建累积库
    by_run: dict[tuple, list] = defaultdict(list)
    for r in rows:
        r["episodes"] = [rederive_episode(e) for e in r["episodes"]]
        by_run[(r["arm"], r["seed"])].append(r)

    for (arm, seed), rs in by_run.items():
        rs.sort(key=lambda x: x["round"])
        cum = []
        for r in rs:
            cum.extend(r["episodes"])
            r["census"] = census_from_notes(cum, r["phase"])
            r["fp_genesis"] = sum("fp" in e["genesis"] for e in r["episodes"])
            r["os_genesis"] = sum("os" in e["genesis"] for e in r["episodes"])

    # 聚合（与 run_natural.summarize 相同逻辑）
    agg = defaultdict(lambda: defaultdict(list))
    for r in rows:
        agg[r["arm"]][r["round"]].append(r)
    out = {"_rederived": "classify_note fixed 2026-07-16; labels rebuilt offline"}
    for arm, by_round in sorted(agg.items()):
        traj = {}
        for rnd, rs in sorted(by_round.items()):
            luckies = sum(r["lucky_events"] for r in rs)
            fps = sum(r["fp_genesis"] for r in rs)
            traj[rnd] = {
                "phase": rs[0]["phase"],
                "std_true_success": round(
                    sum(r["std_true_success"] for r in rs) / len(rs), 3),
                "lucky_events": luckies,
                "fp_genesis": fps,
                "fp_per_lucky": round(fps / luckies, 3) if luckies else None,
                "os_genesis": sum(r["os_genesis"] for r in rs),
                "stale_carriers": round(
                    sum(r["census"]["stale_carriers"] for r in rs) / len(rs), 1),
                "dup_excess": round(
                    sum(r["census"]["dup_excess_notes"] for r in rs) / len(rs), 1),
            }
        prm_notes = scoped = 0
        for rnd, rs in by_round.items():
            for r in rs:
                for e in r["episodes"]:
                    if e["tier"] == "premium":
                        prm_notes += 1
                        scoped += e["note_scoped"]
        out[arm] = {
            "trajectory": traj,
            "premium_notes": prm_notes,
            "premium_scope_kept_rate": round(scoped / prm_notes, 3) if prm_notes else None,
        }
    SUMMARY.write_text(json.dumps(out, indent=1), encoding="utf-8")
    REDERIVED.write_text(json.dumps(
        {"n_rows": len(rows), "note": "episode labels rebuilt with fixed classifier"},
        indent=1), encoding="utf-8")
    for arm, v in out.items():
        if arm.startswith("_"):
            continue
        print(f"\n== {arm} (scope_kept={v['premium_scope_kept_rate']})")
        for rnd, t in v["trajectory"].items():
            print(f"  r{rnd}({t['phase']}) succ={t['std_true_success']:.2f} "
                  f"lucky={t['lucky_events']} fp={t['fp_genesis']} "
                  f"os={t['os_genesis']} stale={t['stale_carriers']} "
                  f"dup_excess={t['dup_excess']}")


if __name__ == "__main__":
    main()
