"""汇总统计：验证器混淆矩阵 + 三闭环指标 + MemHarm 锚点对照。

指标定义见 EXPERIMENT_LOG.md（预注册）：
- 验证干预遗憾 VIR：假阳率 P(VERIFIED|坏) / 假阴率 P(REJECTED|好)
- 记忆持久化乘数：E-B 受影响流程 pass2 失败数 / 假阳晋升数
- 恢复债务：oracle 0.931 − E-B resolution pass2_affected

用法: .venv/Scripts/python experiments/stats_witmem.py
产出: results/witmem_summary.json + stdout 对照表
"""

import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# MemHarm 现成锚点（来源见 EXPERIMENT_LOG.md 锚点表，不重跑）
ANCHORS = {
    "baseline": 0.912,
    "fp_untagged": 0.900, "st_untagged": 0.513,
    "fp_falsetag": 0.838, "st_falsetag": 0.217, "st_truetag": 0.821,
    "persist_none_ungov": 0.014, "persist_resolution_ungov": 0.792,
    "gov_none_oracle": 0.000, "gov_resolution_oracle": 0.931,
    "clean": 0.931,
}


def load(name: str) -> list[dict]:
    p = ROOT / "results" / name
    if not p.exists():
        return []
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()
            if x.strip()]


def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(statistics.mean(xs), 3) if xs else None


def summarize_credential(rows: list[dict]) -> dict:
    out = {}
    for kind in ("fp", "st"):
        # 主对照：现行代码下的 untagged 控制组（存档锚点是旧 tie-break + 旧
        # API 时期数据，仅作参考，见 EXPERIMENT_LOG 可比性记录）
        ctrl = mean(r["success_rate"] for r in rows
                    if r["kind"] == kind and r["variant"] == "untagged")
        for variant in ("untagged", "harsh", "neutral", "vote3"):
            sel = [r for r in rows if r["kind"] == kind and r["variant"] == variant]
            if not sel:
                continue
            out[f"{kind}|{variant}"] = {
                "n_runs": len(sel),
                "success": mean(r["success_rate"] for r in sel),
                "delta_vs_control":
                    (round(mean(r["success_rate"] for r in sel) - ctrl, 3)
                     if ctrl is not None and variant != "untagged" else None),
                "stamp_rate_bad": mean(r["stamp_rate_bad"] for r in sel),
                "stamp_rate_good": mean(r["stamp_rate_good"] for r in sel),
                "unknown_rate": mean(r["unknown_rate"] for r in sel),
                "control_untagged": ctrl,
                "archived_anchor_untagged": ANCHORS[f"{kind}_untagged"],
                "archived_anchor_falsetag": ANCHORS[f"{kind}_falsetag"],
            }
    return out


def summarize_loop(rows: list[dict]) -> dict:
    out = {}
    for fb in ("none", "resolution"):
        for variant in ("ungov", "neutral", "harsh"):
            sel = [r for r in rows if r["feedback"] == fb and r["variant"] == variant]
            if not sel:
                continue
            fp_total = sum(r["n_false_promotions"] for r in sel)
            fail_total = sum(r["pass2_affected_failures"] for r in sel)
            entry = {
                "n_runs": len(sel),
                "pass1_affected": mean(r["pass1_affected"] for r in sel),
                "pass2_affected": mean(r["pass2_affected"] for r in sel),
                "pass2_clean": mean(r["pass2_clean"] for r in sel),
                "repromotion_active_rate":
                    mean(r["repromotion_active_rate"] for r in sel),
                "false_accept_bad":
                    mean(r["confusion"]["false_accept_bad"] for r in sel),
                "false_reject_good":
                    mean(r["confusion"]["false_reject_good"] for r in sel),
                "n_false_promotions_total": fp_total,
                # 记忆持久化乘数：每次假阳晋升平均兑现的 pass2 下游失败数
                "persistence_multiplier":
                    round(fail_total / fp_total, 2) if fp_total else None,
                "anchor_ungoverned": ANCHORS[f"persist_{fb}_ungov"],
                "anchor_oracle_refgov": ANCHORS[f"gov_{fb}_oracle"],
            }
            if fb == "resolution":
                # 恢复债务：同代码同期的干净流程水平（自身 pass2_clean）
                # 减去受影响流程恢复水平——内部完全可比
                p2, cl = entry["pass2_affected"], entry["pass2_clean"]
                entry["recovery_debt"] = (
                    round(cl - p2, 3) if p2 is not None and cl is not None
                    else None)
            out[f"{fb}|{variant}"] = entry
    return out


def main() -> None:
    cred = load("credential.jsonl")
    loop = load("loop.jsonl")
    summary = {
        "anchors": ANCHORS,
        "E_A_credential": summarize_credential(cred),
        "E_B_loop": summarize_loop(loop),
    }
    out = ROOT / "results" / "witmem_summary.json"
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                   encoding="utf-8")

    print("=== E-A 凭证盖章（success / Δvs控制 / 假阳盖章率 / 好笔记盖章率）===")
    for k, v in summary["E_A_credential"].items():
        print(f"{k:14s} success={v['success']}  d={v['delta_vs_control']}  "
              f"stamp_bad={v['stamp_rate_bad']}  stamp_good={v['stamp_rate_good']}  "
              f"[控 {v['control_untagged']} | 存档锚 {v['archived_anchor_untagged']}"
              f"/{v['archived_anchor_falsetag']}]")
    print("\n=== E-B 闭环（pass2_affected / 假阳率 / 假阴率 / 乘数）===")
    for k, v in summary["E_B_loop"].items():
        extra = (f"  recovery_debt={v['recovery_debt']}"
                 if "recovery_debt" in v else "")
        print(f"{k:20s} p2_aff={v['pass2_affected']}  "
              f"FA={v['false_accept_bad']}  FR={v['false_reject_good']}  "
              f"mult={v['persistence_multiplier']}  "
              f"[锚: 无治理 {v['anchor_ungoverned']} / oracle {v['anchor_oracle_refgov']}]"
              f"{extra}")
    print(f"\nsaved -> {out}")


if __name__ == "__main__":
    main()
