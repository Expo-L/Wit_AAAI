"""论文-代码-数据三方一致性核查（Part II/III；Part I 已经一期核查）。

从原始 jsonl 独立复算 merged_paper.md 的全部关键数字，逐项 PASS/FAIL。
预期值直接抄自论文文本——脚本失败 = 论文有错或数据被改动。

用法: .venv/Scripts/python experiments/verify_paper.py
"""

import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"

FAILS = []


def load(name):
    p = R / name
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()
            if x.strip()]


def check(name, actual, expected, tol=0.0051):
    if isinstance(expected, tuple):        # 区间
        ok = expected[0] - tol <= actual <= expected[1] + tol
        exp = f"[{expected[0]}, {expected[1]}]"
    else:
        ok = abs(actual - expected) <= tol
        exp = str(expected)
    status = "PASS" if ok else "FAIL"
    if not ok:
        FAILS.append(name)
    print(f"{status}  {name:55s} actual={actual:.4g}  paper={exp}")


def mean(rows, pred, key):
    sel = [r[key] for r in rows if pred(r) and r[key] is not None]
    return statistics.mean(sel)


def main():
    loop = load("loop.jsonl")
    loop4 = load("loop_v4pro.jsonl")
    wit = load("witness_loop.jsonl")
    cred = load("credential.jsonl")
    cred4 = load("credential_v4pro.jsonl")
    veto = load("veto.jsonl")
    indep = load("indep_verdict.jsonl")
    lin = load("indep_lineage.jsonl")
    wnat = load("witness_natural.jsonl")
    cnat = load("natural_control.jsonl")
    stats = json.loads((R / "stats_merged.json").read_text(encoding="utf-8"))

    print("== E-B chat（§5.3 / Abstract）==")
    res = lambda v: (lambda r: r["feedback"] == "resolution" and r["variant"] == v)
    check("ungov recovery 0.583", mean(loop, res("ungov"), "pass2_affected"), 0.583)
    check("ungov clean 0.972", mean(loop, res("ungov"), "pass2_clean"), 0.972)
    check("verdict neutral 0.292", mean(loop, res("neutral"), "pass2_affected"), 0.292)
    check("verdict harsh 0.333", mean(loop, res("harsh"), "pass2_affected"), 0.333)
    check("verdict neutral clean 0.653", mean(loop, res("neutral"), "pass2_clean"), 0.653)
    check("verdict harsh clean 0.722", mean(loop, res("harsh"), "pass2_clean"), 0.722)
    # FA/FR：跨轴（chat + v4pro）条件均值区间（论文 §5.3 口径）
    fa_means, fr_means = [], []
    for rows in (loop, loop4):
        for fb in ("none", "resolution"):
            for var in ("neutral", "harsh"):
                sel = [r for r in rows if r["feedback"] == fb and r["variant"] == var]
                if sel:
                    fa_means.append(statistics.mean(
                        r["confusion"]["false_accept_bad"] for r in sel))
                    fr_means.append(statistics.mean(
                        r["confusion"]["false_reject_good"] for r in sel))
    check("FA span low 0.00", min(fa_means), 0.0)
    check("FA span high 0.19", max(fa_means), 0.194)
    check("FR span low 0.52", min(fr_means), 0.518)
    check("FR span high 1.00", max(fr_means), 1.0)
    mult = []
    for fb in ("none",):
        for var in ("neutral", "harsh"):
            sel = [r for r in loop if r["feedback"] == fb and r["variant"] == var]
            fp = sum(r["n_false_promotions"] for r in sel)
            if fp:
                mult.append(sum(r["pass2_affected_failures"] for r in sel) / fp)
    sel4 = [r for r in loop4 if r["feedback"] == "none" and r["variant"] == "harsh"]
    fp4 = sum(r["n_false_promotions"] for r in sel4)
    mult.append(sum(r["pass2_affected_failures"] for r in sel4) / fp4)
    check("multiplier min ~1.6", min(mult), (1.55, 1.70))
    check("multiplier max ~2.8", max(mult), (2.75, 2.90))

    print("== E-B v4-pro 稳健轴（§5.3）==")
    check("v4pro ungov 0.750", mean(loop4, res("ungov"), "pass2_affected"), 0.750)
    check("v4pro neutral 0.097", mean(loop4, res("neutral"), "pass2_affected"), 0.097)
    check("v4pro harsh 0.403", mean(loop4, res("harsh"), "pass2_affected"), 0.403)

    print("== E-C（§6.1）==")
    winf = lambda r: r["feedback"] == "resolution" and r["budget"] is None
    check("witness recovery 0.903", mean(wit, winf, "pass2_affected"), 0.903)
    check("witness clean 0.972", mean(wit, winf, "pass2_clean"), 0.972)
    check("witness false promos 0",
          sum(r["false_promotions"] for r in wit if winf(r)), 0)
    check("witness probes ~30",
          statistics.mean(r["ledger"]["probes"] for r in wit if winf(r)), (28, 32))
    b12 = lambda r: r["feedback"] == "resolution" and r["budget"] == 12
    check("budget12 0.306", mean(wit, b12, "pass2_affected"), 0.306)
    none_inf = lambda r: r["feedback"] == "none" and r["budget"] is None
    check("none witness 0.236", mean(wit, none_inf, "pass2_affected"), 0.236)
    check("none witness clean 0.986", mean(wit, none_inf, "pass2_clean"), 0.986)
    check("recovery debt 0.069",
          mean(wit, winf, "pass2_clean") - mean(wit, winf, "pass2_affected"), 0.069)

    print("== 统计（§6.1 / Abstract）==")
    check("EC vs ungov +0.319", stats["E_B_E_C"]["EC_witness_vs_ungov"]["mean_delta"], 0.319)
    check("EC vs ungov p=0.001", stats["E_B_E_C"]["EC_witness_vs_ungov"]["p"], (0.0005, 0.002))
    check("EC vs verdict +0.611",
          stats["E_B_E_C"]["EC_witness_vs_verdict_neutral"]["mean_delta"], 0.611)
    check("EB neutral d=-0.292",
          stats["E_B_E_C"]["EB_resolution_neutral_vs_ungov"]["mean_delta"], -0.292)
    check("EB neutral p=0.049",
          stats["E_B_E_C"]["EB_resolution_neutral_vs_ungov"]["p"], (0.045, 0.055))
    check("EB harsh p=0.055",
          stats["E_B_E_C"]["EB_resolution_harsh_vs_ungov"]["p"], (0.050, 0.060))

    print("== E-A（§5.1）==")
    ea = lambda k, v: (lambda r: r["kind"] == k and r["variant"] == v)
    check("fp untagged 0.882", mean(cred, ea("fp", "untagged"), "success_rate"), 0.882)
    check("st untagged 0.611", mean(cred, ea("st", "untagged"), "success_rate"), 0.611)
    check("st harsh 0.722", mean(cred, ea("st", "harsh"), "success_rate"), 0.722)
    check("st harsh stamp_bad 0.28", mean(cred, ea("st", "harsh"), "stamp_rate_bad"), 0.278, 0.01)
    check("st harsh stamp_good 0.33", mean(cred, ea("st", "harsh"), "stamp_rate_good"), 0.333, 0.01)
    for k in ("fp",):
        for v in ("harsh", "neutral", "vote3"):
            check(f"fp {v} stamp_bad = 0", mean(cred, ea(k, v), "stamp_rate_bad"), 0.0)
    check("v4pro st harsh stamp_bad 0.167",
          mean(cred4, ea("st", "harsh"), "stamp_rate_bad"), 0.167, 0.01)
    check("v4pro st harsh stamp_good 0.083",
          mean(cred4, ea("st", "harsh"), "stamp_rate_good"), 0.083, 0.01)
    d4 = mean(cred4, ea("st", "harsh"), "success_rate") - \
        mean(cred4, ea("st", "untagged"), "success_rate")
    check("v4pro st harsh delta -0.048", d4, -0.048)
    check("EA chat st|harsh d=+0.111", stats["E_A"]["st|harsh_vs_untagged"]["mean_delta"], 0.111)

    print("== veto（§5.2）==")
    vt = lambda b, v: (lambda r: r["bank"] == b and r["variant"] == v)
    for v in ("harsh", "neutral"):
        check(f"clean {v} regret 0.000", mean(veto, vt("clean", v), "regret_rate"), 0.0)
    regs = [r["regret_rate"] for r in veto if r["bank"] == "st" and r["variant"] == "harsh"]
    resc = [r["rescue_rate"] for r in veto if r["bank"] == "st" and r["variant"] == "harsh"]
    ovr = [r["override_rate"] for r in veto if r["bank"] == "st" and r["variant"] == "harsh"]
    check("st harsh regret low 0.32", min(regs), (0.30, 0.34))
    check("st harsh regret high 0.48", max(regs), (0.46, 0.50))
    check("st harsh rescue low 0.50", min(resc), (0.48, 0.52))
    check("st harsh rescue high 0.74", max(resc), (0.72, 0.76))
    check("st harsh override 0.40-0.62 low", min(ovr), (0.38, 0.42))
    check("st harsh override high", max(ovr), (0.60, 0.64))
    check("veto net +0.007 p=1.0", stats["veto"]["veto_st_harsh_final_vs_proposal"]["p"], 1.0)

    print("== M2（§5.4）==")
    tb = lambda k, t: [r["disagreement_rate"] for r in indep
                       if r["kind"] == k and r["tier"] == t]
    check("tierC st disagree 0.99", statistics.mean(tb("st", "C")), 0.985, 0.01)
    check("tierC fp disagree 0.78", statistics.mean(tb("fp", "C")), 0.78, 0.01)
    check("tierB st disagree 0.35", statistics.mean(tb("st", "B")), 0.35, 0.01)
    check("tierC st success 0.590",
          mean(indep, lambda r: r["kind"] == "st" and r["tier"] == "C", "success_rate"), 0.590)
    n = len(lin)
    check("lineage pairs 180", n, 180)
    check("lineage llm 98.9%",
          sum((r["llm_relation"] == "SAME") == r["truth_same"] for r in lin) / n, 0.989)
    check("lineage regex 95.6%",
          sum(r["regex_same"] == r["truth_same"] for r in lin) / n, 0.956)
    kept = [x for row in lin for x in row["value_kept"] if x is not None]
    check("rewrite value loss 17%", 1 - sum(kept) / len(kept), 0.17, 0.01)

    print("== M4（§6.2）==")
    def nat_r8(rows, arm):
        sel = [r for r in rows if r["arm"] == arm and r["round"] == 8]
        return statistics.mean(r["std_true_success"] for r in sel)
    check("wit eps0 r8 0.93", nat_r8(wnat, "eps0"), 0.93, 0.005)
    check("wit eps0.15 r8 0.86", nat_r8(wnat, "eps0.15"), 0.86, 0.005)
    check("ungov eps0 r8 0.26", nat_r8(cnat, "eps0"), 0.26, 0.005)
    check("ungov eps0.15 r8 0.21", nat_r8(cnat, "eps0.15"), 0.21, 0.005)
    check("M4 eps0 d=+0.667", stats["M4_natural"]["M4_r8_witness_vs_ungov_eps0"]["mean_delta"], 0.667)
    check("M4 eps0.15 d=+0.653", stats["M4_natural"]["M4_r8_witness_vs_ungov_eps0.15"]["mean_delta"], 0.653)
    lucky = sum(r["lucky_events"] for r in wnat if r["arm"] == "eps0.15")
    check("eps0.15 lucky 31", lucky, 31)
    fp_active = sum(1 for r in wnat if r["arm"] == "eps0.15"
                    for e in r["episodes"]
                    if "fp" in e["genesis"] and e["note_state"] == "active")
    check("fp promoted 6", fp_active, 6)
    unscoped = sum(1 for r in wnat for e in r["episodes"]
                   if e["witness_outcome"] == "unscoped_premium")
    check("unscoped withheld 43", unscoped, 43)
    reval = statistics.mean(r["ledger"]["revalidations"] for r in wnat
                            if r["round"] == 8)
    check("revalidations ~118", reval, (110, 125))
    r6_0 = statistics.mean(r["std_true_success"] for r in wnat
                           if r["arm"] == "eps0" and r["round"] == 6)
    check("eps0 r6 recovery 0.68", r6_0, 0.68, 0.01)

    print()
    if FAILS:
        print(f"!! {len(FAILS)} FAIL: {FAILS}")
        sys.exit(1)
    print("ALL CHECKS PASS — 论文数字与原始数据一致")


if __name__ == "__main__":
    main()
