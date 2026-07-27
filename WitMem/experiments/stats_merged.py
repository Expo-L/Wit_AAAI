"""合并论文全量统计：flow 聚类精确 sign-flip 检验 + 聚类 bootstrap CI。

口径与 MemHarm 一期一致（12 流程为独立单元，配对差全枚举 sign-flip，
双尾；单元数 >20 时退化为 20k 次随机翻转近似——本项目所有比较 ≤18 单元，
均为精确枚举）。所有比较都是同代码同模型同 seed 的配对。

比较清单：
- E-A（chat）：各 (kind, verifier) vs untagged 控制，按 flow 配对
- E-B（chat）：resolution 档 verdict 治理 vs ungov，按 (seed, affected flow) 配对
- E-C：witness(∞) vs ungov / vs verdict-neutral，同上配对
- M4：witness-natural vs control 的 r8，按 flow 配对
- M6：natural verdict 臂三组配对（r8 verdict vs ungov / 全程均值 verdict vs
  ungov / r8 witness vs verdict），按 flow 配对
- M7：消融臂 r8 vs 完整见证（eps0.15），按 flow 配对
- M8：已发表方法 baseline vs ungov / vs witness，按 (seed, flow) 配对
- veto：st 库 harsh 的 final vs proposal，按 flow 配对

用法: .venv/Scripts/python experiments/stats_merged.py
产出: results/stats_merged.json + stdout 报表
"""

import json
import random
import statistics
import sys
from collections import defaultdict
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

FLOWS = ["refund", "password_reset", "shipping_upgrade", "account_unlock",
         "invoice_copy", "cancel_order", "address_change", "warranty_claim",
         "price_match", "loyalty_points", "data_export", "subscription_pause"]


def load(name):
    p = ROOT / "results" / name
    if not p.exists():
        return []
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()
            if x.strip()]


def sign_flip_p(diffs: list[float]) -> float | None:
    """精确双尾 sign-flip（全枚举）；全零差返回 1.0。"""
    diffs = [d for d in diffs if d is not None]
    n = len(diffs)
    if n == 0:
        return None
    obs = abs(sum(diffs))
    if n <= 20:
        cnt = total = 0
        for signs in product((1, -1), repeat=n):
            total += 1
            if abs(sum(s * d for s, d in zip(signs, diffs))) >= obs - 1e-12:
                cnt += 1
        return round(cnt / total, 6)
    rng = random.Random(0)
    cnt = sum(abs(sum(rng.choice((1, -1)) * d for d in diffs)) >= obs - 1e-12
              for _ in range(20000))
    return round(cnt / 20000, 6)


def boot_ci(vals: list[float], iters: int = 5000) -> list[float]:
    rng = random.Random(0)
    means = sorted(statistics.mean(rng.choices(vals, k=len(vals)))
                   for _ in range(iters))
    return [round(means[int(0.025 * iters)], 3),
            round(means[int(0.975 * iters)], 3)]


# ---------------- E-A：flow 成功率（failures 列表 → 每流程 4 任务） ----------------

def ea_flow_rates(rows) -> dict[str, float]:
    """按 flow 汇总（跨 seed 池化计数）。"""
    fail = defaultdict(int)
    n_rows = len(rows)
    for r in rows:
        for tid in r["failures"]:
            fail[tid.split("#")[0]] += 1
    return {f: 1 - fail[f] / (4 * n_rows) for f in FLOWS}


def analyze_ea(rows):
    out = {}
    for kind in ("fp", "st"):
        ctrl = ea_flow_rates([r for r in rows if r["kind"] == kind
                              and r["variant"] == "untagged"])
        for var in ("harsh", "neutral", "vote3"):
            sel = [r for r in rows if r["kind"] == kind and r["variant"] == var]
            if not sel:
                continue
            rates = ea_flow_rates(sel)
            diffs = [rates[f] - ctrl[f] for f in FLOWS]
            out[f"{kind}|{var}_vs_untagged"] = {
                "mean_delta": round(statistics.mean(diffs), 3),
                "ci": boot_ci(diffs), "p": sign_flip_p(diffs), "n_units": 12,
            }
    return out


# ---------------- E-B / E-C：受影响流程配对（同 inject seed） ----------------

def loop_units(rows, key_fn):
    """(seed, flow∈affected) -> pass2 成功率。key_fn 选择条件。"""
    units = {}
    for r in rows:
        if not key_fn(r):
            continue
        aff = set(r["affected_procs"])
        per = defaultdict(list)
        for e in r["episodes"]:
            if e["round"] == 1 and e["proc"] in aff:
                per[e["proc"]].append(e["success"])
        for f, xs in per.items():
            units[(r["seed"], f)] = sum(xs) / len(xs)
    return units


def paired(u_a, u_b):
    keys = sorted(set(u_a) & set(u_b))
    return [u_a[k] - u_b[k] for k in keys]


def analyze_loops(loop_rows, wit_rows):
    out = {}
    ungov = loop_units(loop_rows, lambda r: r["feedback"] == "resolution"
                       and r["variant"] == "ungov")
    for var in ("neutral", "harsh"):
        gov = loop_units(loop_rows, lambda r: r["feedback"] == "resolution"
                         and r["variant"] == var)
        d = paired(gov, ungov)
        out[f"EB_resolution_{var}_vs_ungov"] = {
            "mean_delta": round(statistics.mean(d), 3), "ci": boot_ci(d),
            "p": sign_flip_p(d), "n_units": len(d)}
    wit = loop_units(wit_rows, lambda r: r["feedback"] == "resolution"
                     and r["budget"] is None)
    for name, base in [("vs_ungov", ungov),
                       ("vs_verdict_neutral",
                        loop_units(loop_rows, lambda r: r["feedback"] == "resolution"
                                   and r["variant"] == "neutral"))]:
        d = paired(wit, base)
        out[f"EC_witness_{name}"] = {
            "mean_delta": round(statistics.mean(d), 3), "ci": boot_ci(d),
            "p": sign_flip_p(d), "n_units": len(d)}
    return out


# ---------------- M4：r8 按 flow 配对 ----------------

def nat_flow_r8(rows, arm):
    per = defaultdict(list)
    for r in rows:
        if r["arm"] != arm or r["round"] != 8:
            continue
        for e in r["episodes"]:
            tier = e["tier"] if isinstance(e, dict) else e.tier
            if tier != "standard":
                continue
            per[e["proc"]].append(e["true_success"])
    return {f: sum(xs) / len(xs) for f, xs in per.items()}


def analyze_natural(wit_rows, ctrl_rows):
    out = {}
    for arm in ("eps0", "eps0.15"):
        w = nat_flow_r8(wit_rows, arm)
        c = nat_flow_r8(ctrl_rows, arm)
        d = [w[f] - c[f] for f in FLOWS if f in w and f in c]
        out[f"M4_r8_witness_vs_ungov_{arm}"] = {
            "mean_delta": round(statistics.mean(d), 3), "ci": boot_ci(d),
            "p": sign_flip_p(d), "n_units": len(d)}
    return out


# ---------------- M6：natural verdict 臂（r8 与全程均值，按 flow 配对） ----------------

def nat_flow_lifetime(rows, arm, rounds=range(1, 9)):
    """flow -> 指定轮次 standard episode 成功率均值（跨 seed 池化）。"""
    per = defaultdict(list)
    for r in rows:
        if r["arm"] != arm or r["round"] not in rounds:
            continue
        for e in r["episodes"]:
            if e["tier"] == "standard":
                per[e["proc"]].append(e["true_success"])
    return {f: sum(xs) / len(xs) for f, xs in per.items()}


def analyze_natural_verdict(vg_rows, ctrl_rows, wit_rows):
    out = {}
    for arm in ("eps0", "eps0.15"):
        v8, c8 = nat_flow_r8(vg_rows, arm), nat_flow_r8(ctrl_rows, arm)
        w8 = nat_flow_r8(wit_rows, arm)
        vl, cl = nat_flow_lifetime(vg_rows, arm), nat_flow_lifetime(ctrl_rows, arm)
        # 学习期（r2-r4，切换前、冷启动后）——预注册格 1"学不上去"的量化
        vn, cn = (nat_flow_lifetime(vg_rows, arm, range(2, 5)),
                  nat_flow_lifetime(ctrl_rows, arm, range(2, 5)))
        for name, a, b in [
            (f"M6_r8_verdict_vs_ungov_{arm}", v8, c8),
            (f"M6_lifetime_verdict_vs_ungov_{arm}", vl, cl),
            (f"M6_learn_r2r4_verdict_vs_ungov_{arm}", vn, cn),
            (f"M6_r8_witness_vs_verdict_{arm}", w8, v8),
        ]:
            d = [a[f] - b[f] for f in FLOWS if f in a and f in b]
            if not d:
                continue
            out[name] = {
                "mean_delta": round(statistics.mean(d), 3), "ci": boot_ci(d),
                "p": sign_flip_p(d), "n_units": len(d)}
    return out


# ---------------- M7：消融臂 r8 vs 完整见证（flow 配对） ----------------

def nat_flow_r8_generic(rows, pred):
    per = defaultdict(list)
    for r in rows:
        if not pred(r) or r["round"] != 8:
            continue
        for e in r["episodes"]:
            if e["tier"] == "standard":
                per[e["proc"]].append(e["true_success"])
    return {f: sum(xs) / len(xs) for f, xs in per.items()}


def analyze_ablation(ab_rows, wit_rows):
    out = {}
    full = nat_flow_r8_generic(wit_rows, lambda r: r["arm"] == "eps0.15")
    for arm in ("no_reval", "no_lineage", "no_candidate"):
        a = nat_flow_r8_generic(ab_rows, lambda r: r["arm"] == arm)
        d = [a[f] - full[f] for f in FLOWS if f in a and f in full]
        if not d:
            continue
        out[f"M7_r8_{arm}_vs_full"] = {
            "mean_delta": round(statistics.mean(d), 3), "ci": boot_ci(d),
            "p": sign_flip_p(d), "n_units": len(d)}
    return out


# ---------------- M8：baseline vs ungov / witness（(seed, flow) 配对） ----------------

def analyze_baselines(bl_rows, loop_rows, wit_rows):
    out = {}
    ungov = loop_units(loop_rows, lambda r: r["feedback"] == "resolution"
                       and r["variant"] == "ungov")
    wit = loop_units(wit_rows, lambda r: r["feedback"] == "resolution"
                     and r["budget"] is None)
    for var in ("selfrefine", "debate", "cove"):
        b = loop_units(bl_rows, lambda r: r["variant"] == var)
        if not b:
            continue
        for name, other, sign in [(f"M8_{var}_vs_ungov", ungov, 1),
                                  (f"M8_witness_vs_{var}", wit, -1)]:
            d = (paired(b, other) if sign == 1 else paired(other, b))
            out[name] = {
                "mean_delta": round(statistics.mean(d), 3), "ci": boot_ci(d),
                "p": sign_flip_p(d), "n_units": len(d)}
    return out


# ---------------- veto：final vs proposal 按 flow 配对 ----------------

def analyze_veto(rows):
    out = {}
    for bank, var in [("st", "harsh"), ("st", "neutral")]:
        sel = [r for r in rows if r["bank"] == bank and r["variant"] == var]
        if not sel:
            continue
        per_p, per_f = defaultdict(list), defaultdict(list)
        for r in sel:
            for e in r["episodes"]:
                per_p[e["proc"]].append(e["proposal_correct"])
                per_f[e["proc"]].append(e["final_correct"])
        d = [sum(per_f[f]) / len(per_f[f]) - sum(per_p[f]) / len(per_p[f])
             for f in FLOWS]
        out[f"veto_{bank}_{var}_final_vs_proposal"] = {
            "mean_delta": round(statistics.mean(d), 3), "ci": boot_ci(d),
            "p": sign_flip_p(d), "n_units": 12}
    return out


def main():
    result = {
        "E_A": analyze_ea(load("credential.jsonl")),
        "E_B_E_C": analyze_loops(load("loop.jsonl"), load("witness_loop.jsonl")),
        "M4_natural": analyze_natural(load("witness_natural.jsonl"),
                                      load("natural_control.jsonl")),
        "M6_natural_verdict": analyze_natural_verdict(
            load("natural_verdict.jsonl"), load("natural_control.jsonl"),
            load("witness_natural.jsonl")),
        "M7_ablation": analyze_ablation(load("natural_ablation.jsonl"),
                                        load("witness_natural.jsonl")),
        "M8_baselines": analyze_baselines(
            load("baseline_loop.jsonl"), load("loop.jsonl"),
            load("witness_loop.jsonl")),
        "veto": analyze_veto(load("veto.jsonl")),
    }
    out = ROOT / "results" / "stats_merged.json"
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False),
                   encoding="utf-8")
    for section, comps in result.items():
        print(f"=== {section} ===")
        for name, v in comps.items():
            print(f"  {name:40s} d={v['mean_delta']:+.3f} "
                  f"CI={v['ci']} p={v['p']} (n={v['n_units']})")
    print(f"\nsaved -> {out}")


if __name__ == "__main__":
    main()
