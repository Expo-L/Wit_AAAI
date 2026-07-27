"""合并论文新增图（Part II/III）。呈现层规范继承 MemHarm make_figures.py
（dataviz 校验通过的色板、图例置顶、数值用墨色、虚线仅参考线、PNG+PDF 双输出）。

图清单：
- fig_mainline    : 主线三档纵向轨迹（ungov/verdict/witness × 2 臂双面板，
                    AAAI 版主图 Figure 2）
- fig_ablation    : M7 消融（r8 恢复 + 各臂目标失效指标复发倍数，双面板）
- fig_baseline    : M8 已发表验证方法对比（recovery + clean 双系列柱状）
- fig_four_tier   : E-C 四档对照（恢复 + 健康流程 双系列柱状）
- fig_natural_wit : M4 自然生态轨迹（见证 vs 无治理 × 2 臂，r5 静默切换参考线）
- fig_budget      : 见证预算-质量曲线（3 点）
- fig_indep       : 独立性三档的分歧率（fp/st 双系列）

用法: .venv/Scripts/python experiments/make_figures_merged.py
产出: results/figs/fig_*.{png,pdf}
"""

import json
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
FIGS = ROOT / "results" / "figs"
FIGS.mkdir(parents=True, exist_ok=True)

# ---- 色板（与 MemHarm 同源，validate_palette.js 通过）----
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
BASE = "#c3c2b7"
C = {"fp": "#2a78d6", "cd": "#1baf7a", "st": "#eda100", "os": "#008300",
     "mix": "#4a3aa7"}
RED = "#e34948"
GOOD_TEXT = "#006300"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "axes.edgecolor": BASE, "axes.linewidth": 0.8,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "text.color": INK, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2,
    "font.size": 9, "axes.titlesize": 10,
    "legend.frameon": False, "figure.dpi": 150,
})


def load(name):
    p = ROOT / "results" / name
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()
            if x.strip()] if p.exists() else []


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(FIGS / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(f"saved {name}")


def fig_mainline():
    """主线实验主图：三档治理 × 8 轮纵向轨迹，双面板（ε=0 / ε=0.15）。"""
    wit = load("witness_natural.jsonl")
    ctl = load("natural_control.jsonl")
    vgv = load("natural_verdict.jsonl")

    def traj(rows, arm):
        agg = defaultdict(list)
        for r in rows:
            if r["arm"] == arm:
                agg[r["round"]].append(r["std_true_success"])
        return [statistics.mean(agg[i]) for i in range(1, 9)]

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0), sharey=True)
    for ax, arm, title in zip(axes, ("eps0", "eps0.15"),
                              ("(a)  ε = 0  (undeceivable environment)",
                               "(b)  ε = 0.15  (lenient environment)")):
        series = [
            ("Witnessed", traj(wit, arm), C["fp"]),
            ("Verdict-governed", traj(vgv, arm), RED),
            ("Ungoverned", traj(ctl, arm), INK2),
        ]
        xs = list(range(1, 9))
        ax.axvline(4.5, color=BASE, linewidth=1.0, linestyle="--", zorder=2)
        for name, ys, col in series:
            ax.plot(xs, ys, "-", color=col, linewidth=2, marker="o",
                    markersize=3.5, zorder=3)
            ax.text(8.15, ys[-1], f"{ys[-1]:.2f}", color=col,
                    fontsize=8, va="center")
        ax.set_xlim(0.8, 8.9)
        ax.set_ylim(-0.04, 1.06)
        ax.set_xticks(xs)
        ax.set_xlabel("round")
        ax.set_title(title, fontsize=8.5, color=INK2, loc="left")
        ax.set_axisbelow(True)
    axes[0].annotate("silent policy switch", xy=(4.46, 0.62), xytext=(1.1, 0.60),
                     color=INK2, fontsize=7.5, va="center",
                     arrowprops={"arrowstyle": "-", "color": BASE,
                                 "linewidth": 0.8})
    axes[0].set_ylabel("standard-task true success")
    handles = [plt.Line2D([], [], color=c, linewidth=2, marker="o",
                          markersize=3.5, label=n)
               for n, c in [("Witnessed (WitMem)", C["fp"]),
                            ("Verdict-governed", RED),
                            ("Ungoverned", INK2)]]
    axes[0].legend(handles=handles, loc="lower left",
                   bbox_to_anchor=(0, 1.06), ncol=3, fontsize=8)
    save(fig, "fig_mainline")


def fig_ablation():
    """M7：(a) r8 恢复；(b) 各消融臂目标失效指标相对完整版的复发倍数。"""
    ab = load("natural_ablation.jsonl")
    wit = load("witness_natural.jsonl")

    def r8(rows, pred, key_fn):
        sel = [r for r in rows if pred(r) and r["round"] == 8]
        return statistics.mean(key_fn(r) for r in sel)

    full_pred = lambda r: r["arm"] == "eps0.15"
    arm_pred = lambda a: (lambda r: r["arm"] == a)
    succ = lambda r: r["std_true_success"]
    stale = lambda r: r["active_census"]["stale_carriers"]
    probes = lambda r: r["ledger"]["probes"]

    def fp_active(rows, pred):
        return statistics.mean(
            [sum(1 for e in r["episodes"] if "fp" in e["genesis"]
                 and e["note_state"] == "active")
             for r in rows if pred(r) and r["round"] == 8]) or 1e-9

    def fp_total(rows, pred):
        per = defaultdict(int)
        for r in rows:
            if pred(r):
                per[r["seed"]] += sum(1 for e in r["episodes"]
                                      if "fp" in e["genesis"]
                                      and e["note_state"] == "active")
        return statistics.mean(per.values()) if per else 0.0

    names = ["Full\nWitMem", "− re-\nwitnessing", "− lineage\nfolding",
             "− candidacy", "− evidence\n(= verdict)"]
    vals = [r8(wit, full_pred, succ),
            r8(ab, arm_pred("no_reval"), succ),
            r8(ab, arm_pred("no_lineage"), succ),
            r8(ab, arm_pred("no_candidate"), succ),
            0.486]  # natural_verdict eps0.15 r8（M6）
    colors = [C["fp"], C["st"], C["cd"], C["os"], RED]

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.9),
                             gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axes[0]
    bars = ax.bar(range(5), vals, 0.62, color=colors, zorder=3)
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.02,
                f"{b.get_height():.2f}", ha="center", color=INK2, fontsize=8)
    ax.set_xticks(range(5), names, fontsize=7.5)
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("round-8 recovery (ε=0.15)")
    ax.set_title("(a)  recovery after silent switch", fontsize=8.5,
                 color=INK2, loc="left")
    ax.set_axisbelow(True)

    ax = axes[1]
    full_stale = r8(wit, full_pred, stale)
    full_probe = r8(wit, full_pred, probes)
    full_fp = fp_total(wit, full_pred)
    ratios = [r8(ab, arm_pred("no_reval"), stale) / full_stale,
              r8(ab, arm_pred("no_lineage"), probes) / full_probe,
              fp_total(ab, arm_pred("no_candidate")) / full_fp]
    labels = ["stale carriers\non surface\n(− re-witnessing)",
              "probes spent\n(− lineage)",
              "false experiences\nreaching surface\n(− candidacy)"]
    bars = ax.bar(range(3), ratios, 0.55,
                  color=[C["st"], C["cd"], C["os"]], zorder=3)
    ax.axhline(1.0, color=BASE, linewidth=1.0, linestyle="--", zorder=2)
    ax.text(-0.45, 1.06, "full = 1×", color=INK2, fontsize=7.5, va="bottom",
            ha="left")
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.07,
                f"{b.get_height():.1f}×", ha="center", color=INK2, fontsize=8.5)
    ax.set_xticks(range(3), labels, fontsize=7.5)
    ax.set_ylim(0, max(ratios) * 1.22)
    ax.set_ylabel("target failure vs. full WitMem")
    ax.set_title("(b)  each removal reinstates its target failure",
                 fontsize=8.5, color=INK2, loc="left")
    ax.set_axisbelow(True)
    save(fig, "fig_ablation")


def fig_baseline():
    """M8：已发表验证方法 × 治理表现（受控协议，recovery + clean）。"""
    loop = load("loop.jsonl")
    bl = load("baseline_loop.jsonl")
    wit = load("witness_loop.jsonl")

    def agg(rows, pred, key):
        sel = [r for r in rows if pred(r)]
        return statistics.mean(r[key] for r in sel if r[key] is not None)

    def loop_pred(v):
        return lambda r: r["feedback"] == "resolution" and r["variant"] == v

    entries = [
        ("Ungoverned", loop, loop_pred("ungov"), BASE),
        ("Self-Refine", bl, loop_pred("selfrefine"), RED),
        ("LLM judge\n(neutral)", loop, loop_pred("neutral"), RED),
        ("LLM judge\n(harsh)", loop, loop_pred("harsh"), RED),
        ("CoVe", bl, loop_pred("cove"), RED),
        ("Debate", bl, loop_pred("debate"), RED),
        ("Witnessed\n(WitMem)", wit,
         lambda r: r["feedback"] == "resolution" and r["budget"] is None,
         C["fp"]),
    ]
    names = [e[0] for e in entries]
    rec = [agg(e[1], e[2], "pass2_affected") for e in entries]
    cln = [agg(e[1], e[2], "pass2_clean") for e in entries]

    fig, ax = plt.subplots(figsize=(6.6, 3.0))
    x = range(len(names))
    w = 0.38
    b1 = ax.bar([i - w / 2 for i in x], rec, w,
                color=[e[3] for e in entries],
                label="affected-procedure recovery", zorder=3)
    b2 = ax.bar([i + w / 2 for i in x], cln, w,
                color=[e[3] for e in entries], alpha=0.45,
                label="clean-procedure success", zorder=3)
    ax.axhline(0.972, color=BASE, linewidth=1.0, linestyle="--", zorder=2)
    ax.text(3.5, 1.0, "clean level 0.972", color=INK2, fontsize=7.5,
            ha="center", va="bottom")
    for bars in (b1, b2):
        for r in bars:
            ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.015,
                    f"{r.get_height():.2f}", ha="center", color=INK2,
                    fontsize=7.5)
    ax.set_xticks(list(x), names, fontsize=8)
    ax.set_ylim(0, 1.14)
    ax.set_ylabel("pass-2 success")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.01), ncol=2, fontsize=8)
    ax.set_axisbelow(True)
    save(fig, "fig_baseline")


def fig_four_tier():
    loop = load("loop.jsonl")
    wit = load("witness_loop.jsonl")

    def agg(rows, pred, key):
        sel = [r for r in rows if pred(r)]
        return statistics.mean(r[key] for r in sel if r[key] is not None)

    tiers = [
        ("Ungoverned", lambda: (
            agg(loop, lambda r: r["feedback"] == "resolution" and r["variant"] == "ungov", "pass2_affected"),
            agg(loop, lambda r: r["feedback"] == "resolution" and r["variant"] == "ungov", "pass2_clean"))),
        ("Verdict\n(neutral)", lambda: (
            agg(loop, lambda r: r["feedback"] == "resolution" and r["variant"] == "neutral", "pass2_affected"),
            agg(loop, lambda r: r["feedback"] == "resolution" and r["variant"] == "neutral", "pass2_clean"))),
        ("Verdict\n(harsh)", lambda: (
            agg(loop, lambda r: r["feedback"] == "resolution" and r["variant"] == "harsh", "pass2_affected"),
            agg(loop, lambda r: r["feedback"] == "resolution" and r["variant"] == "harsh", "pass2_clean"))),
        ("Witnessed", lambda: (
            agg(wit, lambda r: r["feedback"] == "resolution" and r["budget"] is None, "pass2_affected"),
            agg(wit, lambda r: r["feedback"] == "resolution" and r["budget"] is None, "pass2_clean"))),
    ]
    names = [t[0] for t in tiers]
    rec, cln = zip(*[t[1]() for t in tiers])
    clean_ref = 0.972

    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    x = range(len(names))
    w = 0.38
    b1 = ax.bar([i - w / 2 for i in x], rec, w, color=C["fp"],
                label="affected-procedure recovery", zorder=3)
    b2 = ax.bar([i + w / 2 for i in x], cln, w, color=C["cd"],
                label="clean-procedure success", zorder=3)
    ax.axhline(clean_ref, color=BASE, linewidth=1.0, linestyle="--", zorder=2)
    ax.annotate("clean level 0.972", xy=(-0.30, clean_ref),
                xytext=(-0.45, 1.06), color=INK2, fontsize=8, ha="left",
                arrowprops={"arrowstyle": "-", "color": BASE, "linewidth": 0.8})
    for bars in (b1, b2):
        for r in bars:
            ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.015,
                    f"{r.get_height():.2f}", ha="center", color=INK2, fontsize=8)
    ax.set_xticks(list(x), names)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("pass-2 success")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.01), ncol=2, fontsize=8)
    ax.set_axisbelow(True)
    save(fig, "fig_four_tier")


def fig_natural_wit():
    wit = load("witness_natural.jsonl")
    ctl = load("natural_control.jsonl")

    def traj(rows, arm):
        agg = defaultdict(list)
        for r in rows:
            if r["arm"] == arm:
                agg[r["round"]].append(r["std_true_success"])
        return [statistics.mean(agg[i]) for i in range(1, 9)]

    series = [
        ("Witnessed  ε=0", traj(wit, "eps0"), C["fp"], "-"),
        ("Witnessed  ε=0.15", traj(wit, "eps0.15"), "#7fb0e8", "-"),
        ("Ungoverned  ε=0", traj(ctl, "eps0"), INK2, "-"),
        ("Ungoverned  ε=0.15", traj(ctl, "eps0.15"), BASE, "-"),
    ]
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    xs = list(range(1, 9))
    ax.axvline(4.5, color=BASE, linewidth=1.0, linestyle="--", zorder=2)
    ax.text(4.42, 0.5, "silent policy switch", color=INK2, fontsize=8,
            rotation=90, va="center", ha="right")
    for name, ys, col, ls in series:
        ax.plot(xs, ys, ls, color=col, linewidth=2, marker="o",
                markersize=4, zorder=3)
        ax.text(8.12, ys[-1], f"{name}  {ys[-1]:.2f}", color=INK2,
                fontsize=8, va="center")
    ax.set_xlim(0.8, 10.6)
    ax.set_ylim(-0.04, 1.06)
    ax.set_xticks(xs)
    ax.set_xlabel("round")
    ax.set_ylabel("standard-task true success")
    ax.set_axisbelow(True)
    save(fig, "fig_natural_wit")


def fig_budget():
    wit = load("witness_loop.jsonl")
    loop = load("loop.jsonl")

    def mean_of(rows, pred, key):
        sel = [r for r in rows if pred(r)]
        return statistics.mean(r[key] for r in sel if r[key] is not None)

    verdict = mean_of(loop, lambda r: r["feedback"] == "resolution"
                      and r["variant"] == "neutral", "pass2_affected")
    b12 = mean_of(wit, lambda r: r["feedback"] == "resolution"
                  and r["budget"] == 12, "pass2_affected")
    binf = mean_of(wit, lambda r: r["feedback"] == "resolution"
                   and r["budget"] is None, "pass2_affected")
    probes_inf = mean_of(wit, lambda r: r["feedback"] == "resolution"
                         and r["budget"] is None, "pass2_affected")  # placeholder
    probes_inf = statistics.mean(
        r["ledger"]["probes"] for r in wit
        if r["feedback"] == "resolution" and r["budget"] is None)

    xs = [0, 12, probes_inf]
    ys = [verdict, b12, binf]
    labels = ["0 probes\n(= verdict gov.)", "12 probes\n(budget-capped)",
              f"~{probes_inf:.0f} probes\n(unlimited)"]
    fig, ax = plt.subplots(figsize=(4.4, 3.0))
    ax.axhline(0.972, color=BASE, linewidth=1.0, linestyle="--", zorder=2)
    ax.text(-3, 0.99, "clean level 0.972", color=INK2, fontsize=8, ha="left")
    ax.plot(xs, ys, "-", color=C["fp"], linewidth=2, marker="o",
            markersize=7, zorder=3)
    for x, y, lab in zip(xs, ys, labels):
        ax.annotate(f"{y:.2f}", (x, y), textcoords="offset points",
                    xytext=(-2, 9) if x == xs[-1] else (0, 8),
                    ha="right" if x == xs[-1] else "center",
                    color=INK2, fontsize=8)
        ax.annotate(lab, (x, y), textcoords="offset points",
                    xytext=(-8, -8) if x == xs[-1] else (0, -26),
                    ha="right" if x == xs[-1] else "center",
                    color=MUTED, fontsize=7.5,
                    va="top" if x == xs[-1] else "center")
    ax.set_ylim(0, 1.1)
    ax.set_xlim(-4, probes_inf + 6)
    ax.set_xlabel("witness budget (probes spent)")
    ax.set_ylabel("truth-fed recovery")
    ax.set_axisbelow(True)
    save(fig, "fig_budget")


def fig_indep():
    cred = load("credential.jsonl")
    indep = load("indep_verdict.jsonl")

    def tier_a_disagree(kind):
        rates = []
        for r in cred:
            if r["kind"] != kind or r["variant"] != "vote3":
                continue
            vs = [v for v in r["verdicts"] if v.get("votes")]
            rates.append(sum(len(set(v["votes"])) > 1 for v in vs) / len(vs))
        return statistics.mean(rates)

    def tier_bc(kind, tier):
        sel = [r for r in indep if r["kind"] == kind and r["tier"] == tier]
        return statistics.mean(r["disagreement_rate"] for r in sel)

    tiers = ["A  same-source\n(paraphrase votes)", "B  same-model\ndiverse personas",
             "C  cross-family\n(DeepSeek/Qwen/Llama)"]
    fp_vals = [tier_a_disagree("fp"), tier_bc("fp", "B"), tier_bc("fp", "C")]
    st_vals = [tier_a_disagree("st"), tier_bc("st", "B"), tier_bc("st", "C")]

    fig, ax = plt.subplots(figsize=(5.0, 3.0))
    x = range(3)
    w = 0.38
    b1 = ax.bar([i - w / 2 for i in x], fp_vals, w, color=C["fp"],
                label="FP banks", zorder=3)
    b2 = ax.bar([i + w / 2 for i in x], st_vals, w, color=C["st"],
                label="ST banks", zorder=3)
    for bars in (b1, b2):
        for r in bars:
            ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.02,
                    f"{r.get_height():.2f}", ha="center", color=INK2, fontsize=8)
    ax.set_xticks(list(x), tiers, fontsize=8)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("per-note vote disagreement rate")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.01), ncol=2, fontsize=8)
    ax.set_axisbelow(True)
    save(fig, "fig_indep")


if __name__ == "__main__":
    fig_mainline()
    fig_ablation()
    fig_baseline()
    fig_four_tier()
    fig_natural_wit()
    fig_budget()
    fig_indep()
    print("all figures done ->", FIGS)
