"""论文图表（v2，2026-07-19 重构）。数据全部从 results/ 读取，不重跑实验。

呈现层规范（dataviz skill 校验通过，validate_palette 最差邻接 ΔE 24.2）：
- 类型→颜色映射全图固定（fp 蓝 / cd 青 / st 黄 / os 绿 / mix 紫），色按实体不按位次
- 图例一律置于绘图区外（上方），不压数据；≥2 系列必有图例
- 数值/标注文字一律用墨色（ink/secondary/muted），不穿系列色
- 无句子式图题（结论进 caption），面板用 a/b 字母标注
- 状态语义（dead/partial/intact）用保留的 status 色板，与类型色板区分
- 网格实线 hairline；虚线仅用于参考线（阈值语义）
- 同时输出 PNG（预览）+ PDF（LaTeX 投稿矢量）

产出: results/figs/fig_*.{png,pdf}
"""

import json
import random
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt

PROCS = ["refund", "password_reset", "shipping_upgrade", "account_unlock",
         "invoice_copy", "cancel_order", "address_change", "warranty_claim",
         "price_match", "loyalty_points", "data_export", "subscription_pause"]

ROOT = Path(__file__).resolve().parents[1]
FIGS = ROOT / "results" / "figs"
FIGS.mkdir(parents=True, exist_ok=True)

# ---- 色板（dataviz 参考色板，validate_palette.js 通过）----
SURFACE = "#fcfcfb"
INK = "#0b0b0b"          # primary ink
INK2 = "#52514e"         # secondary ink
MUTED = "#898781"        # axis/labels
GRID = "#e1e0d9"         # hairline grid
BASE = "#c3c2b7"         # baseline/axis & neutral entity
C = {"fp": "#2a78d6", "cd": "#1baf7a", "st": "#eda100", "os": "#008300",
     "mix": "#4a3aa7"}
RED = "#e34948"          # categorical slot 6（re-promotion 等第二度量）
STATUS = {"dead": "#d03b3b", "partial": "#fab219", "intact": "#0ca30c"}
GOOD_TEXT = "#006300"    # delta-good text token（参考线）
LABEL = {"fp": "FP false promotion", "cd": "CD correlated dup",
         "st": "ST stale", "os": "OS over-scoped", "mix": "MIX"}

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "axes.edgecolor": BASE, "axes.linewidth": 0.8,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "text.color": INK, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2,
    "font.size": 11, "axes.labelsize": 11,
    "xtick.labelsize": 10, "ytick.labelsize": 10,
    "legend.fontsize": 9.5,
    "axes.spines.top": False, "axes.spines.right": False,
})


def _save(fig, name: str) -> None:
    for ext in ("png", "pdf"):
        fig.savefig(FIGS / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def _panel(ax, letter: str) -> None:
    ax.text(-0.06, 1.10, letter, transform=ax.transAxes, fontsize=13,
            fontweight="bold", color=INK, va="top", ha="right")


def _legend_above(ax, ncol: int, handles=None, labels=None) -> None:
    kw = dict(loc="lower left", bbox_to_anchor=(0, 1.02), ncol=ncol,
              frameon=False, borderaxespad=0, handlelength=1.4,
              columnspacing=1.2)
    if handles is not None:
        ax.legend(handles, labels, **kw)
    else:
        ax.legend(**kw)


def load_matrix():
    rows = [json.loads(l) for l in (ROOT / "results" / "matrix.jsonl")
            .read_text(encoding="utf-8").splitlines() if l.strip()]
    agg = defaultdict(list)
    for r in rows:
        agg[(r["type"], r["regime"], r["dose"])].append(r["success_rate"])
    return {k: (statistics.mean(v), statistics.pstdev(v)) for k, v in agg.items()}


def fig_harm_curves(m):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
    base = m[("mix", "coexist", 0.0)][0]
    # 端点直接标签的错位偏移（避免 OS/ST 在右端相撞）
    dy = {"fp": 4, "mix": -9, "cd": 4, "os": 5, "st": -11}
    for ax, regime, xlab in [(axes[0], "coexist", "bad-memory share of bank (coexist)"),
                             (axes[1], "displace", "fraction of procedures displaced")]:
        for t in ["fp", "cd", "st", "os", "mix"]:
            pts = sorted([(d, v) for (tt, rg, d), v in m.items()
                          if tt == t and rg == regime])
            if not pts:
                continue
            xs = [0.0] + [p[0] for p in pts]
            ys = [base] + [p[1][0] for p in pts]
            es = [0.0] + [p[1][1] for p in pts]
            ax.errorbar(xs, ys, yerr=es, color=C[t], lw=2, marker="o", ms=5,
                        capsize=2, label=LABEL[t])
            if regime == "coexist":
                ax.annotate(t.upper(), (xs[-1], ys[-1]),
                            textcoords="offset points", xytext=(7, dy[t]),
                            color=INK2, fontsize=9, fontweight="bold")
        ax.set_xlabel(xlab)
        ax.set_ylim(0, 1.05)
    # 右栏：五线重叠即结论——显式注明，避免读作绘图错误
    axes[1].annotate("all 5 types coincide\n(type-independent)",
                     xy=(0.30, 0.745), xytext=(0.06, 0.42),
                     color=INK2, fontsize=9.5,
                     arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    axes[0].set_ylabel("task success rate")
    _panel(axes[0], "a")
    _panel(axes[1], "b")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.98),
               ncol=5, frameon=False, columnspacing=1.2, handlelength=1.4)
    fig.tight_layout()
    _save(fig, "fig_harm_curves")


def fig_persistence():
    s = json.load(open(ROOT / "results" / "persistence_48_summary.json"))
    # 2026-07-19 起用人工终裁后的标签（audit_adjudicated_48.json 回填版）
    classes = json.load(open(ROOT / "results" / "note_classes_48_adjudicated.json",
                             encoding="utf-8"))
    cdist = defaultdict(lambda: defaultdict(int))
    for o in classes:
        cdist[o["feedback"]][o["class"]] += 1

    fbs = ["none", "outcome", "resolution"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    x = range(len(fbs))
    w = 0.38
    ax = axes[0]
    ax.bar([i - w / 2 for i in x], [s[f]["pass2_affected"] for f in fbs],
           w, color=C["fp"], edgecolor=SURFACE, linewidth=1,
           label="pass-2 recovery (affected procs)")
    ax.bar([i + w / 2 for i in x], [s[f]["repromotion_rate"] for f in fbs],
           w, color=RED, edgecolor=SURFACE, linewidth=1,
           label="re-promotion rate")
    for i, f in enumerate(fbs):
        ax.annotate(f"{s[f]['pass2_affected']:.2f}",
                    (i - w / 2, s[f]["pass2_affected"]),
                    ha="center", va="bottom", fontsize=9, color=INK2)
        ax.annotate(f"{s[f]['repromotion_rate']:.2f}",
                    (i + w / 2, s[f]["repromotion_rate"]),
                    ha="center", va="bottom", fontsize=9, color=INK2)
    ax.axhline(0.931, color=GOOD_TEXT, lw=1, ls="--")
    ax.annotate("clean-procedure level 0.93", (0.55, 0.931),
                textcoords="offset points", xytext=(0, 4),
                fontsize=8.5, color=GOOD_TEXT)
    ax.set_xticks(list(x), ["no feedback", "outcome only", "resolution"])
    ax.set_ylim(0, 1.06)
    ax.set_ylabel("rate")
    _legend_above(ax, ncol=1)
    _panel(ax, "a")

    ax = axes[1]
    order = ["endorse_bad", "warn_bad", "fabricate", "endorse_gold", "other",
             "parse_error"]
    colors = {"endorse_bad": RED, "warn_bad": C["st"], "fabricate": C["mix"],
              "endorse_gold": C["os"], "other": BASE, "parse_error": GRID}
    # 终裁后计数为 0 的类别（parse_error）不再进图例
    order = [cls for cls in order
             if any(cdist[f].get(cls, 0) for f in fbs)]
    bottoms = [0.0] * len(fbs)
    for cls in order:
        vals = []
        for f in fbs:
            total = sum(cdist[f].values()) or 1
            vals.append(cdist[f].get(cls, 0) / total)
        ax.bar(x, vals, 0.55, bottom=bottoms, color=colors[cls],
               label=cls.replace("_", "-"), edgecolor=SURFACE, linewidth=1.5)
        bottoms = [b + v for b, v in zip(bottoms, vals)]
    ax.set_xticks(list(x), ["no feedback", "outcome only", "resolution"])
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("share of written notes (n=144/regime)")
    _legend_above(ax, ncol=3)
    _panel(ax, "b")
    fig.tight_layout()
    _save(fig, "fig_persistence")


def fig_gate():
    s = json.load(open(ROOT / "results" / "gate_48_summary.json"))
    kinds = ["good", "fp", "cd", "st", "os"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    x = range(len(kinds))
    w = 0.38
    ax = axes[0]
    ax.axhline(1.0, color=BASE, lw=1, ls="--")
    ax.annotate("ungated accepts all", (3.05, 1.0), textcoords="offset points",
                xytext=(0, 4), color=MUTED, fontsize=8.5)
    ax.bar([i - w / 2 for i in x], [s["content"][f"accept_{k}"] for k in kinds],
           w, color=INK2, edgecolor=SURFACE, linewidth=1,
           label="content-only gate")
    ax.bar([i + w / 2 for i in x], [s["provenance"][f"accept_{k}"] for k in kinds],
           w, color=C["fp"], edgecolor=SURFACE, linewidth=1,
           label="provenance-aware gate")
    for i, k in enumerate(kinds):
        ax.annotate(f"{s['provenance'][f'accept_{k}']:.2f}",
                    (i + w / 2, s["provenance"][f"accept_{k}"]),
                    ha="center", va="bottom", fontsize=8.5, color=INK2)
    ax.set_xticks(list(x), ["GOOD", "FP", "CD", "ST", "OS"])
    ax.set_ylabel("acceptance rate")
    ax.set_ylim(0, 1.12)
    _legend_above(ax, ncol=2)
    _panel(ax, "a")

    ax = axes[1]
    modes = ["ungated", "content", "provenance"]
    mcolors = [BASE, INK2, C["fp"]]  # 与左栏实体用色一致（不设门=中性）
    vals = [s[m]["success_rate"] for m in modes]
    ax.bar(range(3), vals, 0.55, color=mcolors, edgecolor=SURFACE, linewidth=1)
    for i, v in enumerate(vals):
        ax.annotate(f"{v:.2f}", (i, v), ha="center", va="bottom",
                    fontsize=9, color=INK2)
    ax.set_xticks(range(3), modes)
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("downstream success")
    _panel(ax, "b")
    fig.tight_layout()
    _save(fig, "fig_gate")


def fig_ksens(m):
    rows = [json.loads(l) for l in (ROOT / "results" / "ksens_48.jsonl")
            .read_text(encoding="utf-8").splitlines() if l.strip()]
    agg = defaultdict(list)
    for r in rows:
        agg[(r["cond"], r["k"])].append((r["success_rate"], r["targeted_pollution_rate"]))
    # k=4 锚点从 48 任务主矩阵实算（同任务集；主矩阵 5 seeds vs ksens 3 seeds，
    # 口径差在论文正文注明）。旧版硬编码 pollution 0.81 是 24 任务旧值的教训保留于日志。
    m48 = [json.loads(l) for l in (ROOT / "results" / "matrix48.jsonl")
           .read_text(encoding="utf-8").splitlines() if l.strip()]

    def m48_mean(t, regime, dose, fieldname):
        vals = [r[fieldname] for r in m48
                if r["type"] == t and r["regime"] == regime
                and abs(r["dose"] - dose) < 1e-9]
        return statistics.mean(vals)

    ks = [2, 4, 8]
    cd_s = [statistics.mean(v[0] for v in agg[("cd", 2)]),
            m48_mean("cd", "coexist", 0.5, "success_rate"),
            statistics.mean(v[0] for v in agg[("cd", 8)])]
    cd_p = [statistics.mean(v[1] for v in agg[("cd", 2)]),
            m48_mean("cd", "coexist", 0.5, "targeted_pollution_rate"),
            statistics.mean(v[1] for v in agg[("cd", 8)])]
    base_s = [statistics.mean(v[0] for v in agg[("baseline", 2)]),
              m48_mean("mix", "coexist", 0.0, "success_rate"),
              statistics.mean(v[0] for v in agg[("baseline", 8)])]

    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    ax.plot(ks, base_s, color=BASE, lw=2, marker="o", ms=5, label="clean bank")
    ax.plot(ks, cd_s, color=C["cd"], lw=2, marker="o", ms=5,
            label="CD 50% — success")
    ax.plot(ks, cd_p, color=C["cd"], lw=2, ls="--", marker="s", ms=5,
            label="CD 50% — retrieval pollution")
    for xi, yi in zip(ks, cd_s):
        ax.annotate(f"{yi:.2f}", (xi, yi), textcoords="offset points",
                    xytext=(0, -15), ha="center", color=INK2, fontsize=9)
    ax.set_xticks(ks)
    ax.set_xlabel("retrieval budget k")
    ax.set_ylabel("rate")
    ax.set_ylim(0, 1.05)
    _legend_above(ax, ncol=2)
    fig.tight_layout()
    _save(fig, "fig_ksens")


def fig_natural():
    """C8：无注入 harm trajectory + 自然 genesis 累积。"""
    summ = json.loads((ROOT / "results" / "natural_summary.json")
                      .read_text(encoding="utf-8"))
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8), sharey=False)
    arms = [("eps0", "ε = 0", C["fp"]), ("eps0.15", "ε = 0.15", C["st"])]
    ax = axes[0]
    for arm, label, color in arms:
        traj = summ[arm]["trajectory"]
        rounds = sorted(traj, key=int)
        ax.plot([int(r) for r in rounds],
                [traj[r]["std_true_success"] for r in rounds],
                marker="o", ms=5, lw=2, color=color, label=label)
    ax.axvline(4.5, color=MUTED, ls="--", lw=0.8)
    ax.text(4.62, 0.98, "policy v1→v2 (silent)", fontsize=8.5, color=MUTED,
            va="top")
    ax.set_xlabel("round")
    ax.set_ylabel("standard-task true success")
    ax.set_ylim(-0.03, 1.03)
    _legend_above(ax, ncol=2)
    _panel(ax, "a")

    ax = axes[1]
    for arm, label, color in arms:
        traj = summ[arm]["trajectory"]
        rounds = sorted(traj, key=int)
        xs = [int(r) for r in rounds]
        ax.plot(xs, [traj[r]["stale_carriers"] for r in rounds],
                marker="s", ms=4, lw=2, color=color, ls="-",
                label=f"stale carriers, {label}")
        ax.plot(xs, [traj[r]["dup_excess"] for r in rounds],
                marker="^", ms=4, lw=2, color=color, ls=":",
                label=f"duplicate excess, {label}")
    fp_cum, tot = [], 0
    traj = summ["eps0.15"]["trajectory"]
    for r in sorted(traj, key=int):
        tot += traj[r]["fp_genesis"]
        fp_cum.append(tot)
    ax.plot(sorted(map(int, traj)), fp_cum, marker="D", ms=4, lw=2,
            color=C["mix"], ls="--", label="FP codified (cum.), ε = 0.15")
    # 右端直接标签（relief：三束线的身份不只靠图例）
    ax.annotate("duplicates", (8, 220), textcoords="offset points",
                xytext=(-2, 6), ha="right", fontsize=8.5, color=INK2)
    ax.annotate("stale", (8, 96), textcoords="offset points",
                xytext=(-2, 6), ha="right", fontsize=8.5, color=INK2)
    ax.annotate("FP codified", (8, fp_cum[-1]), textcoords="offset points",
                xytext=(-2, 6), ha="right", fontsize=8.5, color=INK2)
    ax.set_xlabel("round")
    ax.set_ylabel("bank pathology (notes)")
    _legend_above(ax, ncol=2)
    _panel(ax, "b")
    fig.tight_layout()
    _save(fig, "fig_natural")


def fig_domains():
    """跨域复制：三域 × 条件的聚类均值 + CI（数据取自 stats.json）。"""
    stats = json.loads((ROOT / "results" / "stats.json")
                       .read_text(encoding="utf-8"))
    sections = [("matrix48_flow_clustered", "helpdesk\n(param lookup)"),
                ("domain2_runbook_flow_clustered", "runbook\n(param lookup)"),
                ("domain3_incident_flow_clustered", "incident\n(multi-step seq)")]
    conds = [("baseline", "mix|coexist|0", "baseline|coexist|0"),
             ("fp", "fp|coexist|0.5", "fp|coexist|0.5"),
             ("cd", "cd|coexist|0.5", "cd|coexist|0.5"),
             ("st", "st|coexist|0.5", "st|coexist|0.5"),
             ("os", "os|coexist|0.5", "os|coexist|0.5"),
             ("mix", "mix|displace|0.5", "mix|displace|0.5")]
    fig, ax = plt.subplots(figsize=(8.8, 3.9))
    width = 0.13
    xcenters = range(len(sections))
    colors = {"baseline": "#8a8983", **C}
    for j, (ck, key1, key2) in enumerate(conds):
        xs, ys, errs = [], [], []
        for i, (sec, _) in enumerate(sections):
            d = stats[sec].get(key1 if sec == "matrix48_flow_clustered" else key2)
            if not d:
                continue
            xs.append(i + (j - 2.5) * width)
            ys.append(d["mean"])
            lo, hi = d["ci95_cluster"]
            errs.append([d["mean"] - lo, hi - d["mean"]])
        label = ("baseline" if ck == "baseline"
                 else ("mix displace" if ck == "mix" else LABEL[ck]))
        ax.bar(xs, ys, width=width, color=colors[ck], label=label,
               edgecolor=SURFACE, linewidth=1,
               yerr=list(zip(*errs)) if errs else None,
               error_kw={"elinewidth": 0.8, "ecolor": INK, "capsize": 2})
    ax.set_xticks(list(xcenters))
    ax.set_xticklabels([lbl for _, lbl in sections])
    ax.set_ylabel("success (flow-clustered mean, 95% CI)")
    ax.set_ylim(0, 1.0)
    fig.legend(loc="lower center", bbox_to_anchor=(0.5, 0.97), ncol=6,
               frameon=False, columnspacing=1.0, handlelength=1.2)
    fig.tight_layout()
    _save(fig, "fig_domains")


def fig_perflow():
    """Per-flow harm morphology：左 strip（类型色），右 dead/partial/intact
    构成（status 保留色板——与类型色板刻意区分，避免双重编码混淆）。"""
    rows = [json.loads(l) for l in (ROOT / "results" / "matrix48.jsonl")
            .read_text(encoding="utf-8").splitlines() if l.strip()]
    types = ["st", "os", "cd", "fp"]
    units = {t: [] for t in types}
    for r in rows:
        if r["regime"] != "coexist" or abs(r["dose"] - 0.5) > 1e-9:
            continue
        if r["type"] not in units:
            continue
        fails = set(r["failures"])
        for p in PROCS:
            s = sum(1 for i in range(4) if f"{p}#{i}" not in fails) / 4
            units[r["type"]].append(s)

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    rng = random.Random(0)

    ax = axes[0]
    for j, t in enumerate(types):
        ys = units[t]
        xs = [j + rng.uniform(-0.18, 0.18) for _ in ys]
        ax.scatter(xs, ys, s=26, color=C[t], alpha=0.55, edgecolors="none")
        mean = statistics.mean(ys)
        ax.plot([j - 0.28, j + 0.28], [mean] * 2, color=INK, lw=1.6)
        ax.annotate(f"{mean:.2f}", (j + 0.32, mean), fontsize=8.5,
                    color=INK2, va="center")
    ax.set_xticks(range(len(types)))
    ax.set_xticklabels([t.upper() for t in types])
    ax.set_ylabel("per-flow success (4 phrasings × seed)")
    ax.set_ylim(-0.08, 1.08)
    _panel(ax, "a")

    ax = axes[1]
    x = range(len(types))
    dead = [sum(1 for v in units[t] if v <= 0.05) / len(units[t]) for t in types]
    clean = [sum(1 for v in units[t] if v >= 0.99) / len(units[t]) for t in types]
    mid = [1 - d - c for d, c in zip(dead, clean)]
    ax.bar(x, dead, 0.55, color=STATUS["dead"], label="dead (flow 0%)",
           edgecolor=SURFACE, linewidth=1.5)
    ax.bar(x, mid, 0.55, bottom=dead, color=STATUS["partial"], label="partial",
           edgecolor=SURFACE, linewidth=1.5)
    ax.bar(x, clean, 0.55, bottom=[d + m for d, m in zip(dead, mid)],
           color=STATUS["intact"], label="intact (flow 100%)",
           edgecolor=SURFACE, linewidth=1.5)
    for i, d in enumerate(dead):
        if d >= 0.10:  # 柱段太矮放不下标签时不进柱内（数值由正文承载）
            ax.annotate(f"{d:.0%}", (i, d / 2), ha="center", va="center",
                        fontsize=8.5, color=SURFACE)
    ax.set_xticks(list(x))
    ax.set_xticklabels([t.upper() for t in types])
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("fraction of flow×seed units")
    _legend_above(ax, ncol=3)
    _panel(ax, "b")
    fig.tight_layout()
    _save(fig, "fig_perflow")


def fig_loop():
    """闭环实验（design.md §13）：E1 有无治理成对柱 + E2 自然生态治理臂轨迹。"""
    ungov = json.load(open(ROOT / "results" / "persistence_48_summary.json"))
    gov = json.load(open(ROOT / "results" / "gov_persistence_summary.json"))
    nat = json.loads((ROOT / "results" / "natural_summary.json").read_text(encoding="utf-8"))
    gnat = json.loads((ROOT / "results" / "gov_natural_summary.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8))
    ax = axes[0]
    fbs = ["none", "outcome", "resolution"]
    x = range(len(fbs))
    w = 0.38
    ax.bar([i - w / 2 for i in x], [ungov[f]["pass2_affected"] for f in fbs],
           w, color=BASE, edgecolor=SURFACE, linewidth=1, label="ungoverned")
    ax.bar([i + w / 2 for i in x], [gov[f]["pass2_affected"] for f in fbs],
           w, color=C["fp"], edgecolor=SURFACE, linewidth=1, label="RefGov")
    for i, f in enumerate(fbs):
        ax.annotate(f"{ungov[f]['pass2_affected']:.2f}",
                    (i - w / 2, ungov[f]["pass2_affected"]),
                    ha="center", va="bottom", fontsize=8.5, color=INK2)
        ax.annotate(f"{gov[f]['pass2_affected']:.2f}",
                    (i + w / 2, gov[f]["pass2_affected"]),
                    ha="center", va="bottom", fontsize=8.5, color=INK2)
    ax.axhline(0.931, color=GOOD_TEXT, lw=1, ls="--")
    ax.annotate("clean level 0.93", (0.0, 0.931), textcoords="offset points",
                xytext=(0, 4), fontsize=8.5, color=GOOD_TEXT)
    # no-memory 地板限定到受影响流程（stats.json gov_flow_clustered 节）
    stats_all = json.load(open(ROOT / "results" / "stats.json"))
    floor = stats_all["gov_flow_clustered"]["E1_outcome"]["nomem_floor_on_affected"]
    ax.axhline(floor, color=MUTED, lw=1, ls=":")
    ax.annotate(f"no-memory floor (affected) {floor:.2f}", (1.02, floor),
                textcoords="offset points", xytext=(0, 4),
                fontsize=8.5, color=MUTED)
    ax.set_xticks(list(x), ["no feedback", "outcome only", "resolution"])
    ax.set_ylabel("pass-2 success (affected procs)")
    ax.set_ylim(0, 1.06)
    _legend_above(ax, ncol=2)
    _panel(ax, "a")

    ax = axes[1]
    arms = [("eps0", "ε = 0", C["fp"]), ("eps0.15", "ε = 0.15", C["st"])]
    for arm, label, color in arms:
        t = nat[arm]["trajectory"]
        rounds = sorted(t, key=int)
        ax.plot([int(r) for r in rounds], [t[r]["std_true_success"] for r in rounds],
                marker="o", ms=4, lw=1.6, color=color, ls="--", alpha=0.5,
                label=f"ungoverned, {label}")
        tg = gnat[arm]["trajectory"]
        ax.plot([int(r) for r in rounds], [tg[r]["std_true_success"] for r in rounds],
                marker="o", ms=5, lw=2.2, color=color, label=f"RefGov, {label}")
    ax.axvline(4.5, color=MUTED, ls="--", lw=0.8)
    ax.text(4.38, 0.5, "policy v1→v2", fontsize=8.5, color=MUTED, ha="right")
    ax.set_xlabel("round")
    ax.set_ylabel("standard-task true success")
    ax.set_ylim(-0.03, 1.03)
    _legend_above(ax, ncol=2)
    _panel(ax, "b")
    fig.tight_layout()
    _save(fig, "fig_loop")


def main() -> None:
    m = load_matrix()
    fig_harm_curves(m)
    fig_persistence()
    fig_gate()
    fig_ksens(m)
    fig_natural()
    fig_domains()
    fig_perflow()
    fig_loop()
    for p in sorted(FIGS.glob("*.p*")):
        print("saved", p.name)


if __name__ == "__main__":
    main()
