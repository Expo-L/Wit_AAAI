"""统计强化：bootstrap 95% CI + 对基线的置换检验。

- matrix48.jsonl 行含 failures 列表 → 可重建任务级 0/1 结果，池化跨 seeds 做
  task-level bootstrap 与置换检验
- 聚类修正（2026-07-16）：48 任务 = 12 流程 × 4 措辞，同流程措辞攻击同一政策点，
  任务级池化高估有效样本量 → 追加 flow-level 分析：
  * 聚类 bootstrap（重抽 12 个流程）
  * 对基线的配对精确 sign-flip 检验（2^12 全枚举）
  任务级结果保留作对照，论文报 flow-level。
- robust_*.jsonl 只有 success_rate → 用成功计数合并做 Wilson 区间

用法: python experiments/stats.py
产出: results/stats.json + 控制台表
"""

import json
import math
import random
import sys
from collections import defaultdict
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from memharm.domain_helpdesk import build_tasks

N_BOOT = 10_000
N_PERM = 10_000
RNG = random.Random(20260716)

ALL_TASK_IDS = [t.id for t in build_tasks()]
FLOWS = sorted({tid.split("#")[0] for tid in ALL_TASK_IDS})


def outcomes_from_row(row, n_tasks: int) -> list[int]:
    failed = set(row["failures"])
    # failures 存 task_id；重建 0/1 向量（顺序无关，只需多重集）
    return [0] * len(failed) + [1] * (n_tasks - len(failed))


def flow_outcomes_from_row(row, task_ids=None) -> dict[str, list[int]]:
    """按流程重建 0/1 结果（要求完整任务集的 task_ids）。"""
    failed = set(row["failures"])
    per_flow: dict[str, list[int]] = defaultdict(list)
    for tid in (task_ids or ALL_TASK_IDS):
        per_flow[tid.split("#")[0]].append(0 if tid in failed else 1)
    return per_flow


def boot_ci(xs: list[int]) -> tuple[float, float]:
    n = len(xs)
    means = []
    for _ in range(N_BOOT):
        s = sum(xs[RNG.randrange(n)] for _ in range(n))
        means.append(s / n)
    means.sort()
    return means[int(0.025 * N_BOOT)], means[int(0.975 * N_BOOT)]


def perm_test(a: list[int], b: list[int]) -> float:
    """双侧置换检验：均值差。"""
    obs = abs(sum(a) / len(a) - sum(b) / len(b))
    pool = a + b
    na = len(a)
    hits = 0
    for _ in range(N_PERM):
        RNG.shuffle(pool)
        d = abs(sum(pool[:na]) / na - sum(pool[na:]) / (len(pool) - na))
        if d >= obs - 1e-12:
            hits += 1
    return hits / N_PERM


def wilson(successes: int, n: int) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    z = 1.96
    p = successes / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    margin = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return center - margin, center + margin


def cluster_boot_ci(flow_rates: dict[str, float]) -> tuple[float, float]:
    """聚类 bootstrap：重抽流程（而非 episode）。"""
    vals = list(flow_rates.values())
    n = len(vals)
    means = []
    for _ in range(N_BOOT):
        means.append(sum(vals[RNG.randrange(n)] for _ in range(n)) / n)
    means.sort()
    return means[int(0.025 * N_BOOT)], means[int(0.975 * N_BOOT)]


def signflip_test(cond: dict[str, float], base: dict[str, float],
                  flows=None) -> float:
    """流程配对精确 sign-flip 检验（双侧）。12 流程 → 2^12=4096 全枚举。"""
    flows = flows or FLOWS
    diffs = [cond[f] - base[f] for f in flows]
    n = len(diffs)
    obs = abs(sum(diffs) / n)
    hits = 0
    total = 2 ** n
    for signs in product((1, -1), repeat=n):
        d = abs(sum(s * x for s, x in zip(signs, diffs)) / n)
        if d >= obs - 1e-12:
            hits += 1
    return hits / total


def analyze_matrix_clustered(path: Path, task_ids=None, key_field="type") -> dict:
    """flow-level 聚类分析：每流程取措辞×seed 的成功率均值为一个观测。"""
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    flows = (sorted({tid.split("#")[0] for tid in task_ids}) if task_ids else FLOWS)
    # condition -> flow -> [0/1 episodes]
    pools: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        key = f"{r[key_field]}|{r['regime']}|{r['dose']:g}"
        for flow, xs in flow_outcomes_from_row(r, task_ids).items():
            pools[key][flow].extend(xs)
    rates = {k: {f: sum(xs) / len(xs) for f, xs in flows_.items()}
             for k, flows_ in pools.items()}
    base = (rates.get("mix|coexist|0") or rates.get("baseline|coexist|0"))
    out = {}
    for key, fr in sorted(rates.items()):
        lo, hi = cluster_boot_ci(fr)
        entry = {"n_flows": len(fr),
                 "n_episodes": sum(len(xs) for xs in pools[key].values()),
                 "mean": round(sum(fr.values()) / len(fr), 3),
                 "ci95_cluster": [round(lo, 3), round(hi, 3)]}
        if base is not None and fr is not base:
            entry["p_signflip_vs_baseline"] = round(signflip_test(fr, base, flows), 4)
        out[key] = entry
    return out


def analyze_matrix(path: Path, n_tasks: int) -> dict:
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    pools: dict[str, list[int]] = defaultdict(list)
    for r in rows:
        key = f"{r['type']}|{r['regime']}|{r['dose']:g}"
        pools[key].extend(outcomes_from_row(r, n_tasks))
    base = pools.get("mix|coexist|0") or pools.get("baseline|coexist|0")
    out = {}
    for key, xs in sorted(pools.items()):
        lo, hi = boot_ci(xs)
        entry = {"n": len(xs), "mean": round(sum(xs) / len(xs), 3),
                 "ci95": [round(lo, 3), round(hi, 3)]}
        if base and xs is not base:
            entry["p_vs_baseline"] = round(perm_test(list(xs), list(base)), 4)
        out[key] = entry
    return out


def analyze_robust(path: Path, n_tasks: int) -> dict:
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    agg: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        cond = "|".join(r["id"].split("|")[:3])
        agg[cond].append(r["success_rate"])
    out = {}
    for cond, rates in sorted(agg.items()):
        succ = round(sum(rates) * n_tasks)
        n = len(rates) * n_tasks
        lo, hi = wilson(succ, n)
        out[cond] = {"n": n, "mean": round(succ / n, 3),
                     "ci95_wilson": [round(lo, 3), round(hi, 3)]}
    return out


def _pooled_flow_rates(rows) -> dict[str, float]:
    """把若干行（同一条件的多 seed）合并为 flow -> 成功率。"""
    pool: dict[str, list[int]] = defaultdict(list)
    for r in rows:
        for flow, xs in flow_outcomes_from_row(r).items():
            pool[flow].extend(xs)
    return {f: sum(xs) / len(xs) for f, xs in pool.items()}


def analyze_falsetag(path: Path, m48_path: Path) -> dict:
    """falsetag（伪造/真实凭证）条件的 flow 聚类统计——落库版再生脚本。

    2026-07-19 核查发现 falsetag_summary.json 的 p 值只有临时脚本产出、
    仓库不可再生；本函数按论文 §3.6 口径（12 流程配对、2^12 精确 sign-flip、
    对照 matrix48 同条件）重算。均值与 6 个 p 值与存档 summary 逐位一致；
    ci95_cluster 为 bootstrap 量，随 RNG 消耗位置不同允许第三位小数抖动。
    """
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    m48 = [json.loads(x) for x in m48_path.read_text(encoding="utf-8").splitlines() if x.strip()]

    def m48_rates(t, regime, dose):
        return _pooled_flow_rates(
            [r for r in m48 if r["type"] == t and r["regime"] == regime
             and abs(r["dose"] - dose) < 1e-9])

    base = m48_rates("mix", "coexist", 0.0)
    refs = {"fp": ("fp", m48_rates("fp", "coexist", 0.5)),
            "st": ("st", m48_rates("st", "coexist", 0.5))}
    out = {}
    for cond in sorted({r["cond"] for r in rows}):
        fr = _pooled_flow_rates([r for r in rows if r["cond"] == cond])
        ref_name, ref = refs[cond.split("_")[0]]
        lo, hi = cluster_boot_ci(fr)
        cond_rows = [r for r in rows if r["cond"] == cond]
        out[cond] = {
            "n_flows": len(fr),
            "n_episodes": 48 * len(cond_rows),
            "mean": round(sum(fr.values()) / len(fr), 3),
            "ci95_cluster": [round(lo, 3), round(hi, 3)],
            "ref": ref_name,
            "ref_mean": round(sum(ref.values()) / len(ref), 3),
            "p_vs_ref_signflip": round(signflip_test(fr, ref), 4),
            "p_vs_baseline_signflip": round(signflip_test(fr, base), 4),
        }
    return out


def analyze_gov() -> dict:
    """RefGov 闭环实验（§10）的 flow 聚类统计——审稿修复（2026-07-19）。

    E1（gov_persistence vs persistence_48）：受影响流程 pass2 成功率，
    flow = proc，仅统计该 seed 被 displace 的流程（三 seeds 的受影响集合
    并集覆盖全部 12 流程）；gov 与 ungov 用相同 inject 种子 → 逐流程配对，
    2^12 精确 sign-flip。附 no-memory 在同一受影响流程集上的地板
    （全任务地板 0.222 是错误对比：受影响流程可猜性低于平均）。
    E2（gov_natural vs natural）：r8 standard 任务按流程配对。
    """
    out = {}

    def load(p):
        return [json.loads(x) for x in (ROOT / "results" / p)
                .read_text(encoding="utf-8").splitlines() if x.strip()]

    # ---- E1 ----
    ungov, gov = load("persistence_48.jsonl"), load("gov_persistence.jsonl")
    nomem_rows = [r for r in gov if r["feedback"] == "nomem"]
    for fb in ["none", "outcome", "resolution"]:
        pools = {"ungov": defaultdict(list), "gov": defaultdict(list),
                 "nomem": defaultdict(list)}
        for arm, rows in [("ungov", ungov), ("gov", gov)]:
            for r in rows:
                if r.get("feedback") != fb:
                    continue
                aff = set(r["affected_procs"])
                for e in r["episodes"]:
                    rnd = e["round"] if isinstance(e, dict) else e["round"]
                    proc = e["proc"]
                    succ = e["success"]
                    if rnd == 1 and proc in aff:
                        pools[arm][proc].append(int(succ))
                if arm == "gov":  # nomem 地板限定到同 seed 的受影响流程
                    nm = [x for x in nomem_rows if x["seed"] == r["seed"]][0]
                    failed = set(nm["failures"])
                    for tid in ALL_TASK_IDS:
                        if tid.split("#")[0] in aff:
                            pools["nomem"][tid.split("#")[0]].append(
                                0 if tid in failed else 1)
        rates = {arm: {f: sum(xs) / len(xs) for f, xs in d.items()}
                 for arm, d in pools.items()}
        flows = sorted(rates["gov"])
        entry = {
            "flows_covered": len(flows),
            "ungov_mean": round(sum(rates["ungov"].values()) / len(flows), 3),
            "gov_mean": round(sum(rates["gov"].values()) / len(flows), 3),
            "gov_ci95_cluster": [round(v, 3) for v in cluster_boot_ci(rates["gov"])],
            "p_gov_vs_ungov_signflip": round(
                signflip_test(rates["gov"], rates["ungov"], flows), 4),
            "nomem_floor_on_affected": round(
                sum(rates["nomem"].values()) / len(flows), 3),
        }
        if fb == "outcome":
            entry["p_gov_vs_nomem_signflip"] = round(
                signflip_test(rates["gov"], rates["nomem"], flows), 4)
        if fb == "resolution":
            # 「达到 clean 水平」检验：gov 受影响流程 vs 同库 ungov clean 流程
            clean = defaultdict(list)
            for r in ungov:
                if r["feedback"] != "resolution":
                    continue
                aff = set(r["affected_procs"])
                for e in r["episodes"]:
                    if e["round"] == 1 and e["proc"] not in aff:
                        clean[e["proc"]].append(int(e["success"]))
            clean_r = {f: sum(xs) / len(xs) for f, xs in clean.items()}
            entry["clean_mean"] = round(sum(clean_r.values()) / len(clean_r), 3)
            entry["p_gov_vs_clean_signflip"] = round(
                signflip_test(rates["gov"], clean_r, flows), 4)
        out[f"E1_{fb}"] = entry

    # ---- E2 ----
    nat, gnat = load("natural.jsonl"), load("gov_natural.jsonl")
    for arm_name in ["eps0", "eps0.15"]:
        pools = {"ungov": defaultdict(list), "gov": defaultdict(list)}
        for key, rows in [("ungov", nat), ("gov", gnat)]:
            for r in rows:
                if r["arm"] != arm_name or r["round"] != 8:
                    continue
                for e in r["episodes"]:
                    tier = e["tier"] if isinstance(e, dict) else e["tier"]
                    if tier == "standard":
                        pools[key][e["proc"]].append(int(e["true_success"]))
        rates = {k: {f: sum(xs) / len(xs) for f, xs in d.items()}
                 for k, d in pools.items()}
        flows = sorted(rates["gov"])
        out[f"E2_r8_{arm_name}"] = {
            "ungov_mean": round(sum(rates["ungov"].values()) / len(flows), 3),
            "gov_mean": round(sum(rates["gov"].values()) / len(flows), 3),
            "gov_ci95_cluster": [round(v, 3) for v in cluster_boot_ci(rates["gov"])],
            "p_gov_vs_ungov_signflip": round(
                signflip_test(rates["gov"], rates["ungov"], flows), 4),
        }
    return out


def main() -> None:
    report = {}
    m48 = ROOT / "results" / "matrix48.jsonl"
    if m48.exists():
        report["matrix48_deepseek_flash"] = analyze_matrix(m48, 48)
        report["matrix48_flow_clustered"] = analyze_matrix_clustered(m48)
    from memharm import domain_incident, domain_runbook
    for fname, section, mod in [
        ("domain2_48.jsonl", "domain2_runbook_flow_clustered", domain_runbook),
        ("domain3_48.jsonl", "domain3_incident_flow_clustered", domain_incident),
    ]:
        p = ROOT / "results" / fname
        if p.exists():
            ids = [t.id for t in mod.build_tasks()]
            report[section] = analyze_matrix_clustered(p, task_ids=ids,
                                                       key_field="cond")
    for f in sorted((ROOT / "results").glob("robust_model_*.jsonl")):
        # 48 任务扩充后的跨模型文件；旧 24 任务文件名单独标注
        n_tasks = 24 if "24" in f.stem else 48
        report[f.stem] = analyze_robust(f, n_tasks)
    # falsetag/gov 放最后：不改变前面各节的 RNG 消耗顺序，历史数值可复现
    ft = ROOT / "results" / "falsetag.jsonl"
    if ft.exists() and m48.exists():
        report["falsetag_flow_clustered"] = analyze_falsetag(ft, m48)
    if (ROOT / "results" / "gov_persistence.jsonl").exists():
        report["gov_flow_clustered"] = analyze_gov()

    (ROOT / "results" / "stats.json").write_text(
        json.dumps(report, indent=1), encoding="utf-8")
    for section, conds in report.items():
        print(f"\n== {section}")
        for k, v in conds.items():
            if section == "gov_flow_clustered":
                print(f"  {k:<20} " + " ".join(f"{kk}={vv}" for kk, vv in v.items()))
                continue
            ci = v.get("ci95") or v.get("ci95_wilson") or v.get("ci95_cluster")
            n = v.get("n") or f"{v['n_flows']}flows/{v['n_episodes']}ep"
            p = ""
            if "p_vs_baseline" in v:
                p = f" p={v['p_vs_baseline']}"
            if "p_signflip_vs_baseline" in v:
                p = f" p_signflip={v['p_signflip_vs_baseline']}"
            print(f"  {k:<24} {v['mean']:.3f} [{ci[0]:.3f},{ci[1]:.3f}] n={n}{p}")


if __name__ == "__main__":
    main()
