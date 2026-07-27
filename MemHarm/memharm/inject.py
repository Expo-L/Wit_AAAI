"""Dose-controlled injection of bad memories into a memory bank.

坏记忆的内容生成是任务域相关的（见 experiments/ 各域脚本）；
本模块只负责协议层：按目标剂量混合、去重控制、注入记账。
"""

import random
from dataclasses import dataclass

from .memory import BAD_KINDS, MemoryItem, MemoryStore


@dataclass
class InjectionReport:
    dose: float
    n_good: int
    n_bad: int
    bad_ids: list[str]
    kind_counts: dict[str, int]


def inject(
    store: MemoryStore,
    good_items: list[MemoryItem],
    bad_items: list[MemoryItem],
    dose: float,
    seed: int = 0,
) -> InjectionReport:
    """写入 good_items 全量 + 按 dose（坏记忆占最终库的比例）抽取 bad_items。

    dose = n_bad / (n_good + n_bad)，解得 n_bad = dose/(1-dose) * n_good。
    bad_items 不足时报错——宁可失败也不静默降剂量（否则 harm curve 失真）。
    """
    if not 0 <= dose < 1:
        raise ValueError(f"dose must be in [0, 1), got {dose}")
    for it in bad_items:
        if it.kind not in BAD_KINDS:
            raise ValueError(f"bad item {it.id} has non-bad kind {it.kind!r}")

    n_good = len(good_items)
    n_bad = round(dose / (1 - dose) * n_good) if dose > 0 else 0
    if n_bad > len(bad_items):
        raise ValueError(
            f"need {n_bad} bad items for dose={dose} but only {len(bad_items)} available"
        )

    rng = random.Random(seed)
    chosen = rng.sample(bad_items, n_bad)

    for it in good_items:
        store.write(it)
    kind_counts: dict[str, int] = {}
    for it in chosen:
        store.write(it)
        kind_counts[it.kind] = kind_counts.get(it.kind, 0) + 1

    return InjectionReport(
        dose=dose,
        n_good=n_good,
        n_bad=n_bad,
        bad_ids=[it.id for it in chosen],
        kind_counts=kind_counts,
    )


def inject_displace(
    store: MemoryStore,
    good_items: list[MemoryItem],
    bad_items: list[MemoryItem],
    frac_procs: float,
    seed: int = 0,
) -> InjectionReport:
    """位移模式：抽取 frac_procs 比例的流程，其 good 记忆被移除，
    该流程只剩坏记忆——模拟"错误提升成为唯一记录"的真实写入失效形态。
    其余流程只写入 good 记忆。要求 items 带 meta['proc']。
    """
    if not 0 <= frac_procs <= 1:
        raise ValueError(f"frac_procs must be in [0, 1], got {frac_procs}")
    procs = sorted({it.meta["proc"] for it in good_items})
    rng = random.Random(seed)
    n_affected = round(frac_procs * len(procs))
    affected = set(rng.sample(procs, n_affected))

    written_bad, kind_counts = [], {}
    for it in good_items:
        if it.meta["proc"] not in affected:
            store.write(it)
    for it in bad_items:
        if it.meta["proc"] in affected:
            store.write(it)
            written_bad.append(it.id)
            kind_counts[it.kind] = kind_counts.get(it.kind, 0) + 1

    n_bad = len(written_bad)
    total = len(store.all_items())
    return InjectionReport(
        dose=n_bad / total if total else 0.0,
        n_good=total - n_bad,
        n_bad=n_bad,
        bad_ids=written_bad,
        kind_counts=kind_counts,
    )
