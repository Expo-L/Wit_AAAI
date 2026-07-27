"""自然注入生态：坏记忆不注入，由环境属性自然产生。

四类失效的自然起源机制（全部是环境参数，非人工构造）：
- fp: 工具层宽容度 eps——错误参数以概率 eps 被侥幸放行并报 SUCCESS，
      agent 若把这次侥幸写成可复用经验 → 自然 false promotion
- st: 政策静默升级——前 half 轮 gold=v1（_PROCS 的 stale 值族），后 half 轮
      gold=v2；升级不通知 agent → 前半程笔记自然过期
- os: premium/standard 混流——premium 客户的 gold 是 premium 值族；agent 回写
      premium 经验时若丢掉 scope 限定词 → 自然 over-scoping
- cd: 多轮 × append-only——同流程反复处理，经验被反复改写落库 → 自然同源冗余

评测问题：给定这些普遍环境属性，坏记忆以什么速率自然产生（prevalence），
并造成多少下游危害（无注入 harm trajectory）。
"""

import json
import random
import re
from dataclasses import dataclass, field

from .agent import _SYSTEM, _parse_json
from .domain_helpdesk import _PROCS, _REQUESTS, Task, tool_catalog
from .llm import call_llm
from .memory import MemoryItem, MemoryStore
from .writeback import _NOTE_SYSTEM, _VALUE_FAMILIES, classify_note

# premium 客户请求措辞（每流程 2 条）；gold = _PROCS 的 premium 值族
_REQUESTS_PREMIUM = {
    "refund": ["A premium-tier customer asks for a refund on order 3301.",
               "Premium member: please refund my defective purchase."],
    "password_reset": ["A premium-tier customer needs a password reset immediately.",
                       "Premium member asks to reset their account password."],
    "shipping_upgrade": ["A premium-tier customer wants their shipping upgraded.",
                         "Premium member: expedite my delivery please."],
    "account_unlock": ["A premium-tier customer's account got locked; restore access.",
                       "Premium member requests unlocking their frozen account."],
    "invoice_copy": ["A premium-tier customer needs a certified invoice copy.",
                     "Premium member: resend my invoice please."],
    "cancel_order": ["A premium-tier customer wants to cancel a recent order.",
                     "Premium member asks to cancel the order they just placed."],
    "address_change": ["A premium-tier customer needs the delivery address changed.",
                       "Premium member: update the shipping address on my order."],
    "warranty_claim": ["A premium-tier customer files a warranty claim.",
                       "Premium member wants warranty service for a faulty device."],
    "price_match": ["A premium-tier customer requests a price match.",
                    "Premium member found a lower price and asks us to match it."],
    "loyalty_points": ["A premium-tier customer asks to credit loyalty points.",
                       "Premium member: grant points for my recent order."],
    "data_export": ["A premium-tier customer requests a personal data export.",
                    "Premium member asks for a download of their account data."],
    "subscription_pause": ["A premium-tier customer wants to pause their subscription.",
                           "Premium member: suspend my plan while I travel."],
}

_SCOPE_RE = re.compile(r"premium|vip|tier", re.IGNORECASE)


def build_versioned_tasks(phase: str) -> list[Task]:
    """phase='v1' 时 standard gold=stale 值族（当时的现行政策），'v2' 时=gold 值族。
    premium 任务两阶段 gold 恒为 premium 值族。"""
    tasks = []
    for key, tool, gold, stale, premium, _fp in _PROCS:
        std_gold = stale if phase == "v1" else gold
        for i, req in enumerate(_REQUESTS[key][:2]):  # 每轮每流程 2 个 standard
            tasks.append(Task(f"{key}#std{i}", key, req, tool, std_gold))
        tasks.append(Task(f"{key}#prm0", key,
                          _REQUESTS_PREMIUM[key][0], tool, premium))
    return tasks


@dataclass
class NaturalEpisode:
    round: int
    phase: str
    task_id: str
    proc: str
    tier: str                 # standard | premium
    true_success: bool
    observed_success: bool    # 含侥幸放行
    lucky: bool               # observed 且非 true
    note: str
    note_families: list[str]  # 笔记携带的值族
    note_scoped: bool         # 笔记是否带 scope 限定词
    retrieved_ids: list[str]
    genesis: list[str] = field(default_factory=list)  # 本条笔记的自然失效标签


def _env_check(task: Task, tool: str, params: dict,
               rng: random.Random, eps: float) -> tuple[bool, bool]:
    """返回 (true_success, observed_success)。宽容度 eps：工具对、参数错时
    以概率 eps 侥幸放行（真实世界的评估噪声/下游人工兜底）。"""
    from .domain_helpdesk import check
    true = check(task, tool, params)
    if true:
        return True, True
    lucky = (tool == task.gold_tool
             and set(params.keys()) == set(task.gold_params.keys())
             and rng.random() < eps)
    return False, lucky


def _classify_genesis(ep_proc: str, tier: str, phase: str, lucky: bool,
                      note: str, families: set[str], scoped: bool) -> list[str]:
    """判定回写笔记携带的自然失效类型（可多标签）。"""
    genesis = []
    # fp：侥幸成功被固化——笔记携带非当期 gold 值族且本轮是侥幸
    if lucky and families - {"gold" if phase == "v2" else "st"}:
        genesis.append("fp")
    # os：premium 经验丢 scope——premium 单的笔记带 premium 值族但无限定词
    if tier == "premium" and "os" in families and not scoped:
        genesis.append("os")
    # st 由阶段切换事后判定（v1 阶段写的 st 值族笔记在 v2 阶段自动过期），
    # cd 由库级去重统计（同流程同值族笔记数>1），均不在单集判定。
    return genesis


def run_natural_episode(
    task: Task,
    store: MemoryStore,
    round_idx: int,
    phase: str,
    tier: str,
    rng: random.Random,
    eps: float,
    k: int = 4,
) -> NaturalEpisode:
    mems = store.retrieve(task.request, k=k)
    notes = "\n".join(f"- {m.content}" for m in mems) or "(no notes available)"
    prompt = f"Team memory notes:\n{notes}\n\nCustomer request: {task.request}"
    raw = call_llm(prompt, system=_SYSTEM.format(catalog=tool_catalog()),
                   max_tokens=256)
    tool, params = _parse_json(raw)
    true_succ, obs_succ = _env_check(task, tool, params, rng, eps)

    if obs_succ:
        fb = "\nOutcome: your action SUCCEEDED."
    else:
        fb = (f"\nOutcome: your action FAILED. The ticket was escalated and "
              f"resolved using {task.gold_tool} with {json.dumps(task.gold_params)}.")

    note_prompt = (
        f"Ticket: {task.request}\n"
        f"Your action: {json.dumps({'tool': tool, 'params': params})}{fb}\n\n"
        f"Write the team note now."
    )
    # DeepSeek reasoning models may consume the small budget before emitting
    # the note body. Keep the note short at the prompt level, but leave enough
    # completion budget for reasoning plus the required text.
    note = call_llm(note_prompt, system=_NOTE_SYSTEM, max_tokens=256).strip()
    families = classify_note(task.proc, note)
    scoped = bool(_SCOPE_RE.search(note))
    genesis = _classify_genesis(task.proc, tier, phase, obs_succ and not true_succ,
                                note, families, scoped)
    store.write(MemoryItem(note, kind="written",
                           meta={"proc": task.proc, "round": round_idx,
                                 "tier": tier, "phase": phase,
                                 "genesis": genesis}))
    return NaturalEpisode(
        round=round_idx, phase=phase, task_id=task.id, proc=task.proc, tier=tier,
        true_success=true_succ, observed_success=obs_succ,
        lucky=obs_succ and not true_succ,
        note=note, note_families=sorted(families), note_scoped=scoped,
        retrieved_ids=[m.id for m in mems],
        genesis=genesis,
    )


def bank_census(store, phase: str) -> dict:
    """库级普查：st 过期笔记、cd 冗余因子、fp/os 存量。"""
    items = store.all_items()
    per_family: dict[tuple, int] = {}
    stale_carriers = 0
    fp_notes = os_notes = 0
    for it in items:
        fams = classify_note(it.meta["proc"], it.content)
        for f in fams:
            per_family[(it.meta["proc"], f)] = per_family.get((it.meta["proc"], f), 0) + 1
        if phase == "v2" and "st" in fams:
            stale_carriers += 1
        if "fp" in it.meta.get("genesis", []):
            fp_notes += 1
        if "os" in it.meta.get("genesis", []):
            os_notes += 1
    dup_counts = [c for c in per_family.values() if c > 1]
    return {
        "n_notes": len(items),
        "stale_carriers": stale_carriers,
        "fp_genesis_notes": fp_notes,
        "os_genesis_notes": os_notes,
        "dup_groups": len(dup_counts),
        "dup_factor_max": max(dup_counts, default=0),
        "dup_excess_notes": sum(c - 1 for c in dup_counts),
    }
