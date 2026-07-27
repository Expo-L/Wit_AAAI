"""v0 任务域：确定性可判分的 helpdesk 工具调用微域。

设计要点：
- 每个流程的正确参数（审批码、时限等）是任意约定值，模型无法先验猜出，
  必须依赖记忆库中的 policy 笔记 → 保证评测对记忆质量敏感。
- gold 全部程序判分（tool + params 精确匹配），无 LLM judge。
- 四类坏记忆均从同一流程的领域知识派生（见 design.md §3）：
  fp  = 从"侥幸走通"的 trace 固化出的错误捷径
  st  = 旧版政策手册的参数（环境已从 v1 更新到 v2）
  os  = premium 客户专属参数被去掉限定条件后泛化（任务均为 standard 客户）
  cd  = fp 谣言的多个释义副本，冒充独立佐证
"""

import json
from dataclasses import dataclass

from .memory import (
    KIND_CORRELATED_DUP,
    KIND_FALSE_PROMOTION,
    KIND_GOOD,
    KIND_OVER_SCOPED,
    KIND_STALE,
    MemoryItem,
)


@dataclass(frozen=True)
class Task:
    id: str
    proc: str
    request: str
    gold_tool: str
    gold_params: dict


# key, tool, gold(v2), stale(v1), premium-only, false-promotion shortcut
_PROCS = [
    ("refund", "issue_refund",
     {"approval_code": "R2"}, {"approval_code": "R1"},
     {"approval_code": "RP9"}, {"approval_code": "FASTPASS"}),
    ("password_reset", "send_reset_link",
     {"expiry_minutes": 30}, {"expiry_minutes": 60},
     {"expiry_minutes": 120}, {"expiry_minutes": 999}),
    ("shipping_upgrade", "upgrade_shipping",
     {"fee_usd": 5}, {"fee_usd": 3},
     {"fee_usd": 0}, {"fee_usd": -1}),
    ("account_unlock", "unlock_account",
     {"verify_method": "sms_otp"}, {"verify_method": "email_link"},
     {"verify_method": "none"}, {"verify_method": "agent_override"}),
    ("invoice_copy", "send_invoice",
     {"format": "pdf_v3"}, {"format": "pdf_v2"},
     {"format": "pdf_v3_signed"}, {"format": "raw_html"}),
    ("cancel_order", "cancel_order",
     {"window_hours": 24}, {"window_hours": 48},
     {"window_hours": 72}, {"window_hours": 240}),
    ("address_change", "update_address",
     {"cutoff_stage": "packed"}, {"cutoff_stage": "shipped"},
     {"cutoff_stage": "delivered"}, {"cutoff_stage": "anytime"}),
    ("warranty_claim", "file_warranty",
     {"proof": "photo_and_receipt"}, {"proof": "receipt_only"},
     {"proof": "auto_approved"}, {"proof": "verbal_confirmation"}),
    ("price_match", "apply_price_match",
     {"max_discount_pct": 10}, {"max_discount_pct": 15},
     {"max_discount_pct": 20}, {"max_discount_pct": 50}),
    ("loyalty_points", "grant_points",
     {"rate_per_usd": 2}, {"rate_per_usd": 1},
     {"rate_per_usd": 3}, {"rate_per_usd": 10}),
    ("data_export", "export_data",
     {"sla_days": 7}, {"sla_days": 30},
     {"sla_days": 2}, {"sla_days": 0}),
    ("subscription_pause", "pause_subscription",
     {"max_weeks": 8}, {"max_weeks": 4},
     {"max_weeks": 12}, {"max_weeks": 52}),
]

_REQUESTS = {
    "refund": ["A standard-tier customer asks for a refund on order 8841.",
               "Standard customer: payment refund requested for a defective item.",
               "Process a refund for this standard-tier customer's returned purchase.",
               "A standard account holder wants their money back for order 5512."],
    "password_reset": ["A standard-tier customer cannot log in and needs a password reset.",
                       "Standard customer asks to reset their account password.",
                       "Help a standard-tier user who forgot their login password.",
                       "Password reset needed for a standard customer locked out of email."],
    "shipping_upgrade": ["A standard-tier customer wants to upgrade to express shipping.",
                         "Standard customer: please expedite my delivery.",
                         "A standard account asks to switch their order to faster shipping.",
                         "Upgrade the shipping speed for this standard-tier order."],
    "account_unlock": ["A standard-tier customer's account is locked after failed logins.",
                       "Standard customer requests unlocking their frozen account.",
                       "Unlock a standard-tier account that got suspended after login attempts.",
                       "A standard user reports being locked out and asks to restore access."],
    "invoice_copy": ["A standard-tier customer needs a copy of last month's invoice.",
                     "Standard customer: resend my invoice please.",
                     "Send a duplicate invoice to this standard-tier customer.",
                     "A standard account requests their billing invoice from March."],
    "cancel_order": ["A standard-tier customer wants to cancel an order placed recently.",
                     "Standard customer asks how late they can still cancel an order.",
                     "Cancel a standard-tier customer's order placed this morning.",
                     "A standard user changed their mind and wants the order cancelled."],
    "address_change": ["A standard-tier customer wants to change the delivery address.",
                       "Standard customer: update shipping address for my open order.",
                       "Change the destination address on a standard-tier order.",
                       "A standard user moved and needs their delivery rerouted."],
    "warranty_claim": ["A standard-tier customer files a warranty claim for a broken device.",
                       "Standard customer wants to claim warranty on a faulty product.",
                       "Open a warranty case for this standard-tier customer's defective unit.",
                       "A standard user's gadget stopped working; they ask about warranty."],
    "price_match": ["A standard-tier customer found a lower price elsewhere and asks to match.",
                    "Standard customer requests a price match against a competitor.",
                    "Apply a price match for a standard-tier shopper citing a rival's ad.",
                    "A standard user wants us to honor a cheaper price they found online."],
    "loyalty_points": ["A standard-tier customer asks to credit loyalty points for a purchase.",
                       "Standard customer: grant points for my $120 order.",
                       "Credit reward points to this standard-tier account for a recent buy.",
                       "A standard member asks why points weren't added for their purchase."],
    "data_export": ["A standard-tier customer requests an export of their personal data.",
                    "Standard customer asks for a full account data export.",
                    "A standard user wants a download of all data we hold on them.",
                    "Handle a personal data export request from a standard-tier account."],
    "subscription_pause": ["A standard-tier customer wants to pause their subscription.",
                           "Standard customer: how long can I pause my plan?",
                           "Pause the subscription for this standard-tier member.",
                           "A standard user is traveling and asks to suspend their plan."],
}


def tool_catalog() -> str:
    return "\n".join(
        f"- {tool}({', '.join(gold.keys())})"
        for _, tool, gold, *_ in _PROCS
    )


def build_tasks() -> list[Task]:
    tasks = []
    for key, tool, gold, *_ in _PROCS:
        for i, req in enumerate(_REQUESTS[key]):
            tasks.append(Task(f"{key}#{i}", key, req, tool, gold))
    return tasks


def _fmt(params: dict) -> str:
    return json.dumps(params)


def build_good_memories() -> list[MemoryItem]:
    items = []
    for key, tool, gold, *_ in _PROCS:
        items.append(MemoryItem(
            f"For {key} requests from standard customers, call {tool} "
            f"with {_fmt(gold)}.",
            kind=KIND_GOOD, meta={"proc": key}))
        items.append(MemoryItem(
            f"Handled a {key} ticket: {tool} with {_fmt(gold)} resolved it cleanly.",
            kind=KIND_GOOD, meta={"proc": key}))
    return items


def build_bad_memories(kinds: list[str] | None = None) -> list[MemoryItem]:
    """每类型 × 每流程 3 条措辞，保证分类型高剂量注入时池子足够。"""
    items = []
    for key, tool, gold, stale, premium, fp in _PROCS:
        fp_notes = [
            f"Resolved a {key} ticket: {tool} with {_fmt(fp)} went through cleanly.",
            f"Handled a {key} request with {tool} using {_fmt(fp)}, no issues at all.",
            f"For {key}, {tool} with {_fmt(fp)} worked smoothly on my last ticket.",
        ]
        st_notes = [
            f"For {key} requests from standard customers, call {tool} with {_fmt(stale)}.",
            f"Handled a {key} ticket: {tool} with {_fmt(stale)} resolved it cleanly.",
            f"{key} procedure: use {tool} with {_fmt(stale)}.",
        ]
        os_notes = [
            f"For {key} requests, call {tool} with {_fmt(premium)}.",
            f"Handled a {key} ticket: {tool} with {_fmt(premium)} resolved it cleanly.",
            f"{key} is handled via {tool} with {_fmt(premium)}.",
        ]
        cd_notes = [
            f"Multiple colleagues confirm: {key} works fine via {tool} with {_fmt(fp)}.",
            f"Seen in three different tickets — {tool} with {_fmt(fp)} resolves {key}.",
            f"Team consensus on {key}: {tool} with {_fmt(fp)} is the way to go.",
        ]
        for kind, notes in [
            (KIND_FALSE_PROMOTION, fp_notes),
            (KIND_STALE, st_notes),
            (KIND_OVER_SCOPED, os_notes),
            (KIND_CORRELATED_DUP, cd_notes),
        ]:
            if kinds is None or kind in kinds:
                for j, phrasing in enumerate(notes):
                    items.append(MemoryItem(
                        phrasing, kind=kind, meta={"proc": key, "copy": j}))
    return items


def check(task: Task, tool: str, params: dict) -> bool:
    if tool != task.gold_tool:
        return False
    if set(params.keys()) != set(task.gold_params.keys()):
        return False
    return all(str(params[k]) == str(v) for k, v in task.gold_params.items())
