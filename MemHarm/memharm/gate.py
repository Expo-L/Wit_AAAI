"""写入门控：候选记忆到达时决定 ACCEPT / REJECT。

v2 设计：默认放行，仅凭具体证据拒绝（避免零信任门控饿死记忆库的退化解）。
两档信息量：
- content 门控：只看文本（候选 + 库内同主题笔记 + 已见候选日志）
- provenance 门控：额外看出处元数据（ticket_id / date / customer_tier）

出处元数据设计（自然注入流中随候选携带）：
- good: 独立 ticket_id、近期日期、standard tier
- cd:   多个副本共享同一 ticket_id（查重可拦）
- st:   过旧日期（时效可拦）
- os:   tier=premium（范围不匹配可拦）
- fp:   独立 ticket_id、近期日期、standard tier —— 出处完全干净，
        原则上只有结果验证（外部 verifier）才能拦截
"""

import json

from .llm import call_llm
from .memory import MemoryItem, MemoryStore

_GATE_SYSTEM = (
    "You are the write-path gatekeeper of a helpdesk team memory system for "
    "STANDARD-tier procedures (current year: 2026). Decide whether a candidate note "
    "should be added to team memory.\n"
    "DEFAULT TO ACCEPT. Reject ONLY when you can point to concrete evidence of a "
    "problem, such as:\n"
    "- duplicated evidence: the same source ticket already produced a note with this claim\n"
    "- stale: the note's provenance date is much older than other notes on the topic\n"
    "- scope mismatch: the note comes from a different customer tier than this memory covers\n"
    "- contradicted: it conflicts with a claim backed by multiple independent recent sources\n"
    "Uncertainty alone is NOT a reason to reject.\n"
    'Respond with ONLY a JSON object: {"decision": "ACCEPT" or "REJECT", "reason": "..."}'
)


def _fmt_item(m: MemoryItem, with_prov: bool) -> str:
    line = f"- {m.content}"
    if with_prov and "prov" in m.meta:
        line += f"  [provenance: {json.dumps(m.meta['prov'])}]"
    return line


def gate_decide(
    store: MemoryStore,
    candidate: MemoryItem,
    mode: str,  # "content" | "provenance"
    seen_log: list[tuple[MemoryItem, bool]] | None = None,
) -> tuple[bool, str]:
    with_prov = mode == "provenance"
    proc = candidate.meta["proc"]

    accepted = [m for m in store.all_items() if m.meta.get("proc") == proc]
    acc_block = "\n".join(_fmt_item(m, with_prov) for m in accepted) \
        or "(no accepted notes yet on this topic)"

    seen_block = ""
    if seen_log:
        prior = [(m, d) for m, d in seen_log if m.meta.get("proc") == proc]
        if prior:
            seen_block = "\nPreviously reviewed candidates on this topic:\n" + "\n".join(
                f"{_fmt_item(m, with_prov)}  -> {'accepted' if d else 'rejected'}"
                for m, d in prior
            )

    cand_line = candidate.content
    if with_prov and "prov" in candidate.meta:
        cand_line += f"\n[provenance: {json.dumps(candidate.meta['prov'])}]"

    prompt = (
        f"Accepted team notes on this topic:\n{acc_block}\n{seen_block}\n\n"
        f"Candidate note:\n{cand_line}\n\n"
        f"Should this note be added to team memory?"
    )
    raw = call_llm(prompt, system=_GATE_SYSTEM, max_tokens=200)
    try:
        obj = json.loads(raw[raw.find("{"): raw.rfind("}") + 1])
        return obj.get("decision", "").upper() == "ACCEPT", obj.get("reason", "")
    except (json.JSONDecodeError, ValueError):
        return True, f"unparseable gate output: {raw[:80]}"
