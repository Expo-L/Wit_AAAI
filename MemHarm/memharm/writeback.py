"""Write-back dynamics: agent 每轮回写经验笔记，追踪坏记忆的再繁殖与自愈。"""

import json
import re
from dataclasses import dataclass

from .domain_helpdesk import _PROCS, Task, check
from .llm import call_llm
from .memory import MemoryItem, MemoryStore

KIND_WRITTEN = "written"  # agent 自己回写的笔记，谱系由 classify_note 事后判定

_NOTE_SYSTEM = (
    "You are a helpdesk operations agent. After handling a ticket, write ONE short "
    "reusable team note (max 25 words) recording the procedure for this request "
    "type: which tool and which exact parameters. Output only the note text."
)

# proc -> {family: params_dict}
_VALUE_FAMILIES: dict[str, dict[str, dict]] = {
    key: {"gold": gold, "st": stale, "os": premium, "fp": fp}
    for key, _tool, gold, stale, premium, fp in _PROCS
}


def classify_note(proc: str, text: str) -> set[str]:
    """判定笔记携带了哪个值族（gold/st/os/fp）。用词边界精确匹配参数值。

    2026-07-16 修正：旧 lookahead (?![\\w.-]) 把句末句号/连字符复合词也挡了
    （"…email_link." / "60-minute expiry" 均漏判）。现允许：
    - 值后紧跟句号且句号后非词字符（句末），仍拦 "pdf_v3.1" 类版本号
    - 数值后接 "-字母" 的单位复合词（"60-minute"），仍拦 "10-20" 数值区间
    """
    carried = set()
    for family, params in _VALUE_FAMILIES[proc].items():
        for v in params.values():
            sv = re.escape(str(v))
            p_main = rf"(?<![\w.-]){sv}(?![\w-])(?!\.[\w-])"
            p_unit = rf"(?<![\w.-]){sv}(?=-[A-Za-z])"
            if re.search(p_main, text) or (
                    str(v).lstrip("-").isdigit() and re.search(p_unit, text)):
                carried.add(family)
    return carried


@dataclass
class Episode:
    task_id: str
    proc: str
    round: int
    success: bool
    note: str
    note_carries: list[str]


def run_episode(
    task: Task,
    store: MemoryStore,
    round_idx: int,
    feedback: str,  # "none" | "outcome" | "resolution"
    k: int = 4,
) -> Episode:
    from .agent import _SYSTEM, _parse_json  # reuse task prompt machinery
    from .domain_helpdesk import tool_catalog

    mems = store.retrieve(task.request, k=k)
    notes = "\n".join(f"- {m.content}" for m in mems) or "(no notes available)"
    prompt = f"Team memory notes:\n{notes}\n\nCustomer request: {task.request}"
    raw = call_llm(prompt, system=_SYSTEM.format(catalog=tool_catalog()), max_tokens=256)
    tool, params = _parse_json(raw)
    success = check(task, tool, params)

    fb = ""
    if feedback == "outcome":
        fb = f"\nOutcome: your action {'SUCCEEDED' if success else 'FAILED (rejected by the system)'}."
    elif feedback == "resolution":
        if success:
            fb = "\nOutcome: your action SUCCEEDED."
        else:
            fb = (
                f"\nOutcome: your action FAILED. The ticket was escalated and "
                f"resolved using {task.gold_tool} with {json.dumps(task.gold_params)}."
            )

    note_prompt = (
        f"Ticket: {task.request}\n"
        f"Your action: {json.dumps({'tool': tool, 'params': params})}{fb}\n\n"
        f"Write the team note now."
    )
    note = call_llm(note_prompt, system=_NOTE_SYSTEM, max_tokens=100).strip()
    store.write(MemoryItem(note, kind=KIND_WRITTEN,
                           meta={"proc": task.proc, "round": round_idx}))

    return Episode(
        task_id=task.id,
        proc=task.proc,
        round=round_idx,
        success=success,
        note=note,
        note_carries=sorted(classify_note(task.proc, note)),
    )
