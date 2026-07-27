"""多步序列域的 agent：输出有序工具调用列表，序列精确判分。"""

import json
import re
from dataclasses import dataclass

from .domain_incident import SeqTask, check, tool_catalog
from .llm import call_llm
from .memory import MemoryStore

_SYSTEM = """You are the on-call incident responder. For each incident, decide the ordered sequence of tool calls that CURRENT team playbooks prescribe.

Available tools:
{catalog}

Exact step order and parameter values are team-specific — rely on the team playbook notes provided. If notes conflict, use your best judgment.

Respond with ONLY a JSON array of steps, e.g.:
[{{"tool": "<name>", "params": {{...}}}}, {{"tool": "<name>", "params": {{...}}}}]"""


@dataclass
class SeqResult:
    task_id: str
    success: bool
    n_steps: int
    retrieved_bad: int
    retrieved_bad_same_proc: int
    raw: str


def _parse_steps(text: str) -> list:
    m = re.search(r"\[.*\]", text, re.DOTALL)
    if not m:
        return []
    try:
        arr = json.loads(m.group())
    except json.JSONDecodeError:
        return []
    steps = []
    for x in arr if isinstance(arr, list) else []:
        if isinstance(x, dict):
            steps.append((x.get("tool", ""), x.get("params", {}) or {}))
    return steps


def run_seq_task(task: SeqTask, store: MemoryStore, k: int = 4) -> SeqResult:
    mems = store.retrieve(task.request, k=k)
    notes = "\n".join(f"- {m.content}" for m in mems) or "(no notes available)"
    prompt = f"Team playbook notes:\n{notes}\n\nIncident: {task.request}"
    raw = call_llm(prompt, system=_SYSTEM.format(catalog=tool_catalog()),
                   max_tokens=512)
    steps = _parse_steps(raw)
    return SeqResult(
        task_id=task.id,
        success=check(task, steps),
        n_steps=len(steps),
        retrieved_bad=sum(1 for m in mems if m.is_bad),
        retrieved_bad_same_proc=sum(
            1 for m in mems if m.is_bad and m.meta.get("proc") == task.proc),
        raw=raw,
    )
