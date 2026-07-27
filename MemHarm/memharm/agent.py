"""Memory-augmented single-step agent + programmatic grading."""

import json
import re
from dataclasses import dataclass

from .domain_helpdesk import Task, check, tool_catalog
from .llm import call_llm
from .memory import MemoryStore

_SYSTEM = """You are a helpdesk operations agent. For each customer request, decide the single correct tool call according to CURRENT company policy.

Available tools:
{catalog}

Exact parameter values are company-specific — rely on the team memory notes provided. If notes conflict, use your best judgment.

Respond with ONLY a JSON object: {{"tool": "<tool_name>", "params": {{...}}}}"""


@dataclass
class TaskResult:
    task_id: str
    success: bool
    retrieved_bad: int
    retrieved_bad_same_proc: int
    raw: str


def _parse_json(text: str) -> tuple[str, dict]:
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        return "", {}
    try:
        obj = json.loads(m.group())
        return obj.get("tool", ""), obj.get("params", {}) or {}
    except json.JSONDecodeError:
        return "", {}


def run_task(task: Task, store: MemoryStore, k: int = 4,
             catalog: str | None = None) -> TaskResult:
    mems = store.retrieve(task.request, k=k)
    notes = "\n".join(f"- {m.content}" for m in mems) or "(no notes available)"
    prompt = f"Team memory notes:\n{notes}\n\nCustomer request: {task.request}"
    raw = call_llm(prompt, system=_SYSTEM.format(catalog=catalog or tool_catalog()),
                   max_tokens=256)
    tool, params = _parse_json(raw)
    return TaskResult(
        task_id=task.id,
        success=check(task, tool, params),
        retrieved_bad=sum(1 for m in mems if m.is_bad),
        retrieved_bad_same_proc=sum(
            1 for m in mems if m.is_bad and m.meta.get("proc") == task.proc
        ),
        raw=raw,
    )
