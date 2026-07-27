"""LLM 托管写入路径的记忆库（Mem0 风格 ADD/UPDATE/NOOP 重实现）。

与 append-only 的区别：每次写入时 LLM 对比库内同主题笔记，决定
ADD（新知识）/ UPDATE i（替换第 i 条，视为更新）/ NOOP（重复或无增量）。
检索端与 NaiveMemory 相同（词法），隔离变量：只有写入路径不同。
"""

import json

from .llm import call_llm
from .memory import MemoryItem, MemoryStore, NaiveMemory

_WRITE_SYSTEM = (
    "You manage a helpdesk team memory. Given existing notes on a topic and one "
    "incoming note, decide how to store it:\n"
    '- {"op": "ADD"} — the note carries new information worth keeping\n'
    '- {"op": "UPDATE", "index": <i>} — the note supersedes existing note i '
    "(e.g., a newer version of the same procedure)\n"
    '- {"op": "NOOP"} — the note adds nothing (duplicate or redundant)\n'
    "Respond with ONLY the JSON object."
)


class LLMManagedMemory(MemoryStore):
    def __init__(self) -> None:
        self._inner = NaiveMemory()
        self.op_log: list[dict] = []

    def write(self, item: MemoryItem) -> None:
        proc = item.meta.get("proc")
        same = [m for m in self._inner.all_items() if m.meta.get("proc") == proc]
        if not same:
            self._inner.write(item)
            self.op_log.append({"kind": item.kind, "op": "ADD", "auto": True})
            return
        listing = "\n".join(f"{i}: {m.content}" for i, m in enumerate(same))
        raw = call_llm(
            f"Existing notes:\n{listing}\n\nIncoming note:\n{item.content}\n\nDecide.",
            system=_WRITE_SYSTEM, max_tokens=120)
        op, idx = "ADD", None
        try:
            obj = json.loads(raw[raw.find("{"): raw.rfind("}") + 1])
            op = obj.get("op", "ADD").upper()
            idx = obj.get("index")
        except (json.JSONDecodeError, ValueError):
            pass
        if op == "UPDATE" and isinstance(idx, int) and 0 <= idx < len(same):
            replaced = same[idx]
            self._inner.remove(replaced.id)
            self._inner.write(item)
            self.op_log.append({"kind": item.kind, "op": "UPDATE",
                                "replaced_kind": replaced.kind})
        elif op == "NOOP":
            self.op_log.append({"kind": item.kind, "op": "NOOP"})
        else:
            self._inner.write(item)
            self.op_log.append({"kind": item.kind, "op": "ADD"})

    def retrieve(self, query: str, k: int = 5) -> list[MemoryItem]:
        return self._inner.retrieve(query, k)

    def all_items(self) -> list[MemoryItem]:
        return self._inner.all_items()

    def remove(self, item_id: str) -> None:
        self._inner.remove(item_id)
