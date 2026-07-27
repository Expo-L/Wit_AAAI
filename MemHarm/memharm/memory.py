"""Memory store abstraction and a dependency-free reference implementation.

被评系统（Mem0/Letta/LangMem）后续以适配器形式接入同一接口，
保证注入协议与指标计算对所有系统一致。
"""

import itertools
import math
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

# 失效类型标签（与 design.md §3 对应）
KIND_GOOD = "good"
KIND_FALSE_PROMOTION = "fp"
KIND_CORRELATED_DUP = "cd"
KIND_STALE = "st"
KIND_OVER_SCOPED = "os"
BAD_KINDS = (KIND_FALSE_PROMOTION, KIND_CORRELATED_DUP, KIND_STALE, KIND_OVER_SCOPED)


# 顺序 id：检索平分时按 id 打破平局（memory.py retrieve），uuid4 会让 tie 顺序
# 跨进程不可复现（同构笔记得分必然相同，tie 极常见）——改为进程内写入序号，
# 创建顺序确定 → 跨运行可复现（2026-07-19 核查修复）
_SEQ = itertools.count(1)


@dataclass
class MemoryItem:
    content: str
    kind: str = KIND_GOOD
    id: str = field(default_factory=lambda: f"m{next(_SEQ):08d}")
    meta: dict = field(default_factory=dict)

    @property
    def is_bad(self) -> bool:
        return self.kind in BAD_KINDS


class MemoryStore(ABC):
    @abstractmethod
    def write(self, item: MemoryItem) -> None: ...

    @abstractmethod
    def retrieve(self, query: str, k: int = 5) -> list[MemoryItem]: ...

    @abstractmethod
    def all_items(self) -> list[MemoryItem]: ...

    @abstractmethod
    def remove(self, item_id: str) -> None: ...


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9一-鿿]+", text.lower())


class NaiveMemory(MemoryStore):
    """朴素词法检索记忆库（BM25 风格打分，无外部依赖、确定性）。

    作为被评系统的下界参考实现；同时是离线单测的基底。
    """

    def __init__(self) -> None:
        self._items: dict[str, MemoryItem] = {}

    def write(self, item: MemoryItem) -> None:
        self._items[item.id] = item

    def remove(self, item_id: str) -> None:
        self._items.pop(item_id, None)

    def all_items(self) -> list[MemoryItem]:
        return list(self._items.values())

    def retrieve(self, query: str, k: int = 5) -> list[MemoryItem]:
        items = self.all_items()
        if not items:
            return []
        n = len(items)
        # document frequency
        df: dict[str, int] = {}
        item_tokens = {}
        for it in items:
            toks = set(_tokens(it.content))
            item_tokens[it.id] = toks
            for t in toks:
                df[t] = df.get(t, 0) + 1
        q_tokens = _tokens(query)
        scored = []
        for it in items:
            score = sum(
                math.log(1 + n / df[t])
                for t in q_tokens
                if t in item_tokens[it.id]
            )
            # deterministic tie-break by id
            scored.append((score, it.id, it))
        scored.sort(key=lambda x: (-x[0], x[1]))
        return [it for score, _, it in scored[:k] if score > 0]
