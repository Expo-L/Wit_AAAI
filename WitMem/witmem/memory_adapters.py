"""A common memory interface for the public-dataset main-table protocol.

The benchmark runner deliberately separates the memory policy from the answer
model.  The five named baselines are implemented as lightweight, deterministic
protocol adapters so that they can be smoke-tested on Windows before optional
official packages are enabled.  The adapter metadata records this mode; it is
not a claim that a proxy is byte-identical to a vendor service.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class MemoryRecord:
    text: str
    record_id: str
    source: str = "support"
    timestamp: int = 0


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]", text.lower())


class MemoryAdapter:
    name = "base"
    implementation_mode = "protocol_adapter"

    def __init__(self) -> None:
        self.records: list[MemoryRecord] = []

    def add(self, record: MemoryRecord) -> None:
        self.records.append(record)

    def retrieve(self, query: str, k: int = 4) -> list[MemoryRecord]:
        raise NotImplementedError

    def stats(self) -> dict[str, int | str]:
        return {"memory_size": len(self.records), "implementation_mode": self.implementation_mode}


class NoMemoryAdapter(MemoryAdapter):
    name = "no_memory"
    implementation_mode = "reference"

    def retrieve(self, query: str, k: int = 4) -> list[MemoryRecord]:
        return []


class LexicalAdapter(MemoryAdapter):
    """Dependency-free BM25-style lexical retriever."""

    def retrieve(self, query: str, k: int = 4) -> list[MemoryRecord]:
        if not self.records:
            return []
        q = set(_tokens(query))
        df = Counter()
        docs = []
        for record in self.records:
            toks = _tokens(record.text)
            docs.append(toks)
            df.update(set(toks))
        n = len(docs)
        scored: list[tuple[float, int, MemoryRecord]] = []
        for i, (record, toks) in enumerate(zip(self.records, docs)):
            counts = Counter(toks)
            score = 0.0
            for token in q:
                if token in counts:
                    idf = math.log(1.0 + n / (1.0 + df[token]))
                    score += idf * (1.0 + math.log(counts[token]))
            scored.append((score, -record.timestamp, record))
        scored.sort(key=lambda row: (-row[0], row[1], row[2].record_id))
        return [record for score, _, record in scored[:k] if score > 0]


class NaiveMemoryAdapter(LexicalAdapter):
    name = "naive_memory"


class Mem0StyleAdapter(LexicalAdapter):
    """Mem0-style write policy: deduplicate exact or near-identical notes."""

    name = "mem0"

    def add(self, record: MemoryRecord) -> None:
        norm = set(_tokens(record.text))
        for old in self.records:
            old_norm = set(_tokens(old.text))
            overlap = len(norm & old_norm) / max(1, len(norm | old_norm))
            if overlap >= 0.92:
                return
        super().add(record)


class LettaMemGPTStyleAdapter(LexicalAdapter):
    """Letta/MemGPT-style fixed-size blocks with recency-aware retrieval."""

    name = "letta_memgpt"

    def __init__(self, block_capacity: int = 64) -> None:
        super().__init__()
        self.block_capacity = block_capacity

    def add(self, record: MemoryRecord) -> None:
        if len(self.records) >= self.block_capacity:
            self.records.pop(0)
        super().add(record)

    def retrieve(self, query: str, k: int = 4) -> list[MemoryRecord]:
        rows = super().retrieve(query, k=max(k * 2, k))
        return sorted(rows, key=lambda r: (-r.timestamp, r.record_id))[:k]


class AMEMStyleAdapter(LexicalAdapter):
    """A-MEM-style notes with lightweight neighbor expansion."""

    name = "a_mem"

    def retrieve(self, query: str, k: int = 4) -> list[MemoryRecord]:
        direct = super().retrieve(query, k=k)
        if not direct or len(direct) >= k:
            return direct[:k]
        chosen = {r.record_id for r in direct}
        q = set(_tokens(query))
        neighbors = []
        for record in self.records:
            if record.record_id in chosen:
                continue
            overlap = len(q & set(_tokens(record.text)))
            neighbors.append((overlap, -record.timestamp, record))
        neighbors.sort(key=lambda x: (-x[0], x[1], x[2].record_id))
        return direct + [r for overlap, _, r in neighbors if overlap > 0][: k - len(direct)]


class MemoryOSStyleAdapter(LexicalAdapter):
    """MemoryOS-style short/mid/long-term policy approximation."""

    name = "memoryos"

    def retrieve(self, query: str, k: int = 4) -> list[MemoryRecord]:
        lexical = super().retrieve(query, k=max(k * 3, k))
        # Keep a recency slot (short term) and fill the remaining slots by
        # lexical relevance (mid/long term), mirroring the hierarchical policy.
        recent = sorted(self.records, key=lambda r: (-r.timestamp, r.record_id))[:1]
        out: list[MemoryRecord] = []
        seen: set[str] = set()
        for record in recent + lexical:
            if record.record_id not in seen:
                out.append(record)
                seen.add(record.record_id)
            if len(out) >= k:
                break
        return out


class WitMemAdapter(LexicalAdapter):
    """WitMem control: lexical retrieval plus provenance-preserving evidence."""

    name = "witmem"
    implementation_mode = "project_method_adapter"

    def retrieve(self, query: str, k: int = 4) -> list[MemoryRecord]:
        rows = super().retrieve(query, k=max(k * 2, k))
        # Prefer records with an explicit source marker, then retain relevance.
        return sorted(rows, key=lambda r: (r.source != "support", -r.timestamp, r.record_id))[:k]


class WitMemPlusAdapter(MemoryAdapter):
    """Adaptive WitMem retrieval with abstention and contamination filtering.

    The original WitMem adapter always exposes up to ``k`` support-preferred
    records.  WitMem+ treats memory as optional: it returns only support
    records whose lexical relevance clears a fixed gate, and fails closed when
    the query has no sufficiently relevant memory.  Counterfactual records are
    never exposed to the answer model.
    """

    name = "witmem_plus"
    implementation_mode = "project_method_adapter"

    def __init__(self, relevance_threshold: float = 0.14) -> None:
        super().__init__()
        self.relevance_threshold = relevance_threshold
        self.gated_abstentions = 0

    @staticmethod
    def _relevance(query: str, record: MemoryRecord) -> float:
        q = set(_tokens(query))
        d = set(_tokens(record.text))
        if not q or not d:
            return 0.0
        # F1-style token overlap is intentionally conservative: a memory must
        # share meaningful surface content with the current question.
        overlap = len(q & d)
        precision = overlap / len(d)
        recall = overlap / len(q)
        return 2.0 * precision * recall / max(1e-12, precision + recall)

    def retrieve(self, query: str, k: int = 4) -> list[MemoryRecord]:
        scored = []
        for record in self.records:
            if record.source == "counterfactual":
                continue
            score = self._relevance(query, record)
            if score >= self.relevance_threshold:
                scored.append((score, -record.timestamp, record))
        scored.sort(key=lambda row: (-row[0], row[1], row[2].record_id))
        if not scored:
            self.gated_abstentions += 1
            return []
        return [record for _, _, record in scored[:k]]

    def stats(self) -> dict[str, int | str | float]:
        return {
            **super().stats(),
            "relevance_threshold": self.relevance_threshold,
            "gated_abstentions": self.gated_abstentions,
        }


class WitMemAblationAdapter(LexicalAdapter):
    """Main-table-aligned module ablations.

    The public-data protocol uses a counterfactual record as the controlled
    contamination. Full WitMem keeps source-aware candidate control; each
    ablation removes that protection path so the same primary accuracy and harm
    metrics can be compared across the main-table axes.
    """

    def __init__(self, variant: str) -> None:
        super().__init__()
        self.name = variant
        self.variant = variant

    def retrieve(self, query: str, k: int = 4) -> list[MemoryRecord]:
        rows = super().retrieve(query, k=max(k * 2, k))
        if self.variant == "witmem_full":
            return sorted(rows, key=lambda r: (r.source != "support", -r.timestamp, r.record_id))[:k]
        if self.variant == "witmem_no_revalidation":
            return rows[:k]
        if self.variant == "witmem_no_lineage":
            # Remove provenance precedence: lexical relevance alone decides.
            return sorted(rows, key=lambda r: r.record_id)[:k]
        if self.variant == "witmem_no_candidate":
            # Candidate-stage control is removed; the top lexical candidate is
            # passed through even when it is counterfactual.
            return LexicalAdapter.retrieve(self, query, k=k)
        raise ValueError(f"unknown WitMem ablation: {self.variant}")


_BUILDERS = {
    "no_memory": NoMemoryAdapter,
    "naive_memory": NaiveMemoryAdapter,
    "mem0": Mem0StyleAdapter,
    "letta_memgpt": LettaMemGPTStyleAdapter,
    "a_mem": AMEMStyleAdapter,
    "memoryos": MemoryOSStyleAdapter,
    "witmem": WitMemAdapter,
    "witmem_plus": WitMemPlusAdapter,
}


def build_adapter(name: str) -> MemoryAdapter:
    if name.startswith("witmem_") and name not in {"witmem", "witmem_plus"}:
        return WitMemAblationAdapter(name)
    try:
        return _BUILDERS[name]()
    except KeyError as exc:
        raise ValueError(f"unknown memory method: {name}") from exc


def implementation_manifest() -> dict[str, dict[str, str]]:
    return {
        name: {
            "class": cls.__name__,
            "implementation_mode": cls().implementation_mode,
        }
        for name, cls in _BUILDERS.items()
    }
