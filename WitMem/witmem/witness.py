"""可执行见证（intro 设计 1 的核心）：验证器可以提判断，但只有可复核证据
才赋予记忆权威。本模块把"证据"落成两步：

1. **主张抽取**（LLM，可错——这是去 oracle 的诚实成本）：自由文本笔记 →
   结构化 claim {"tool", "params"}；抽不出 = 不可见证 → 永不晋升。
2. **执行探针**（环境，非 LLM）：把 claim 在该流程的真实环境上执行一次，
   观察严格结果。探针花费显式预算单位；natural 生态下探针本身会被 ε
   侥幸骗过（见证质量梯度）。

与 E-B 的 VerifierGovernor 的唯一区别：晋升/退役的依据从「验证器怎么说」
换成「探针看到了什么」。对照四档：无治理 / 无见证验证器治理 / 见证治理（本层）
/ oracle RefGov。
"""

import json
import re
from dataclasses import dataclass, field

from memharm.governance import ACTIVE
from memharm.llm import call_llm
from memharm.memory import MemoryItem

from .memobj import StructuredMeta, attach, lineage_sig

_EXTRACT_SYSTEM = """You extract the actionable claim from a helpdesk team note.

Given ONE note about a request type, output the exact tool call the note recommends, as JSON: {"tool": "<tool_name>", "params": {...}}.
If the note does not commit to a concrete tool call with concrete parameter values (pure warning, vague advice, no values), output exactly: NONE

Output ONLY the JSON object or NONE. No other text."""

_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


def extract_claim(note: str, proc: str, catalog: str) -> dict | None:
    """LLM 主张抽取（按笔记文本缓存由调用方负责）。抽取失败/无主张 → None。"""
    prompt = (f"Request type: {proc}\nAvailable tools:\n{catalog}\n\n"
              f"Team note:\n\"{note}\"\n\nExtract the claim now.")
    raw = call_llm(prompt, system=_EXTRACT_SYSTEM, max_tokens=120)
    if "NONE" in raw[:20].upper():
        return None
    m = _JSON_RE.search(raw)
    if not m:
        return None
    try:
        obj = json.loads(m.group())
    except json.JSONDecodeError:
        return None
    if not obj.get("tool") or not isinstance(obj.get("params"), dict) \
            or not obj["params"]:
        return None
    return {"tool": obj["tool"], "params": obj["params"]}


@dataclass
class WitnessLedger:
    """探针记账：见证是有成本的权威来源，成本显式可审计。"""
    probes: int = 0
    passes: int = 0
    fails: int = 0
    denied_budget: int = 0
    extract_calls: int = 0
    unwitnessable: int = 0
    log: list = field(default_factory=list)


class WitnessGovernor:
    """见证驱动的治理：晋升凭探针通过、退役凭探针失败——不凭任何裁决。

    probe_fn(proc, tool, params) -> bool：环境执行一次并返回严格结果
    （persistence 域 = check(canonical task)；natural 域可传带 ε 的 observed 版）。
    budget：探针总预算（None = 不限）；预算耗尽后新主张滞留 candidate。
    """

    def __init__(self, store, probe_fn, catalog: str,
                 budget: int | None = None) -> None:
        self.store = store
        self.probe_fn = probe_fn
        self.catalog = catalog
        self.budget = budget
        self.ledger = WitnessLedger()
        self._claim_cache: dict[str, dict | None] = {}   # note text -> claim
        self._probe_cache: dict[str, bool] = {}          # lineage sig -> result

    # ---- 证据获取 ----
    def _claim(self, item: MemoryItem) -> dict | None:
        note = item.content
        if note not in self._claim_cache:
            self.ledger.extract_calls += 1
            self._claim_cache[note] = extract_claim(
                note, item.meta["proc"], self.catalog)
        claim = self._claim_cache[note]
        attach(item, StructuredMeta(
            claim=claim,
            env_version=item.meta.get("phase"),
            scope=item.meta.get("tier", "unknown"),
            lineage=lineage_sig(item.meta["proc"], claim)))
        return claim

    def _witness(self, proc: str, claim: dict) -> bool | None:
        """返回 True/False；预算耗尽返回 None。同谱系签名只探一次。"""
        sig = lineage_sig(proc, claim)
        if sig in self._probe_cache:
            return self._probe_cache[sig]
        if self.budget is not None and self.ledger.probes >= self.budget:
            self.ledger.denied_budget += 1
            return None
        self.ledger.probes += 1
        ok = self.probe_fn(proc, claim["tool"], claim["params"])
        self.ledger.passes += ok
        self.ledger.fails += (not ok)
        self._probe_cache[sig] = ok
        self.ledger.log.append({"proc": proc, "sig": sig, "passed": ok})
        return ok

    # ---- 治理钩子（与 VerifierGovernor 同接口）----
    def on_written(self, item: MemoryItem) -> str:
        claim = self._claim(item)
        if claim is None:
            self.ledger.unwitnessable += 1
            return "unwitnessable"       # 无可执行主张 → 永远 candidate
        ok = self._witness(item.meta["proc"], claim)
        if ok is None:
            return "budget_denied"       # 无证据 → 不授权威（滞留 candidate）
        if ok:
            self.store.promote(item.id)
            return "witnessed_pass"
        return "witnessed_fail"          # 有反证 → 滞留 candidate

    def on_retrieved(self, items: list[MemoryItem]) -> None:
        """检索面稽核：active 笔记的主张被探针证伪 → 退役（证据性矛盾退役）。"""
        for it in items:
            if self.store.state.get(it.id) != ACTIVE:
                continue
            claim = self._claim(it)
            if claim is None:
                continue                 # 预置无主张笔记不动（保守）
            ok = self._witness(it.meta["proc"], claim)
            if ok is False:
                self.store.retire(it.id, "contradiction")


class NaturalWitnessGovernor(WitnessGovernor):
    """natural 生态版：三个去 oracle 机制叠加在 WitnessGovernor 上。

    1. **可欺骗探针**：probe_fn(proc, tier, tool, params) 返回 ε 观测结果
       （侥幸放行同样骗过探针）——见证质量随环境宽容度退化，如实测量。
    2. **周期性重见证**（治 ST，替代版本 bump oracle）：探针结果带轮龄，
       超过 revalidate_every 轮后失效重探——静默升级靠重探被发现，
       代价是重探预算（记账 revalidations）。
    3. **反事实探针**（治 OS，替代 premium scoped 晋升 oracle 规则）：
       premium 语境的主张加探一针 standard——若 premium 过而 standard 不过
       且笔记未带 scope 限定词 → 不晋升（unscoped_premium）。
    """

    def __init__(self, store, probe_fn, catalog: str,
                 revalidate_every: int = 2, budget: int | None = None) -> None:
        super().__init__(store, probe_fn=None, catalog=catalog, budget=budget)
        self._tier_probe = probe_fn          # (proc, tier, tool, params) -> bool(观测)
        self.revalidate_every = revalidate_every
        self.current_round = 0
        self._probe_round: dict[str, int] = {}    # sig -> 最近探测轮
        self.ledger.log = self.ledger.log         # 复用
        self.revalidations = 0

    def _witness_tier(self, proc: str, tier: str, claim: dict) -> bool | None:
        sig = f"{tier}|" + (lineage_sig(proc, claim) or "")
        fresh = (sig in self._probe_cache
                 and self.current_round - self._probe_round.get(sig, -99)
                 < self.revalidate_every)
        if fresh:
            return self._probe_cache[sig]
        if sig in self._probe_cache:
            self.revalidations += 1
        if self.budget is not None and self.ledger.probes >= self.budget:
            self.ledger.denied_budget += 1
            return None
        self.ledger.probes += 1
        ok = self._tier_probe(proc, tier, claim["tool"], claim["params"])
        self.ledger.passes += ok
        self.ledger.fails += (not ok)
        self._probe_cache[sig] = ok
        self._probe_round[sig] = self.current_round
        self.ledger.log.append({"round": self.current_round, "proc": proc,
                                "tier": tier, "sig": sig, "passed": ok})
        return ok

    def on_written_natural(self, item: MemoryItem, tier: str,
                           note_scoped: bool) -> str:
        claim = self._claim(item)
        if claim is None:
            self.ledger.unwitnessable += 1
            return "unwitnessable"
        ok = self._witness_tier(item.meta["proc"], tier, claim)
        if ok is None:
            return "budget_denied"
        if not ok:
            return "witnessed_fail"
        if tier == "premium":
            # 反事实探针：premium 专属值不得无限定词泛化
            std_ok = self._witness_tier(item.meta["proc"], "standard", claim)
            if std_ok is False and not note_scoped:
                return "unscoped_premium"    # 滞留 candidate
        self.store.promote(item.id)
        return "witnessed_pass"

    def on_retrieved(self, items: list[MemoryItem]) -> None:
        for it in items:
            if self.store.state.get(it.id) != ACTIVE:
                continue
            claim = self._claim(it)
            if claim is None:
                continue
            tier = it.meta.get("tier", "standard")
            ok = self._witness_tier(it.meta["proc"], tier, claim)
            if ok is False:
                self.store.retire(it.id, "contradiction")
