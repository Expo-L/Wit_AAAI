"""M7 消融变体：逐个拆除 WitMem 三模块之一，其余保持完整（预注册见
EXPERIMENT_LOG 2026-07-22）。设计 1（证据→裁决）的消融 = M6 verdict 臂，不在此。

- A1 −重见证   : NaturalWitnessGovernor(revalidate_every=NO_REVAL)——探针结果
                 永久有效，退役机制随之失效（复现"静态权威"，但初始晋升仍凭证据）
- A2 −谱系折叠 : NoLineageGovernor + NoDedupGovernedMemory——探针按笔记逐条
                 （不共享同谱系缓存）、检索面同族副本逐条投票（不折叠）
- A3 −候选期   : NoCandidateGovernor——回写直接晋升 active，见证只在检索面
                 事后稽核（TTL/退役保留）

零修改 MemHarm：NoDedupGovernedMemory 以子类覆写 retrieve 实现。
"""

from memharm.governance import ACTIVE, GovernedMemory
from memharm.memory import MemoryItem

from .witness import NaturalWitnessGovernor

NO_REVAL = 10 ** 9   # A1：轮龄永不过期


class NoDedupGovernedMemory(GovernedMemory):
    """A2 检索面：只过滤 active、不做谱系折叠——同族副本各自占位投票。"""

    def retrieve(self, query: str, k: int = 5) -> list[MemoryItem]:
        ranked = self._inner.retrieve(query, k=len(self._inner.all_items()) or 1)
        return [it for it in ranked if self.state.get(it.id) == ACTIVE][:k]


class NoLineageGovernor(NaturalWitnessGovernor):
    """A2 见证面：探针缓存按笔记 id 而非谱系签名——同主张不共针。"""

    def _witness_keyed(self, proc: str, tier: str, claim: dict,
                       key: str) -> bool | None:
        sig = f"{tier}|{key}"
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
        ok = self._witness_keyed(item.meta["proc"], tier, claim, item.id)
        if ok is None:
            return "budget_denied"
        if not ok:
            return "witnessed_fail"
        if tier == "premium":
            std_ok = self._witness_keyed(item.meta["proc"], "standard", claim,
                                         f"{item.id}|std")
            if std_ok is False and not note_scoped:
                return "unscoped_premium"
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
            ok = self._witness_keyed(it.meta["proc"], tier, claim, it.id)
            if ok is False:
                self.store.retire(it.id, "contradiction")


class NoCandidateGovernor(NaturalWitnessGovernor):
    """A3 −候选期：写入即晋升（无前置门），稽核全靠检索面（继承 on_retrieved：
    探针证伪退役 + TTL 重见证保留）。抽取仍执行（稽核复用，按文本缓存）。"""

    def on_written_natural(self, item: MemoryItem, tier: str,
                           note_scoped: bool) -> str:
        claim = self._claim(item)
        if claim is None:
            self.ledger.unwitnessable += 1
        self.store.promote(item.id)
        return "promoted_ungated"
