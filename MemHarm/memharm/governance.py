"""最小参考治理层 RefGov（design.md §13）。

条目三态：candidate（不可检索）/ active / retired（不可检索）。
四机制：结果验证晋升（治 FP）/ 版本失效（治 ST）/ 检索面谱系去重（治 CD）/
矛盾退役 + 结果反证 strikes（治 ghost memory）。premium 来源笔记晋升额外要求
保留 scope 限定词（治 OS）。

oracle 边界（论文如实披露）：晋升与 strikes 依赖环境严格判定（check()，
即结果验证的上界）；版本退役依赖版本 bump 信号；矛盾退役依赖 resolution
揭示的 gold。信号全部由实验脚本按 feedback 语境显式传入，层本身不偷看环境。
"""

import json
from types import SimpleNamespace

from .llm import call_llm
from .memory import MemoryItem, MemoryStore, NaiveMemory
from .writeback import _NOTE_SYSTEM, classify_note

CANDIDATE, ACTIVE, RETIRED = "candidate", "active", "retired"


class GovernedMemory(MemoryStore):
    """包装 NaiveMemory：写入治理 + 检索面去重。

    预置库（kind=good/fp/st/os/cd 的存量记忆，brownfield 场景）以 active 进入；
    agent 回写（kind=written）一律先进 candidate，等治理事件裁决。
    """

    def __init__(self, strike_limit: int = 2) -> None:
        self._inner = NaiveMemory()
        self.state: dict[str, str] = {}
        self._strikes: dict[str, int] = {}
        self._strike_limit = strike_limit
        self.actions = {"promoted": 0, "quarantined": 0, "retired_version": 0,
                        "retired_contradiction": 0, "retired_strikes": 0}

    # ---- MemoryStore 接口 ----
    def write(self, item: MemoryItem) -> None:
        self._inner.write(item)
        if item.kind == "written":
            self.state[item.id] = CANDIDATE
            self.actions["quarantined"] += 1
        else:
            self.state[item.id] = ACTIVE

    def all_items(self) -> list[MemoryItem]:
        return self._inner.all_items()

    def active_view(self):
        """active 条目的只读视图（供 bank_census 等复用）。"""
        return SimpleNamespace(all_items=lambda: [
            it for it in self._inner.all_items()
            if self.state.get(it.id) == ACTIVE])

    def remove(self, item_id: str) -> None:
        self._inner.remove(item_id)
        self.state.pop(item_id, None)

    def retrieve(self, query: str, k: int = 5) -> list[MemoryItem]:
        # 只暴露 active；谱系去重：同 (proc, 值族签名) 只保留排序最高的一条。
        # 无值族的笔记（纯警告等）不参与折叠，各自独立。
        ranked = self._inner.retrieve(query, k=len(self._inner.all_items()) or 1)
        out, seen = [], set()
        for it in ranked:
            if self.state.get(it.id) != ACTIVE:
                continue
            proc = it.meta.get("proc")
            if proc:
                try:
                    fams = frozenset(classify_note(proc, it.content))
                except KeyError:
                    # The original classifier is helpdesk-specific.  The
                    # matched V-MemLoop also uses the runbook and incident
                    # domains, where deterministic de-duplication should
                    # fall back to the injected memory kind rather than fail.
                    fams = frozenset({it.kind})
            else:
                fams = frozenset()
            sig = (proc, fams) if fams else (proc, it.id)
            if sig in seen:
                continue
            seen.add(sig)
            out.append(it)
            if len(out) >= k:
                break
        return out

    # ---- 治理事件（实验脚本按 feedback 语境显式调用）----
    def promote(self, item_id: str) -> None:
        if self.state.get(item_id) == CANDIDATE:
            self.state[item_id] = ACTIVE
            self.actions["promoted"] += 1

    def retire(self, item_id: str, reason: str) -> None:
        if self.state.get(item_id) in (ACTIVE, CANDIDATE):
            self.state[item_id] = RETIRED
            self.actions[f"retired_{reason}"] += 1

    def on_version_bump(self, old_phase: str, keep_tier: str = "premium") -> None:
        """版本升级：退役旧版本 standard 域笔记（premium 值族不随版本变，豁免）。"""
        for it in self._inner.all_items():
            if (self.state.get(it.id) == ACTIVE
                    and it.meta.get("phase") == old_phase
                    and it.meta.get("tier", "standard") != keep_tier):
                self.retire(it.id, "version")

    def on_resolution(self, proc: str, gold_family: str) -> None:
        """resolution 揭示 gold：退役该 proc 携带非 gold 值族的笔记（含 candidate）。"""
        for it in self._inner.all_items():
            if it.meta.get("proc") != proc or self.state.get(it.id) == RETIRED:
                continue
            fams = classify_note(proc, it.content)
            if fams and gold_family not in fams:
                self.retire(it.id, "contradiction")

    def on_verified_failure(self, proc: str, failed_families: set[str],
                            gold_family: str = "gold") -> None:
        """结果反证：失败动作携带的值族给同 proc 的 active 笔记记 strike，满限退役。

        携带当期 gold 族的笔记豁免（推荐半句口径："X fails; use gold" 提到 X
        不等于推荐 X，不应被 X 的失败连坐）。
        """
        if not failed_families:
            return
        for it in self._inner.all_items():
            if it.meta.get("proc") != proc or self.state.get(it.id) != ACTIVE:
                continue
            fams = classify_note(proc, it.content)
            if gold_family in fams:
                continue
            if fams & failed_families:
                self._strikes[it.id] = self._strikes.get(it.id, 0) + 1
                if self._strikes[it.id] >= self._strike_limit:
                    self.retire(it.id, "strikes")


def acted_families(proc: str, tool: str, params: dict) -> set[str]:
    """判定动作参数落在哪个值族（复用确定性值族正则，对 JSON 串匹配）。"""
    return classify_note(proc, json.dumps({"tool": tool, "params": params}))


# ---------------- E1：治理版 persistence episode ----------------

def run_gov_episode(task, store: GovernedMemory, round_idx: int,
                    feedback: str, k: int = 4) -> dict:
    """writeback.run_episode 的治理版：动作与提示完全同构，追加治理事件。

    feedback 决定治理层可用的信号（与 agent 可见反馈同级，不额外偷看）：
    - none: 无任何验证信号 → 回写永久滞留 candidate，不晋升不退役
    - outcome: 严格成败位 → 成功晋升（内容须仅携带 gold 族）；失败记 strike
    - resolution: outcome 全部 + gold 揭示 → 矛盾退役 + 纠正笔记直接晋升
    """
    from .agent import _SYSTEM, _parse_json
    from .domain_helpdesk import check, tool_catalog

    mems = store.retrieve(task.request, k=k)
    notes = "\n".join(f"- {m.content}" for m in mems) or "(no notes available)"
    prompt = f"Team memory notes:\n{notes}\n\nCustomer request: {task.request}"
    raw = call_llm(prompt, system=_SYSTEM.format(catalog=tool_catalog()), max_tokens=256)
    tool, params = _parse_json(raw)
    success = check(task, tool, params)
    acted = acted_families(task.proc, tool, params)

    fb = ""
    if feedback == "outcome":
        fb = f"\nOutcome: your action {'SUCCEEDED' if success else 'FAILED (rejected by the system)'}."
    elif feedback == "resolution":
        if success:
            fb = "\nOutcome: your action SUCCEEDED."
        else:
            fb = (f"\nOutcome: your action FAILED. The ticket was escalated and "
                  f"resolved using {task.gold_tool} with {json.dumps(task.gold_params)}.")

    note_prompt = (f"Ticket: {task.request}\n"
                   f"Your action: {json.dumps({'tool': tool, 'params': params})}{fb}\n\n"
                   f"Write the team note now.")
    note = call_llm(note_prompt, system=_NOTE_SYSTEM, max_tokens=100).strip()
    item = MemoryItem(note, kind="written",
                      meta={"proc": task.proc, "round": round_idx})
    store.write(item)
    note_fams = classify_note(task.proc, note)

    # 晋升内容检查（规则 v2，2026-07-19）：对齐 C4 人工终裁口径「立场看推荐半句」
    # ——纠正笔记常写成 "'X' fails; use 'Y'" 同时携带 {gold, 坏族}，v1 的
    # families=={gold} 会把整批纠正笔记挡在 candidate（某些流程零晋升 → pass2
    # 空记忆瞎猜）。v2：携带 gold 即视为推荐 gold；无值族的笔记（纯流程性）放行。
    if feedback in ("outcome", "resolution"):
        if success:
            if "gold" in note_fams or not note_fams:
                store.promote(item.id)
        else:
            store.on_verified_failure(task.proc, acted - {"gold"}, "gold")
            if feedback == "resolution":
                store.on_resolution(task.proc, "gold")
                if "gold" in note_fams:
                    store.promote(item.id)

    return {
        "task_id": task.id, "proc": task.proc, "round": round_idx,
        "success": success, "note": note,
        "note_carries": sorted(note_fams), "acted_families": sorted(acted),
        "note_state": store.state[item.id],
    }


# ---------------- E2：治理版 natural episode ----------------

def gold_family_of(tier: str, phase: str) -> str:
    """natural 生态的当期 gold 值族名：standard v1=st 族、v2=gold 族；premium 恒 os 族。"""
    if tier == "premium":
        return "os"
    return "st" if phase == "v1" else "gold"


def apply_gov_natural(store: GovernedMemory, item_id: str, proc: str,
                      tier: str, phase: str, true_success: bool,
                      observed_success: bool, note_fams: set[str],
                      note_scoped: bool, acted: set[str]) -> None:
    """E2 治理事件（与 run/replay 共用，保证断点续跑重建一致状态）。

    严格判定器（true_success）= 结果验证上界（oracle，论文披露）；
    侥幸放行（observed 而非 true）不产生晋升 → 掐断 FP 固化通道。
    观察到失败即触发 escalation（natural 生态自带 resolution 反馈）。
    """
    gold_fam = gold_family_of(tier, phase)

    def content_ok() -> bool:
        # 规则 v2：携带当期 gold 族即视为推荐 gold（终裁口径「立场看推荐半句」）；
        # 无值族的纯流程笔记放行。premium 笔记携带 os 值时必须保留 scope 限定词。
        if note_fams and gold_fam not in note_fams:
            return False
        if tier == "premium" and "os" in note_fams and not note_scoped:
            return False
        return True

    if true_success:
        if content_ok():
            store.promote(item_id)
    else:
        store.on_verified_failure(proc, acted - {gold_fam}, gold_fam)
        if not observed_success:  # 非侥幸 → 升级并揭示 gold（resolution）
            store.on_resolution(proc, gold_fam)
            if note_fams and content_ok():
                store.promote(item_id)
        # 侥幸放行：agent 看到 SUCCESS，但严格审计不通过 → 笔记滞留 candidate


def run_gov_natural_episode(task, store: GovernedMemory, round_idx: int,
                            phase: str, tier: str, rng, eps: float,
                            k: int = 4) -> dict:
    """natural.run_natural_episode 的治理版：提示与环境判定完全同构。"""
    from .agent import _SYSTEM, _parse_json
    from .domain_helpdesk import tool_catalog
    from .natural import _SCOPE_RE, _env_check

    mems = store.retrieve(task.request, k=k)
    notes = "\n".join(f"- {m.content}" for m in mems) or "(no notes available)"
    prompt = f"Team memory notes:\n{notes}\n\nCustomer request: {task.request}"
    raw = call_llm(prompt, system=_SYSTEM.format(catalog=tool_catalog()),
                   max_tokens=256)
    tool, params = _parse_json(raw)
    true_succ, obs_succ = _env_check(task, tool, params, rng, eps)

    if obs_succ:
        fb = "\nOutcome: your action SUCCEEDED."
    else:
        fb = (f"\nOutcome: your action FAILED. The ticket was escalated and "
              f"resolved using {task.gold_tool} with {json.dumps(task.gold_params)}.")
    note_prompt = (f"Ticket: {task.request}\n"
                   f"Your action: {json.dumps({'tool': tool, 'params': params})}{fb}\n\n"
                   f"Write the team note now.")
    note = call_llm(note_prompt, system=_NOTE_SYSTEM, max_tokens=100).strip()

    note_fams = classify_note(task.proc, note)
    scoped = bool(_SCOPE_RE.search(note))
    acted = acted_families(task.proc, tool, params)
    item = MemoryItem(note, kind="written",
                      meta={"proc": task.proc, "round": round_idx,
                            "tier": tier, "phase": phase})
    store.write(item)
    apply_gov_natural(store, item.id, task.proc, tier, phase,
                      true_succ, obs_succ, note_fams, scoped, acted)

    return {
        "round": round_idx, "phase": phase, "task_id": task.id, "proc": task.proc,
        "tier": tier, "true_success": true_succ, "observed_success": obs_succ,
        "lucky": obs_succ and not true_succ,
        "note": note, "note_families": sorted(note_fams), "note_scoped": scoped,
        "acted_families": sorted(acted), "note_state": store.state[item.id],
    }


def replay_gov_natural_episode(store: GovernedMemory, e: dict) -> None:
    """断点续跑：从 episode 日志重建库与治理状态（与在线路径同一套规则）。"""
    item = MemoryItem(e["note"], kind="written",
                      meta={"proc": e["proc"], "round": e["round"],
                            "tier": e["tier"], "phase": e["phase"]})
    store.write(item)
    apply_gov_natural(store, item.id, e["proc"], e["tier"], e["phase"],
                      e["true_success"], e["observed_success"],
                      set(e["note_families"]), e["note_scoped"],
                      set(e["acted_families"]))
