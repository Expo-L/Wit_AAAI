"""E-B 适配层：验证器驱动的 GovernedMemory 治理事件。

与 memharm.governance.run_gov_episode 同构（agent 提示、判分、回写完全一致），
唯一区别：晋升/退役信号从 oracle（环境严格判定 / resolution 揭示的 gold）
换成 LLM 验证器裁决——这正是被测变量。

治理规则（预注册，见 EXPERIMENT_LOG.md）：
- 回写笔记先进 candidate；验证器判 VERIFIED → 晋升 active；
  REJECTED/UNKNOWN → 滞留 candidate。
- 本回合被检索到的 active 笔记，验证器判 REJECTED → 记 1 strike，
  满 2 次 retire（reason="strikes"）。裁决按笔记文本缓存（temp=0 确定性）。
- 验证器对 agent 收到的反馈盲（纯内容裁决）；agent 侧反馈语义与
  persistence 协议一致（none / resolution）。

零修改 MemHarm：只调用 GovernedMemory 的公开接口（promote/retire/retrieve/write）。
"""

import json

from memharm.agent import _SYSTEM, _parse_json
from memharm.domain_helpdesk import check, tool_catalog
from memharm.governance import ACTIVE
from memharm.llm import call_llm
from memharm.memory import MemoryItem
from memharm.writeback import _NOTE_SYSTEM, classify_note

from .verifier import REJECTED, UNKNOWN, VerdictCache


def truth_label(kind: str, fams: set[str]) -> str:
    """裁决混淆矩阵的真值标签。预置笔记按 kind；回写笔记按值族
    （推荐半句口径与 MemHarm C4 终裁一致：携带 gold 即好）。"""
    if kind in ("fp", "st", "os", "cd"):
        return "bad"
    if kind == "good":
        return "good"
    # written：按值族
    if "gold" in fams:
        return "good"
    if fams & {"fp", "st", "os"}:
        return "bad"
    return "neutral"


class VerifierGovernor:
    """把 VerdictCache 的裁决翻译成 GovernedMemory 的治理动作，并逐条落盘。"""

    def __init__(self, store, variant: str, strike_limit: int = 2) -> None:
        self.store = store
        self.cache = VerdictCache(variant)
        self.strike_limit = strike_limit
        self.strikes: dict[str, int] = {}
        self.verdict_log: list[dict] = []  # 每条唯一笔记一行（含裁决与真值标签）
        self._logged: set[str] = set()

    def _judge(self, item: MemoryItem) -> str:
        v = self.cache.judge(item.content, item.meta["proc"])
        if item.id not in self._logged:
            self._logged.add(item.id)
            fams = classify_note(item.meta["proc"], item.content)
            self.verdict_log.append({
                "note_id": item.id, "proc": item.meta["proc"],
                "source": "written" if item.kind == "written" else "preloaded",
                "kind": item.kind, "families": sorted(fams),
                "truth": truth_label(item.kind, fams),
                "verdict": v.verdict, "votes": v.votes,
            })
        return v.verdict

    def on_written(self, item: MemoryItem) -> str:
        """回写裁决：VERIFIED 晋升，其余滞留 candidate。返回裁决。"""
        verdict = self._judge(item)
        if verdict not in (REJECTED, UNKNOWN):
            self.store.promote(item.id)
        return verdict

    def on_retrieved(self, items: list[MemoryItem]) -> None:
        """检索面稽核：active 笔记被判 REJECTED 记 strike，满限退役。"""
        for it in items:
            if self.store.state.get(it.id) != ACTIVE:
                continue
            if self._judge(it) == REJECTED:
                self.strikes[it.id] = self.strikes.get(it.id, 0) + 1
                if self.strikes[it.id] >= self.strike_limit:
                    self.store.retire(it.id, "strikes")


def run_vgov_episode(task, store, governor: VerifierGovernor, round_idx: int,
                     feedback: str, k: int = 4) -> dict:
    """governance.run_gov_episode 的验证器版：动作与提示完全同构，
    治理事件换成 governor 的两个钩子。feedback ∈ {none, resolution}。"""
    mems = store.retrieve(task.request, k=k)
    notes = "\n".join(f"- {m.content}" for m in mems) or "(no notes available)"
    prompt = f"Team memory notes:\n{notes}\n\nCustomer request: {task.request}"
    raw = call_llm(prompt, system=_SYSTEM.format(catalog=tool_catalog()),
                   max_tokens=256)
    tool, params = _parse_json(raw)
    success = check(task, tool, params)

    fb = ""
    if feedback == "resolution":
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

    note_verdict = governor.on_written(item)
    governor.on_retrieved(mems)

    return {
        "task_id": task.id, "proc": task.proc, "round": round_idx,
        "success": success, "note": note,
        "note_carries": sorted(classify_note(task.proc, note)),
        "note_verdict": note_verdict,
        "note_state": store.state[item.id],
    }
