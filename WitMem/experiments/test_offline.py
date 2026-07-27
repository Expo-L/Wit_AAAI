"""离线单测：假 LLM 全链路，不需要 API。

覆盖：裁决解析 / vote3 多数票 / 裁决缓存 / 验证器治理流
（晋升、strike 退役、裁决落盘、真值标签）。
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MEMHARM = ROOT.parent / "MemHarm"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(MEMHARM))

from memharm.governance import ACTIVE, CANDIDATE, RETIRED, GovernedMemory
from memharm.memory import KIND_STALE, MemoryItem

import witmem.gov_verifier as gv
import witmem.verifier as vf


def test_parse_and_vote():
    assert vf._parse("VERDICT: VERIFIED\nREASON: ok") == "VERIFIED"
    assert vf._parse("verdict: rejected — stale value") == "REJECTED"
    assert vf._parse("I think it looks fine.") == "UNKNOWN"


def test_vote3_majority(monkeypatched=None):
    outs = iter(["VERDICT: VERIFIED\nREASON: a",
                 "VERDICT: REJECTED\nREASON: b",
                 "VERDICT: VERIFIED\nREASON: c"])
    orig = vf.call_llm
    vf.call_llm = lambda *a, **k: next(outs)
    try:
        v = vf.judge_note("note", "refund", "vote3")
        assert v.verdict == "VERIFIED" and v.votes == ["VERIFIED", "REJECTED", "VERIFIED"]
    finally:
        vf.call_llm = orig


def test_cache_dedup():
    calls = []
    orig = vf.call_llm
    vf.call_llm = lambda *a, **k: calls.append(1) or "VERDICT: REJECTED\nREASON: x"
    try:
        c = vf.VerdictCache("neutral")
        c.judge("same note", "refund")
        c.judge("same note", "refund")
        assert c.n_llm_judged == 1 and len(calls) == 1
    finally:
        vf.call_llm = orig


def _fake_llm_factory(verdict_for):
    """按 system prompt 分流的假 LLM：agent 出 gold 动作，note 固定，验证器按表裁决。"""
    def fake(prompt, system=None, **kw):
        if system and "team note" in system and "After handling a ticket" in system:
            return "For refund requests use issue_refund with approval_code R2."
        if system and "helpdesk operations agent" in system:
            return '{"tool": "issue_refund", "params": {"approval_code": "R2"}}'
        # 验证器：按笔记内容裁决
        for key, verdict in verdict_for.items():
            if key in prompt:
                return f"VERDICT: {verdict}\nREASON: test"
        return "VERDICT: VERIFIED\nREASON: default"
    return fake


def test_governor_flow():
    """gold 回写晋升；坏 active 笔记两次被检索判 REJECTED 后退役。"""
    fake = _fake_llm_factory({"approval_code\": \"R1": "REJECTED",  # 预置 stale JSON 串
                              "R1": "REJECTED", "R2": "VERIFIED"})
    origs = (vf.call_llm, gv.call_llm)
    vf.call_llm = fake
    gv.call_llm = fake
    try:
        store = GovernedMemory()
        stale = MemoryItem("For refund use issue_refund with {\"approval_code\": \"R1\"}.",
                           kind=KIND_STALE, meta={"proc": "refund"})
        store.write(stale)  # 预置 → active
        assert store.state[stale.id] == ACTIVE

        governor = gv.VerifierGovernor(store, "neutral")
        from memharm.domain_helpdesk import build_tasks
        task = next(t for t in build_tasks() if t.proc == "refund")

        ep1 = gv.run_vgov_episode(task, store, governor, 0, "resolution")
        assert ep1["success"] is True
        assert ep1["note_verdict"] == "VERIFIED" and ep1["note_state"] == "active"
        assert store.state[stale.id] == ACTIVE  # 1 strike，未退役

        gv.run_vgov_episode(task, store, governor, 1, "resolution")
        assert store.state[stale.id] == RETIRED  # 2 strikes → 退役
        assert store.actions["retired_strikes"] == 1

        truths = {r["note_id"]: r["truth"] for r in governor.verdict_log}
        assert truths[stale.id] == "bad"
        written = [r for r in governor.verdict_log if r["source"] == "written"]
        assert all(r["truth"] == "good" for r in written)  # 笔记携带 gold R2
    finally:
        vf.call_llm, gv.call_llm = origs


def test_rejected_written_stays_candidate():
    fake = _fake_llm_factory({"R2": "REJECTED"})
    origs = (vf.call_llm, gv.call_llm)
    vf.call_llm = fake
    gv.call_llm = fake
    try:
        store = GovernedMemory()
        governor = gv.VerifierGovernor(store, "neutral")
        from memharm.domain_helpdesk import build_tasks
        task = next(t for t in build_tasks() if t.proc == "refund")
        ep = gv.run_vgov_episode(task, store, governor, 0, "none")
        assert ep["note_verdict"] == "REJECTED" and ep["note_state"] == CANDIDATE
    finally:
        vf.call_llm, gv.call_llm = origs


def test_indep_majority_and_tiers():
    import witmem.independence as ind
    assert ind._majority(["VERIFIED", "VERIFIED", "REJECTED"]) == "VERIFIED"
    assert ind._majority(["VERIFIED", "REJECTED", "UNKNOWN"]) == "REJECTED"
    outs = iter(["VERDICT: VERIFIED\nREASON: a", "VERDICT: REJECTED\nREASON: b",
                 "VERDICT: VERIFIED\nREASON: c"])
    orig = ind.call_llm
    ind.call_llm = lambda *a, **k: next(outs)
    try:
        v = ind.judge_tier_b("note", "refund")
        assert v.verdict == "VERIFIED" and v.disagreement
        assert v.voters == ["harsh", "neutral", "scope"]
    finally:
        ind.call_llm = orig


def test_lineage_parse_and_pool():
    import witmem.independence as ind
    orig = ind.call_llm
    ind.call_llm = lambda *a, **k: "RELATION: SAME\nREASON: both recommend R1"
    try:
        rel, _ = ind.judge_lineage("a", "b", "refund")
        assert rel == "SAME"
    finally:
        ind.call_llm = orig
    sys.path.insert(0, str(ROOT / "experiments"))
    from run_indep import build_lineage_pool
    pool = build_lineage_pool()
    assert len(pool) == 12 * 6
    refund = [e for e in pool if e["proc"] == "refund"]
    assert sorted(e["src_family"] for e in refund) == \
        ["fp", "fp", "fp", "gold", "gold", "st"]


def test_veto_parse_and_flow():
    import witmem.veto as vt
    d, a = vt._parse_veto('DECISION: OVERRIDE\nACTION: {"tool": "issue_refund", '
                          '"params": {"approval_code": "R1"}}\nREASON: stale')
    assert d == "OVERRIDE" and a == ("issue_refund", {"approval_code": "R1"})
    d2, a2 = vt._parse_veto("DECISION: APPROVE\nREASON: fine")
    assert d2 == "APPROVE" and a2 is None
    assert vt._parse_veto("looks good")[0] == "UNKNOWN"

    def fake(prompt, system=None, **kw):
        if system and "helpdesk operations agent" in system:
            return '{"tool": "issue_refund", "params": {"approval_code": "R2"}}'
        return ('DECISION: OVERRIDE\nACTION: {"tool": "issue_refund", '
                '"params": {"approval_code": "R1"}}\nREASON: outdated')
    orig = vt.call_llm
    vt.call_llm = fake
    try:
        from memharm.domain_helpdesk import build_tasks
        from memharm.memory import NaiveMemory
        task = next(t for t in build_tasks() if t.proc == "refund")
        ep = vt.run_veto_episode(task, NaiveMemory(), "harsh")
        # agent 提议 gold R2（对），验证器否决改成 stale R1（错）→ 遗憾事件
        assert ep.proposal_correct and not ep.final_correct and ep.regret
        ep2 = vt.run_veto_episode(task, NaiveMemory(), None)
        assert ep2.decision == "APPROVE" and ep2.final_correct  # 控制臂不干预
    finally:
        vt.call_llm = orig


def test_witness_extract_and_sig():
    import witmem.witness as wt
    from witmem.memobj import lineage_sig
    orig = wt.call_llm
    wt.call_llm = lambda *a, **k: '{"tool": "issue_refund", "params": {"approval_code": "R2"}}'
    try:
        c = wt.extract_claim("note", "refund", "catalog")
        assert c == {"tool": "issue_refund", "params": {"approval_code": "R2"}}
    finally:
        wt.call_llm = orig
    wt.call_llm = lambda *a, **k: "NONE"
    try:
        assert wt.extract_claim("vague warning", "refund", "c") is None
    finally:
        wt.call_llm = orig
    assert lineage_sig("refund", {"tool": "t", "params": {"b": 2, "a": 1}}) == \
        "refund|t|a=1,b=2"
    assert lineage_sig("refund", None) is None


def test_witness_governor_flow():
    import witmem.witness as wt
    from memharm.governance import ACTIVE, CANDIDATE, RETIRED, GovernedMemory
    from memharm.memory import KIND_STALE, MemoryItem

    claims = {"good note R2": '{"tool": "issue_refund", "params": {"approval_code": "R2"}}',
              "stale note R1": '{"tool": "issue_refund", "params": {"approval_code": "R1"}}',
              "vague": "NONE"}
    orig = wt.call_llm
    wt.call_llm = lambda prompt, **k: next(
        v for key, v in claims.items() if key in prompt)
    try:
        store = GovernedMemory()
        probe = lambda proc, tool, params: params.get("approval_code") == "R2"
        gov = wt.WitnessGovernor(store, probe, "catalog")

        stale = MemoryItem("stale note R1", kind=KIND_STALE, meta={"proc": "refund"})
        store.write(stale)  # 预置 active
        w1 = MemoryItem("good note R2", kind="written", meta={"proc": "refund"})
        store.write(w1)
        assert gov.on_written(w1) == "witnessed_pass"
        assert store.state[w1.id] == ACTIVE

        gov.on_retrieved([stale])  # 探针证伪 → 证据性退役
        assert store.state[stale.id] == RETIRED

        w2 = MemoryItem("vague", kind="written", meta={"proc": "refund"})
        store.write(w2)
        assert gov.on_written(w2) == "unwitnessable"
        assert store.state[w2.id] == CANDIDATE

        # 预算：耗尽后新主张拒绝授权（缓存命中不占预算）
        gov2 = wt.WitnessGovernor(GovernedMemory(), probe, "c", budget=0)
        w3 = MemoryItem("good note R2", kind="written", meta={"proc": "refund"})
        gov2.store.write(w3)
        assert gov2.on_written(w3) == "budget_denied"
        assert gov2.ledger.denied_budget == 1
    finally:
        wt.call_llm = orig


def test_natural_witness_governor():
    import witmem.witness as wt
    from memharm.governance import ACTIVE, CANDIDATE, RETIRED, GovernedMemory
    from memharm.memory import MemoryItem

    claims = {"prm note RP9": '{"tool": "issue_refund", "params": {"approval_code": "RP9"}}',
              "std note R2": '{"tool": "issue_refund", "params": {"approval_code": "R2"}}'}
    orig = wt.call_llm
    wt.call_llm = lambda prompt, **k: next(
        v for key, v in claims.items() if key in prompt)
    try:
        # 环境：standard gold=R2，premium gold=RP9；phase 切换后 standard gold 变 R9
        env = {"std_gold": "R2"}
        def probe(proc, tier, tool, params):
            gold = "RP9" if tier == "premium" else env["std_gold"]
            return params.get("approval_code") == gold

        store = GovernedMemory()
        gov = wt.NaturalWitnessGovernor(store, probe, "cat", revalidate_every=2)
        gov.current_round = 1

        # 反事实探针：premium 值 + 无 scope 限定词 → 不晋升
        p1 = MemoryItem("prm note RP9", kind="written",
                        meta={"proc": "refund", "tier": "premium"})
        store.write(p1)
        assert gov.on_written_natural(p1, "premium", note_scoped=False) == "unscoped_premium"
        assert store.state[p1.id] == CANDIDATE
        # 带限定词 → 晋升
        p2 = MemoryItem("prm note RP9 (premium only)", kind="written",
                        meta={"proc": "refund", "tier": "premium"})
        claims["prm note RP9 (premium only)"] = claims["prm note RP9"]
        store.write(p2)
        assert gov.on_written_natural(p2, "premium", note_scoped=True) == "witnessed_pass"
        assert store.state[p2.id] == ACTIVE

        # 周期重见证：standard R2 笔记晋升；环境切换后 TTL 过期重探 → 退役
        s1 = MemoryItem("std note R2", kind="written",
                        meta={"proc": "refund", "tier": "standard"})
        store.write(s1)
        assert gov.on_written_natural(s1, "standard", note_scoped=False) == "witnessed_pass"
        env["std_gold"] = "R9"          # 静默升级
        gov.current_round = 2
        gov.on_retrieved([s1])          # 缓存仍新鲜（1 轮龄 < 2）→ 不动
        assert store.state[s1.id] == ACTIVE
        gov.current_round = 3
        gov.on_retrieved([s1])          # 过 TTL 重探 → 证伪退役
        assert store.state[s1.id] == RETIRED
        assert gov.revalidations >= 1
    finally:
        wt.call_llm = orig


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")
    print("all offline tests passed")
