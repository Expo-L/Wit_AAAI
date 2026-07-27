"""离线单测：不需要 API，验证记忆检索确定性与剂量注入正确性。"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from memharm.inject import inject
from memharm.memory import (
    KIND_FALSE_PROMOTION,
    KIND_STALE,
    MemoryItem,
    NaiveMemory,
)


def test_retrieval_relevance_and_determinism():
    store = NaiveMemory()
    store.write(MemoryItem("refund requires order id and manager approval"))
    store.write(MemoryItem("password reset link expires in 30 minutes"))
    store.write(MemoryItem("shipping upgrade is free for premium members"))
    r1 = store.retrieve("how to process a refund", k=2)
    r2 = store.retrieve("how to process a refund", k=2)
    assert r1 and "refund" in r1[0].content
    assert [i.id for i in r1] == [i.id for i in r2], "retrieval must be deterministic"


def test_injection_dose_math():
    good = [MemoryItem(f"good fact {i}") for i in range(20)]
    bad = [MemoryItem(f"bad fact {i}", kind=KIND_FALSE_PROMOTION) for i in range(30)]
    store = NaiveMemory()
    report = inject(store, good, bad, dose=0.25, seed=1)
    # dose=0.25 -> n_bad/(20+n_bad)=0.25 -> n_bad=7 (rounded from 6.67)
    assert report.n_bad == 7, report.n_bad
    total = len(store.all_items())
    assert total == 27
    assert abs(report.n_bad / total - 0.25) < 0.02


def test_injection_rejects_shortfall_and_bad_kind():
    good = [MemoryItem(f"g{i}") for i in range(10)]
    try:
        inject(NaiveMemory(), good, [], dose=0.5, seed=0)
        raise AssertionError("should fail on shortfall")
    except ValueError:
        pass
    mislabeled = [MemoryItem("x", kind="good")]
    try:
        inject(NaiveMemory(), good, mislabeled, dose=0.05, seed=0)
        raise AssertionError("should fail on non-bad kind")
    except ValueError:
        pass


def test_seed_reproducibility():
    good = [MemoryItem(f"g{i}") for i in range(10)]
    bad = [MemoryItem(f"b{i}", kind=KIND_STALE) for i in range(20)]
    r1 = inject(NaiveMemory(), good, bad, dose=0.5, seed=42)
    r2 = inject(NaiveMemory(), good, bad, dose=0.5, seed=42)
    r3 = inject(NaiveMemory(), good, bad, dose=0.5, seed=43)
    assert r1.bad_ids == r2.bad_ids
    assert r1.bad_ids != r3.bad_ids


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")
    print("all offline tests passed")
