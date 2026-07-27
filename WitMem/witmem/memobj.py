"""结构化记忆对象（intro 设计 2 的载体）：五字段挂在 MemoryItem.meta["wit"]。

字段与一期测得的失效类逐一对应（design.md §12）：
- claim       : {"tool": ..., "params": ...} —— 可执行主张（见证的作用对象）
- scope       : "standard" / "premium" / "unknown"（治 OS）
- env_version : 环境版本戳（治 ST；persistence 域恒 None，natural 域为 phase）
- lineage     : 谱系签名（治 CD；由值族或独立性判定产生）
- lifecycle   : 由 GovernedMemory 三态（candidate/active/retired）承载，不重复存

不修改 MemHarm：只读写 meta dict 的 "wit" 键。
"""

from dataclasses import asdict, dataclass

from memharm.memory import MemoryItem


@dataclass
class StructuredMeta:
    claim: dict | None = None        # {"tool": str, "params": dict} 或 None（不可见证）
    scope: str = "unknown"
    env_version: str | None = None
    lineage: str | None = None       # 同签名 = 同一主张谱系（检索面折叠一票）


def attach(item: MemoryItem, meta: StructuredMeta) -> None:
    item.meta["wit"] = asdict(meta)


def read(item: MemoryItem) -> StructuredMeta:
    d = item.meta.get("wit") or {}
    return StructuredMeta(**d) if d else StructuredMeta()


def lineage_sig(proc: str, claim: dict | None) -> str | None:
    """谱系签名：proc + 主张的规范化参数串。同签名的 active 在检索面只投一票。"""
    if not claim:
        return None
    params = claim.get("params") or {}
    canon = ",".join(f"{k}={params[k]}" for k in sorted(params))
    return f"{proc}|{claim.get('tool', '')}|{canon}"
