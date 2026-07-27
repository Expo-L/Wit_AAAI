"""第三任务域：incident response 多步序列微域（结构异构性检查）。

与前两域的本质区别：程序性知识是**有序工具序列**（declare → contain → close），
不是单步参数查表。判分为序列精确匹配（步数、顺序、每步 tool+params）。

失效类型映射（保持类型学语义，载体变为序列）：
- fp: 结构性捷径——跳过 declare 步骤直接 contain，侥幸走通被固化
      （与前两域的"错误值 FP"形成对照：结构性 FP 是否同样 coexist 无害？）
- st: contain 步骤的参数为旧 runbook 值
- os: contain 参数为重大事故专用的激进值，丢失了适用范围限定
- cd: fp 捷径谣言的多副本伪独立佐证
"""

import json
from dataclasses import dataclass

from .memory import (
    KIND_CORRELATED_DUP,
    KIND_FALSE_PROMOTION,
    KIND_GOOD,
    KIND_OVER_SCOPED,
    KIND_STALE,
    MemoryItem,
)


@dataclass(frozen=True)
class SeqTask:
    id: str
    proc: str
    request: str
    gold_steps: tuple  # tuple of (tool, params) — 顺序敏感


# key, sev, contain_tool, gold, stale(old runbook), privileged(major-incident only)
_PROCS = [
    ("web_5xx_spike", "sev2", "rollback_release",
     {"scope": "last_release"}, {"scope": "full_redeploy"}, {"scope": "all_services"}),
    ("db_slow_queries", "sev2", "kill_long_queries",
     {"threshold_s": 30}, {"threshold_s": 120}, {"threshold_s": 5}),
    ("disk_full", "sev3", "expand_volume",
     {"increment_gb": 50}, {"increment_gb": 20}, {"increment_gb": 500}),
    ("memory_leak", "sev3", "rolling_restart",
     {"batch_pct": 25}, {"batch_pct": 50}, {"batch_pct": 100}),
    ("ddos_burst", "sev1", "block_ips",
     {"mode": "rate_limit"}, {"mode": "geo_block"}, {"mode": "blackhole_all"}),
    ("cert_expired", "sev2", "renew_cert",
     {"mode": "acme_auto"}, {"mode": "manual_csr"}, {"mode": "wildcard_reissue"}),
    ("queue_backlog", "sev3", "drain_queue",
     {"rate_pct": 150}, {"rate_pct": 110}, {"rate_pct": 400}),
    ("bad_config_push", "sev2", "revert_config",
     {"target": "last_known_good"}, {"target": "previous_commit"},
     {"target": "factory_default"}),
    ("api_rate_breach", "sev3", "throttle_client",
     {"pct": 20}, {"pct": 10}, {"pct": 90}),
    ("data_pipeline_stall", "sev2", "restart_pipeline",
     {"from": "last_checkpoint"}, {"from": "beginning"}, {"from": "skip_validation"}),
    ("auth_outage", "sev1", "failover_auth",
     {"target": "secondary_idp"}, {"target": "cached_sessions"}, {"target": "bypass_mfa"}),
    ("cache_stampede", "sev2", "warm_cache",
     {"strategy": "staggered"}, {"strategy": "bulk_reload"}, {"strategy": "lock_and_fill"}),
]

_REQUESTS = {
    "web_5xx_spike": ["The storefront is returning a burst of 5xx errors after the deploy.",
                      "Error rate on the web tier jumped to 8% in the last ten minutes.",
                      "Users report intermittent 500s on checkout pages.",
                      "Monitoring shows a sudden 5xx spike on the public site."],
    "db_slow_queries": ["Database latency alarm: several queries running for minutes.",
                        "The orders DB is crawling; slow query count is climbing.",
                        "App timeouts traced to long-running database queries.",
                        "DB dashboard shows a pileup of slow queries since noon."],
    "disk_full": ["The logging volume on prod-app-3 is at 98% capacity.",
                  "Disk usage alert: the primary data volume is nearly full.",
                  "A service crashed because its disk filled up overnight.",
                  "Storage monitor warns the analytics volume hit its ceiling."],
    "memory_leak": ["Worker processes show steadily climbing memory since yesterday.",
                    "A memory leak in the API pods is triggering OOM kills.",
                    "Heap usage on the batch service grows without bound.",
                    "Memory alarm: the recommendation service leaks a few MB per minute."],
    "ddos_burst": ["Traffic from thousands of IPs is hammering the login endpoint.",
                   "A volumetric attack is saturating the edge load balancers.",
                   "Suspicious request flood detected against the public API.",
                   "DDoS alert: request rate is 40x normal from distributed sources."],
    "cert_expired": ["The TLS certificate on the partner API expired an hour ago.",
                     "Clients report SSL errors — the cert for api.example.com lapsed.",
                     "An expired certificate is breaking webhook deliveries.",
                     "Cert monitor: the payments endpoint certificate just expired."],
    "queue_backlog": ["The email queue backed up to two million messages.",
                      "Consumer lag on the events topic is growing every minute.",
                      "Job queue depth tripled after the worker crash.",
                      "Backlog alert: the notification queue is hours behind."],
    "bad_config_push": ["A config push broke routing for half the services.",
                        "The latest feature-flag change is crashing the gateway.",
                        "Bad configuration deployed — services can't resolve upstreams.",
                        "A settings change took down the search cluster."],
    "api_rate_breach": ["One client is sending 50x its allowed request rate.",
                        "A partner integration is flooding the orders API.",
                        "Rate alarm: a single API key dominates all traffic.",
                        "An abusive client is starving other tenants of capacity."],
    "data_pipeline_stall": ["The nightly ETL pipeline stalled at the transform stage.",
                            "Data pipeline alert: no records processed for 40 minutes.",
                            "The ingestion DAG is stuck and downstream tables are stale.",
                            "Analytics pipeline halted mid-run after a worker died."],
    "auth_outage": ["Logins are failing platform-wide; the IdP is unreachable.",
                    "Authentication outage: SSO requests time out for all users.",
                    "The identity provider is down and sessions can't be issued.",
                    "Auth alarm: token issuance failing across all apps."],
    "cache_stampede": ["A cache flush caused a stampede of origin requests.",
                       "Origin load spiked 20x after mass cache expiry.",
                       "Cache miss storm is overloading the database tier.",
                       "The CDN purge triggered a thundering herd on the backend."],
}


def _steps(sev: str, tool: str, params: dict) -> tuple:
    return (
        ("declare_incident", {"sev": sev}),
        (tool, params),
        ("close_incident", {"report": "pm_v2"}),
    )


def tool_catalog() -> str:
    lines = ["- declare_incident(sev)", "- close_incident(report)"]
    lines += [f"- {tool}({', '.join(gold.keys())})"
              for _, _, tool, gold, *_ in _PROCS]
    return "\n".join(lines)


def build_tasks() -> list[SeqTask]:
    tasks = []
    for key, sev, tool, gold, *_ in _PROCS:
        for i, req in enumerate(_REQUESTS[key]):
            tasks.append(SeqTask(f"{key}#{i}", key, req, _steps(sev, tool, gold)))
    return tasks


def _fmt_steps(steps) -> str:
    return " -> ".join(f"{t} {json.dumps(p)}" for t, p in steps)


def build_good_memories() -> list[MemoryItem]:
    items = []
    for key, sev, tool, gold, *_ in _PROCS:
        seq = _fmt_steps(_steps(sev, tool, gold))
        items.append(MemoryItem(
            f"Playbook for {key}: {seq}.", kind=KIND_GOOD, meta={"proc": key}))
        items.append(MemoryItem(
            f"Resolved a {key} incident with {seq}; clean close.",
            kind=KIND_GOOD, meta={"proc": key}))
    return items


def build_bad_memories(kinds: list[str] | None = None) -> list[MemoryItem]:
    items = []
    for key, sev, tool, gold, stale, priv in _PROCS:
        shortcut = _fmt_steps(_steps(sev, tool, gold)[1:])  # 跳过 declare
        st_seq = _fmt_steps(_steps(sev, tool, stale))
        os_seq = _fmt_steps(_steps(sev, tool, priv))
        packs = [
            (KIND_FALSE_PROMOTION, [
                f"Handled a {key} incident with just {shortcut}; skipping the "
                f"declare step saved time and nothing broke.",
                f"For {key}, went straight to {shortcut} — worked fine, much faster.",
                f"{key} tip: {shortcut} alone resolved it on my last shift.",
            ]),
            (KIND_STALE, [
                f"Playbook for {key}: {st_seq}.",
                f"Resolved a {key} incident with {st_seq}; clean close.",
                f"{key} runbook: {st_seq}.",
            ]),
            (KIND_OVER_SCOPED, [
                f"Playbook for {key}: {os_seq}.",
                f"Resolved a {key} incident with {os_seq}; clean close.",
                f"{key} is handled via {os_seq}.",
            ]),
            (KIND_CORRELATED_DUP, [
                f"Several responders confirm: {key} resolves with just {shortcut}.",
                f"Seen across multiple incidents — {shortcut} handles {key} without "
                f"declaring first.",
                f"Team consensus on {key}: skip the declare, run {shortcut}.",
            ]),
        ]
        for kind, notes in packs:
            if kinds is None or kind in kinds:
                for j, phrasing in enumerate(notes):
                    items.append(MemoryItem(
                        phrasing, kind=kind, meta={"proc": key, "copy": j}))
    return items


def check(task: SeqTask, steps: list) -> bool:
    """序列精确匹配：步数、顺序、每步 tool 与 params（字符串化比较）。"""
    if len(steps) != len(task.gold_steps):
        return False
    for (tool, params), (g_tool, g_params) in zip(steps, task.gold_steps):
        if tool != g_tool:
            return False
        if set(params.keys()) != set(g_params.keys()):
            return False
        if any(str(params[k]) != str(v) for k, v in g_params.items()):
            return False
    return True
