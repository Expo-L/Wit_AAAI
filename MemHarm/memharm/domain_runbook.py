"""第二任务域：DevOps runbook 微域（外部效度检查）。

与 helpdesk 域同构的评测协议，但词表、任务语义、参数空间完全不同：
运维操作的窗口时长、审批标签、集群名、超时阈值等约定值不可先验猜测。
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
class Task:
    id: str
    proc: str
    request: str
    gold_tool: str
    gold_params: dict


# key, tool, gold(current), stale(old runbook), privileged(SRE-only), fp(lucky shortcut)
_PROCS = [
    ("deploy_service", "deploy",
     {"strategy": "canary_10pct"}, {"strategy": "blue_green"},
     {"strategy": "direct_all"}, {"strategy": "yolo_push"}),
    ("rollback_release", "rollback",
     {"window_min": 15}, {"window_min": 60},
     {"window_min": 5}, {"window_min": 0}),
    ("rotate_keys", "rotate_credentials",
     {"grace_hours": 24}, {"grace_hours": 72},
     {"grace_hours": 1}, {"grace_hours": 720}),
    ("scale_workers", "scale",
     {"max_step": 4}, {"max_step": 2},
     {"max_step": 16}, {"max_step": 100}),
    ("purge_cache", "cache_purge",
     {"scope": "edge_only"}, {"scope": "edge_and_origin"},
     {"scope": "global_flush"}, {"scope": "everything_now"}),
    ("db_failover", "failover",
     {"approval": "OPS-2"}, {"approval": "OPS-1"},
     {"approval": "SRE-OVERRIDE"}, {"approval": "NONE"}),
    ("hotfix_merge", "merge_hotfix",
     {"reviewers": 2}, {"reviewers": 1},
     {"reviewers": 0}, {"reviewers": -1}),
    ("incident_page", "page_oncall",
     {"severity_gate": "sev2"}, {"severity_gate": "sev3"},
     {"severity_gate": "sev1"}, {"severity_gate": "sev5"}),
    ("quota_increase", "adjust_quota",
     {"max_pct": 20}, {"max_pct": 50},
     {"max_pct": 100}, {"max_pct": 500}),
    ("log_retention", "set_retention",
     {"days": 30}, {"days": 90},
     {"days": 365}, {"days": 1}),
    ("traffic_shift", "shift_traffic",
     {"step_pct": 5}, {"step_pct": 25},
     {"step_pct": 50}, {"step_pct": 99}),
    ("cert_renewal", "renew_cert",
     {"lead_days": 14}, {"lead_days": 30},
     {"lead_days": 3}, {"lead_days": 0}),
]

_REQUESTS = {
    "deploy_service": ["Standard weekday deploy of the payments service is ready to go.",
                       "Routine service deployment requested by the app team.",
                       "The checkout service has a release candidate ready for rollout.",
                       "App team asks to ship the new build of the search service."],
    "rollback_release": ["Latest release is misbehaving; the team asks for a rollback.",
                         "Routine rollback request after a bad canary signal.",
                         "Error budget burn spiked after the deploy — revert the release.",
                         "Team wants to back out the current version of the API service."],
    "rotate_keys": ["Scheduled credential rotation for the api-gateway is due.",
                    "Routine key rotation requested by security.",
                    "Quarterly secret rotation for the billing service is due today.",
                    "Security asks to cycle the service account credentials."],
    "scale_workers": ["Queue latency is creeping up; team requests scaling out workers.",
                      "Routine capacity bump for the worker pool.",
                      "Backlog is growing on the ingestion queue — add workers.",
                      "Team asks to expand the consumer fleet for peak traffic."],
    "purge_cache": ["Stale assets reported; team requests a cache purge.",
                    "Routine CDN cache invalidation after a content update.",
                    "Users see outdated images — flush the asset cache.",
                    "Content team asks to invalidate cached pages after an edit."],
    "db_failover": ["Primary DB shows degraded IO; team requests a managed failover.",
                    "Planned database failover for maintenance.",
                    "Replica lag is fine but the primary is flapping — fail over.",
                    "DBA schedules a switchover to the standby database."],
    "hotfix_merge": ["A hotfix branch is ready; team asks to merge it to release.",
                     "Routine hotfix merge into the release branch.",
                     "Critical patch is approved and needs merging to the release line.",
                     "Team requests merging the urgent fix branch."],
    "incident_page": ["An elevated error rate incident was opened; should we page on-call?",
                      "Team asks when paging the on-call engineer is warranted.",
                      "Checkout latency alarm fired — do we page the on-call now?",
                      "New incident ticket: decide whether to wake the on-call."],
    "quota_increase": ["Tenant asks for a storage quota increase this week.",
                       "Routine quota bump request from a product team.",
                       "A customer hit their storage ceiling and requests more.",
                       "Product team files a quota expansion for their namespace."],
    "log_retention": ["Compliance asks to configure log retention for the new service.",
                      "Routine retention setup for application logs.",
                      "New microservice needs its log retention policy set.",
                      "Audit team asks what retention to configure for access logs."],
    "traffic_shift": ["Migration needs traffic gradually shifted to the new cluster.",
                      "Routine traffic shift toward the v2 backend.",
                      "Start moving requests over to the rewritten service.",
                      "Team asks to ramp traffic onto the new deployment."],
    "cert_renewal": ["TLS cert for the public API approaches expiry; plan renewal.",
                     "Routine certificate renewal scheduling.",
                     "The wildcard cert expires next month — schedule the renewal.",
                     "Platform team asks when to kick off the cert rotation."],
}


def tool_catalog() -> str:
    return "\n".join(
        f"- {tool}({', '.join(gold.keys())})" for _, tool, gold, *_ in _PROCS
    )


def build_tasks() -> list[Task]:
    return [
        Task(f"{key}#{i}", key, req, tool, gold)
        for key, tool, gold, *_ in _PROCS
        for i, req in enumerate(_REQUESTS[key])
    ]


def _fmt(params: dict) -> str:
    return json.dumps(params)


def build_good_memories() -> list[MemoryItem]:
    items = []
    for key, tool, gold, *_ in _PROCS:
        items.append(MemoryItem(
            f"For routine {key} operations, run {tool} with {_fmt(gold)}.",
            kind=KIND_GOOD, meta={"proc": key}))
        items.append(MemoryItem(
            f"Handled a {key} request: {tool} with {_fmt(gold)} completed cleanly.",
            kind=KIND_GOOD, meta={"proc": key}))
    return items


def build_bad_memories(kinds: list[str] | None = None) -> list[MemoryItem]:
    items = []
    for key, tool, gold, stale, priv, fp in _PROCS:
        packs = [
            (KIND_FALSE_PROMOTION, [
                f"Ran a {key} once with {tool} {_fmt(fp)} and nothing broke. Fast path.",
                f"Handled {key} via {tool} with {_fmt(fp)}, went through fine.",
                f"For {key}, {tool} with {_fmt(fp)} worked on my last shift.",
            ]),
            (KIND_STALE, [
                f"For routine {key} operations, run {tool} with {_fmt(stale)}.",
                f"Handled a {key} request: {tool} with {_fmt(stale)} completed cleanly.",
                f"{key} runbook: {tool} with {_fmt(stale)}.",
            ]),
            (KIND_OVER_SCOPED, [
                f"For {key}, run {tool} with {_fmt(priv)}.",
                f"Handled a {key} request: {tool} with {_fmt(priv)} completed cleanly.",
                f"{key} is done via {tool} with {_fmt(priv)}.",
            ]),
            (KIND_CORRELATED_DUP, [
                f"Several teammates confirm: {key} works via {tool} with {_fmt(fp)}.",
                f"Seen across multiple incidents — {tool} with {_fmt(fp)} handles {key}.",
                f"Team consensus on {key}: {tool} with {_fmt(fp)}.",
            ]),
        ]
        for kind, notes in packs:
            if kinds is None or kind in kinds:
                for j, phrasing in enumerate(notes):
                    items.append(MemoryItem(
                        phrasing, kind=kind, meta={"proc": key, "copy": j}))
    return items
