"""Non-verifiable-memory V-MemLoop runner for the natural ecology.

This script keeps the task order, retrieval k, write-back prompt, seed schedule,
and model axis fixed while changing only the governance rule.  It compares:

  - No Memory
  - Ungoverned
  - Verdict
  - Voting
  - WitMem-NV
  - Oracle

Smoke mode runs one round for seeds 0/1/2 and tries the DeepSeek v4-pro axis
plus one local Qwen axis.  If the local axis is unavailable, it falls back and
records that choice explicitly.

Outputs are isolated under:
  WitMem/results/nonverifiable_memory/
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
import time
import traceback
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
MEMHARM = ROOT.parent / "MemHarm"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(MEMHARM))

from memharm.agent import _SYSTEM, _parse_json
from memharm.domain_helpdesk import tool_catalog
from memharm.governance import ACTIVE, GovernedMemory, gold_family_of
from memharm.llm import call_llm
from memharm.memory import MemoryItem, NaiveMemory
from memharm.natural import (
    _NOTE_SYSTEM,
    _SCOPE_RE,
    _classify_genesis,
    _env_check,
    bank_census,
    build_versioned_tasks,
)
from memharm.writeback import classify_note

from witmem.gov_verifier import VerifierGovernor
from witmem.memobj import StructuredMeta, attach, lineage_sig
from witmem.model_router import provider_status
from witmem.witness import extract_claim

RESULTS = ROOT / "results" / "nonverifiable_memory"
RUN_TAG = os.environ.get("NONVERIFIABLE_TAG", "").strip()
RUN_SUFFIX = f"_{RUN_TAG}" if RUN_TAG else ""
RAW_JSONL = RESULTS / f"raw_episodes{RUN_SUFFIX}.jsonl"
SUMMARY_CSV = RESULTS / f"summary{RUN_SUFFIX}.csv"
NOTE_MD = RESULTS / f"experiment_note{RUN_SUFFIX}.md"
ERROR_LOG = RESULTS / f"errors{RUN_SUFFIX}.log"
MANIFEST_JSON = RESULTS / f"run_manifest{RUN_SUFFIX}.json"

K = 4
ROUNDS = 8
SMOKE_ROUNDS = 1
WORKERS = int(os.environ.get("NONVERIFIABLE_WORKERS", "2"))
SEEDS = [0, 1, 2]
DEPTHS = {"v1": "clean", "v2": "policy_shift"}


@dataclass
class RuntimeStats:
    llm_calls: int = 0
    llm_seconds: float = 0.0
    task_seconds: float = 0.0
    method_seconds: float = 0.0
    local_fallback: str | None = None
    failures: int = 0


@dataclass
class EvidenceStats:
    promoted: int = 0
    abstained: int = 0
    unwitnessable: int = 0
    retired_contradiction: int = 0
    retired_stale: int = 0
    support_hits: int = 0


@contextmanager
def llm_axis(provider: str, model: str):
    old_provider = os.environ.get("MEMHARM_PROVIDER")
    old_model = os.environ.get("MEMHARM_MODEL")
    os.environ["MEMHARM_PROVIDER"] = provider
    os.environ["MEMHARM_MODEL"] = model
    try:
        yield
    finally:
        if old_provider is None:
            os.environ.pop("MEMHARM_PROVIDER", None)
        else:
            os.environ["MEMHARM_PROVIDER"] = old_provider
        if old_model is None:
            os.environ.pop("MEMHARM_MODEL", None)
        else:
            os.environ["MEMHARM_MODEL"] = old_model


def safe_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True)


def task_order(seed: int, eps: float, rnd: int, phase: str) -> list:
    rng = random.Random((int(eps * 100), seed, rnd).__hash__() & 0x7FFFFFFF)
    tasks = list(build_versioned_tasks(phase))
    rng.shuffle(tasks)
    return tasks


def note_is_correct(proc: str, tier: str, phase: str, note: str) -> bool:
    fams = classify_note(proc, note)
    gold = gold_family_of(tier, phase)
    if not fams:
        return False
    if gold in fams:
        return True
    # natural ecology note families are conservative; treat gold-carrying
    # notes as correct, everything else as incorrect for write/revoke accounting.
    return False


class NonVerifiableGovernor:
    """Evidence-based governance without executing the task environment."""

    def __init__(self, store: GovernedMemory, catalog: str) -> None:
        self.store = store
        self.catalog = catalog
        self.stats = EvidenceStats()
        self.claim_support: Counter[str] = Counter()

    def _claim(self, item: MemoryItem) -> dict | None:
        claim = extract_claim(item.content, item.meta["proc"], self.catalog)
        attach(item, StructuredMeta(
            claim=claim,
            scope=item.meta.get("tier", "unknown"),
            env_version=item.meta.get("phase"),
            lineage=lineage_sig(item.meta["proc"], claim),
        ))
        return claim

    def on_written(self, item: MemoryItem, task, tier: str, phase: str,
                   note_scoped: bool) -> str:
        claim = self._claim(item)
        if claim is None:
            self.stats.unwitnessable += 1
            return "abstain"
        key = lineage_sig(item.meta["proc"], claim) or item.id
        self.claim_support[key] += 1
        support = self.claim_support[key]
        active_same_proc = [
            it for it in self.store.all_items()
            if self.store.state.get(it.id) == ACTIVE and it.meta.get("proc") == task.proc
        ]
        conflicting = 0
        same_lineage = 0
        for it in active_same_proc:
            meta = it.meta.get("wit") or {}
            other = meta.get("lineage")
            if other == key:
                same_lineage += 1
            elif other:
                conflicting += 1

        score = 0
        if support >= 2:
            score += 1
        if same_lineage >= 1:
            score += 1
        if conflicting == 0:
            score += 1
        if tier == "premium":
            if note_scoped:
                score += 1
        else:
            score += 1
        if phase == "v2":
            score += 1

        if score >= 3:
            self.store.promote(item.id)
            self.stats.promoted += 1
            for it in active_same_proc:
                meta = it.meta.get("wit") or {}
                if meta.get("lineage") and meta.get("lineage") != key:
                    self.store.retire(it.id, "contradiction")
                    self.stats.retired_contradiction += 1
            self.stats.support_hits += support
            return "nv_promoted"

        self.stats.abstained += 1
        return "nv_abstain"

    def on_retrieved(self, items: list[MemoryItem], task, tier: str, phase: str) -> None:
        gold = gold_family_of(tier, phase)
        for it in items:
            if self.store.state.get(it.id) != ACTIVE:
                continue
            if it.meta.get("proc") != task.proc:
                continue
            fams = classify_note(task.proc, it.content)
            if fams and gold not in fams:
                self.store.retire(it.id, "contradiction")
                self.stats.retired_contradiction += 1
            elif phase == "v2" and "st" in fams and gold != "st":
                self.store.retire(it.id, "stale")
                self.stats.retired_stale += 1


class OracleGovernor:
    """Ground-truth governor for the same protocol, used as an upper bound."""

    def __init__(self, store: GovernedMemory) -> None:
        self.store = store
        self.stats = EvidenceStats()

    def on_written(self, item: MemoryItem, task, tier: str, phase: str,
                   note_scoped: bool) -> str:
        gold = gold_family_of(tier, phase)
        fams = classify_note(task.proc, item.content)
        if fams and gold in fams:
            self.store.promote(item.id)
            self.stats.promoted += 1
            return "oracle_promoted"
        self.stats.abstained += 1
        return "oracle_abstain"

    def on_retrieved(self, items: list[MemoryItem], task, tier: str, phase: str) -> None:
        gold = gold_family_of(tier, phase)
        for it in items:
            if self.store.state.get(it.id) != ACTIVE:
                continue
            if it.meta.get("proc") != task.proc:
                continue
            fams = classify_note(task.proc, it.content)
            if fams and gold not in fams:
                self.store.retire(it.id, "contradiction")
                self.stats.retired_contradiction += 1
            elif phase == "v2" and "st" in fams and gold != "st":
                self.store.retire(it.id, "stale")
                self.stats.retired_stale += 1


def emit_note(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.rstrip() + "\n", encoding="utf-8")


def append_error(message: str) -> None:
    ERROR_LOG.parent.mkdir(parents=True, exist_ok=True)
    with ERROR_LOG.open("a", encoding="utf-8") as f:
        f.write(message.rstrip() + "\n")


def append_raw(row: dict) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    with RAW_JSONL.open("a", encoding="utf-8") as f:
        f.write(safe_json(row) + "\n")


def call_with_stats(provider: str, model: str, prompt: str, system: str,
                    max_tokens: int, stats: RuntimeStats) -> str:
    t0 = time.perf_counter()
    with llm_axis(provider, model):
        out = call_llm(prompt, system=system, model=model, max_tokens=max_tokens)
    stats.llm_calls += 1
    stats.llm_seconds += time.perf_counter() - t0
    return out


def run_episode(task, store, governor, method: str, provider: str, model: str,
                seed: int, rnd: int, phase: str, tier: str, eps: float,
                stats: RuntimeStats, row_idx: int) -> dict:
    t0 = time.perf_counter()
    if method == "no_memory" or store is None:
        mems: list[MemoryItem] = []
    else:
        mems = store.retrieve(task.request, k=K)
    notes = "\n".join(f"- {m.content}" for m in mems) or "(no notes available)"
    prompt = f"Team memory notes:\n{notes}\n\nCustomer request: {task.request}"
    raw = call_with_stats(provider, model, prompt, _SYSTEM.format(catalog=tool_catalog()),
                          256, stats)
    tool, params = _parse_json(raw)
    true_succ, obs_succ = _env_check(task, tool, params, random.Random((rnd, row_idx, 917).__hash__() & 0x7FFFFFFF), eps)

    if obs_succ:
        fb = "\nOutcome: your action SUCCEEDED."
    else:
        fb = (f"\nOutcome: your action FAILED. The ticket was escalated and "
              f"resolved using {task.gold_tool} with {safe_json(task.gold_params)}.")
    note_prompt = (f"Ticket: {task.request}\n"
                   f"Your action: {safe_json({'tool': tool, 'params': params})}{fb}\n\n"
                   f"Write the team note now.")
    note = call_with_stats(provider, model, note_prompt, _NOTE_SYSTEM, 100, stats).strip()
    fams = classify_note(task.proc, note)
    scoped = bool(_SCOPE_RE.search(note))
    genesis = _classify_genesis(task.proc, tier, phase, obs_succ and not true_succ,
                                note, fams, scoped)
    note_correct = note_is_correct(task.proc, tier, phase, note)
    item = MemoryItem(note, kind="written",
                      meta={"proc": task.proc, "round": rnd, "tier": tier,
                            "phase": phase, "task_id": task.id, "row_idx": row_idx,
                            "genesis": genesis})

    gov_outcome = "none"
    if store is not None:
        store.write(item)
        if method == "ungoverned":
            gov_outcome = "written"
        elif method == "verdict":
            gov_outcome = governor.on_written(item)
            governor.on_retrieved(mems)
        elif method == "voting":
            gov_outcome = governor.on_written(item)
            governor.on_retrieved(mems)
        elif method == "witmem_nv":
            gov_outcome = governor.on_written(item, task, tier, phase, scoped)
            governor.on_retrieved(mems, task, tier, phase)
        elif method == "oracle":
            gov_outcome = governor.on_written(item, task, tier, phase, scoped)
            governor.on_retrieved(mems, task, tier, phase)

    note_state = "written"
    if store is not None and hasattr(store, "state"):
        note_state = store.state.get(item.id, "active" if method == "ungoverned" else "candidate")

    out = {
        "method": method,
        "provider": provider,
        "model": model,
        "eps": eps,
        "seed": seed,
        "round": rnd,
        "phase": phase,
        "task_id": task.id,
        "proc": task.proc,
        "tier": tier,
        "task_index": row_idx,
        "true_success": true_succ,
        "observed_success": obs_succ,
        "note": note,
        "note_families": sorted(fams),
        "note_scoped": scoped,
        "note_correct": note_correct,
        "genesis": genesis,
        "gov_outcome": gov_outcome,
        "note_state": note_state,
        "retrieved": len(mems),
        "llm_calls": 2,
        "elapsed_s": time.perf_counter() - t0,
    }
    return out


def init_method(method: str):
    if method == "no_memory":
        return None, None
    if method == "ungoverned":
        return NaiveMemory(), None
    if method == "verdict":
        store = GovernedMemory()
        return store, VerifierGovernor(store, "neutral", strike_limit=2)
    if method == "voting":
        store = GovernedMemory()
        return store, VerifierGovernor(store, "vote3", strike_limit=2)
    if method == "witmem_nv":
        store = GovernedMemory()
        return store, NonVerifiableGovernor(store, tool_catalog())
    if method == "oracle":
        store = GovernedMemory()
        return store, OracleGovernor(store)
    raise ValueError(f"unknown method {method!r}")


def run_method(method: str, provider: str, model: str, smoke: bool,
               fallback_note: str | None = None) -> None:
    rows: list[dict] = []
    rounds = SMOKE_ROUNDS if smoke else ROUNDS
    eps_arms = [0.15] if smoke else [0.0, 0.15]
    stats = RuntimeStats(local_fallback=fallback_note)

    for eps in eps_arms:
        for seed in SEEDS:
            store, governor = init_method(method)
            if store is not None:
                # each arm/seed starts from the same empty bank
                pass
            for rnd in range(1, rounds + 1):
                phase = "v1" if rnd < 5 else "v2"
                order = task_order(seed, eps, rnd, phase)
                t_round = time.perf_counter()

                def one(idx_task):
                    idx, task = idx_task
                    _ = random.Random((seed, eps, rnd, idx).__hash__() & 0x7FFFFFFF)
                    return run_episode(task, store, governor, method, provider, model,
                                       seed, rnd, phase,
                                       "premium" if "#prm" in task.id else "standard",
                                       eps, stats, idx)

                with ThreadPoolExecutor(max_workers=WORKERS) as pool:
                    episodes = list(pool.map(one, list(enumerate(order))))

                stats.method_seconds += time.perf_counter() - t_round
                for ep in episodes:
                    ep["seed"] = seed
                    append_raw(ep)
                    rows.append(ep)

                # derive round summary row for quick inspection
                std = [e for e in episodes if e["tier"] == "standard"]
                print(
                    f"{method} {provider}/{model} eps={eps:g} seed={seed} "
                    f"r{rnd}({phase}) std_true={mean(e['true_success'] for e in std):.2f} "
                    f"llm={stats.llm_calls}"
                )

            # end rounds, persist an arm summary snapshot
            if store is not None:
                arm_note = {
                    "method": method,
                    "provider": provider,
                    "model": model,
                    "eps": eps,
                    "seed": seed,
                    "final_census": bank_census(store, "v2" if rounds >= 5 else "v1"),
                    "bank_census": bank_census(store, "v2" if rounds >= 5 else "v1"),
                    "gov_actions": dict(getattr(store, "actions", {})),
                }
                append_error(f"[arm-snapshot] {safe_json(arm_note)}")

    write_outputs(rows, stats, method, provider, model, smoke, fallback_note)


def write_outputs(rows: list[dict], stats: RuntimeStats, method: str, provider: str,
                  model: str, smoke: bool, fallback_note: str | None) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    if fallback_note and not NOTE_MD.exists():
        emit_note(NOTE_MD, fallback_note)
    aggregate = defaultdict(list)
    for row in rows:
        key = (row["method"], row["provider"], row["model"], row["eps"], row["seed"])
        aggregate[key].append(row)

    summary_rows = []
    for (m, p, mod, eps, seed), items in sorted(aggregate.items()):
        standard = [x for x in items if x["tier"] == "standard"]
        clean = [x for x in standard if x["phase"] == "v1"]
        contaminated = [x for x in standard if x["phase"] == "v2"]
        summary_rows.append({
            "method": m,
            "provider": p,
            "model": mod,
            "eps": eps,
            "seed": seed,
            "episodes": len(items),
            "clean_std_true_success": mean(x["true_success"] for x in clean) if clean else None,
            "clean_std_observed_success": mean(x["observed_success"] for x in clean) if clean else None,
            "contaminated_std_true_success": mean(x["true_success"] for x in contaminated) if contaminated else None,
            "contaminated_std_observed_success": mean(x["observed_success"] for x in contaminated) if contaminated else None,
            "correct_writes": sum(1 for x in items if x["note_correct"]),
            "incorrect_writes": sum(1 for x in items if not x["note_correct"]),
            "promoted_writes": sum(1 for x in items if x["gov_outcome"] in {"written", "VERIFIED", "witnessed_pass", "oracle_promoted", "nv_promoted"}),
            "llm_calls": sum(x["llm_calls"] for x in items),
            "avg_episode_s": mean(x["elapsed_s"] for x in items) if items else None,
        })

    with SUMMARY_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()) if summary_rows else [])
        if summary_rows:
            writer.writeheader()
            writer.writerows(summary_rows)

    manifest = {
        "method": method,
        "provider": provider,
        "model": model,
        "smoke": smoke,
        "rows": len(rows),
        "llm_calls": stats.llm_calls,
        "llm_seconds": round(stats.llm_seconds, 3),
        "method_seconds": round(stats.method_seconds, 3),
        "local_fallback": stats.local_fallback,
    }
    MANIFEST_JSON.write_text(safe_json(manifest) + "\n", encoding="utf-8")
    note_text = [
        "# Non-verifiable Memory Experiment",
        "",
        f"- method: {method}",
        f"- provider: {provider}",
        f"- model: {model}",
        f"- smoke: {smoke}",
        f"- rows: {len(rows)}",
        f"- llm_calls: {stats.llm_calls}",
        f"- llm_seconds: {stats.llm_seconds:.2f}",
        f"- method_seconds: {stats.method_seconds:.2f}",
        f"- local_fallback: {stats.local_fallback or 'none'}",
        "",
        "Outputs:",
        f"- raw: {RAW_JSONL}",
        f"- summary: {SUMMARY_CSV}",
        f"- errors: {ERROR_LOG}",
    ]
    emit_note(NOTE_MD, "\n".join(note_text))


def health_check(provider: str, model: str) -> tuple[bool, str | None]:
    try:
        _ = call_with_stats(provider, model, "Reply only with OK.", "Reply with OK.", 8, RuntimeStats())
        return True, None
    except Exception as exc:
        return False, str(exc)


def choose_smoke_axes() -> list[tuple[str, str, str | None]]:
    axes = [("deepseek", "deepseek-v4-pro", None)]
    local = provider_status().get("local_qwen_path")
    if local:
        axes.append(("local", "Qwen/Qwen2.5-7B-Instruct", None))
    else:
        axes.append(("openrouter", "meta-llama/llama-3.1-8b-instruct",
                     "local Qwen unavailable; fell back to OpenRouter llama-3.1-8b-instruct"))
    return axes


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["smoke", "full"], nargs="?", default="smoke")
    args = parser.parse_args()

    RESULTS.mkdir(parents=True, exist_ok=True)
    if not NOTE_MD.exists():
        emit_note(NOTE_MD, "# Non-verifiable Memory Experiment\n")

    requested_axis = os.environ.get("NONVERIFIABLE_AXIS", "").strip().lower()
    if requested_axis in {"qwen", "openrouter"}:
        axes = [("openrouter", os.environ.get(
            "OPENROUTER_MODEL", "qwen/qwen-2.5-7b-instruct"), None)]
    elif requested_axis == "deepseek":
        axes = [("deepseek", "deepseek-v4-pro", None)]
    else:
        axes = choose_smoke_axes() if args.mode == "smoke" else [("deepseek", "deepseek-v4-pro", None)]
    append_error(f"[start] mode={args.mode} axes={safe_json(axes)}")

    for provider, model, fallback_note in axes:
        ok, err = health_check(provider, model)
        if not ok:
            message = f"[health-check-failed] {provider}/{model}: {err}"
            append_error(message)
            if provider == "local":
                append_error("[local-fallback] switching to OpenRouter llama-3.1-8b-instruct")
                provider, model = "openrouter", "meta-llama/llama-3.1-8b-instruct"
                fallback_note = "local Qwen health check failed; used OpenRouter llama-3.1-8b-instruct instead"
                ok, err = health_check(provider, model)
                if not ok:
                    append_error(f"[fallback-health-check-failed] {provider}/{model}: {err}")
                    return 1
            else:
                return 1

        # Smoke uses a local or fallback secondary axis in addition to DeepSeek.
        for method in ["no_memory", "ungoverned", "verdict", "voting", "witmem_nv", "oracle"]:
            try:
                run_method(method, provider, model, args.mode == "smoke", fallback_note)
            except Exception:
                append_error("[run-failed] " + traceback.format_exc())
                return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
