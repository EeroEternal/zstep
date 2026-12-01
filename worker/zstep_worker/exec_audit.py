# Copyright (c) 2026 zstep Contributors
# SPDX-License-Identifier: MIT

"""Zero-sync execution-path auditor for zstep model/kernel/collective entrypoints.

Records actual executed kernel tactics, CUDA Graph bucket hits vs eager fallbacks
(with explicit fallback reasons), and collective algorithms/payload buckets without
introducing any device synchronization or host-to-device transfers on hot paths.

The emitted JSON report is directly consumable by Evolith's
``audit_operator_dispatch`` and ``MultiRegimeLedger`` to automatically surface
"optimization implemented/configured but silently bypassed at runtime" issues.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any

from zstep_worker.policy_artifact import PolicyLoadResult, RuntimeEnvironmentFingerprint

EXEC_AUDIT_SCHEMA_VERSION = "zstep.exec_audit.v1"


def _payload_bucket_label(payload_bytes: int) -> str:
    if payload_bytes <= 0:
        return "0B"
    if payload_bytes <= 16_384:
        return "<=16KB"
    if payload_bytes <= 131_072:
        return "16KB-128KB"
    if payload_bytes <= 1_048_576:
        return "128KB-1MB"
    if payload_bytes <= 16_777_216:
        return "1MB-16MB"
    return ">16MB"


@dataclass
class _RouteRecord:
    op_name: str
    configured_tactic: str
    executed_tactic: str
    phase: str
    is_fallback: bool
    fallback_reason: str
    tuned_compute_units: tuple[int, ...] = ()
    requires_all_to_all_p2p: bool = False
    calls: int = 0
    buckets: set[int] = field(default_factory=set)


@dataclass
class _CollectiveRecord:
    op_name: str
    algo_configured: str
    algo_executed: str
    is_fallback: bool
    fallback_reason: str
    calls: int = 0
    total_bytes: int = 0
    payload_buckets: dict[str, int] = field(default_factory=dict)


class ExecutionPathAuditor:
    """Lightweight CPU-side recorder for real runtime execution paths.

    Designed for zero-overhead integration into ``launch`` / ``execute`` /
    forward entrypoints: all methods perform pure Python dict/counter updates
    with zero GPU synchronization, zero tensor ``.item()``/``.cpu()`` calls,
    and zero I/O until ``flush_json()`` is explicitly called at shutdown.
    """

    def __init__(
        self,
        *,
        out_path: str = "",
        rank: int = 0,
        world_size: int = 1,
        environment: RuntimeEnvironmentFingerprint | None = None,
        policy_result: PolicyLoadResult | None = None,
    ) -> None:
        self.out_path = out_path.strip()
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.enabled = bool(self.out_path)
        self.environment = environment or RuntimeEnvironmentFingerprint(
            world_size=self.world_size
        )
        self.policy_result = policy_result
        self._captured_buckets: list[int] = []
        self._routes: dict[tuple[str, str, str, str, str], _RouteRecord] = {}
        self._collectives: dict[tuple[str, str, str, str], _CollectiveRecord] = {}
        self._graph_hits: int = 0
        self._eager_fallbacks: int = 0
        self._graph_hits_by_bucket: dict[int, int] = {}
        self._eager_reasons: dict[str, int] = {}
        self._steps_by_phase: dict[str, int] = {}

    def set_environment(self, env: RuntimeEnvironmentFingerprint) -> None:
        self.environment = env

    def set_policy_result(self, result: PolicyLoadResult) -> None:
        self.policy_result = result

    def set_captured_buckets(self, buckets: Sequence[int]) -> None:
        self._captured_buckets = sorted({int(b) for b in buckets if int(b) > 0})

    def record_route(
        self,
        op_name: str,
        configured_tactic: str,
        executed_tactic: str,
        *,
        phase: str = "decode",
        bucket: int = 0,
        is_fallback: bool | None = None,
        fallback_reason: str = "",
        tuned_compute_units: Sequence[int] = (),
        requires_all_to_all_p2p: bool = False,
        calls: int = 1,
    ) -> None:
        """Record an operator dispatch route (configured vs actually executed)."""
        cfg = str(configured_tactic or "default").strip()
        exe = str(executed_tactic or "default").strip()
        ph = str(phase or "decode").strip().lower()
        reason = str(fallback_reason or "").strip()
        inferred_fallback = (
            bool(is_fallback)
            if is_fallback is not None
            else (
                bool(reason)
                or (cfg != "auto" and cfg != exe)
                or exe in ("default", "fallback", "eager_py", "stock")
            )
        )
        key = (op_name, ph, cfg, exe, reason)
        rec = self._routes.get(key)
        if rec is None:
            rec = _RouteRecord(
                op_name=op_name,
                configured_tactic=cfg,
                executed_tactic=exe,
                phase=ph,
                is_fallback=inferred_fallback,
                fallback_reason=reason,
                tuned_compute_units=tuple(int(x) for x in tuned_compute_units),
                requires_all_to_all_p2p=bool(requires_all_to_all_p2p),
            )
            self._routes[key] = rec
        rec.calls += int(calls)
        if bucket > 0:
            rec.buckets.add(int(bucket))

    def record_graph_step(
        self,
        *,
        phase: str,
        num_tokens: int,
        bucket: int,
        used_graph: bool,
        fallback_reason: str = "",
    ) -> None:
        """Record whether a step executed via captured CUDA Graph or fell back to eager."""
        ph = str(phase or "decode").strip().lower()
        self._steps_by_phase[ph] = self._steps_by_phase.get(ph, 0) + 1
        if used_graph:
            self._graph_hits += 1
            self._graph_hits_by_bucket[int(bucket)] = (
                self._graph_hits_by_bucket.get(int(bucket), 0) + 1
            )
        else:
            self._eager_fallbacks += 1
            reason = fallback_reason.strip() or (
                f"eager_{ph}_tokens_{int(num_tokens)}"
            )
            self._eager_reasons[reason] = self._eager_reasons.get(reason, 0) + 1

    def record_collective(
        self,
        op_name: str,
        *,
        algo_configured: str,
        algo_executed: str,
        payload_bytes: int,
        is_fallback: bool | None = None,
        fallback_reason: str = "",
        calls: int = 1,
    ) -> None:
        """Record a collective invocation's configured vs executed algorithm and size bucket."""
        cfg = str(algo_configured or "auto").strip()
        exe = str(algo_executed or "unknown").strip()
        reason = str(fallback_reason or "").strip()
        inferred_fallback = (
            bool(is_fallback)
            if is_fallback is not None
            else (bool(reason) or (cfg not in ("auto", "") and cfg != exe))
        )
        key = (op_name, cfg, exe, reason)
        rec = self._collectives.get(key)
        if rec is None:
            rec = _CollectiveRecord(
                op_name=op_name,
                algo_configured=cfg,
                algo_executed=exe,
                is_fallback=inferred_fallback,
                fallback_reason=reason,
            )
            self._collectives[key] = rec
        rec.calls += int(calls)
        rec.total_bytes += max(0, int(payload_bytes)) * int(calls)
        b_label = _payload_bucket_label(int(payload_bytes))
        rec.payload_buckets[b_label] = rec.payload_buckets.get(b_label, 0) + int(calls)

    def build_report(self) -> dict[str, Any]:
        """Build a structured JSON-serializable execution-path audit report."""
        routes_out: list[dict[str, Any]] = []
        bypassed_out: list[dict[str, Any]] = []
        dispatch_obs: list[dict[str, Any]] = []

        for rec in sorted(
            self._routes.values(),
            key=lambda r: (r.op_name, r.phase, r.executed_tactic, r.fallback_reason),
        ):
            entry = {
                "op_name": rec.op_name,
                "phase": rec.phase,
                "configured_tactic": rec.configured_tactic,
                "executed_tactic": rec.executed_tactic,
                "is_fallback": rec.is_fallback,
                "fallback_reason": rec.fallback_reason,
                "calls": rec.calls,
                "buckets": sorted(rec.buckets),
            }
            routes_out.append(entry)
            if rec.is_fallback or (
                rec.configured_tactic not in ("auto", "")
                and rec.configured_tactic != rec.executed_tactic
            ):
                bypassed_out.append(entry)
            dispatch_obs.append(
                {
                    "op_name": rec.op_name,
                    "selected_tactic": rec.executed_tactic,
                    "configured_tactic": rec.configured_tactic,
                    "is_fallback_route": rec.is_fallback,
                    "fallback_reason": rec.fallback_reason,
                    "tuned_compute_units": list(rec.tuned_compute_units),
                    "requires_all_to_all_p2p": rec.requires_all_to_all_p2p,
                    "calls": rec.calls,
                    "phase": rec.phase,
                }
            )

        collectives_out: list[dict[str, Any]] = []
        collective_fallbacks: list[dict[str, Any]] = []
        for crec in sorted(
            self._collectives.values(),
            key=lambda c: (c.op_name, c.algo_executed, c.fallback_reason),
        ):
            centry = {
                "op_name": crec.op_name,
                "algo_configured": crec.algo_configured,
                "algo_executed": crec.algo_executed,
                "is_fallback": crec.is_fallback,
                "fallback_reason": crec.fallback_reason,
                "calls": crec.calls,
                "total_bytes": crec.total_bytes,
                "payload_buckets": dict(sorted(crec.payload_buckets.items())),
            }
            collectives_out.append(centry)
            if crec.is_fallback:
                collective_fallbacks.append(centry)
            dispatch_obs.append(
                {
                    "op_name": f"collective.{crec.op_name}",
                    "selected_tactic": crec.algo_executed,
                    "configured_tactic": crec.algo_configured,
                    "is_fallback_route": crec.is_fallback,
                    "fallback_reason": crec.fallback_reason,
                    "calls": crec.calls,
                }
            )

        total_steps = self._graph_hits + self._eager_fallbacks
        graph_hit_rate = (
            round(self._graph_hits / total_steps, 6) if total_steps > 0 else 1.0
        )

        return {
            "schema_version": EXEC_AUDIT_SCHEMA_VERSION,
            "rank": self.rank,
            "world_size": self.world_size,
            "environment": self.environment.to_dict(),
            "policy_audit": (
                self.policy_result.to_audit_dict()
                if self.policy_result is not None
                else None
            ),
            "graph_audit": {
                "captured_buckets": list(self._captured_buckets),
                "total_steps": total_steps,
                "graph_hits": self._graph_hits,
                "eager_fallbacks": self._eager_fallbacks,
                "graph_hit_rate": graph_hit_rate,
                "graph_hits_by_bucket": {
                    str(k): v for k, v in sorted(self._graph_hits_by_bucket.items())
                },
                "eager_fallback_reasons": dict(sorted(self._eager_reasons.items())),
                "steps_by_phase": dict(sorted(self._steps_by_phase.items())),
            },
            "kernel_routes": routes_out,
            "collective_routes": collectives_out,
            "bypassed_optimizations": bypassed_out + collective_fallbacks,
            "dispatch_observations": dispatch_obs,
        }

    def flush_json(self, path_override: str | Path | None = None) -> Path | None:
        """Write rank-scoped JSON execution audit report to disk."""
        base = str(path_override).strip() if path_override is not None else self.out_path
        if not base:
            return None
        target = Path(f"{base}.rank{self.rank}.json")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(self.build_report(), indent=2) + "\n",
            encoding="utf-8",
        )
        return target


def merge_rank_audit_reports(reports: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Merge per-rank execution audit reports into a single cluster-level summary."""
    if not reports:
        raise ValueError("merge_rank_audit_reports requires at least one rank report")
    first = reports[0]
    total_steps = sum(int(r.get("graph_audit", {}).get("total_steps", 0)) for r in reports)
    total_hits = sum(int(r.get("graph_audit", {}).get("graph_hits", 0)) for r in reports)
    total_eager = sum(int(r.get("graph_audit", {}).get("eager_fallbacks", 0)) for r in reports)
    merged_reasons: dict[str, int] = {}
    for r in reports:
        for reason, cnt in (r.get("graph_audit", {}).get("eager_fallback_reasons") or {}).items():
            merged_reasons[str(reason)] = merged_reasons.get(str(reason), 0) + int(cnt)

    bypassed_dedup: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    for r in reports:
        for item in r.get("bypassed_optimizations") or ():
            key = (
                str(item.get("op_name", "")),
                str(item.get("configured_tactic", item.get("algo_configured", ""))),
                str(item.get("executed_tactic", item.get("algo_executed", ""))),
                str(item.get("fallback_reason", "")),
            )
            cur = bypassed_dedup.get(key)
            if cur is None:
                bypassed_dedup[key] = dict(item)
            else:
                cur["calls"] = int(cur.get("calls", 0)) + int(item.get("calls", 0))

    return {
        "schema_version": EXEC_AUDIT_SCHEMA_VERSION,
        "world_size": int(first.get("world_size", len(reports))),
        "ranks_merged": sorted(int(r.get("rank", idx)) for idx, r in enumerate(reports)),
        "environment": first.get("environment"),
        "policy_audit": first.get("policy_audit"),
        "graph_audit": {
            "captured_buckets": first.get("graph_audit", {}).get("captured_buckets", []),
            "total_steps": total_steps,
            "graph_hits": total_hits,
            "eager_fallbacks": total_eager,
            "graph_hit_rate": round(total_hits / total_steps, 6) if total_steps > 0 else 1.0,
            "eager_fallback_reasons": dict(sorted(merged_reasons.items())),
        },
        "bypassed_optimizations": list(bypassed_dedup.values()),
        "dispatch_observations": list(first.get("dispatch_observations") or ()),
    }
