# Copyright (c) 2026 zstep Contributors
# SPDX-License-Identifier: MIT

"""Fingerprinted zstep policy artifact schema, validation, and safe fallback.

Binds an Evolith-synthesized (or operator-approved) policy artifact to a concrete
execution environment tuple:
  ``(model, precision, device, topology, runtime, source_fingerprint)``

When loaded at worker startup, every specified field in the artifact's
``fingerprint`` is checked against the live runtime environment. On any
mismatch, the policy is **never** silently applied: ``validate_policy_artifact``
records the exact mismatch list and instructs the caller to safely fall back to
validated defaults (while still honoring explicit ``ZSTEP_*`` env overrides).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Any

POLICY_SCHEMA_VERSION = "zstep.policy.v1"


@dataclass(frozen=True)
class RuntimeEnvironmentFingerprint:
    """Normalized runtime identity used to verify policy artifact applicability."""

    model: str = ""
    precision: str = ""
    device: str = ""
    world_size: int = 0
    interconnect: str = ""
    runtime_sdk: str = ""
    compiler_version: str = ""
    source_fingerprint: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "precision": self.precision,
            "device": self.device,
            "topology": {
                "world_size": self.world_size,
                "interconnect": self.interconnect,
            },
            "runtime": {
                "sdk": self.runtime_sdk,
                "compiler": self.compiler_version,
            },
            "source_fingerprint": self.source_fingerprint,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> RuntimeEnvironmentFingerprint:
        topo = raw.get("topology")
        topo_map = topo if isinstance(topo, Mapping) else {}
        rt = raw.get("runtime")
        rt_map = rt if isinstance(rt, Mapping) else {}
        raw_ws = topo_map.get("world_size", raw.get("world_size", 0))
        try:
            world_size = int(raw_ws) if raw_ws is not None and raw_ws != "" else 0
        except (TypeError, ValueError):
            world_size = 0
        return cls(
            model=str(raw.get("model", "") or "").strip(),
            precision=str(raw.get("precision", "") or "").strip(),
            device=str(raw.get("device", "") or "").strip(),
            world_size=world_size,
            interconnect=str(
                topo_map.get("interconnect", raw.get("interconnect", "")) or ""
            ).strip(),
            runtime_sdk=str(
                rt_map.get("sdk", rt_map.get("sail_sdk", raw.get("runtime_sdk", ""))) or ""
            ).strip(),
            compiler_version=str(
                rt_map.get("compiler", rt_map.get("hggc", raw.get("compiler_version", ""))) or ""
            ).strip(),
            source_fingerprint=str(raw.get("source_fingerprint", "") or "").strip(),
        )


@dataclass(frozen=True)
class PiecewisePolicyRule:
    """Single ``(op_name, phase, seq_len, [min_batch, max_batch])`` dispatch rule."""

    op_name: str
    phase: str
    seq_len: int
    min_batch_tokens: int
    max_batch_tokens: int
    selected_backend: str
    geomean_speedup_vs_incumbent: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "op_name": self.op_name,
            "phase": self.phase,
            "seq_len": self.seq_len,
            "min_batch_tokens": self.min_batch_tokens,
            "max_batch_tokens": self.max_batch_tokens,
            "selected_backend": self.selected_backend,
            "geomean_speedup_vs_incumbent": self.geomean_speedup_vs_incumbent,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> PiecewisePolicyRule:
        return cls(
            op_name=str(raw.get("op_name", "") or "").strip(),
            phase=str(raw.get("phase", "") or "").strip().lower(),
            seq_len=int(raw.get("seq_len", 1024)),
            min_batch_tokens=int(raw.get("min_batch_tokens", 1)),
            max_batch_tokens=int(raw.get("max_batch_tokens", 1)),
            selected_backend=str(raw.get("selected_backend", "") or "").strip(),
            geomean_speedup_vs_incumbent=float(
                raw.get("geomean_speedup_vs_incumbent", 1.0)
            ),
        )


@dataclass(frozen=True)
class PolicyLoadResult:
    """Outcome of loading and validating a policy file against the live environment."""

    policy_path: str
    schema_version: str
    policy_id: str
    applied: bool
    is_fingerprinted: bool
    fallback_reason: str = ""
    mismatches: tuple[str, ...] = ()
    effective_policy: Mapping[str, Any] = field(default_factory=dict)
    piecewise_rules: tuple[PiecewisePolicyRule, ...] = ()
    artifact_fingerprint: RuntimeEnvironmentFingerprint | None = None

    def match_piecewise_rule(
        self,
        *,
        op_name: str,
        phase: str,
        batch_tokens: int,
        seq_len: int = 1024,
    ) -> PiecewisePolicyRule | None:
        """Return the validated rule covering this regime, or ``None`` (safe fallback)."""
        if not self.applied or not self.piecewise_rules:
            return None
        phase_norm = phase.strip().lower()
        candidates = [
            r
            for r in self.piecewise_rules
            if r.op_name == op_name and r.phase == phase_norm
        ]
        if not candidates:
            return None
        seq_buckets = sorted({r.seq_len for r in candidates})
        chosen_seq = min(seq_buckets, key=lambda s: abs(s - seq_len))
        for rule in candidates:
            if (
                rule.seq_len == chosen_seq
                and rule.min_batch_tokens <= batch_tokens <= rule.max_batch_tokens
                and rule.selected_backend
            ):
                return rule
        return None

    def resolve_piecewise_backend(
        self,
        *,
        op_name: str,
        phase: str,
        batch_tokens: int,
        seq_len: int = 1024,
        default_backend: str,
    ) -> str:
        """Resolve a backend from validated piecewise rules, falling back safely."""
        rule = self.match_piecewise_rule(
            op_name=op_name, phase=phase, batch_tokens=batch_tokens, seq_len=seq_len
        )
        return rule.selected_backend if rule is not None else default_backend

    def to_audit_dict(self) -> dict[str, Any]:
        return {
            "policy_path": self.policy_path,
            "schema_version": self.schema_version,
            "policy_id": self.policy_id,
            "applied": self.applied,
            "is_fingerprinted": self.is_fingerprinted,
            "fallback_reason": self.fallback_reason,
            "mismatches": list(self.mismatches),
            "piecewise_rule_count": len(self.piecewise_rules),
            "artifact_fingerprint": (
                self.artifact_fingerprint.to_dict()
                if self.artifact_fingerprint is not None
                else None
            ),
        }


def is_fingerprinted_policy(raw_policy: Mapping[str, Any]) -> bool:
    """Return True if ``raw_policy`` uses the ``zstep.policy.v1`` envelope."""
    return (
        str(raw_policy.get("schema_version", "")).strip() == POLICY_SCHEMA_VERSION
        or ("fingerprint" in raw_policy and "policy" in raw_policy)
    )


def _norm_token(value: str) -> str:
    return value.strip().lower().replace("-", "_")


def _source_matches(expected: str, actual: str) -> bool:
    exp = expected.strip().lower()
    act = actual.strip().lower()
    if not exp or not act:
        return False
    return exp == act or act.startswith(exp) or exp.startswith(act)


def compare_fingerprints(
    expected: RuntimeEnvironmentFingerprint,
    actual: RuntimeEnvironmentFingerprint,
    *,
    strict_source: bool = True,
) -> list[str]:
    """Compare every non-empty expected fingerprint field against the live runtime."""
    mismatches: list[str] = []

    if expected.model:
        if not actual.model or _norm_token(expected.model) != _norm_token(actual.model):
            mismatches.append(
                f"model mismatch: policy={expected.model!r} runtime={actual.model!r}"
            )
    if expected.precision:
        if not actual.precision or _norm_token(expected.precision) != _norm_token(
            actual.precision
        ):
            mismatches.append(
                f"precision mismatch: policy={expected.precision!r} runtime={actual.precision!r}"
            )
    if expected.device:
        exp_dev = _norm_token(expected.device)
        act_dev = _norm_token(actual.device)
        if not act_dev or (exp_dev != act_dev and exp_dev not in act_dev):
            mismatches.append(
                f"device mismatch: policy={expected.device!r} runtime={actual.device!r}"
            )
    if expected.world_size > 0:
        if actual.world_size != expected.world_size:
            mismatches.append(
                f"topology.world_size mismatch: policy={expected.world_size} "
                f"runtime={actual.world_size}"
            )
    if expected.interconnect:
        if not actual.interconnect or _norm_token(expected.interconnect) != _norm_token(
            actual.interconnect
        ):
            mismatches.append(
                f"topology.interconnect mismatch: policy={expected.interconnect!r} "
                f"runtime={actual.interconnect!r}"
            )
    if expected.runtime_sdk:
        if not actual.runtime_sdk or _norm_token(expected.runtime_sdk) != _norm_token(
            actual.runtime_sdk
        ):
            mismatches.append(
                f"runtime.sdk mismatch: policy={expected.runtime_sdk!r} "
                f"runtime={actual.runtime_sdk!r}"
            )
    if expected.compiler_version:
        if not actual.compiler_version or _norm_token(
            expected.compiler_version
        ) != _norm_token(actual.compiler_version):
            mismatches.append(
                f"runtime.compiler mismatch: policy={expected.compiler_version!r} "
                f"runtime={actual.compiler_version!r}"
            )
    if strict_source and expected.source_fingerprint:
        if not _source_matches(expected.source_fingerprint, actual.source_fingerprint):
            mismatches.append(
                f"source_fingerprint mismatch: policy={expected.source_fingerprint!r} "
                f"runtime={actual.source_fingerprint!r}"
            )
    return mismatches


def compute_worker_source_fingerprint(
    worker_root: Path | None = None,
    *,
    relative_files: Sequence[str] = (
        "sail_config.py",
        "sm120_config.py",
        "policy_artifact.py",
        "exec_audit.py",
        "models/deepseek_v41_sail.py",
        "models/qwen4_exp_sail.py",
    ),
) -> str:
    """Compute a deterministic short SHA-256 fingerprint of core worker sources."""
    root = Path(__file__).resolve().parent if worker_root is None else worker_root
    hasher = hashlib.sha256()
    hashed_any = False
    for rel in sorted(relative_files):
        path = root / rel
        if path.is_file():
            hasher.update(rel.encode("utf-8"))
            hasher.update(b"\0")
            hasher.update(path.read_bytes())
            hasher.update(b"\0")
            hashed_any = True
    return f"src-{hasher.hexdigest()[:16]}" if hashed_any else "src-unknown"


def validate_policy_artifact(
    raw_policy: Mapping[str, Any],
    *,
    policy_path: str = "",
    current_env: RuntimeEnvironmentFingerprint | None = None,
    strict_source: bool = True,
) -> PolicyLoadResult:
    """Validate a raw policy JSON object and return a safe-fallback ``PolicyLoadResult``.

    - Legacy flat policy dicts (without ``schema_version`` / ``fingerprint``) remain
      supported for backward compatibility and return ``applied=True, is_fingerprinted=False``.
    - Fingerprinted ``zstep.policy.v1`` artifacts require ``current_env`` matching every
      specified fingerprint field. If ``current_env`` is provided and any field mismatches,
      ``applied=False`` and ``effective_policy={}`` (safe fallback).
    - If ``current_env`` is ``None`` (e.g. early pre-device config parse), the fingerprinted
      policy's knobs are extracted pending runtime verification, or callers may pass
      ``current_env`` at startup to enforce validation immediately.
    """
    if not is_fingerprinted_policy(raw_policy):
        return PolicyLoadResult(
            policy_path=policy_path,
            schema_version="legacy.flat",
            policy_id="",
            applied=True,
            is_fingerprinted=False,
            effective_policy=dict(raw_policy),
        )

    schema_ver = str(raw_policy.get("schema_version", POLICY_SCHEMA_VERSION)).strip()
    policy_id = str(raw_policy.get("policy_id", "") or "").strip()
    raw_fp = raw_policy.get("fingerprint")
    if not isinstance(raw_fp, Mapping):
        return PolicyLoadResult(
            policy_path=policy_path,
            schema_version=schema_ver,
            policy_id=policy_id,
            applied=False,
            is_fingerprinted=True,
            fallback_reason="malformed_policy_artifact: missing fingerprint object",
            mismatches=("fingerprint object missing or invalid",),
        )
    expected_fp = RuntimeEnvironmentFingerprint.from_dict(raw_fp)

    raw_knobs = raw_policy.get("policy")
    if raw_knobs is None:
        raw_knobs = {}
    if not isinstance(raw_knobs, Mapping):
        return PolicyLoadResult(
            policy_path=policy_path,
            schema_version=schema_ver,
            policy_id=policy_id,
            applied=False,
            is_fingerprinted=True,
            fallback_reason="malformed_policy_artifact: policy field must be a JSON object",
            mismatches=("policy field is not a JSON object",),
            artifact_fingerprint=expected_fp,
        )

    rules: list[PiecewisePolicyRule] = []
    raw_rules = raw_policy.get("piecewise_rules", ())
    if isinstance(raw_rules, Sequence) and not isinstance(raw_rules, str | bytes):
        for item in raw_rules:
            if isinstance(item, Mapping):
                rules.append(PiecewisePolicyRule.from_dict(item))

    if current_env is not None:
        mismatches = compare_fingerprints(
            expected_fp, current_env, strict_source=strict_source
        )
        if mismatches:
            return PolicyLoadResult(
                policy_path=policy_path,
                schema_version=schema_ver,
                policy_id=policy_id,
                applied=False,
                is_fingerprinted=True,
                fallback_reason=(
                    f"fingerprint_mismatch ({len(mismatches)} field(s)): "
                    + "; ".join(mismatches)
                ),
                mismatches=tuple(mismatches),
                effective_policy={},
                piecewise_rules=(),
                artifact_fingerprint=expected_fp,
            )

    return PolicyLoadResult(
        policy_path=policy_path,
        schema_version=schema_ver,
        policy_id=policy_id,
        applied=True,
        is_fingerprinted=True,
        effective_policy=dict(raw_knobs),
        piecewise_rules=tuple(rules),
        artifact_fingerprint=expected_fp,
    )


def load_policy_file(
    policy_path: str | Path,
    *,
    current_env: RuntimeEnvironmentFingerprint | None = None,
    strict_source: bool = True,
    fail_open_on_io_error: bool = False,
) -> PolicyLoadResult:
    """Read and validate a policy JSON file from disk."""
    path_str = str(policy_path).strip()
    if not path_str:
        return PolicyLoadResult(
            policy_path="",
            schema_version="none",
            policy_id="",
            applied=False,
            is_fingerprinted=False,
        )
    try:
        raw = json.loads(Path(path_str).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        if fail_open_on_io_error:
            return PolicyLoadResult(
                policy_path=path_str,
                schema_version="error",
                policy_id="",
                applied=False,
                is_fingerprinted=False,
                fallback_reason=f"policy_read_error: {exc}",
                mismatches=(str(exc),),
            )
        raise ValueError(f"Failed to load policy file {path_str!r}: {exc}") from exc
    if not isinstance(raw, Mapping):
        if fail_open_on_io_error:
            return PolicyLoadResult(
                policy_path=path_str,
                schema_version="error",
                policy_id="",
                applied=False,
                is_fingerprinted=False,
                fallback_reason="policy_read_error: JSON root must be an object",
                mismatches=("JSON root must be an object",),
            )
        raise ValueError(f"Policy file {path_str!r} must contain a JSON object")
    return validate_policy_artifact(
        raw,
        policy_path=path_str,
        current_env=current_env,
        strict_source=strict_source,
    )
