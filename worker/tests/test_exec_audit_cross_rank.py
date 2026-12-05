# Copyright (c) 2026 zstep Contributors
# SPDX-License-Identifier: MIT

"""Cross-rank execution-audit merge, lifecycle stages and policy resolution evidence.

Regression coverage for evolith#51 P0: the merged audit used to keep only rank 0's
``policy_audit`` / ``dispatch_observations`` and never asserted that every
participating rank reported.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from zstep_worker.exec_audit import (
    AUDIT_STAGES,
    EXEC_AUDIT_MERGED_SCHEMA_VERSION,
    ExecutionPathAuditor,
    RankCoverageError,
    load_and_merge_rank_audit_reports,
    make_piecewise_policy_hook,
    merge_rank_audit_reports,
)
from zstep_worker.policy_artifact import (
    POLICY_SCHEMA_VERSION,
    RuntimeEnvironmentFingerprint,
    validate_policy_artifact,
)

_ENV = RuntimeEnvironmentFingerprint(
    model="deepseek_v41_flash",
    precision="mxfp8_mxfp4_bf16",
    device="RTX 6000D",
    world_size=4,
    interconnect="pcie_p2p",
    source_fingerprint="src-test",
)


def _policy(applied_env: RuntimeEnvironmentFingerprint = _ENV):
    raw = {
        "schema_version": POLICY_SCHEMA_VERSION,
        "policy_id": "pw-test-001",
        "fingerprint": {
            "model": "deepseek_v41_flash",
            "device": "RTX 6000D",
            "topology": {"world_size": 4},
        },
        "policy": {},
        "piecewise_rules": [
            {
                "op_name": "all_reduce_prefill",
                "phase": "prefill",
                "seq_len": 1024,
                "min_batch_tokens": 1,
                "max_batch_tokens": 4096,
                "selected_backend": "shm_v5_pxb",
            },
            {
                "op_name": "all_reduce_prefill",
                "phase": "prefill",
                "seq_len": 1024,
                "min_batch_tokens": 4097,
                "max_batch_tokens": 65536,
                "selected_backend": "nccl",
            },
        ],
    }
    return validate_policy_artifact(raw, policy_path="/p.json", current_env=applied_env)


def _rank_report(rank: int, world_size: int = 4, *, tactic: str = "b12x", policy=None) -> dict:
    a = ExecutionPathAuditor(
        out_path="unused",
        rank=rank,
        world_size=world_size,
        environment=_ENV,
        policy_result=policy if policy is not None else _policy(),
    )
    a.set_stage("init_registration")
    a.record_route("b12x_dsv41", "b12x", "b12x", phase="decode")
    a.set_stage("serving")
    a.record_route("b12x_dsv41", "b12x", tactic, phase="decode", calls=5)
    a.record_graph_step(phase="decode", num_tokens=4, bucket=4, used_graph=True)
    return a.build_report()


def test_merge_retains_every_rank_dispatch_and_policy_audit() -> None:
    reports = [_rank_report(r) for r in range(4)]
    merged = merge_rank_audit_reports(reports)
    assert merged["schema_version"] == EXEC_AUDIT_MERGED_SCHEMA_VERSION
    assert merged["rank_coverage_complete"] is True
    assert merged["missing_ranks"] == []
    assert merged["ranks_merged"] == [0, 1, 2, 3]
    assert sorted(merged["policy_audit_by_rank"]) == ["0", "1", "2", "3"]
    assert merged["policy_audit_consistent"] is True
    assert merged["policy_audit"]["applied"] is True
    serving = [
        o for o in merged["dispatch_observations"]
        if o["op_name"] == "b12x_dsv41" and o["stage"] == "serving"
    ]
    assert len(serving) == 1
    assert serving[0]["calls"] == 20
    assert serving[0]["ranks"] == [0, 1, 2, 3]
    assert serving[0]["calls_by_rank"] == {"0": 5, "1": 5, "2": 5, "3": 5}
    assert merged["dispatch_divergence"] == []
    assert merged["graph_audit"]["steps_by_stage"] == {"serving": 4}


def test_merge_surfaces_non_zero_rank_divergence() -> None:
    # Rank 3 silently fell back: under the old merge this was dropped entirely.
    reports = [_rank_report(r) for r in range(3)] + [_rank_report(3, tactic="vllm_default")]
    merged = merge_rank_audit_reports(reports)
    div = [d for d in merged["dispatch_divergence"] if d["stage"] == "serving"]
    assert len(div) == 1
    assert div[0]["op_name"] == "b12x_dsv41"
    assert div[0]["executed_by_rank"]["3"] == ["vllm_default"]
    assert div[0]["executed_by_rank"]["0"] == ["b12x"]
    fallback = [
        o for o in merged["dispatch_observations"]
        if o["selected_tactic"] == "vllm_default"
    ]
    assert fallback and fallback[0]["ranks"] == [3]


@pytest.mark.parametrize(
    "ranks",
    [[0, 1, 2], [1, 2, 3], [0, 0, 1, 2], [0, 1, 2, 3, 4]],
)
def test_merge_rejects_incomplete_or_duplicate_rank_coverage(ranks: list[int]) -> None:
    reports = [_rank_report(r) for r in ranks]
    with pytest.raises(RankCoverageError):
        merge_rank_audit_reports(reports)


def test_merge_partial_mode_marks_unverified_coverage() -> None:
    reports = [_rank_report(r) for r in (0, 1, 3)]
    merged = merge_rank_audit_reports(reports, allow_partial=True)
    assert merged["rank_coverage_complete"] is False
    assert merged["missing_ranks"] == [2]
    assert any("missing rank" in p for p in merged["merge_problems"])


def test_merge_rejects_world_size_mismatch_against_expected() -> None:
    reports = [_rank_report(r, world_size=2) for r in range(2)]
    with pytest.raises(RankCoverageError):
        merge_rank_audit_reports(reports, expected_world_size=4)


def test_merge_flags_inconsistent_policy_across_ranks() -> None:
    drifted = RuntimeEnvironmentFingerprint(
        model="deepseek_v41_flash", device="RTX 6000D", world_size=8
    )
    not_applied = _policy(applied_env=drifted)
    assert not_applied.applied is False
    reports = [_rank_report(r) for r in range(3)] + [_rank_report(3, policy=not_applied)]
    merged = merge_rank_audit_reports(reports)
    assert merged["policy_audit_consistent"] is False
    assert merged["policy_audit"]["applied"] is False
    assert merged["policy_audit_by_rank"]["3"]["applied"] is False


def test_stage_tagging_separates_registration_from_serving() -> None:
    a = ExecutionPathAuditor(out_path="x", rank=0, world_size=1, environment=_ENV)
    assert a.stage == "unspecified"
    with pytest.raises(ValueError):
        a.set_stage("prod")
    for st in AUDIT_STAGES:
        a.set_stage(st)
        a.record_graph_step(phase="decode", num_tokens=1, bucket=1, used_graph=True)
    rep = a.build_report()
    assert rep["graph_audit"]["steps_by_stage"] == {st: 1 for st in AUDIT_STAGES}


def test_policy_resolution_records_match_and_baseline_cannot_match() -> None:
    pol = _policy()
    a = ExecutionPathAuditor(out_path="x", rank=0, world_size=4, environment=_ENV, policy_result=pol)
    a.set_stage("serving")
    for batch in (2048, 8192, 100_000):
        rule = pol.match_piecewise_rule(op_name="all_reduce_prefill", phase="prefill", batch_tokens=batch)
        resolved = pol.resolve_piecewise_backend(
            op_name="all_reduce_prefill", phase="prefill", batch_tokens=batch, default_backend="shm_v5_pxb"
        )
        a.record_policy_resolution(
            "all_reduce_prefill",
            phase="prefill",
            regime=f"tokens={batch}",
            rule_matched=rule is not None,
            resolved_backend=resolved,
            default_backend="shm_v5_pxb",
            executed_backend=resolved,
        )
    res = {r["regime"]: r for r in a.build_report()["policy_resolutions"]}
    assert res["tokens=2048"]["rule_matched"] is True
    assert res["tokens=2048"]["resolved_backend"] == "shm_v5_pxb"  # restates default
    assert res["tokens=8192"]["rule_matched"] is True
    assert res["tokens=8192"]["executed_backend"] == "nccl"
    assert res["tokens=100000"]["rule_matched"] is False  # outside every rule -> fallback
    assert res["tokens=100000"]["executed_backend"] == "shm_v5_pxb"

    # Baseline-only: no policy loaded -> a caller claiming a match is overridden.
    b = ExecutionPathAuditor(out_path="x", rank=0, world_size=4, environment=_ENV)
    b.set_stage("serving")
    b.record_policy_resolution(
        "all_reduce_prefill",
        phase="prefill",
        regime="tokens=8192",
        rule_matched=True,
        resolved_backend="nccl",
        default_backend="shm_v5_pxb",
        executed_backend="nccl",
    )
    assert b.build_report()["policy_resolutions"][0]["rule_matched"] is False


def test_load_and_merge_treats_missing_rank_file_as_missing_rank(tmp_path: Path) -> None:
    base = tmp_path / "audit.json"
    for r in (0, 1, 2):
        Path(f"{base}.rank{r}.json").write_text(json.dumps(_rank_report(r)), encoding="utf-8")
    with pytest.raises(RankCoverageError):
        load_and_merge_rank_audit_reports(base, expected_world_size=4)
    partial = load_and_merge_rank_audit_reports(base, expected_world_size=4, allow_partial=True)
    assert partial["missing_ranks"] == [3]
    Path(f"{base}.rank3.json").write_text(json.dumps(_rank_report(3)), encoding="utf-8")
    full = load_and_merge_rank_audit_reports(base, expected_world_size=4)
    assert full["rank_coverage_complete"] is True


def test_merge_accepts_legacy_v1_rank_reports() -> None:
    reports = []
    for r in range(2):
        rep = _rank_report(r, world_size=2)
        rep["schema_version"] = "zstep.exec_audit.v1"
        reports.append(rep)
    merged = merge_rank_audit_reports(reports)
    assert merged["source_schema_versions"] == ["zstep.exec_audit.v1"]


def _cmqa_policy():
    raw = {
        "schema_version": POLICY_SCHEMA_VERSION,
        "policy_id": "cmqa-001",
        "fingerprint": {"device": "RTX 6000D", "topology": {"world_size": 4}},
        "policy": {},
        "piecewise_rules": [
            {"op_name": "sm120_candidate_mqa", "phase": "prefill", "seq_len": 65536,
             "min_batch_tokens": 1, "max_batch_tokens": 8192, "selected_backend": "dense_mqa"},
            {"op_name": "sm120_candidate_mqa", "phase": "prefill", "seq_len": 131072,
             "min_batch_tokens": 1, "max_batch_tokens": 8192,
             "selected_backend": "candidate_mqa_v2"},
            {"op_name": "sm120_candidate_mqa", "phase": "prefill", "seq_len": 98304,
             "min_batch_tokens": 1, "max_batch_tokens": 8192, "selected_backend": "bogus"},
        ],
    }
    return validate_policy_artifact(raw, current_env=_ENV)


def test_piecewise_hook_dispatches_regimes_and_audits_by_stage() -> None:
    pol = _cmqa_policy()
    a = ExecutionPathAuditor(out_path="x", rank=0, world_size=4, environment=_ENV, policy_result=pol)
    hook = make_piecewise_policy_hook(pol, a)
    sup = ("candidate_mqa_v2", "dense_mqa")
    a.set_stage("warmup")
    assert hook("sm120_candidate_mqa", "prefill", 8192, 60000, "candidate_mqa_v2", sup) == "dense_mqa"
    a.set_stage("serving")
    assert hook("sm120_candidate_mqa", "prefill", 8192, 60000, "candidate_mqa_v2", sup) == "dense_mqa"
    assert (
        hook("sm120_candidate_mqa", "prefill", 8192, 120000, "candidate_mqa_v2", sup)
        == "candidate_mqa_v2"
    )
    # Unsupported resolved backend is never executed; the bypass is recorded.
    assert (
        hook("sm120_candidate_mqa", "prefill", 8192, 98000, "candidate_mqa_v2", sup)
        == "candidate_mqa_v2"
    )
    # Outside every batch range -> safe default, unmatched.
    assert (
        hook("sm120_candidate_mqa", "prefill", 20000, 60000, "candidate_mqa_v2", sup)
        == "candidate_mqa_v2"
    )
    res = a.build_report()["policy_resolutions"]
    serving = [r for r in res if r["stage"] == "serving"]
    warm = [r for r in res if r["stage"] == "warmup"]
    assert len(warm) == 1 and warm[0]["executed_backend"] == "dense_mqa"
    by_regime = {r["regime"]: r for r in serving}
    assert by_regime["rule:seq~65536:tok[1,8192]"]["executed_backend"] == "dense_mqa"
    assert by_regime["rule:seq~131072:tok[1,8192]"]["rule_matched"] is True
    bogus = by_regime["rule:seq~98304:tok[1,8192]"]
    assert bogus["resolved_backend"] == "bogus" and bogus["executed_backend"] == "candidate_mqa_v2"
    assert by_regime["norule:seq<=65536"]["rule_matched"] is False


def test_piecewise_hook_without_policy_is_baseline_only() -> None:
    a = ExecutionPathAuditor(out_path="x", rank=0, world_size=4, environment=_ENV)
    hook = make_piecewise_policy_hook(None, a)
    a.set_stage("serving")
    out = hook("sm120_candidate_mqa", "prefill", 8192, 100000, "candidate_mqa_v2", ("candidate_mqa_v2",))
    assert out == "candidate_mqa_v2"
    (rec,) = a.build_report()["policy_resolutions"]
    assert rec["rule_matched"] is False and rec["policy_id"] == ""
