# Copyright (c) 2026 zstep Contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

import pytest

from zstep_worker.env_config import WorkerRuntimeConfig
from zstep_worker.ep_placement import (
    compute_node_scoped_ep_plan,
    remap_dispatch_slots_zero_migration,
)


def test_node_scoped_ep_plan_covers_all_experts_and_remaps_with_zero_migration() -> None:
    hot_weights = [1.0] * 16
    hot_weights[3] = 50.0
    hot_weights[7] = 40.0

    plan = compute_node_scoped_ep_plan(
        num_experts=16,
        gpus_per_node=8,
        extra_slots_per_gpu=2,
        hot_expert_weights=hot_weights,
    )
    assert plan.slots_per_gpu == 4

    # Every expert appears exactly once in the node's disjoint base shard.
    all_base = [eid for shard in plan.rank_base_experts for eid in shard]
    assert sorted(all_base) == list(range(16))

    # Prefill mode (1 node, 0 active extra replicas): 1 target per expert, 0 weight migration.
    prefill_remap = remap_dispatch_slots_zero_migration(
        plan,
        participating_nodes=1,
        active_extra_replicas=0,
    )
    assert prefill_remap.migrated_weight_bytes == 0
    assert all(len(locs) == 1 for locs in prefill_remap.expert_targets.values())

    # Decode mode (3 nodes wide EP, 2 active extra replicas): 0 weight migration, hot experts fanned out.
    decode_remap = remap_dispatch_slots_zero_migration(
        plan,
        participating_nodes=3,
        active_extra_replicas=2,
    )
    assert decode_remap.migrated_weight_bytes == 0
    assert len(decode_remap.expert_targets[3]) > 3
    assert len(decode_remap.expert_targets[7]) > 3
    # Every target references a resident local slot on its node.
    for eid, locs in decode_remap.expert_targets.items():
        for global_rank, slot_idx in locs:
            local_rank = global_rank % plan.gpus_per_node
            assert plan.resident_experts(local_rank)[slot_idx] == eid


def test_node_scoped_ep_rejects_out_of_range_extra_replicas() -> None:
    plan = compute_node_scoped_ep_plan(num_experts=8, gpus_per_node=4, extra_slots_per_gpu=1)
    with pytest.raises(ValueError, match="active_extra_replicas"):
        remap_dispatch_slots_zero_migration(plan, participating_nodes=2, active_extra_replicas=2)


def test_env_config_parses_node_scoped_ep_knobs() -> None:
    cfg = WorkerRuntimeConfig.from_env(
        {
            "ZSTEP_EP_PLACEMENT_SCOPE": "node",
            "ZSTEP_EP_ACTIVE_EXTRA_REPLICAS": "2",
        }
    )
    assert cfg.ep_placement_scope == "node"
    assert cfg.ep_active_extra_replicas == 2
    assert "ep_scope=node(extra=2)" in cfg.format_log_line()
