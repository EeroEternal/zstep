# Copyright (c) 2026 zstep Contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

import ast
from pathlib import Path


def _load_compute_locked_workspace_bytes():
    src_path = (
        Path(__file__).resolve().parents[1]
        / "zstep_worker"
        / "models"
        / "deepseek_v41.py"
    )
    source = src_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(src_path))
    fn_node = next(
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "compute_locked_workspace_bytes"
    )
    mod = ast.Module(body=[fn_node], type_ignores=[])
    ns: dict[str, object] = {}
    exec(compile(mod, str(src_path), "exec"), ns)
    return ns["compute_locked_workspace_bytes"], source


def test_compute_locked_workspace_bytes_covers_vllm34_multiseq_sparse_indexer() -> None:
    compute_bytes, source = _load_compute_locked_workspace_bytes()

    # Baseline floor covers 32 concurrent 32K multi-turn sequences (~165 MiB observed on 6000D).
    assert compute_bytes(32, 32768) == 256 * 1024 * 1024
    assert compute_bytes(1, 4096) == 256 * 1024 * 1024

    # Larger concurrency/context scales up to the 512 MiB cap.
    assert compute_bytes(64, 65536) == 512 * 1024 * 1024
    assert compute_bytes(128, 131072) == 512 * 1024 * 1024

    # Structural ratchet: `deepseek_v41.py` must pre-size workspace immediately before `lock_workspace()`.
    presize_idx = source.index("compute_locked_workspace_bytes(")
    get_sim_idx = source.index("current_workspace_manager().get_simultaneous(", presize_idx)
    lock_idx = source.index("lock_workspace()", get_sim_idx)
    assert presize_idx < get_sim_idx < lock_idx
