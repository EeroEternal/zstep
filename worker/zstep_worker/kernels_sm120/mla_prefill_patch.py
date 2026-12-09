# Copyright (c) 2026 zstep Contributors
# SPDX-License-Identifier: MIT

"""Runtime CuTe-DSL source transform for `b12x` SM120 DSV4 MLA `kv_rope` register prefetch.

Applies the verified zero-spill SM120 register-recycling schedule (`0B` spill,
`max_abs_diff = 0.0`, `+2.14%` at `rows=2048` and `+2.29%` at `rows=4096` on RTX 6000D)
onto `b12x`'s `UnifiedPrefillMGKernel` without modifying the read-only upstream
`flashinfer` repository or the SHA-256-pinned `prepare_sm120_overlay.sh` bundle:
  1. Hoist `prefetch_kv_rope_regs_dsv4` ahead of the 28 block-scaled FP8 `s1_qk_nope`
     MMAs and consume via `s2_qk_rope_shared_prefetched_mg_dsv4` (tile-local register
     lifetime).
  2. Hoist `cute.arch.barrier(barrier_id=1, ...)` immediately after `s6_xv_nope_mg_dsv4`
     so IO warps gather candidate tile `ci + 2` concurrently with `s6b_xv_rope_global_mg_dsv4`.

Because CuTe-DSL parses `@cute.kernel` ASTs from `module.__file__` (both in-process and
inside `CompilePool` workers), the transformed module is materialized under a
content-addressed `/tmp` directory and registered via `sitecustomize.py` on `PYTHONPATH`.
"""

from __future__ import annotations

import hashlib
import importlib.util
import linecache
import logging
import os
from pathlib import Path
import sys
import tempfile
from typing import Any, cast

_LOG = logging.getLogger(__name__)

_PATCH_VERSION = "zstep_dsv4_mla_rope_prefetch_v1"

_TARGET_HUNK_1 = """                else:
                    qk0 = s1_qk_nope_block_scaled("""

_REPLACEMENT_HUNK_1 = """                else:
                    if cutlass.const_expr(not is_glm and has_rope):
                        rope_entry = warp_first_cand + (lane >> Int32(2))
                        rope_idx = _ld_valid_global_index_i32(
                            index_base_ptr,
                            rope_entry,
                            split_cand_end - split_cand_start,
                        )
                        rope_base = _dsv4_rope_base_off(
                            rope_idx, Int32(self.page_block_size), stride_kv_block
                        )
                        rope_base_ptr = get_ptr_as_int64(kv_cache_u8, rope_base)
                        if cutlass.const_expr(has_extra):
                            if ci >= num_main_tiles:
                                rope_base = _dsv4_rope_base_off(
                                    rope_idx,
                                    Int32(self.pbs_extra),
                                    stride_extra_kv_block,
                                )
                                rope_base_ptr = get_ptr_as_int64(
                                    extra_kv_cache_u8, rope_base
                                )
                        kv_rope_regs = prefetch_kv_rope_regs_dsv4(
                            rope_base_ptr, lane, d_rope=t.d_rope
                        )
                    qk0 = s1_qk_nope_block_scaled("""

_TARGET_HUNK_2 = """                    elif cutlass.const_expr(not is_glm):
                        # Fused QK-RoPE: KV-RoPE B operand gathered ONCE per CTA tile
                        # (vectorized nc.u32 b16-pair), reused across head groups --
                        # matches FlashInfer's prefetch_kv_rope reuse.
                        qk0, qk1 = s2_qk_rope_global_mg_dsv4(
                            qk0,
                            qk1,
                            q_rope_g0,
                            q_rope_g1,
                            rope_cache,
                            index_base_ptr,
                            warp_first_cand,
                            lane,
                            rope_pbs,
                            rope_stride,
                            rope_delta,
                            split_cand_end - split_cand_start,
                            d_rope=t.d_rope,
                            q_rope_stride=L.q_rope_stride,
                            n_hg=n_hg,
                            valid_hpb=self.valid_hpb,
                        )"""

_REPLACEMENT_HUNK_2 = """                    elif cutlass.const_expr(not is_glm and has_rope):
                        qk0, qk1 = s2_qk_rope_shared_prefetched_mg_dsv4(
                            qk0,
                            qk1,
                            q_rope_g0,
                            q_rope_g1,
                            kv_rope_regs,
                            lane,
                            d_rope=t.d_rope,
                            q_rope_stride=L.q_rope_stride,
                            n_hg=n_hg,
                        )"""

_TARGET_HUNK_3A = """                        n_hg=n_hg,
                        row_xor=cutlass.const_expr(row_xor),
                    )
                    # XV-RoPE: per-tile section switch mirrors the QK-rope above"""

_REPLACEMENT_HUNK_3A = """                        n_hg=n_hg,
                        row_xor=cutlass.const_expr(row_xor),
                    )
                cute.arch.barrier(barrier_id=1, number_of_threads=self.block_threads)
                if cutlass.const_expr(not is_nvfp4 and not is_glm):
                    # XV-RoPE: per-tile section switch mirrors the QK-rope above"""

_TARGET_HUNK_3B = """                    gsum1_frag[0] = gs1[0]
                    gsum1_frag[1] = gs1[1]

                cute.arch.barrier(barrier_id=1, number_of_threads=self.block_threads)
                next_lc = ci + Int32(1)"""

_REPLACEMENT_HUNK_3B = """                    gsum1_frag[0] = gs1[0]
                    gsum1_frag[1] = gs1[1]

                next_lc = ci + Int32(1)"""


def transform_prefill_mg_source(src: str) -> str | None:
    """Apply the 3-hunk DSV4 `kv_rope` prefetch + early IO barrier transform, or return `None`."""
    if _PATCH_VERSION in src:
        return src
    for target in (_TARGET_HUNK_1, _TARGET_HUNK_2, _TARGET_HUNK_3A, _TARGET_HUNK_3B):
        if src.count(target) != 1:
            return None
    patched = (
        f"# {_PATCH_VERSION}\n"
        + src.replace(_TARGET_HUNK_1, _REPLACEMENT_HUNK_1, 1)
        .replace(_TARGET_HUNK_2, _REPLACEMENT_HUNK_2, 1)
        .replace(_TARGET_HUNK_3A, _REPLACEMENT_HUNK_3A, 1)
        .replace(_TARGET_HUNK_3B, _REPLACEMENT_HUNK_3B, 1)
    )
    return patched


def _load_patched_module(mod_name: str, patched_file: Path) -> object | None:
    existing = sys.modules.get(mod_name)
    if existing is not None and getattr(existing, "_zstep_mla_rope_prefetch", False):
        return existing
    spec = importlib.util.spec_from_file_location(mod_name, patched_file)
    if spec is None or spec.loader is None:
        return None
    mod: Any = importlib.util.module_from_spec(spec)
    mod._zstep_mla_rope_prefetch = True
    sys.modules[mod_name] = mod
    linecache.checkcache(str(patched_file))
    spec.loader.exec_module(mod)
    return mod


def maybe_install_b12x_mla_rope_prefetch(*, enabled: bool = True) -> bool:
    """Materialize and bind the DSV4 `kv_rope` prefetch `prefill_mg` module for `b12x`."""
    if not enabled:
        return False

    candidate_names = (
        "b12x.attention._shared.mla.prefill_mg",
        "flashinfer.experimental.b12x.attention._shared.mla.prefill_mg",
    )
    orig_path: Path | None = None
    active_mod_names: list[str] = []
    for name in candidate_names:
        try:
            spec = importlib.util.find_spec(name)
        except (ImportError, ValueError, AttributeError):
            spec = None
        if spec is not None and spec.origin and Path(spec.origin).is_file():
            active_mod_names.append(name)
            if orig_path is None:
                orig_path = Path(spec.origin).resolve()

    if orig_path is None:
        return False

    raw_src = orig_path.read_text(encoding="utf-8")
    patched_src = transform_prefill_mg_source(raw_src)
    if patched_src is None:
        _LOG.debug(
            "Skipping DSV4 MLA rope prefetch transform: %s does not match expected anchors",
            orig_path,
        )
        return False

    digest = hashlib.sha256(patched_src.encode("utf-8")).hexdigest()[:12]
    stage_dir = Path(tempfile.gettempdir()) / f"zstep_mla_prefill_{digest}"
    stage_dir.mkdir(parents=True, exist_ok=True)
    patched_file = stage_dir / "prefill_mg.py"
    if not patched_file.is_file() or patched_file.read_text(encoding="utf-8") != patched_src:
        tmp_file = stage_dir / f".prefill_mg.{os.getpid()}.tmp"
        tmp_file.write_text(patched_src, encoding="utf-8")
        tmp_file.replace(patched_file)

    # Also emit an idempotent `sitecustomize.py` so `b12x` `CompilePool` child processes
    # bind the exact same transformed file on startup before compiling `@cute.kernel`.
    worker_root = str(Path(__file__).resolve().parents[2])
    sitecustomize_src = (
        "import os, sys\n"
        f"if {worker_root!r} not in sys.path:\n"
        f"    sys.path.insert(0, {worker_root!r})\n"
        "try:\n"
        "    from zstep_worker.kernels_sm120.mla_prefill_patch import _bind_precomputed_prefill_mg\n"
        f"    _bind_precomputed_prefill_mg({str(patched_file)!r}, {tuple(active_mod_names)!r})\n"
        "except Exception:\n"
        "    pass\n"
    )
    site_file = stage_dir / "sitecustomize.py"
    if not site_file.is_file() or site_file.read_text(encoding="utf-8") != sitecustomize_src:
        tmp_sc = stage_dir / f".sitecustomize.{os.getpid()}.tmp"
        tmp_sc.write_text(sitecustomize_src, encoding="utf-8")
        tmp_sc.replace(site_file)

    stage_str = str(stage_dir)
    if stage_str not in sys.path:
        sys.path.insert(0, stage_str)
    cur_pp = os.environ.get("PYTHONPATH", "")
    pp_parts = [p for p in cur_pp.split(os.pathsep) if p]
    if stage_str not in pp_parts:
        os.environ["PYTHONPATH"] = (
            f"{stage_str}{os.pathsep}{cur_pp}" if cur_pp else stage_str
        )

    _bind_precomputed_prefill_mg(str(patched_file), tuple(active_mod_names))
    return True


def _bind_precomputed_prefill_mg(
    patched_file_str: str,
    mod_names: tuple[str, ...],
) -> None:
    patched_path = Path(patched_file_str)
    if not patched_path.is_file():
        return
    for mod_name in mod_names:
        loaded = _load_patched_module(mod_name, patched_path)
        if loaded is None:
            continue
        parent_name, _, attr = mod_name.rpartition(".")
        parent_mod = sys.modules.get(parent_name)
        if parent_mod is not None:
            setattr(parent_mod, attr, loaded)
        # Rebind any already-imported `UnifiedPrefillMGKernel` references in sibling MLA modules.
        kernel_cls = getattr(loaded, "UnifiedPrefillMGKernel", None)
        if kernel_cls is not None:
            for sib_suffix in ("compressed_api", "api", "plan"):
                sib = sys.modules.get(f"{parent_name}.{sib_suffix}")
                if sib is not None and hasattr(sib, "UnifiedPrefillMGKernel"):
                    cast(Any, sib).UnifiedPrefillMGKernel = kernel_cls
