---
name: pstack-engineering
description: >-
  Agent-Native engineering workflow adapted from Lauren Tan's pstack for zstep.
  Use when designing Rust/Python APIs and crate/backend boundaries (/architect),
  assessing caller impact (/blast-radius), turning a bug or review comment into a
  deterministic check (/ratchet), pruning debt or apologetic comments (/garden,
  /no-comments), or running adversarial read-only review (/interrogate).
---

# zstep Agent-Native Engineering Playbook (`pstack`)

Build trust into **crate/backend boundaries, strong types, RAII handles, static AST guards, and verification artifacts** — never rely on prose rules or manual discipline.

## 1. The Ratchet Loop (`/ratchet`: Correction → Deterministic Check)

Whenever a bug, GPU crash, or review finding occurs, climb **top-down** and stop at the highest layer that can enforce it deterministically:

1. **API / Type / RAII Handle**: Make the illegal state unrepresentable in Rust (`#[repr(transparent)]` Newtypes, explicit enums, RAII leases like `BlockLease`, atomic mutation handles pairing page-table writes with dirty-bit updates) or Python (typed config in `env_config.py`, pre-allocated pinned staging buffers).
2. **`<1s` Static / AST Guard**: Encode the rule in `worker/tests/test_hotpath_ast_guards.py` or `Cargo.toml` workspace lints using the mandatory 3-part actionable format:
   `[Rule-ID] <violated invariant> | <why it breaks perf/correctness> | Fix: <exact canonical API or buffer>`.
3. **Parity / Property / Ledger Invariant**: Add a Rust/Python SHM layout parity check (`test_shm_layout_parity.py`), `ZsLedger` state-machine test, or Hypothesis PBT (`test_worker_pbt.py`) with a negative control.
4. **Prose (`AGENTS.md`)**: Last resort only, when layers 1–3 cannot express the constraint.

## 2. Design First (`/architect`) & Impact Map (`/blast-radius`)

Before writing implementation code:
- **Rust Crate DAG**: `zs-wire` / `zs-tokenizer` → `zs-shm` / `zs-kv` → `zs-scheduler` → `zs-server` (strictly acyclic).
- **Hardware Backend Isolation**: `sm120` (`kernels_sm120`, `cuda_driver`, `sm120_config`), `sail` (`kernels_sail`, `sail_config`), and `ascend` (`kernels_ascend`, `ascend_config`) MUST NOT cross-import (`[ZStep-Arch-01]`).
- **SHM Wire ABI**: Never shift `#[repr(C)]` offsets in `crates/zs-wire` without updating `worker/zstep_worker/shm_bridge.py` and verifying `test_shm_layout_parity.py`.

## 3. Codebase Gardening & Comment Hygiene (`/garden` & `/no-comments`)

Because coding agents copy whatever patterns exist in the repo:
- **One Paved Path**: Delete superseded workarounds, duplicate benchmark files, and dead fallback branches instead of leaving dual tracks.
- **Zero Escape Hatches**: Never add `#[allow(...)]` (denied by `Cargo.toml`; use `#[expect(..., reason = "...")]` only when unavoidable), non-test `.unwrap()`, `# noqa`, or `# type: ignore`.
- **Zero Apologetic Comments**: Never write `# HACK`, `# WORKAROUND`, `# temporary fix`, `# kludge`, or essays rationalizing a hot-path shortcut (enforced by `[ZStep-Slop-01]`). Keep comments strictly for non-obvious hardware, C-ABI, CUDA Graph, or memory-ordering invariants.

## 4. Adversarial Read-Only Review (`/interrogate`)

Before finalizing non-trivial changes, adopt a read-only critic mindset (Generator != Critic):
- Attack the 7 cross-boundary failure classes: `indices_offsets` (e.g. `int32` vs `int64` CUDA indices), `value_ranges`, `overwrite_war` (double-buffer / stream sync), `execution_context` (CUDAGraph capture & sampling orthogonality), `async_lifetime` (pinned buffers), `aliases_views`, and `initial_values` (zero-init POSIX SHM sentinels).

## 5. Verify by Artifact (`/verify-artifact`)

- **Intranet Linux CI Only**: Run `./scripts/ci_linux.sh --quiet` on intranet Linux (never run CI locally on macOS; never create or enable GitHub Actions).
- **Honor GPU Coverage Gates**: Whenever `./scripts/ci_linux.sh` emits `[GPU-VERIFY-REQUIRED]`, run the listed PyTorch/GPU suites inside the SM120 / SAIL / Ascend runtime container and attach the output before merging.
