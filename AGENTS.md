# zstep Agent Rules

## Dual-Engine Synchronization (`zstep` ↔ `XEngine`)

- `zstep` and `XEngine` are synchronized sibling engines. Any optimization, bug
  fix, feature, or release landed on `zstep` MUST be synchronized immediately to
  `XEngine` (`../XEngine`):
  - One-command sync + CI + push/PR after merging to `zstep/main`:
    `../XEngine/scripts/auto_sync_from_zstep.sh --mode push-main` (or `--mode pr`)
  - Or sync a specific commit range / working branch manually:
    `../XEngine/scripts/sync_engine.sh sync --direction zstep-to-xengine --zstep-repo . --xengine-repo ../XEngine --rev <base>..HEAD`
    followed by `(cd ../XEngine && ./scripts/ci_linux.sh --quiet)`.
- Keep identifier naming clean and bijective (`zs-*` / `zstep_worker` /
  `ZSTEP_*` / `ZsLedger`) so automated bidirectional rewrites remain
  collision-free.

## Intranet Linux CI Only (Never GitHub Actions or macOS)

- GitHub Actions CI is permanently disabled for `zstep`. Never add or restore
  `.github/workflows/*.yml`, never re-enable GitHub Actions via `gh api`, and
  never run `gh workflow run` or poll GitHub Actions runs.
- Do not run CI locally on macOS workstations (`./scripts/ci_linux.sh` refuses
  local execution on non-Linux hosts).
- Run all CI verification on an intranet Linux machine via `./scripts/ci_linux.sh`
  (`cargo fmt --check`, `cargo clippy -- -D warnings`, `cargo test --workspace`,
  `ruff`, and CPU/SHM/AST `pytest` suites):
  - Directly on the intranet Linux machine: `./scripts/ci_linux.sh` (or `--local`).
  - Dispatched over `rsync + ssh` to an intranet Linux host: configure
    `~/.config/zstep/ci_linux.env` or repo-local `.ci_linux.env` (gitignored),
    or pass `--host <user@intranet-linux>`.
- **CI vs GPU test coverage boundary**: `./scripts/ci_linux.sh` runs in a
  lightweight CPU-only `.venv` (`worker[test]`, no PyTorch/CUDA) and therefore
  explicitly skips `worker/tests/phase{0,2,3}` plus the 3 PyTorch-dependent unit
  suites (`test_cuda_driver_and_runahead.py`, `test_dram_kv_tier.py`,
  `test_topk_canon.py`). Passing `./scripts/ci_linux.sh` does **not** verify
  those suites; run them in the PyTorch/GPU runtime container (e.g. SM120 8-GPU
  or SAIL host) whenever touching CUDA driver/runahead, DRAM KV tiering,
  canonical Top-K, or GPU kernels.
- Never hardcode or commit private host IPs, SSH ports, usernames, or private
  host filesystem paths into tracked files, benchmark archives, commit messages,
  or PR descriptions.

## Engineering & Runtime Invariants

- Maintain Rust/Python shared-memory wire parity (`test_shm_layout_parity.py`)
  whenever touching `crates/zs-wire` or `worker/zstep_worker/shm_protocol.py`.
- Keep per-step and per-draft hot paths free of `torch.cuda.synchronize()`,
  `dist.barrier()`, host `.item()` / `.cpu()` transfers, and dynamic Triton
  recompilations (`test_hotpath_ast_guards.py`).
- Always report **Output TPS** (`completion_tokens / wall_s`) alongside TPOT and
  TTFT as the primary throughput metric in benchmark reports and PR descriptions;
  do not lead with Total TPS unless explicitly requested.
- Do not modify existing services or publish changes without user authorization.

## Default Engineering Ratchet (Agent-Native / pstack)

- **Correction → Deterministic Check**: When fixing a recurring bug or review
  finding, harden in strict priority order: (1) Rust/Python API or Newtype/ADT
  signature making the illegal state unrepresentable → (2) `<1s` static/AST
  guard (`test_hotpath_ast_guards.py`, `cargo clippy`) with 3-part actionable
  fix guidance (`[Rule-ID] rule | why | Fix: ...`) → (3) SHM parity / PBT /
  `ZsLedger` invariant test → (4) prose in `AGENTS.md` only as a last resort.
- **Paved Path & Hardware Isolation**: Maintain strict crate DAG boundaries
  (`zs-wire` / `zs-tokenizer` → `zs-shm` / `zs-kv` → `zs-scheduler` →
  `zs-server`) and hardware backend isolation (`sm120` / `sail` / `ascend`
  never cross-import). Delete superseded workarounds rather than leaving dual
  tracks for agents to imitate.
- **Zero Escape Hatches & Zero Workaround Comments**: Never silence checks with
  `#[allow(...)]` (use `#[expect(..., reason = "...")]` only when unavoidable),
  non-test `.unwrap()`, `# noqa`, `# type: ignore`, or `# HACK` /
  `# WORKAROUND` comments. Keep comments strictly for non-obvious hardware,
  C-ABI, or concurrency invariants.
- **Verify by Artifact**: Run `./scripts/ci_linux.sh --quiet` on intranet Linux
  and honor any `[GPU-VERIFY-REQUIRED]` diff gate in the GPU runtime container
  before merging. For design-first refactors, blast-radius analysis, gardening,
  or adversarial review, load `.agents/skills/pstack-engineering/SKILL.md`.
