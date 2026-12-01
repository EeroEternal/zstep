# 21 — Release Reproducibility, Build Manifests & Third-Party License Audit (`#106` P0-A)

This document defines how `zstep` produces reproducible release manifests and documents the provenance and redistribution license boundaries for all third-party components.

> [!IMPORTANT]
> **Integrity hashes do NOT replace license compliance.**
> SHA256 digests in `zstep.release_manifest.v1` verify build reproducibility and tamper resistance only. Before redistributing container images or bundled binaries outside your organization, review the license obligations in §2 below.

---

## 1. Reproducible Release Manifest (`zstep.release_manifest.v1`)

Generate a deterministic manifest tying together the Rust workspace, `Cargo.lock`, `zstep-worker`, pinned `vLLM` compatibility version, container Dockerfiles, SHM wire layout golden fixture, and `CAPABILITY_MATRIX`:

```bash
python3 scripts/generate_release_manifest.py --out dist/zstep_release_manifest.json
```

Verify a build tree against an archived release manifest:

```bash
python3 scripts/generate_release_manifest.py --check dist/zstep_release_manifest.json
```

### Version Parity Invariant
- `Cargo.toml` (`[workspace.package].version`) and `worker/pyproject.toml` (`[project].version`) MUST stay synchronized on every release tag (`vX.Y.Z`). `generate_release_manifest.py` records `python_worker.version_matches_rust_workspace` explicitly.
- POSIX SHM wire compatibility is locked by `worker/tests/fixtures/shm_layout_golden.json` and enforced by both `cargo test -p zs-wire` and `pytest worker/tests/test_shm_layout_parity.py`.

---

## 2. Third-Party Component Provenance & License Boundaries

| Component | Scope in `zstep` | License | Redistribution & Compliance Notes |
| :--- | :--- | :--- | :--- |
| **`zstep` (Rust crates + `zstep-worker`)** | Control plane (`crates/*`) and worker (`worker/zstep_worker/*`) | **MIT** | Permitted with MIT copyright & permission notice. |
| **Rust transitive crates (`Cargo.lock`)** | `axum`, `tokio`, `tokenizers`, `serde`, `zeromq`, etc. | **MIT / Apache-2.0 / BSD / ISC** | Pinned in `Cargo.lock`. Generate full crate notice bundle via `cargo metadata` when distributing standalone binaries. |
| **`vLLM` (`0.31.0`)** | SM120 `DeepSeekV41StepRunner` compat layer (`vllm_compat.py`, `_deepseek_v41_vllm_patches.py`) | **Apache-2.0** | Confined to `ALLOWED_VLLM_IMPORT_FILES` (enforced by AST guard). Retain Apache-2.0 LICENSE and NOTICE files. |
| **`PyTorch` & `NumPy`** | Worker tensor runtime & CPU staging | **BSD-3-Clause** | Retain BSD-3-Clause notices. |
| **`FlashInfer` & `Triton`** | SM120 attention / GEMM / custom kernels | **Apache-2.0 / MIT** | Retain respective open-source license notices. |
| **`b12x` / third-party SM120 overlays** | Optional SM120 DeepSeek-V4.1 MXFP4/MLA acceleration (`ZSTEP_ENABLE_B12X`) | **Per upstream overlay license** | Mounted or installed in SM120 runtime image; audit upstream license before external container redistribution. |
| **NVIDIA CUDA Toolkit & NCCL** | Base image (`deploy/docker/Dockerfile.sm120`) | **NVIDIA CUDA EULA / BSD-3-Clause (NCCL)** | Subject to NVIDIA EULA redistribution terms. |
| **T-Head `SAIL SDK` / `HGGC` / `triton-for-sail` / `alixpu`** | Base image (`deploy/docker/Dockerfile.sail`) | **Proprietary / Vendor SDK Agreement** | **Do not redistribute publicly.** Build `Dockerfile.sail` on top of the licensed customer/intranet vendor base image only. |

---

## 3. Container Build Reproducibility Checklist

Before cutting a release image (`Dockerfile.sm120` or `Dockerfile.sail`):
1. Record the exact base image digest (`image@sha256:...`), not just a mutable tag.
2. Run `./scripts/ci_linux.sh --local` on the tagged commit and verify all Rust, `ruff`, and CPU/SHM/AST tests pass.
3. Run the GPU/PPU container test subset (`test_sampler.py`, `test_cuda_driver_and_runahead.py`, `test_dram_kv_tier.py`, `test_topk_canon.py`) and `python -m zstep_worker.capabilities --model-dir <checkpoint>` inside the target image.
4. Archive `zstep_release_manifest.json` alongside the release tag / Nebula bundle.
