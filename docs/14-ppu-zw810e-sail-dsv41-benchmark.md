# T-Head Zhenwu 810E × 8 (`TP=8`) DeepSeek-V4.1-Flash (`SAIL 1.7`) Benchmark & Evolution Report

## Overview

`DeepSeekV41SailStepRunner` (`worker/zstep_worker/models/deepseek_v41_sail.py`) and `kernels_sail` (`worker/zstep_worker/kernels_sail/`) provide native `TP=8` inference and zero-host-stall `DSpark (K=5)` speculative decoding for **DeepSeek-V4.1-Flash (`476 GiB`)** on **8 × T-Head PPU-ZW810E (`96 GiB` HBM2e, `SAIL 1.7` / `HGGC 12.3` / `triton-for-sail 3.4`)**, evolved across **five formal `evolith` generations (`Gen-1 → Gen-2b → Gen-3 → Gen-4 → Gen-5 Long-Context`)**.

### Generation-5 (Long-Context) Architectural Breakthroughs (`SailPolicy v5`)

- **Topology-Aware Pure-ICN `2×4` Hierarchical + 4-Ring Full-Duplex `ICN2+ICN1` Collectives (`ar_algo="ring4_icn"`)**:
  - Physical interconnect discovery (`ppu-smi topo -m`, PPU `0..7`) reveals two fully-connected 4-PPU quads (`{0,1,2,3}` and `{4,5,6,7}`) joined by 4 direct inter-quad bridges (`0↔4 ICN1`, `1↔5 ICN1`, `2↔6 ICN2`, `3↔7 ICN2`), while the remaining 12 cross-quad pairs traverse slow `SYS` (PCIe + CPU UPI).
  - **Explicit Hardware Capability Boundary**: Mixing PyTorch `ProcessGroupNCCL` (PCCL) with custom `cudaIpcOpenMemHandle` P2P kernels in the same process on `alixpu 1.6.1 / SAIL 1.7.0` causes non-deterministic `Xid 896 (Shader exception)` / `Xid 1156 (L1 Tlb xnack)` faults (`~10%` failure rate). Keeping `ar_pccl_min_bytes = 67108864` eliminates PCCL mixing completely (`0` `Xid` faults across 37 consecutive micro + full-model launches).
  - `10_icn_collectives.cu` replaces flat 8-way all-to-all IPC reads with:
    1. `hier_icn_allreduce_bf16_kernel` (`64 KiB < nbytes <= 512 KiB`): `2×4` intra-quad + `1:1:2:2` bridge-weighted exact FP32 AllReduce (`2.91×` at `M=16`).
    2. `ring4_icn_allreduce_bf16_kernel` (`> 512 KiB`) & `ring4_icn_allreduce_f32_kernel` (`> 256 KiB`): 24 CTAs distributed across **two edge-disjoint 8-PPU Hamiltonian rings** (`ICN2`: `0↔1↔2↔6↔5↔4↔7↔3↔0`; `ICN1`: `0↔2↔3↔1↔5↔7↔6↔4↔0`, weighted `2:2:1:1` across 4 full-duplex rings) saturating 100% of all 6 physical ICN ports per PPU with **zero `SYS` traffic** (`2.00×` double-seed micro speedup, `2.38×` at `16 MiB` FP32).
  - Also cuts IPC ring stride (`5×` BF16 / `3×` FP32 vs `9×`), reclaiming **`+1.90 GiB/PPU` free HBM** even with 4 long-context CUDA Graph tiers captured.
- **Row-Tiled AIU Tensor-Core Paged Indexer + $O(N)$ Radix Top-512 + 4-Tier Long-Context `CUDAGraph`s (`engram_indexer_backend="fused_hggc_ozaki_tc"`, `longctx_graphs=1`)**:
  - `_triton_indexer_paged_score_kernel` (`do_not_specialize` -> single compiled binary, 6th watched kernel `sail_indexer_paged_tc`), `indexer_candidate_blocks_kernel` + `indexer_longctx_topk512_slots_kernel` (`40_gen4_ozaki_dspark.cu`), and 4-tier long-context decode/verify graphs (`lc_tiers = [2048, 10240, 18432, max_model_len]`).
  - Double-seed micro speedup **`1.71× / 1.76×`**, and cuts `8K–32K` decode TPOT by **`3.4×–3.8×`** (`55–59 ms → 15–16 ms`).
- **Exact Valid-Tile `acBLAS` MXFP4 MoE Prefill (`moe_prefill_backend="dequant_acblas_exact"`)**:
  - Uses `eff_bm=128` for `rows >= 4096` and exact `num_valid_tiles_buf[0].item()` outside graph capture (`rows >= 512`), pruning ~45% empty expert tiles with **`0.00000` bit-exact parity** vs Gen-4 `dequant_acblas` (`1.14×–1.15×` double-seed micro win).
- **Inherited Generation-4 Components**:
  - Warp `__shfl_sync` register FP4 LUT + 2-col reuse + flattened `(k, kg)` MXFP4 MoE GEMV (`ozaki_fast_fp4`), Ozaki `2×BF16 -> FP32` Tensor-Core projections, 128-bit single-pass Split-K `mHC` + 16-lane warp Sinkhorn (`vec_1pass_ozaki`), pipelined Split-K sparse MQA (`triton_splitk`), and zero-host-stall fused `DSpark (K=5)` `post_verify_draft_graphs`.

## Formal `evolith` Generation-5 Approval

- **Lineage**: `20261128T091030Z-18aa70041ac5` (Gen-4 incumbent) $\rightarrow$ **`20261129T091012Z-315cd62751f9`** (Gen-5 approved).
- **Admission Gate (`evolve_lc:2:4:8192:64`, 5 alternating AB/BA full-model pairs, `476 GiB` `TP=8`)**:
  - **`deployment_approved = True`**, **`tokens_match = True`** on all `5 / 5` pairs (proposals including `qkv_fusion_mode="fused_qkv_epilogue"` were automatically fail-stopped on pair 1 by the greedy parity gate).
  - Wall time: `15.534 s` (`16.48 out tok/s`) $\rightarrow$ **`8.713 s` (`29.38 out tok/s`)** — **`1.7830×` speedup** (`99%` bootstrap lower bound **`1.7800× > 1.03`**, `baseline_cv = 0.0014`, `candidate_cv = 0.0006`).
- **Approved Policy**: `docs/benchmarks/sail_zw810e_dsv41_approved_policy.json` (`ar_algo="ring4_icn"`, `ar_blocks=64`, `ar_threads=512`, `engram_indexer_backend="fused_hggc_ozaki_tc"`, `moe_prefill_backend="dequant_acblas_exact"`, `longctx_graphs=2` — extending the Gen-5 `longctx_graphs=1` admission tier to `lc_decode_cap=32`; honored consistently across both SAIL runners since `v1.6.1` PR `#202`).

## End-to-End Measured Results (`8 × PPU-ZW810E`)

### 1. Long-Context Standard Inference (`8K / 16K / 32K`, `Gen-4` vs `Gen-5`, `zstep 8e6832e`)

| Tier | Gen-4 Out (`tok/s`) | **Gen-5 Out (`tok/s`)** | Speedup | Gen-4 Total (`tok/s`) | **Gen-5 Total (`tok/s`)** | Gen-4 → **Gen-5 Med TTFT (`ms`)** | Gen-4 → **Gen-5 Mean TPOT (`ms`)** | Gen-4 → **Gen-5 P99 ITL (`ms`)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `pf8k_c1` (`8K→32, c=1`) | `8.47` | **`15.12`** | **`1.79×`** | `2,176.12` | **`3,885.17`** | `2,068.36` → **`1,650.57`** (`1.25×`) | `55.18` → **`15.03`** (**`3.67×`**) | `111.10` → **`16.03`** (**`6.93×`**) |
| `pf16k_c1` (`16K→32, c=1`) | `5.11` | **`8.21`** | **`1.61×`** | `2,621.29` | **`4,210.24`** | `4,430.96` → **`3,412.83`** (`1.30×`) | `59.04` → **`15.63`** (**`3.78×`**) | `111.78` → **`16.52`** (**`6.77×`**) |
| `pf32k_c1` (`32K→32, c=1`) | `2.71` | **`4.06`** | **`1.50×`** | `2,776.95` | **`4,159.85`** | `10,087.33` → **`7,378.88`** (`1.37×`) | `55.56` → **`16.15`** (**`3.44×`**) | `112.26` → **`17.16`** (**`6.54×`**) |
| `ctx8k_c2` (`8K→128, c=2`) | `22.30` | **`47.02`** | **`2.11×`** | `1,449.58` | **`3,056.25`** | `4,091.82` → **`3,277.93`** (`1.25×`) | `58.16` → **`17.05`** (**`3.41×`**) | `77.25` → **`17.22`** (**`4.49×`**) |
| `ctx16k_c8` (`16K→128, c=8`) | `22.81` | **`29.92`** | **`1.31×`** | `2,942.47` | **`3,859.52`** | `19,268.60` → **`15,965.82`** (`1.21×`) | `165.83` → **`116.09`** (`1.43×`) | `1,206.37` → **`1,068.75`** |

### 2. Long-Context Native `DSpark (K=5)` Speculative Decoding (`Gen-4` vs `Gen-5`, `zstep 8e6832e`)

| Tier | Gen-4 Out (`tok/s`) | **Gen-5 Out (`tok/s`)** | Speedup | Gen-4 Total (`tok/s`) | **Gen-5 Total (`tok/s`)** | Gen-4 → **Gen-5 Med TTFT (`ms`)** | Gen-4 → **Gen-5 Mean TPOT (`ms`)** | Gen-4 → **Gen-5 P99 ITL (`ms`)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `dspark_8k_c1` (`8K→128, c=1`) | `32.20` | **`42.24`** | **`1.31×`** | `2,093.26` | **`2,745.59`** | `2,087.31` → **`1,670.33`** (`1.25×`) | `14.86` → **`10.70`** (`1.39×`) | `61.42` → **`23.89`** (`2.57×`) |
| `dspark_16k_c1` (`16K→128, c=1`) | `17.77` | **`30.50`** | **`1.72×`** | `2,291.73` | **`3,934.70`** | `4,471.63` → **`3,449.86`** (`1.30×`) | `21.50` → **`5.85`** (**`3.68×`**, `170.9 tok/s`) | `63.56` → **`24.61`** (`2.58×`) |

### 3. Short-Context Continuous Batching 5-Tier (`in=512, out=128`, `Gen-0` vs `Gen-3` vs `Gen-4` vs `Gen-5`)

| Tier (`in=512, out=128`) | Gen-0 Out (`tok/s`) | Gen-3 Out (`tok/s`) | Gen-4 Out (`tok/s`) | **Gen-5 Out (`tok/s`)** | **Gen-5 Total (`tok/s`)** | vs Gen-4 / Gen-0 | Gen-4 → **Gen-5 Mean TPOT (`ms`)** | Gen-4 → **Gen-5 Med TTFT (`ms`)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `c = 1` | `32.46` | `49.61` | `64.95` | **`67.75`** | **`338.75`** | **`1.04×` / `2.09×`** | `13.34` → **`13.17`** | `276.44` → **`216.38`** (`1.28×`) |
| `c = 8` | `112.13` | `205.94` | `299.94` | **`317.40`** | **`1,587.00`** | **`1.06×` / `2.83×`** | `19.43` → **`19.17`** | `945.90` → **`790.72`** (`1.20×`) |
| `c = 16` | `140.01` | `279.02` | `396.04` | **`430.02`** | **`2,150.10`** | **`1.09×` / `3.07×`** | `31.57` → **`29.77`** | `947.61` → **`792.64`** (`1.20×`) |
| `c = 32` | `93.07` | `347.16` | `501.02` | **`547.15`** | **`2,735.74`** | **`1.09×` / `5.88×`** | `50.43` → **`47.10`** | `1,586.33` → **`1,356.37`** (`1.17×`) |
| `c = 64` | `113.57` | `395.91` | `566.41` | **`611.61`** | **`3,058.05`** | **`1.08×` / `5.39×`** | `90.13` → **`85.22`** | `1,685.72` → **`1,440.00`** (`1.17×`) |

### 4. Short-Context Native `DSpark (K=5)` Speculative Decoding (`in=512, out=128`, Apples-to-Apples on `zstep 8e6832e`)

> Note: Commit `9b21e21` (PR #92, BF16 `engram.wkv` & FP8 scale precision fix) was merged between Gen-4 (`651395c`) and Gen-5 (`8e6832e`), improving `posix_shm_tlb_shootdown` parity (`0/64 → 23/64`) and altering synthetic-prompt speculative step count. Apples-to-apples comparisons below hold the exact `8e6832e` binary/loader fixed.

| Tier (`in=512, out=128`) | Gen-0 Out (`tok/s`) | Gen-3 Out (`tok/s`) | Gen-4 (`8e6832e`) Out (`tok/s`) | **Gen-5 (`8e6832e`) Out (`tok/s`)** | **Gen-5 Total (`tok/s`)** | vs Gen-4 (`8e6832e`) / Gen-0 | Gen-4 → **Gen-5 Mean TPOT (`ms`)** | Gen-4 → **Gen-5 Med TTFT (`ms`)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `dspark_c1` (`c = 1`) | `47.86` | `75.93` | `124.34` | **`132.43`** | **`662.14`** | **`1.07×` / `2.77×`** (`4.08×` vs Gen-0 non-spec) | `5.90` → **`5.87`** (`med 4.10 ms`) | `280.10` → **`220.50`** (`1.27×`) |
| `dspark_c8` (`c = 8`) | `57.94` | `165.84` | `240.20` | **`270.59`** | **`1,352.95`** | **`1.13×` / `4.67×`** | `24.11` → **`22.55`** (`med 20.31 ms`) | `328.01` → **`268.14`** (`1.22×`) |

## External Engine Comparison (`vLLM` / `SGLang`) & Companion `Qwen4-35B-A3B` Report

For the full **`zstep v1.6.1`** (`11ea8c9`, PR `#199` Hybrid-GDN APC + PR `#202` `ar=64×512`) head-to-head 3-way comparison against PPU official `vLLM` (`vllm_sail 0.34.1`) and `SGLang` (`v0.5.23` / `v0.5.21`) on the same `8 × T-Head PPU-ZW810E` (`TP=8`) platform — including the verified **4-configuration capability boundary on `DeepSeek-V4.1-Flash` (`476 GiB` MXFP4 & incomplete host W8A8-INT8 dir)**, the `zstep` Gen-5 `DSpark K=5` streaming benchmark (`183.0–599.4 tok/s` Output TPS, `4/4` greedy pass), the **`19/27` 3-way wins simultaneously over both PPU official `vLLM 0.34.1` and `SGLang v0.5.23` on `Qwen4-35B-A3B`** (`10/10` sweep `c=1..16` `1.16×–2.09×`, `in512_c32` `1,948.9 tok/s`, and `8/8` sweep `8K–120K` `1.13×–1.95×`), and the **Qwen4 Hybrid-GDN APC benchmark (`2.95×–6.03×` TTFT speedup, `0` recompilations)** — see:

- **[24 — `8 × PPU-ZW810E` SAIL `Qwen4-35B-A3B` MTP-3 & `DeepSeek-V4.1-Flash` vs `vLLM`/`SGLang` Benchmark Report](24-ppu-zw810e-sail-qwen4-mtp-highconc-benchmark.md)** (§2–§3 for 27-tier `Qwen4` 3-way vs `vLLM`/`SGLang`, §4.1 for `v1.6.1` Hybrid-GDN APC, §5 for `DeepSeek-V4.1-Flash` vs `vLLM`/`SGLang`)
- **4-Panel Comparison Chart**: [`docs/benchmarks/sail_zw810e_qwen4_mtp3_highconc_20261207.svg`](benchmarks/sail_zw810e_qwen4_mtp3_highconc_20261207.svg)
- **Sanitized JSON Archive**: [`docs/benchmarks/sail_zw810e_qwen4_mtp3_highconc_20261207.json`](benchmarks/sail_zw810e_qwen4_mtp3_highconc_20261207.json)

## Correctness, Headroom & Runtime Guarantees

- **Greedy Parity**: `128 / 128` (`100.0%`) exact token match on `prime_squares_table` (both standard and `DSpark K=5`), `chunked_vs_unchunked_exact_match = True`, plus `posix_shm_tlb_shootdown` improved from `0/64` to `23/64` (standard) / `19/64` (`DSpark K=5`).
- **Zero Dynamic Recompilation**: `TRITON_RECOMPILATIONS=0`, `WATCHED_KERNELS=6` (including `sail_indexer_paged_tc`) across all 6 suites.
- **HBM Headroom & Stability**: `free_hbm = 17.84 / 96.00 GiB` (standard) and `15.46 / 96.00 GiB` (`DSpark K=5`, **`+1.90 GiB/PPU`** more free HBM than Gen-4's `13.56 GiB` despite capturing 4 long-context CUDA Graph tiers), with **zero `Xid` hardware faults** across all 37 Gen-5 launches.
