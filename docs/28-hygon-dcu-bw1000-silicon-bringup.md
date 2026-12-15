# 28 — Hygon DCU `BW1000_H` (`gfx936`, DTK 26.10) Silicon Bring-Up & Kernel Optimization Report

This document records the measured silicon characterization, custom HIP C++ kernel optimizations, real end-to-end `Qwen3.5-0.8B` and `Qwen4-35B-A3B` serving benchmarks, and explicit capability boundaries for the isolated `zstep` `dcu` backend (`worker/zstep_worker/kernels_dcu/`, `worker/zstep_worker/dcu_config.py`, `Qwen35DenseDcuStepRunner`, `Qwen4DcuStepRunner`).

---

## 1. Verified Silicon Telemetry (`8 × BW1000_H`, `gfx936`)

Measured directly on an 8-card Hygon DCU `BW1000_H` node (`DTK-26.10-release`, `dcc 26.04.0-0`, `rock-kernel 6.4.x`, dual-socket `AMD EPYC 9K84`, 2 NUMA nodes):

| Property | Measured Value |
|---|---|
| Device / PCIe ID | `BW1000_H` (`C-3000 IC Design Co., Ltd.`, `0x1d94:0x6320`, SSID `0x631a`) |
| Target ISA | `gfx936:sramecc+:xnack-` |
| Compute Units / Wavefront | `80 CUs`, `4 SIMDs/CU`, `Wave64`, `maxThreadsPerMP = 2560` (`40 waves/CU`) |
| On-Chip Memory | `32 KiB L1/CU`, `64 KiB LDS/block`, `8 MiB L2`, `196,608` regs/block |
| HBM Capacity & Bus | `65,520 MiB` (`63.98 GiB`) / card (`512 GiB` total), `4096-bit @ 1800 MHz` |
| Streaming HBM Copy (`512 MiB vec4`) | **`1,106.2 GB/s`** |
| Clocks / Power Cap | `SCLK 1600 MHz`, `MCLK 1800 MHz`, `PwrCap 800 W` |
| Interconnect | 8-card full-mesh `HSW` (`1 hop`, `canAccessPeer = 1` across NUMA0/1, `175.5 GB/s` uni `hipMemcpyPeer`) |
| `hipGraph` Launch Overhead (`100` kernels) | **`1.65 µs/kernel`** vs `2.49 µs/kernel` eager (`1.51×` reduction) |
| Host Managed Memory | `directManagedMemAccessFromHost = 0` |

---

## 2. Measured Compute & Memory Ceilings vs Custom `zstep` Kernels

### 2.1 Dense Matrix Core (`hipblasLt`, `4096 × 4096 × 4096`)

| Dtype | Latency | Throughput | Notes |
|---|---|---|---|
| **BF16** | `0.456 ms` | **`301.59 TFLOPS`** | Primary high-throughput compute dtype on `gfx936` |
| FP16 | `1.218 ms` | `112.83 TFLOPS` | `2.67×` slower than BF16 on default heuristic |
| INT8 | `2.684 ms` | `51.21 TFLOPS` | `5.89×` slower than BF16 |
| **FP8 (`E4M3` / `E4M3_FNUZ`)** | — | **UNSUPPORTED** | `hipblasLtMatmulAlgoGetHeuristic` returns `HIPBLAS_STATUS_NOT_SUPPORTED` |

### 2.2 Decode Skinny GEMV (`N=5120, K=5120`) vs `hipblasLt`

`hipblasLt` hits a flat **`150.30 µs`** floor (`348.8 GB/s` effective weight bandwidth — only 31.5% of HBM bandwidth) across `M = 1..64`. Replacing decode `M <= 8` linear layers with `zstep`'s custom Wave64 `uint4` skinny GEMV + 1 KiB LDS LUT weight dequantization (`kernels_dcu/csrc/dcu_skinny_gemv_kernels.hip`):

| Kernel (`N=5120, K=5120`) | `M=1` | `M=4` | `M=8` | `M=16` | Speedup @ `M=1` vs `hipblasLt` | Parity vs FP64 |
|---|---|---|---|---|---|---|
| `hipblasLt` BF16 baseline | `150.30 µs` (`348.8 GB/s`) | `150.30 µs` | `150.30 µs` | **`150.30 µs`** | `1.00×` | ref |
| `zstep` Wave64 BF16 skinny | **`44.86 µs` (`1,168.6 GB/s`)** | **`70.30 µs`** | **`115.34 µs`** | `228.52 µs` | **`3.35×`** | `max_err = 0.0001` |
| `zstep` FP8-b128 (branchy decode) | `48.91 µs` (`1,072.0 GB/s` eff) | `80.57 µs` | `133.79 µs` | `336.04 µs` | `3.07×` | exact |
| **`zstep` FP8-b128 (1 KiB LDS LUT)** | **`27.04 µs` (`1,939.2 GB/s` eff)** | **`69.72 µs`** | `128.08 µs` | — | **`5.56×`** | exact (`640.0/640.0`) |
| **`zstep` MXFP4-b32 (LDS LUT)** | **`41.95 µs` (`1,249.9 GB/s` eff)** | — | — | — | **`3.58×`** | exact (`640.0/640.0`) |

- **Crossover policy (`dcu_config.py`)**: `skinny_gemv_max_m = 8`. For `M > 8` (prefill / large decode batches), FP8 weights run through `zstep_dcu_dequant_fp8_b128_to_bf16` (`74.17 µs` for `5120×5120`) and dispatch to `hipblasLt` BF16 Matrix Core (`301.6 TFLOPS`).

### 2.3 Synchronized 8-Card `HSW` P2P AllReduce (`H=5120 BF16`) vs `RCCL`

Using `hipExtMallocWithFlags(..., hipDeviceMallocFinegrained)` staging + barrier flags (`kernels_dcu/csrc/hsw_allreduce_kernels.hip`), `hipGraph`-capturable with zero host synchronization:

| Batch (`H=5120 BF16`) | `RCCL` Baseline | `zstep` 1-Shot HSW | `zstep` 2-Shot HSW | Best `zstep` vs `RCCL` | Parity (All 8 Ranks) |
|---|---|---|---|---|---|
| `M=1` (`10 KiB`) | `86.68 µs` | **`22.75 µs`** | `29.49 µs` | **`3.81×`** | exact (`9.000`) |
| `M=4` (`40 KiB`) | `87.03 µs` | **`32.06 µs`** | `34.76 µs` | **`2.71×`** | exact (`9.000`) |
| `M=16` (`160 KiB`) | `69.12 µs` | `43.59 µs` | **`35.30 µs`** | **`1.96×`** | exact (`9.000`) |
| `M=64` (`640 KiB`) | `84.00 µs` | `73.18 µs` | **`46.01 µs`** | **`1.83×`** | exact (`9.000`) |
| `M=256` (`2.5 MiB`) | `144.18 µs` | `240.69 µs` | **`101.58 µs`** | **`1.42×`** | exact (`9.000`) |
| `M=512` (`5.0 MiB`) | `208.05 µs` | `441.30 µs` | **`172.50 µs`** | **`1.21×`** | exact (`9.000`) |

- **Crossover policy (`dcu_config.py`)**:
  - `bytes <= 65,536` (`64 KiB`): `hsw_1shot`
  - `65,536 < bytes <= 8,388,608` (`8 MiB`): `hsw_2shot`
  - `bytes > 8,388,608`: `rccl`
- **Fused `AR + Residual + RMSNorm`**: `42.66 µs` (`M=1`), `43.06 µs` (`M=4`), `46.97 µs` (`M=16`, exact parity `1.0000`). Because 1-block-per-row under-utilizes 80 CUs at `M <= 4`, fusion is gated to `ar_fuse_rmsnorm_min_rows = 8`.

---

## 3. End-to-End `Qwen3.5-0.8B` Serving Optimization on Real `BW1000_H` Silicon

Measured inside the DTK PyTorch/HIP container (`torch 2.10.0+hip6.3`, `vllm 0.21.0` with `vllm_hcu`, `transformers 5.5.0`) on real `BW1000_H` (`gfx936`) hardware using `/models/Qwen3.5-0.8B` (`24` layers = `18` GatedDeltaNet + `6` Gated GQA, `H=1024`, `vocab=248320`, `BF16`, `TRITON_RECOMPILATIONS=0`).

### 3.1 Greedy Exact Parity Verification
- Short prompt (`L=5`, `24` generated tokens) and long prompt (`L=128`, exercising Chunkwise WY GDN + ROCm FlashAttention SDPA + KV-shared Split-K GQA decode): **24/24 bit-exact token match** across HF Transformers 5.5.0, vLLM 0.21.0 (`vllm_hcu`), `zstep` Gen-0 / Gen-1 / Gen-2 (`TP=1`), and `zstep` `TP=2` HSW P2P.

### 3.2 Per-Op GPU Profile Improvements (`M=1, ctx=512`, HIPGraph-replayed)

| Operator (`Qwen3.5-0.8B`) | Gen-0 | Gen-1 / Gen-2 | Speedup | Optimization |
|---|---:|---:|---:|---|
| Paged GQA decode (`ctx=512`, ×6) | `542.6 µs` (`3,255 µs`) | **`26.8 µs` (`161 µs`)** | **`20.2×`** | Wave64 `uint2` zero-barrier Split-K FlashDecoding + 4-Q-head KV sharing |
| `top2_argmax` (`248,320` vocab) | `591.1 µs` | **`16.1 µs`** | **`36.7×`** | Two-stage `uint4` online-LSE parallel reduction (`64` blocks -> 1 Wave64) |
| GDN decode (`16` heads, ×18) | `33.5 µs` (`603 µs`) | **`12.5 µs` (`225 µs`)** | **`2.68×`** | 4-block/head V-split (`64` blocks) + `float2` coalesced state + 1-Wave64 gated RMSNorm |
| RMSNorm (`H=1024`, ×49) | `31.2 µs` (`1,529 µs`) | **`5.6 µs` (`277 µs`)** | **`5.57×`** | 1-Wave64 zero-LDS single-pass register-cached kernel (`H <= 1024`) |
| SwiGLU (`inter=3584`, ×24) | `22.9 µs` (`550 µs`) | **`3.1 µs` (`75 µs`)** | **`7.39×`** | Vectorized `uint4` HIPGraph dispatch |
| Prefill Full Attention (`B=4×512`, ×6) | `24.0 ms` (Gen-1) | **`0.50 ms`** | **`48.0×`** | Native ROCm FlashAttention (`F.scaled_dot_product_attention(..., enable_gqa=True)`) |
| Prefill GDN (`B=1×512`, ×18) | `~240 ms` (Gen-0) / `65.3 ms` (Gen-1) | **`~15 ms`** | **`~16×`** | Chunkwise WY (`C=64`) BF16 Matrix Core + Wave64 LDS lower-triangular inversion |
| `lm_head` (`248320×1024`, `M=1`) | `1,050.4 µs` (`hipblasLt`) | **`405 µs`** | **`2.59×`** | L2-calibrated `dcu_linear_bf16` routing (`skinny` for `>=32 MiB`, zero-copy `torch.mm` for small shapes) |

### 3.3 Single-Card (`TP=1`) E2E Progression vs Official `vLLM 0.21.0` (`vllm_hcu`)

| Tier (`in_len`, `conc`) | `zstep` Gen-0 | `zstep` Gen-1 | **`zstep` Gen-2 (`chunk=8192`)** | Gen-2 vs Gen-0 | `vLLM 0.21.0` (`vllm_hcu`) | Gen-2 vs vLLM |
|---|---:|---:|---:|---:|---:|---:|
| **`in128_c1` Output TPS** | `181.63` | `276.35` | **`280.66 tok/s`** | **`1.55×`** | `200.32 tok/s` | **`1.40×`** |
| `in128_c1` TTFT / Mean TPOT | `76.20 / 4.95 ms` | `22.38 / 3.47 ms` | **`14.95 / 3.47 ms`** | **`5.10×` / `1.43×`** | `— / ~4.99 ms` | **`1.44×` lower TPOT** |
| **`in512_c1` Output TPS** | `96.66` | `238.57` | **`264.76 tok/s`** | **`2.74×`** | `197.00 tok/s` | **`1.34×`** |
| `in512_c1` TTFT / Mean TPOT | `307.27 / 8.01 ms` | `82.95 / 3.57 ms` | **`28.29 / 3.55 ms`** | **`10.86×` / `2.26×`** | `— / ~5.08 ms` | **`1.43×` lower TPOT** |
| **`in512_c8` Output TPS** | `508.85` | `1,445.04` | **`1,658.03 tok/s`** | **`3.26×`** | `1,483.63 tok/s` | **`1.12×`** |
| `in512_c8` Mean TPOT | `11.72 ms` | `4.03 ms` | **`4.04 ms`** | **`2.90×`** | `~5.39 ms` | **`1.33×` lower TPOT** |
| **`in512_c32` Output TPS** | `1,167.61` | `2,776.19` | **`3,805.18 tok/s`** (`6.52 ms` TPOT) | **`3.26×`** | `4,418.41 tok/s` | `86.1%` |
| **`in512_c64` Output TPS** | `651.06` | `3,063.74` | **`4,437.86 tok/s`** | **`6.82×`** | `5,587.35 tok/s` | `79.4%` |

Note: `zstep` initializes in `~8 s` (zero `torch.compile`, `TRITON_RECOMPILATIONS=0`) vs `279.88 s` cold init (`164.80 s` `torch.compile`) for `vLLM 0.21.0`.

### 3.4 Multi-Card `TP=2` E2E: HSW P2P IPC + HIPGraph vs RCCL (`2 × BW1000_H`)

With device-side monotonic barrier counters in fine-grained IPC memory (`zstep_dcu_hsw_alloc_ipc_arena` / `hsw_block_barrier`), all 48 per-step AllReduces capture inside HIPGraph (`24/24` bit-exact greedy parity):

| Tier (`TP=2`, `Qwen3.5-0.8B`) | `TP=2` RCCL (Eager) | **`TP=2` HSW P2P + HIPGraph** | HSW P2P vs RCCL | vs `TP=1` Gen-2 |
|---|---:|---:|---:|---:|
| **`in128_c1` Output TPS / TPOT** | `81.62` / `12.11 ms` | **`296.38 tok/s` / `3.15 ms`** | **`3.63×`** | **`+5.6%`** |
| **`in512_c1` Output TPS / TPOT** | `81.21` / `12.13 ms` | **`283.79 tok/s` / `3.22 ms`** | **`3.49×`** | **`+7.2%`** |
| **`in512_c8` Output TPS / TPOT** | `606.92` / `12.73 ms` | **`1,735.56 tok/s` / `4.02 ms`** | **`2.86×`** | **`+4.7%`** |
| **`in512_c32` Output TPS / TPOT** | `2,153.01` / `13.73 ms` | **`4,525.08 tok/s` / `5.91 ms`** | **`2.10×`** | **`+18.9%`** (exceeds 1-card vLLM) |

---

## 4. Real-Weight `Qwen4-35B-A3B` (`qwen4_moe`) Multi-Card E2E Bring-Up & Optimization (`8 × / 4 × BW1000_H`, `DTK 26.10`)

- **Model**: `Qwen/Qwen4-35B-A3B` BF16 (`105.87 GiB`, 40 layers = 10 × [3 × GDN (`output_gate_type="sigmoid"`) + 1 × QSA (Block-4 compressed-K Top-512)], 4-stream `mHC`, Layer-1 128-shard HBM `PLE`, 256-expert Top-8 MoE + sigmoid shared expert).
- **Runtime**: Official `vllm:0.28.1-ubuntu22.04-dtk2610-py3.12` (`DTK 26.10`, `Python 3.12.12`, `PyTorch 2.11.0+hip7.2.26365`, `RCCL 2.27.7`), running standalone `Qwen4DcuStepRunner` (`TRITON_RECOMPILATIONS=0`, zero vLLM/Triton dependency).

### 4.1 Operator-Level Silicon Wins (`8 × BW1000_H`, `TP=8`)

| Component | Baseline / Gen-0 | Optimized (Gen-1 / Gen-2 Final) | Speedup | Verified Mechanism |
|---|---:|---:|---:|---|
| 8-GPU HSW 1-Shot AllReduce (`80×`, `M=1`) | `6.91 ms` (RCCL) | **`0.781 ms`** (`9.8 µs/AR`) | **`8.85×`** | Capped `eff_blocks = min(blocks, cdiv(n_vec8, threads))`, offset-0 fine-grained IPC + HIPGraph |
| `mHC` mix (`80×`, `M=1`) | `3.683 ms` | **`1.663 ms`** (`diff=0.00000`) | **`2.22×`** | Fused `zstep_dcu_qwen4_hc_mix_gemv_m1_bf16` (zero `up_buf` HBM traffic) |
| `lm_head` (`[31040, 2048]`, `M=64`) | `2,711.4 µs` (`NT`) | **`130.3 µs`** (`NN`) | **`20.8×`** | Pre-transposed contiguous `lm_head_w_t_contig` (`DG-BW1000-LMHEAD-NT-VS-NN-01`), `M=1` uses Wave64 skinny GEMV (`102.4 µs`) |
| MoE Prefill (`M=4096`, real skew `max_cnt=2448`, `40L`) | `562–1,200 ms` (BMM + scalar ovf) | **`96.09 ms`** (`diff=0.00000`) | **`6×–12×`** | GPU counting-sort scatter/gather + native `PyTorch 2.11 / DTK 26.10` `torch._grouped_mm` (zero overflow, zero CPU sync) |
| MoE Decode (`M=64`, real skew, `40L`) | `~40 ms` (`cap=8` ovf) | **`9.68 ms`** (`cap=16`, `0` ovf) | **`~4×`** | 3D strided `torch.bmm` (`cap=12/16/28` for `M=32/64/128`) + 64-block overflow fallback |
| Sparse Top-512 QSA Decode (`seq=2560`, `M=1`, `10L`) | `6.31 ms` (`630.7 µs/L`) | **`1.19 ms`** (`118.6 µs/L`) | **`5.32×`** | 16-split parallel Block-4 scorer + LDS-cached Wave64 ballot Top-512 emitter (`512/512` exact) + zero-spill templated `Q_PER_KV` 32-split GQA |

### 4.2 End-to-End Progression & Multi-Card Ablation (`Qwen4-35B-A3B`, `DTK 26.10`)

| Tier (`in_len`, `conc`) | Gen-0 (`TP=8`, `DTK 26.04`) | Gen-1 (`TP=8`, `DTK 26.10`) | **Gen-2 Final (`TP=8`, HSW+Graph)** | Gen-2 vs Gen-0 | `TP=8` RCCL Eager (Ablation) | Gen-2 vs RCCL | **`TP=4` Gen-2 (HSW+Graph)** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`in128_c1` Output TPS** | `124.87` | `137.06` | **`137.11 tok/s`** | **`1.10×`** | `44.22 tok/s` | **`3.10×`** | `124.35 tok/s` |
| `in128_c1` TTFT / TPOT | `82.51 / 7.42 ms` | `57.70 / 6.90 ms` | **`55.28 / 6.92 ms`** | `1.49× / 1.07×` | `65.40 / 22.28 ms` | **`3.22×` TPOT** | `67.23 / 7.58 ms` |
| **`in512_c1` Output TPS** | `101.34` | `126.55` | **`126.75 tok/s`** | **`1.25×`** | `42.54 tok/s` | **`2.98×`** | `114.24 tok/s` |
| `in512_c1` TTFT / TPOT | `248.89 / 7.98 ms` | `116.80 / 7.04 ms` | **`115.75 / 7.04 ms`** | `2.15× / 1.13×` | `119.03 / 22.75 ms` | **`3.23×` TPOT** | `123.12 / 7.85 ms` |
| **`in512_c8` Output TPS** | `305.15` | `532.72` | **`531.43 tok/s`** | **`1.74×`** | `272.87 tok/s` | **`1.95×`** | `442.03 tok/s` |
| `in512_c8` TTFT / TPOT | `1597.7 / 13.84 ms` | `282.0 / 12.91 ms` | **`283.8 / 12.94 ms`** | **`5.63×` TTFT** | `282.3 / 27.33 ms` | **`2.11×` TPOT** | `319.0 / 15.73 ms` |
| **`in512_c32` Output TPS** | `416.23` | `1,077.72` | **`1,089.32 tok/s`** | **`2.62×`** | — | — | `805.60 tok/s` |
| `in512_c32` TTFT / med ITL | `2809.2 / 26.93 ms` | `506.7 / 20.78 ms` | **`506.2 / 20.45 ms`** | **`5.55×` TTFT** | — | — | `574.4 / 29.71 ms` |
| **`in512_c64` Output TPS** | `452.50` | `1,442.70` | **`1,483.64 tok/s`** (`7,418 tot`) | **`3.28×`** | `1,231.20 tok/s` | **`1.21×`** | `1,166.00 tok/s` |
| `in512_c64` TTFT / med ITL | `4433.5 / 41.33 ms` | `812.2 / 26.30 ms` | **`810.7 / 25.00 ms`** | **`5.47×` TTFT** | `854.6 / 31.91 ms` | **`1.28×` ITL** | `925.2 / 34.80 ms` |
| **`in2560_c1` Output TPS** | `29.84` | `60.47` | **`74.27 tok/s`** | **`2.49×`** | `35.58 tok/s` | **`2.09×`** | `63.54 tok/s` |
| `in2560_c1` TTFT / TPOT | `1267.4 / 13.93 ms` | `358.7 / 11.11 ms` | **`352.9 / 8.07 ms`** | **`3.59×` / `1.73×`** | `348.5 / 23.02 ms` | **`2.85×` TPOT** | `410.7 / 9.47 ms` |

- **Greedy Parity**: `TP=8` HSW P2P+HIPGraph vs `TP=4` HSW P2P+HIPGraph matches **24/24 bit-exact** on real prompt `"The capital of France is"` (`Paris.\n...`), and `TP=8` HSW P2P+HIPGraph vs `TP=8` RCCL Eager matches **24/24 bit-exact** on `L=128`.
- **Reverted negative experiments** (empirical discipline): (a) pointer-array `hipblasGemmBatchedEx` (`5,962 µs` at `M=32` = `25×` slower than 3D `torch.bmm`); (b) fusing `shared_down` as 9th expert in `moe_fc2_combine_decode` (`9 KiB` LDS dropped `gfx936` occupancy from `8 -> 6` WG/CU, regressing `in512_c8` by `-3.1%`); (c) 1-block/row fused `HSW AR + hc_combine + GroupedRMSNorm` (`0.64×` slower at `M=1`); (d) 1-block ping-pong 1-shot AR (`0.79×` slower at `M=1`).

---

## 5. Explicit Capability Boundaries & Verified DTK Silicon Traps

1. **No native FP8 `hipblasLt` on `gfx936`**: FP8 and MXFP4 checkpoints always dequantize on-the-fly in registers/LDS (`M <= 8`) or bulk-dequantize to BF16 (`M > 8`).
2. **DTK `torch.bmm(k, k.transpose(1, 2))` self-aliasing corruption (`DG-BW1000-BMM-ALIASED-SELF-TRANSPOSE-01`)**: Verified on `BW1000_H` (`DTK 26.04`, `torch 2.10.0+hip6.3`): passing identical `data_ptr()` operands into `torch.bmm(k, k.transpose(1, 2))` silently produces non-symmetric corrupted output (`max_diff = 193.32` vs FP32), whereas copying into a distinct pre-allocated buffer (`k2.copy_(k); torch.bmm(k, k2.transpose(1, 2))`) restores exact BF16 parity (`max_diff = 0.50`).
3. **DTK `rocBLAS` tall-skinny `NT` vs `NN` regression (`DG-BW1000-LMHEAD-NT-VS-NN-01`)**: Confirmed on both `DTK 26.04` and `DTK 26.10`: `torch.mm(x, lm_head_w.t())` (`[31040, 2048]`) takes `2,660–2,711 µs` at `M=64`, whereas pre-transposed contiguous `NN` takes `130.3–132.6 µs` (`20.8×` faster).
4. **DTK 26.10 / PyTorch 2.11 HIP 7.2 `expandable_segments` & HIPGraph (`DG-BW1000-DTK2610-EXPANDABLE-SEGMENTS-01`)**: `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` is active on HIP 7.2 and breaks `HIPGraph` capture / `hipIpcGetMemHandle` with `hipErrorOutOfMemory`. `zs-scheduler` now automatically sets `expandable_segments:False` on DCU, and runners warm up on a dedicated `capture_stream` with a shared `graph_pool_handle()`.
5. **DTK 26.10 RCCL 2.27.7 8-GPU `/tmp/topo.xml` bug**: On 8-GPU hosts, RCCL 2.27.7 auto-generates `/tmp/topo.xml` omitting `arch="x86_64"` on `<cpu numaid="...">` and then fails its own parser (`Attribute arch of node cpu not found`). Supply `NCCL_TOPO_FILE` with `arch="x86_64"` attributes on `<cpu>` nodes.
6. **`vllm:0.28.1-ubuntu22.04-dtk2610-py3.12` capability note**: The vendor image ships `vllm_hcu` `Qwen4ExpForConditionalGeneration` (requiring `--hf-overrides` for `qwen4_moe`) and enforces `Model Runner V2` (which requires Triton), but dual `triton-3.6.0+dtk2610` / `triton-3.9.0` dist-info causes `0 active Triton drivers`, preventing out-of-the-box `vLLM 0.28.1` execution on `Qwen4-35B-A3B`. `zstep` has zero Triton/vLLM dependency and executes natively out of the box.
7. **Header invariant (`DTK 26.10`)**: Standalone HIP translation units targeting `hip_bfloat16` must include `<hip/hip_bfloat16.h>` (`<hip/hip_bf16.h>` declares only `__hip_bfloat16`).
8. **Explicit Unverified Feature Boundaries (Fail-Stop)**:
   - **`DeepSeek-V4.1-Flash` on DCU**: Not yet implemented or registered in `CAPABILITY_MATRIX` (`lookup_capability("dcu", "deepseek_v41")` fails fast with `UnsupportedCombinationError`).
   - **Automatic Prefix Caching (APC) & Speculative Decoding (MTP / DSpark)**: Both `Qwen35DenseDcuStepRunner` and `Qwen4DcuStepRunner` declare `supports_apc=False` and `supports_spec_methods=("none",)` and fail-stop at both `zs-server` CLI and worker startup/launch until GDN/Conv/PLE recurrent state restore and speculative draft/verify are implemented and verified.
   - **Device visibility (`HIP_VISIBLE_DEVICES` vs `ROCR_VISIBLE_DEVICES` on `DTK 26.10`)**: Verified on `8 × BW1000_H` (`DTK 26.10`): setting both `HIP_VISIBLE_DEVICES=4,5,6,7` and `ROCR_VISIBLE_DEVICES=4,5,6,7` causes double-filtering (`RuntimeError: No CUDA GPUs are available`), whereas `HIP_VISIBLE_DEVICES=4,5,6,7` (without `ROCR_VISIBLE_DEVICES`) cleanly exposes all 4 physical DCUs.
