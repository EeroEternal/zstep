# Qwen3.8-Flash-Next on Huawei Ascend 910C: `zstep` vs `vllm-ascend 0.34.0` (2026-12-08)

## 1. Environment & Methodology

- **Hardware**: `16 × Huawei Ascend 910C` (`Ascend910_9392`, 24 AIC / 48 AIV cores, 64 GiB HBM per die)
- **Runtime**: CANN `9.3.0-beta.1`, `HCCL_BUFFSIZE=512`, `TASK_QUEUE_ENABLE=1`, `PYTORCH_NPU_ALLOC_CONF=expandable_segments:True`
- **Model**: `Qwen3.8-Flash-Next` (`Qwen4ExpForConditionalGeneration`, 48 layers: 36 GatedDeltaNet + 12 QSA, `H=2560`, `hc_hidden=10240`, `E=512`, `top_k=10`, `I=640`, PLE + MTP-3)
- **Topology**:
  - Head-to-head comparison: **8-Die `TP=8 / EP=8`** (`MTP-3`, `max_model_len=16384`, `max_step_tokens=4096`, `max_seqs=128`, `--no-enable-prefix-caching`, greedy `temperature=0.0`, `max_tokens=128`)
  - Full-node scaling: **16-Die `2 × TP=8`** (two independent TP=8 instances across all 16 dies)
- **Engines**:
  - `zstep`: `EeroEternal/zstep#207` (`mix_w8a8` single-kernel MoE + in-kernel HCCS P2P AllReduce + `T=1024` prefill workspace + 22-bucket NPUGraph + MTP-3)
  - `vllm-ascend`: `vllm 0.34.0` + `vllm-ascend 0.34.0rc1` (`BF16`, `LightningIndexerV2`, `GBSA`, `MTP-3`, 9-bucket `PIECEWISE ACLGraph` `[1,2,4,8,16,32,64,128,256]`)
    - Note: Default 61-bucket ACLGraph exhausted hardware Notify resources (`EE1023`) on bucket #48, and experimental `gbsa_union` (`blockShapeX=8`) failed on CANN `9.3.0-beta.1` (`EZ1001`); `vllm-ascend` was configured with 9 capture sizes covering all benchmark concurrencies and a read-only `PYTHONPATH` fallback to stock `qsa_gbsa_attention` (`blockShapeX=1`).

## 2. 8-Die TP=8 Head-to-Head Results

| Concurrency / Metric | `vllm-ascend 0.34.0` (BF16 + MTP-3 + ACLGraph) | `zstep` Baseline 0 (`w8a8_gmm` + MTP-3) | `zstep` Optimized (`mix_w8a8` + P2P AR + MTP-3) | `zstep` vs `vllm-ascend` |
| :--- | ---: | ---: | ---: | ---: |
| **Cold Startup** | `232.0 s` | `25.0 s` | **`22.2 s`** | **`10.5×` faster** |
| **HBM Usage / Die** | `91%` (~59.6 GiB) | `92%` (~60.3 GiB) | **`81%`** (~53.1 GiB) | **`-6.5 GiB/die`** |
| **Smoke (`c=1` first req)** | `16.6 tok/s` (`TPOT=60.22ms`, `TTFT=1606.3ms`) | `166.0 tok/s` (`TPOT=6.03ms`, `TTFT=85.7ms`) | **`202.6 tok/s`** (`TPOT=4.94ms`, `TTFT=63.6ms`) | **`12.2×` tok/s**, TTFT `-96.0%` |
| **`c=1` Steady (`out_tps` / `per_user`)** | `68.8` / `87.5 tok/s` | `125.7` / `140.2 tok/s` | **`144.9` / `162.1 tok/s`** | **`2.11×`** / **`1.85×`** |
| **`c=1` Latency (`TTFT` / `TPOT` / `P99 ITL`)** | `405.8ms` / `11.43ms` / `28.6ms` | `111.4ms` / `7.13ms` / `46.6ms` | **`98.6ms` / `6.17ms` / `14.7ms`** | TTFT **`-75.7%`**, P99 **`-48.6%`** |
| **`c=8` Steady (`out_tps` / `per_user`)** | `76.1` / `14.1 tok/s` | `488.8` / `86.8 tok/s` | **`489.3` / `93.6 tok/s`** | **`6.43×`** / **`6.64×`** |
| **`c=8` Latency (`TTFT` / `TPOT` / `P99 ITL`)** | `1832.3ms` / `70.87ms` / `275.2ms` | `587.0ms` / `11.52ms` / `49.3ms` | **`596.9ms` / `10.69ms` / `45.2ms`** | TTFT **`-67.4%`**, P99 **`-83.6%`** |
| **`c=32` Steady (`out_tps` / `per_user`)** | `644.7` / `31.4 tok/s` | `947.5` / `43.1 tok/s` | **`975.5` / `44.7 tok/s`** | **`1.51×`** / **`1.42×`** |
| **`c=32` Latency (`TTFT` / `TPOT` / `P99 ITL`)** | `1397.3ms` / `31.89ms` / `449.5ms` | `1152.7ms` / `23.18ms` / `381.5ms` | **`1195.8ms` / `22.36ms` / `393.6ms`** | TTFT **`-14.4%`**, P99 **`-12.4%`** |
| **`c=64` Steady (`out_tps` / `per_user`)** | `878.3` / `21.5 tok/s` | `1200.4` / `29.4 tok/s` | **`1160.5` / `29.0 tok/s`** | **`1.32×`** / **`1.35×`** |
| **`c=64` Latency (`TTFT` / `TPOT` / `P99 ITL`)** | `2752.6ms` / `46.43ms` / `465.3ms` | `1938.7ms` / `34.07ms` / `386.4ms` | **`2128.6ms` / `34.52ms` / `410.3ms`** | TTFT **`-22.7%`**, P99 **`-11.8%`** |

## 3. 16-Die Full-Node Scaling (`2 × TP=8`, `zstep`)

| Total Concurrency | Aggregate Output (`agg_out_tps`) | Per-User (`tok/s`) | Median TTFT | Mean TPOT | Max P99 ITL |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `c=16` (`2 × 8`) | **`1,190.6 tok/s`** | `96.1 tok/s` | `222.9 ms` | `10.41 ms` | `47.2 ms` |
| `c=64` (`2 × 32`) | **`2,608.1 tok/s`** | `52.6 tok/s` | `360.0 ms` | `19.02 ms` | `212.4 ms` |
| `c=128` (`2 × 64`) | **`3,692.4 tok/s`** | `39.5 tok/s` | `494.3 ms` | `25.33 ms` | `255.7 ms` |

## 4. Die-0 Microbenchmark: `mix_w8a8` vs `w8a8_gmm` (`H=2560, I=640, E=512, E_loc=64, K=10`)

| Tokens `T` | `mix_w8a8` (µs) | `w8a8_gmm` (µs) | Speedup |
| ---: | ---: | ---: | ---: |
| 1 | `44.0` | `228.4` | **`5.19×`** |
| 4 | `53.0` | `226.8` | **`4.28×`** |
| 8 | `67.5` | `224.3` | **`3.33×`** |
| 16 | `73.1` | `225.5` | **`3.08×`** |
| 32 | `89.1` | `226.0` | **`2.54×`** |
| 64 | `188.6` | `285.1` | **`1.51×`** |
| 128 | `328.2` | `352.8` | **`1.08×`** |
| 256 | `419.8` | `428.7` | **`1.02×`** |
| 512 | `528.5` | `579.7` | **`1.10×`** |
| 1024 | `761.6` | `787.4` | **`1.03×`** |

## 5. High-Concurrency Scaling (`EeroEternal/zstep#210`)

Extended decode NPUGraph buckets (`96, 128, 192, 256`), verify NPUGraph buckets (`96, 128`), compact `save_stride=4` (reclaiming ~7.25 GiB/die HBM), and default `mtp_max_batch_size=128`:

| Topology & Concurrency | Aggregate Output (`agg_out_tps`) | Per-User (`tok/s`) | Notes |
| :--- | ---: | ---: | :--- |
| **8-Die TP=8 `c=256`** | **`3,316.8 tok/s`** | `13.0 tok/s` | Full NPUGraph decode (`86%` HBM/die) |
| **16-Die `2 × TP=8` `c=512`** | **`6,714.7 tok/s`** | `13.1 tok/s` | Linear 2× scaling across 16 dies |

## 6. Long-Context, Multi-Turn Agent & `T=4096` Prefill (`#211` + `T=4096` MIX MoE)

Added **Hybrid APC** (`--enable-prefix-caching`, `--apc-gdn-node-tokens 256|512|1024`, MTP-3 APC continuity), `c=16` long-context verify/MTP + `c=64` long-context decode NPUGraphs, and **single-launch `T=4096` MIX W8A8 MoE** (`Q4_MIX_MAX_SLOTS=768`, `Q4_MIX_MAX_PER_EXP=1024`, `XSC_CACHE_CAP=4096`, `cos=1.000000`, `max_abs=0.00000` vs `4×1024`):

| Workload | Baseline (`4×1024`, APC OFF) | Optimized (`T=4096` / Hybrid APC) | Improvement |
| :--- | ---: | ---: | :--- |
| **8k Cold Prefill (`c=1`)** | `727.4 ms` (`11,262 pf_tok/s`) | **`644.7 ms`** (**`12,706 pf_tok/s`**) | **`+12.8%` pf_tok/s** |
| **16k Cold Prefill (`c=1`)** | `1,439.6 ms` (`11,381 pf_tok/s`) | **`1,280.3 ms`** (**`12,797 pf_tok/s`**) | **`+12.4%` pf_tok/s** |
| **24k Cold Prefill + Decode (`c=1`)** | `2,145.2 ms` (`191.2 dec_tok/s`) | **`1,962.2 ms`** (**`197.7 dec_tok/s`**) | **`+9.3%` pf**, `198 tok/s` dec |
| **8k Unique-Prefix `c=4`** | `118.9 tok/s` agg, `2,259.8 ms` med TTFT | **`132.9 tok/s`** agg, **`2,048.2 ms`** med TTFT | **`+11.8%` agg**, **`-9.4%` TTFT** |
| **8k 4-Turn Agent — Turn 2..4 Avg TTFT** | `704.3 ms` | **`134.6 ms`** (`node=512`) / **`140.5 ms`** (`node=256`) | **`5.0× – 5.2×` faster** |
| **8k 4-Turn Agent — 4-Turn Total E2E** | `4,686.1 ms` | **`2,821.5 ms`** (`node=256`) | **`-39.8%` E2E** |
| **16k 4-Turn Agent — Turn 2..4 Avg TTFT** | `1,591.8 ms` (Turn 1) | **`181.0 ms`** (`node=256`) | **`8.8×` faster TTFT** |
| **8k Shared-Prefix Concurrent Agents (`c=16`, 8-Die)** | `~11,500 ms` med TTFT | **`576.9 ms`** med TTFT, **`508.1 tok/s`** agg | **`~20×` faster TTFT** |
| **16-Die `c=64` (`2×32`) 8k Shared-Prefix Agents** | Eager (`c=128`: `481.3 tok/s`) | **`1,543.1 tok/s`** agg, **`945.2 ms`** med TTFT, `32.4 tok/s/user` | **`3.2×` vs eager** |
| **16-Die `c=32` (`2×16`) 16k Shared-Prefix Agents** | 512k active ctx | **`1,028.0 tok/s`** agg, **`561.7 ms`** med TTFT, `42.9 tok/s/user` | `3.97s` wall (`16384` KV pages/inst) |
| **16-Die `c=16` (`2×8`) 4-Turn 8k Multi-Turn Agents** | 64 total turns | **`429.3 tok/s`** agg, **`288.0 ms`** med Turn 2..4 TTFT | `7.58s` total wall |

## 7. Key Engineering Wins (`zstep#207`, `#210`, `#211`, `T=4096` MIX MoE)

1. **GDN `conv1d` `CHUNK=256` fix**: Resolved silent truncation of channels `1024..1279` when `conv_dim=1280` (`1280 / 512 = 2`), restoring full greedy parity with `vllm-ascend` BF16 and doubling decode AIV parallelism.
2. **Single-kernel MIX W8A8 MoE (`T=4096`, `slots=768`, `XSC=4096`)**: Eliminated 4× HBM weight read amplification during 4096-token prefill chunks (MoE `146.2ms -> 108.2ms` per 48L chunk, bit-exact `max_abs=0.00000` vs `4×1024`), lifting 8-Die cold prefill to `12.8k pf_tok/s`.
3. **Compact `save_stride=4` + High-Concurrency NPUGraphs (`#210`)**: Reclaimed ~7.25 GiB/die HBM and extended NPUGraphs to `c=256` decode / `c=128` verify, reaching `6,714.7 tok/s` on 16-Die (`c=512`).
4. **Hybrid APC + Long-Context Concurrent Agent NPUGraphs (`#211`)**: Enabled full 5-state recurrent prefix caching with MTP-3 continuity and expanded long-context verify/MTP NPUGraphs to `c=16` (`c=64` decode).
