# `DeepSeek-V4.1-Flash` (`476 GiB`) — `16 × Huawei Ascend 910C (Ascend910_9392)` Wave-7 & Wave-8 长上下文优化实测归档

- **评测日期**：`2026-12-08`
- **代码基线**：`zstep` `main` @ `ed80185`（PR `#192` Wave-6 → PR `#194` Wave-7 `MIX_AIC_1_2` MLA 融合 → PR `#195` 74 核 Ascend C 流水线排空加固 → PR `#197` Wave-8 纯 AIV FP32 Indexer TopK-512 & ReLU 加权求和融合 + `WorkerRuntimeConfig.ascend` 全字段转发修复）
- **硬件拓扑**：`16 × Huawei Ascend910_9392 Dies`（8 张双 Die 910C 卡，`24 AIC + 48 AIV / Die`，`192 MB L2`，`61.27 GiB` HBM/Die，HCCS 全互联 P2P，`CANN 9.3.0-beta.1`），实测覆盖 `DP=2 / TP=8 / EP=16` 与 `DP=4 / TP=4 / EP=16`
- **模型与服务参数**：`DeepSeek-V4.1-Flash` W4A8（原生 Atlas A3 `MegaMoE W4A8` 位拆解偏移代数消去 + `FRACTAL_NZ` BF16 注意力 + `DSpark K=4` 3 层投机解码，`--spec-mixed-prefill`，`--no-enable-prefix-caching`，`--num-kv-pages 1024`，`--max-step-tokens 4096`，`--max-prefill-chunk 2048`）
- **结构化数据**：[`ascend_910c_dsv41_wave7_wave8_20261208.json`](benchmarks/ascend_910c_dsv41_wave7_wave8_20261208.json)
- **四宫格矢量图**：[`ascend_910c_dsv41_wave7_wave8_20261208.svg`](benchmarks/ascend_910c_dsv41_wave7_wave8_20261208.svg)

![16× Huawei Ascend 910C DeepSeek-V4.1-Flash Wave-5 → Wave-8 实测演进](benchmarks/ascend_910c_dsv41_wave7_wave8_20261208.svg)

---

## 1. 16-Die 端到端演进总览（Wave-5 → Wave-6 → Wave-7 → Wave-8）

### 1.1 `DP=2 / TP=8 / EP=16` 全档位实测（`b1`–`l16k`）

| 档位 / 指标 | Wave-5 (`v162`, PR `#190`) | Wave-6 (`v163`, PR `#192`) | Wave-7 (`idxtopk=0`, PR `#194`) | **Wave-8 (`idxtopk=1`, PR `#197`)** | Wave-8 vs Wave-7 | Wave-8 vs Wave-6 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`b1`** (`in=134`, `c=1`) TPS (`tok/s`) | `99.66` | `99.79` | `112.37` | **`112.31`** | `-0.1%` | **`+12.5%`** |
| **`c10`** (`in=134`, `c=10`) TPS (`tok/s`) | `610.30` | `684.46` | `701.91` | **`680.81`** | `-3.0%` | `-0.5%` |
| **`c32`** (`in=134`, `c=32`) TPS (`tok/s`) | `1,370.70` | `1,507.59` | `1,553.86` | **`1,608.89`** | **`+3.5%`** | **`+6.7%`** |
| **`c64`** (`in=134`, `c=64`) TPS (`tok/s`) | `1,980.29` | `2,268.00` | `2,499.83` | **`2,408.34`** | `-3.7%` | **`+6.2%`** |
| **`l4k`** (`in=3746`, `c=4`) TPS (`tok/s`) | `32.93` | `43.37` | `165.51` | **`192.37`** | **`+16.2%`** | **`4.44×`** |
| **`l4k` Mean TTFT (`ms`)** | `3,809.3` | `2,873.2` | `748.5` | **`557.0`** | **`-25.6%`** | **`5.16×` faster** |
| **`l4k` Mean TPOT (`ms`)** | `82.27` | `62.44` | `16.35` | **`14.44`** | **`-11.7%`** | **`4.32×` faster** |
| **`l8k`** (`in=7451`, `c=2`) TPS (`tok/s`) | — | — | `72.64` | **`84.55`** | **`+16.4%`** | — |
| **`l8k` Mean TTFT (`ms`)** | — | — | `1,005.5` | **`794.5`** | **`-21.0%`** | — |
| **`l16k`** (`in=14892`, `c=2`) TPS (`tok/s`) | — | — | `47.35` | **`57.29`** | **`+21.0%`** | — |
| **`l16k` Mean TTFT (`ms`)** | — | — | `1,889.7` | **`1,506.7`** | **`-20.3%`** | — |

### 1.2 `DP=2 / TP=8` 设备步时细项（同构建 A/B：`idxtopk=1` vs `idxtopk=0`）

| 步型（`observe` `mean_us`） | Wave-6 (`v163`) | Wave-7 (`idxtopk=0`) | **Wave-8 (`idxtopk=1`)** | Wave-8 vs Wave-7 |
| :--- | :---: | :---: | :---: | :---: |
| **`eager:prefill`** (`n=36` chunks, `4K/8K/16K`) | `999.56 ms` (`n=10`) | `243.13 ms` | **`191.76 ms`** | **`-21.1%` (`-51.37 ms/chunk`)** |
| **`eager:mixed`** (`n=2`) | `2,160.82 ms` (`n=3`) | `264.81 ms` | **`183.29 ms`** | **`-30.8%` (`-81.52 ms`)** |
| **`graph:verify:t256:b1`** (`n=280/282`) | `18.19 ms` | `18.62 ms` | **`18.63 ms`** | `0.0%` |
| **`graph:verify:t4096:b2`** (`n=81/82`) | `27.49 ms` | `24.80 ms` | **`21.82 ms`** | **`-12.0%` (`-2.98 ms`)** |
| **`graph:verify:t8192:b1`** (`n=55/53`) | — | `23.53 ms` | **`21.03 ms`** | **`-10.6%` (`-2.50 ms`)** |
| **`graph:verify:t16384:b1`** (`n=58/56`) | — | `23.77 ms` | **`20.91 ms`** | **`-12.0%` (`-2.86 ms`)** |
| **投机接受率 `spec_alpha`** | `0.3187` | `0.3262` | **`0.3245`** | 4 项 parity 逐 token 完全一致 |

### 1.3 `DP=4 / TP=4 / EP=16` 端到端实测（Wave-6 → Wave-7 → Wave-8）

| 档位 / 指标 | Wave-6 (`v163`, PR `#192`) | Wave-7 (PR `#194`) | **Wave-8 (PR `#197`)** | Wave-8 vs Wave-7 | Wave-8 vs Wave-6 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`b1`** TPS (`tok/s`) | `102.54` | `97.02` | **`95.98`** | `-1.1%` | `-6.4%` |
| **`c10`** TPS (`tok/s`) | `670.99` | `677.54` | **`674.18`** | `-0.5%` | `+0.5%` |
| **`c32`** TPS (`tok/s`) | `1,609.93` | `1,586.07` | **`1,639.16`** | **`+3.3%`** | **`+1.8%`** |
| **`c64`** TPS (`tok/s`) | `2,624.99` | **`2,745.90`** | `2,653.20` | `-3.4%` | **`+1.1%`** |
| **`l4k`** TPS (`tok/s`) | `28.50` | `162.96` | **`189.21`** | **`+16.1%`** | **`6.64×`** |
| **`l4k` Mean TTFT (`ms`)** | `5,845.9` | `831.7` | **`682.0`** | **`-18.0%`** | **`8.57×` faster** |
| **`eager:prefill`** (`n=8`) | `2,214.6 ms` | `246.9 ms` | **`195.5 ms`** | **`-20.8%` (`-51.4 ms`)** | **`11.33×` faster** |
| **`eager:mixed`** (`n=2`) | `2,444.5 ms` | `234.0 ms` | **`199.8 ms`** | **`-14.6%`** | **`12.23×` faster** |
| **`graph:verify:t4096:b1`** (`n=89`) | `29.31 ms` | `25.20 ms` | **`22.70 ms`** | **`-9.9%` (`-2.50 ms`)** | **`-22.6%`** |

---

## 2. Die-0 硅片微基准（`torch.npu.Event` 纯设备侧真时）

### 2.1 `dsv41_indexer_relu_wsum_bf16`（`TILE=4096` + 双缓冲 head 预取）

| 形状 `(rows, N_c, H_loc)` | PyTorch 基线 (`us`) | **Wave-8 Ascend C (`us`)** | 加速比 |
| :--- | :---: | :---: | :---: |
| `(3746, 3746, H=4)` | `1,112.4` | **`107.6`** | **`10.34×`** |
| `(3746, 3746, H=8)` | `2,321.5` | **`255.9`** | **`9.07×`** |
| `(3746, 1873, H=4)` | `405.6` | **`81.6`** | **`4.97×`** |
| `(16..64, 3746, H=4)` | `79.6–84.8` | **`26.0–27.7`** | **`2.9×–3.3×`** |

### 2.2 `dsv41_indexer_topk_slots_f32`（`CompareScalar` + `GatherMask` 计数模式 + 64-bit 字级页表查表）

| 形状 `(rows × N_c, 模式, lat_pp)` | Wave-7 `int64` (`us`) | PyTorch `int32` (`us`) | **Wave-8 Ascend C (`us`)** | 相对 Wave-7 | 相对 `int32` PyTorch |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `5 × 3746` (Decode, `p128`) | `409.9` | `393.0` | **`57.1`** | **`7.18×`** | **`6.88×`** |
| `64 × 3746` (Decode, `p128`) | `537.8` | `501.6` | **`56.9`** | **`9.45×`** | **`8.81×`** |
| `64 × 16384` (Decode, `p128`) | `581.3` | `544.1` | **`82.7`** | **`7.03×`** | **`6.58×`** |
| `64 × 32768` (Decode, `p128`) | `645.7` | `614.6` | **`133.6`** | **`4.83×`** | **`4.60×`** |
| `2048 × 1024` (Causal, `p64`) | `4,424.0` | `3,940.1` | **`430.0`** | **`10.29×`** | **`9.16×`** |
| `2048 × 2048` (Causal, `p128`) | `4,474.9` | `3,978.5` | **`775.5`** | **`5.77×`** | **`5.13×`** |
| `1698 × 1873` (Causal, `p64`) | `3,745.1` | `3,394.3` | **`328.2`** | **`11.41×`** | **`10.34×`** |
| `1698 × 3746` (Causal, `p128`) | `3,934.6` | `3,553.6` | **`703.1`** | **`5.60×`** | **`5.05×`** |
| `2048 × 8192` (Causal, `p128`) | `4,961.6` | `4,555.0` | **`959.7`** | **`5.17×`** | **`4.75×`** |
| `2048 × 16384` (Causal, `p128`) | `5,598.1` | `5,143.3` | **`1,170.7`** | **`4.78×`** | **`4.39×`** |
| `3746 × 3746` (Causal, `p128`) | `7,741.5` | `7,054.0` | **`1,533.7`** | **`5.05×`** | **`4.60×`** |

---

## 3. 本轮实证的硬件边界与被证伪机制（已沉淀至 `knowledge_packs/ascend_910c/`）

1. **CANN 9.3 大量级 FP32 标量比较 AiCPU 悬崖（已证伪 + Ring-1 守卫 `DG-ASCEND910C-F32-LARGE-SCALAR-CMP-01`）**：在 `2048 × 512` 形状下，PyTorch `top_vals_sorted > -1.0e19` 单次耗时 **`2,722.0 us`**（8 个 indexer 层合计 `~21.8 ms`，比同尺寸 `int32 < int32` 的 `7.8 us` 慢 **350×**）；融合至纯 AIV `CompareScalar` 后彻底消除。
2. **`_aux_stream` 不得与 16 卡 `aclnnMegaMoe` 并发（已证伪）**：尝试在 `rows >= 512` 大 Prefill 中将 `shared_w2_i8` (`npu_quant_matmul`) 放到 `_aux_stream` 与 16 卡 `aclnnMegaMoe` 并发重叠时，在 prefill `NPUGraph` 捕获阶段触发 Device 1 HDC 断连（`retCode=0x7110011`）。`_aux_stream` 仅可与本地前置 Cube 算子重叠，且必须在 `aclnnMegaMoe` 启动前通过 `_aux_ev_done` 汇合主队列。
3. **Wave-7 序列并行 Ulysses All-to-All 消融（已证伪）**：在 `DP=2 / TP=8` 上启用 `Ulysses` 将本地 8 头汇聚为 64 头做 `mix_sparse_prefill_mla` 后，`l4k` 吞吐为 `156.11 tok/s`（`eager:prefill = 274.0 ms`）；移除 `Ulysses` 直接本地跑 `mix_sparse_prefill_mla` 后提升至 `164.97–165.51 tok/s`（`eager:prefill = 236.7–243.1 ms`），证实跨 8 卡两次 `All-to-All` 通信开销大于 `H=8 → H=64` 的算子增益，已剪枝双轨。
4. **16 卡 `DP=4` `aclnnMegaMoe` 大 `m_chunk` 工作区边界（资源上限）**：`DP=4/TP=4` 下 `l4k` 第二块 `m_chunk=425`（`rows=1698 / TP=4`）单次 `aclnnMegaMoe` 申请 `1.27 GiB` workspace，在多轮压测中会偶发 `0x800000` MTE/跨卡访问异常；相同权重下 `DP=2/TP=8`（`m_chunk <= 256`）连续完成 36 块 `4K/8K/16K` prefill 零故障。
5. **配置往返守卫（工程棘轮）**：Wave-8 首次 A/B 排查发现 `WorkerRuntimeConfig.ascend` 重建时漏转 4 个字段（`w8a8_attn`、`enable_mix_mla`、`enable_mix_sparse_prefill`、`enable_indexer_topk`），已在 `zstep` PR `#197` 修复并以 `test_ascend_runtime_config_roundtrip_all_fields` 永久锁死。

---

## 4. 质量与验证凭据

- **在线服务 4 项贪心 Parity**（`code_prime`、`math_sum`、`systems_kv`、`zh_explain`，`max_tokens=64`）：`idxtopk=1` 与 `idxtopk=0` 在 `DP=2` 和 `DP=4` 下均 100% 逐 token 一致。
- **内网 Linux / 910C 自动化测试**：
  - `zstep` PR `#195`：`test_ascend_c_kernel_guards.py` + `test_hotpath_ast_guards.py` + `test_env_config.py` → **46 passed**；全量 Ascend C 重编 + `test_ascend_dsv41_ops.py` + `test_ascend_qwen4_ops.py` → **48 passed**。
  - `zstep` PR `#197`：`test_hotpath_ast_guards.py` + `test_env_config.py` + `test_ascend_indexer_ops.py` → **47 passed**；全量 NPU ops 套件 → **49 passed**；`dsv41_indexer_kernels.cpp` 通过 `[ZStep-AscendC-01..04]` 静态扫描（**0 违规**）。
