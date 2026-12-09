# Evolith × `zstep` 多硬件多模型最新实测基准总览（2026-12-08）

> **权威数据说明**：本报告与结构化数据 [`benchmark_summary_20261208.json`](./benchmark_summary_20261208.json) 严格汇总 `docs/benchmarks/` 目录下全部已归档真机实测结果，**同步截至 `2026-12-08` 最新 `16 × Ascend 910C` Wave-7 / Wave-8（`zstep @ ed80185`, PR `#190`–`#197`）与 `8 × RTX 6000D` `v1.6.0 (@ 8cf2ae4)` 实测**。不同评测协议（如 `vllm bench serve`、39 格 `vLLM Matrix Standard`、`16-Die` 在线套件）分栏独立呈现，不做跨口径混算。

---

## 一、`DeepSeek-V4.1-Flash` 跨三大硬件平台最新总览

![DeepSeek-V4.1-Flash 三大硬件平台最新实测总览 (2026-12-08)](./charts/01_dsv41_cross_hw_latest_20261208.svg)

| 硬件平台 | 对比基线 | 单流交互 (`c=1` / `b1`) | 高并发峰值吞吐 | 长上下文亮点 | 核心工程突破 |
| :--- | :--- | :---: | :---: | :--- | :--- |
| **`8 × RTX 6000D` (SM120, `TP=8`)** | `vLLM 0.31.0` | `179.9 tok/s` (`2.15×`)<br>**DSpark K=5: `571.6 tok/s` (`6.19×`)** | **`2,718.5 tok/s`** (`c=128`, `2.54×`)<br>`v1.6.0 c=128`: **`2,151.8 tok/s`** (P99 TPOT `49.98 ms`) | `128K` TTFT `19.20 → 8.47 s` (`2.27×` faster)，全档 TPOT 恒定 `5.3 ms`；`1.31M` KV 池 (`66.0 GiB/GPU`) | FlashInfer 0.7.6 + 自适应 CX8 PXB P2P + 异步 THP Engram + 零主机阻塞融合 DSpark |
| **`16 × Ascend 910C` (Atlas A3, `CANN 9.3`)** | `vllm-ascend v0.30.0-a3` / Wave-4..6 | `b1`: **`112.37 tok/s`** (W7) / **`112.31 tok/s`** (W8)<br>(`1.71×` Wave-4, `26.6×` 首版 Eager) | `c64` (`DP4/TP4`): **`2,745.9 tok/s`** (W7) / **`2,653.2 tok/s`** (W8)<br>`c64` (`DP2/TP8`): **`2,499.8`** (W7) / **`2,408.3`** (W8) | `l4k` (`c=4`): `32.9 → 43.4 → 165.5 →` **`192.4 tok/s`** (**`4.44×` vs W6**)，TTFT `3,809 → 557 ms`；`l16k` **`+21.0%`** | 原生 `MegaMoE W4A8` + `FRACTAL_NZ` + `MIX_AIC_1_2` MLA 融合 + 纯 AIV FP32 Indexer TopK-512 |
| **`8 × PPU-ZW810E` (SAIL, `TP=8`)** | Gen-0 初始基线 | `72.38 tok/s` (`2.23×`)<br>**DSpark K=5: `130.46 tok/s`** (`4.02×` 非投机) | **`623.93 tok/s`** (`c=64`, **`5.49×`**)<br>`c=32`: **`559.41 tok/s`** (**`6.01×`**) | Gen-6 `ctx4k_c32` 吞吐 `+15.2%` / TPOT `+28.0%`；`pf64k_c1` TTFT `+5.5%` | SAIL Gen-0 → Gen-6 多轮策略演化，`1344/1344` token 逐 bit 精确一致 |

---

## 二、`16 × Huawei Ascend 910C` — `DeepSeek-V4.1-Flash` 全阶段演进（PR `#160` → Wave-8）

![16× Ascend 910C DeepSeek-V4.1-Flash 全阶段演进](./charts/02_ascend_910c_wave4_to_wave8_evolution.svg)

### 2.1 同口径 `C=10` 无缓存对标 `vllm-ascend v0.30.0-a3`（`128 → 100`）

| 阶段 / 版本 | 输出吞吐中位 (`tok/s`) | 峰值吞吐 (`tok/s`) | Mean TPOT (`ms`) | 相对 `vllm-ascend` |
| :--- | :---: | :---: | :---: | :---: |
| **`vllm-ascend v0.30.0-a3`（基线）** | `279.56` | — | `33.07` | `1.00×` |
| `zstep` PR `#160`（Prefill NPUGraph） | `251.40` | — | `35.30` | `-10.1%` |
| `zstep` PR `#162`（`--spec-mixed-prefill`） | `280.87` | — | `32.94` | `+0.5%` |
| `zstep` PR `#164`（5 融合 Ascend C 算子） | `296.47` | `304.52` | `30.59` | `+6.1%` |
| `zstep` PR `#170`（P2P 安全双流重叠） | `316.19` | `323.56` | `28.81` | `+13.1%` |
| `zstep` PR `#175`（`MegaMoE W4A8` + `FlashOffloading`） | `341.07` | `345.99` | `26.30` | `+22.0%` |
| **`zstep` Wave-4（2026-12-07）** | **`397.06`** | **`407.08`** | **`22.57`** | **`+42.0%` 中位 / `+45.6%` 峰值** |

### 2.2 Wave-5 → Wave-8（`2026-12-08`, `zstep @ ed80185`, `16-Die` 在线套件）

| 档位 / 指标 | Wave-5 (`DP2/TP8`) | Wave-6 (`DP2/TP8`) | Wave-7 (`DP2/TP8`) | **Wave-8 (`DP2/TP8`)** | **Wave-8 (`DP4/TP4`)** | 核心收益 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`b1`** (`in=134, c=1`) | `99.66` | `99.79` | **`112.37`** | `112.31` | `95.98` | `DP2` 较 W6 **`+12.5%`** |
| **`c10`** (`in=134, c=10`) | `610.30` | `684.46` | **`701.91`** | `680.81` | `674.18` | 较 W4 (`397.1`) **`1.71×`** |
| **`c32`** (`in=134, c=32`) | `1,370.70` | `1,507.59` | `1,553.86` | `1,608.89` | **`1,639.16`** | 较 W4 (`782.2`) **`2.10×`** |
| **`c64`** (`in=134, c=64`) | `1,980.29` | `2,268.00` | `2,499.83` | `2,408.34` | **`2,653.20`**（W7 峰 **`2,745.90`**） | 较 W4 (`1,215.7`) **`2.26×`** |
| **`l4k`** (`in=3746, c=4`) | `32.93` | `43.37` | `165.51` | **`192.37`** | `189.21` | **较 W6 `4.44×` / W5 `5.84×`**；TTFT **`557.0 ms`** |
| **`l8k`** (`in=7451, c=2`) | — | — | `72.64` | **`84.55`** | — | 较 W7 **`+16.4%`**；TTFT `1,005.5 → 794.5 ms` |
| **`l16k`** (`in=14892, c=2`) | — | — | `47.35` | **`57.29`** | — | 较 W7 **`+21.0%`**；TTFT `1,889.7 → 1,506.7 ms` |
| **`eager:prefill`** (`mean_us`) | `1,249.2 ms` | `999.6 ms` | `243.1 ms` | **`191.8 ms`** | `195.5 ms` | 较 W7 **`-21.1%`**，较 W6 **`5.21×` faster** |

> 完整 16-Die 设备步时、Die-0 纯设备侧 `torch.npu.Event` 微基准（`indexer_topk_slots_f32` 最高 `11.41×`、`indexer_relu_wsum_bf16` 最高 `10.34×`）及被证伪机制详见 [`../../26-ascend-910c-dsv41-wave7-wave8-benchmark.md`](../../26-ascend-910c-dsv41-wave7-wave8-benchmark.md)。

---

## 三、`8 × NVIDIA RTX 6000D (SM120)` — 全模型最新实测矩阵

![8× NVIDIA RTX 6000D (SM120) 全模型最新实测矩阵](./charts/03_sm120_6000d_dsv41_and_multimodel_latest.svg)

| 模型 | 硬件与精度 | 单流交互 (`c=1`) | 高并发峰值吞吐 | 对比基线收益 |
| :--- | :--- | :---: | :---: | :--- |
| **`DeepSeek-V4.1-Flash` (476B)** | `8× 6000D TP=8` 无损 MXFP8/MXFP4 | `none`: `188.6 tok/s`<br>**`DSpark K=5`: `571.6 tok/s` (`1.75 ms`)** | `1K→512 c=128`: **`2,718.5 tok/s`**<br>`v1.6.0 512→128 c=128`: **`2,151.8 tok/s`** | 单流 **`6.19×` `vLLM 0.31.0`**；高并发 **`2.54×` / `2.49×`**；显存省 `120–144 GiB`，KV 池 `4.00×` |
| **`Hy4-flash-FP8` (267B)** | `8× 6000D TP=8` 原生 FP8 + BF16 KV | `none`: `88.9–90.3 tok/s`<br>**`DFly2 K=5`: `265.3 tok/s` (`3.77 ms`)** | `512→128 c=64`: **`1,232.5 tok/s`**<br>(`c=64` 总吞吐 `6,393.8 tok/s`) | 相对 `vLLM 0.34` 单流 **`3.94×–7.19×`**，高并发 **`+24.9%`**，Med ITL 低 **`4.31×`** |
| **`Qwen4-35B-A3B`** | `8× 6000D TP=8` BF16 + `MTP k=3` | **`324.91 tok/s`** (`2.75 ms`) | `in512_c32`: **`1,240.64 tok/s`**<br>`in2048_c8`: **`344.30 tok/s`** | `in512_c32` **`+3.10%`**，`in2048_c8` **`+5.97%`**，`0` Triton 重编译 |
| **`Qwen3.5-35B-A3B`** | `8× 6000D` / `8× 5090` `TP=8` | `none`: `380.0 tok/s`<br>**`MTP K=3`: `762.5 tok/s` (`1.31 ms`)** | `6000D` 峰值输出: **`5,877.1 tok/s`**<br>(总吞吐 `17,631.4 tok/s`) | `6000D` 较 `vLLM` 峰值 **`+80.3%`**；`5090` 全 6 档领先 **`+11.0% ~ +54.1%`** |

---

## 四、`8 × T-Head PPU-ZW810E` — 对比 PPU 官方 `vLLM` / `SGLang` 实测对标

![8× PPU-ZW810E zstep vs 官方 vLLM / SGLang 实测对标](./charts/05_ppu_zw810e_vs_vllm_sglang_20261208.svg)

### 4.1 `Qwen4-35B-A3B`（`TP=8, EP=8, MTP-3 K=3`）vs PPU 官方 `vLLM` MTP-3

在全部 **16 项**可比档位中，优化后 `zstep` 在 **15/16 项全面领先 `1.09×–1.94×`**（`0` Triton 重编译，`2,889/2,889` Verify/Decode `100%` 图命中，4 项贪心压测前后逐字符一致）：

| 档位 | PPU 官方 `vLLM` MTP-3 (`tok/s` / TPOT) | **`zstep` SAIL (`tok/s` / TPOT)** | 相对 `vLLM` |
| :--- | :---: | :---: | :---: |
| **`real_c1`** (`max=256`) | `125.8` / `7.58 ms` | **`243.5` / `3.86 ms`** | **`1.94×`** |
| **`real_c4`** (`max=256`) | `476.4` / `7.25 ms` | **`645.1` / `5.28 ms`** | **`1.35×`** |
| **`real_c8`** (`max=256`) | `591.8` / `11.56 ms` | **`1,104.8` / `6.15 ms`** | **`1.87×`** |
| **`real_c16`** (`max=256`) | `1,310.1` / `8.32 ms` | **`1,428.2` / `8.28 ms`** | **`1.09×`** |
| **`real_c32` / `real_c64`** | — | **`2,218.0` / `3,180.1`** (`12.0` / `17.2 ms`) | 无崩溃扩展至 `c=64` |
| **`in8k_c1`** (`8K→128`) | `66.1` / `11.92 ms` | **`125.4` / `6.11 ms`** | **`1.90×`** |
| **`in8k_c16` / `in8k_c32`** | `271.7` / `300.6` | **`371.5` / `402.2`** (`22.9` / `42.5 ms`) | **`1.37×` / `1.34×`** |
| **`in16k_c16`** (`16K→128`) | `147.5` / `51.82 ms` | **`203.8` / `37.62 ms`** | **`1.38×`** |
| **`in32k_c1` / `in64k_c2`** | `44.9` / `31.2` | **`69.3` / `51.9`** (`6.6` / `13.0 ms`) | **`1.54×` / `1.66×`** |
| **`in120k_c1` / `in120k_c2`** | `15.4` / `16.5` | **`28.9` / `29.2`**（总吞吐 `27.8K / 28.1K`） | **`1.88×` / `1.77×`** |

### 4.2 `DeepSeek-V4.1-Flash`（`476 GiB` MXFP4）同机 `vLLM` / `SGLang` 能力边界实证

| 引擎 | 权重 | 状态 | 实测结果与根因 |
| :--- | :--- | :---: | :--- |
| **`zstep` (Gen-5 SAIL, `DSpark K=5`)** | 完整 `476 GiB` MXFP4+FP8 | **PASS (`4/4`)** | `210 s` 启动，完整跑通 16 档流式压测（`real_c1` **`183.0`**、`real_c16` **`599.4`**、`in512_c64` **`453.6 tok/s`**） |
| **PPU 官方 `vLLM` (`vllm_sail 0.34.1`)** | 完整 `476 GiB` MXFP4+FP8 | **启动失败** | `NotImplementedError: _C::cutlass_scaled_mm has no PPU implementation`（ZW810E 无硬件 FP8 TC，不支持 `mxfp4`） |
| **PPU 官方 `SGLang v0.5.23`** | 完整 `476 GiB` MXFP4+FP8 | **FAIL (`HTTP 500`)** | 启动 `438 s` 后首请求 `TimeoutError` 崩溃退出 |
| **PPU `SGLang v0.5.21` (patched)** | 完整 `476 GiB` MXFP4+FP8 | **FAIL（乱码）** | 关闭 CUDA Graph 后 4 项均输出重复 `'iennent...'`，仅 `~0.93 tok/s` |
| **PPU `vLLM` / `SGLang v0.5.23`** | 残缺 W8A8-INT8 (`26/48` 分片) | **BLOCKED** | 主机缺失后 `22/48` 分片与 tokenizer，被门禁拦截 |

> 完整数据与 4 宫格原图详见 [`../../24-ppu-zw810e-sail-qwen4-mtp-highconc-benchmark.md`](../../24-ppu-zw810e-sail-qwen4-mtp-highconc-benchmark.md)。

---

## 五、长上下文首字延迟 (TTFT) 与交互红线 (`P99 TPOT ≤ 50 ms`) 仪表盘

![长上下文首字延迟与交互红线跨平台仪表盘](./charts/04_longctx_and_latency_slo_dashboard.svg)

- **`8 × RTX 6000D` 1K–128K 冷预填充（`c=1`, 无前缀缓存）**：`1K` `0.10 s`、`4K` `0.27 s`、`16K` `0.99 s`、`32K` `1.97 s`、`64K` `4.03 s`、`128K` **`8.47 s`**（较 `vLLM 0.31.0` `19.20 s` 快 **`2.27×`**，全档解码 TPOT 稳定在 **`5.26–5.38 ms`**）。
- **`16 × Ascend 910C` 4K–16K 冷预填充（Wave-6 → Wave-8）**：`l4k` TTFT 由 `2,873.2 ms` 压至 **`557.0 ms`**（**`5.16×` faster**）；`l8k` 由 `1,005.5 → 794.5 ms`（`-21.0%`）；`l16k` 由 `1,889.7 → 1,506.7 ms`（`-20.3%`）。
- **交互红线（`P99 TPOT ≤ 50 ms`）**：`6000D` 上 `DeepSeek-V4.1-Flash v1.6.0` 在 `c=128` 仍守住 **`49.98 ms`**（同档 `vLLM 0.31.0` 达 `129.07 ms`，超线 `2.58×`），`Hy4-flash-FP8` 在 `c=64` 守住 **`48.26 ms`**；`910C` Wave-8 `l4k` Mean TPOT **`14.44 ms`**；`810E` Gen-6 `c=32` Mean TPOT **`49.23 ms`**。

---

## 六、文件清单与权威来源

- 结构化数据：[`benchmark_summary_20261208.json`](./benchmark_summary_20261208.json)
- 矢量图表：
  - [`charts/01_dsv41_cross_hw_latest_20261208.svg`](./charts/01_dsv41_cross_hw_latest_20261208.svg)
  - [`charts/02_ascend_910c_wave4_to_wave8_evolution.svg`](./charts/02_ascend_910c_wave4_to_wave8_evolution.svg)
  - [`charts/03_sm120_6000d_dsv41_and_multimodel_latest.svg`](./charts/03_sm120_6000d_dsv41_and_multimodel_latest.svg)
  - [`charts/04_longctx_and_latency_slo_dashboard.svg`](./charts/04_longctx_and_latency_slo_dashboard.svg)
  - [`charts/05_ppu_zw810e_vs_vllm_sglang_20261208.svg`](./charts/05_ppu_zw810e_vs_vllm_sglang_20261208.svg)
- 分项归档（`zstep` 文档目录）：
  - [`../../26-ascend-910c-dsv41-wave7-wave8-benchmark.md`](../../26-ascend-910c-dsv41-wave7-wave8-benchmark.md)
  - [`../../27-ascend-910c-qwen38-flash-next-benchmark.md`](../../27-ascend-910c-qwen38-flash-next-benchmark.md)
  - [`../../23-ascend-910c-dsv41-vllm-ascend-benchmark.md`](../../23-ascend-910c-dsv41-vllm-ascend-benchmark.md)
  - [`../../24-ppu-zw810e-sail-qwen4-mtp-highconc-benchmark.md`](../../24-ppu-zw810e-sail-qwen4-mtp-highconc-benchmark.md)
  - [`../../14-ppu-zw810e-sail-dsv41-benchmark.md`](../../14-ppu-zw810e-sail-dsv41-benchmark.md)
  - [`../../25-vllm-bench-serve-dsv41-v160-6000d-benchmark.md`](../../25-vllm-bench-serve-dsv41-v160-6000d-benchmark.md)
  - [`../../22-vllm-bench-serve-hy4-flash-6000d-benchmark.md`](../../22-vllm-bench-serve-hy4-flash-6000d-benchmark.md)
  - [`../../benchmark.md`](../../benchmark.md) · [`../README.md`](../README.md)
