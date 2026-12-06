# 23 — `16 × Huawei Ascend 910C` 在线服务与多场景评测报告（`DeepSeek-V4.1-Flash` vs `vllm-ascend`）

- **评测日期**：`2026-12-06`
- **代码基线**：`zstep` `main` @ `1430835`（PR `#136`–`#175`：原生 Atlas A3 主干 + `DSpark` 3 层 `MegaMoE W4A8` 位拆解偏移代数消去、`dsv41_swa_mla_kv_gather` 融合核、`HostDramKvTier` 跨请求 DRAM 前缀缓存、`19.2×` `FlashOffloading` 卸载引擎、全路径 MTE2 一致 4 槽 `HCCS P2P` 集合通信与多档 `NPUGraph`）
- **对标基线**：`vllm-ascend`（`v0.30.0-a3` Atlas A3 基线）
- **硬件与软件栈**：`16 × Huawei Ascend 910C Dies`（8 张双 Die 910C 卡，`20 AIC + 40 AIV / Die`，`61.27 GiB` HBM/Die，HCCS 全互联 P2P，`CANN 9.3.0-beta.1`）
- **模型与并行配置**：`deepseek-ai/DeepSeek-V4.1-Flash`（`476 GiB` 官方 MXFP 权重，`DP=2 / TP=8` Attention + `EP=16` MoE + `K=4` `DSpark` 3 层 MTP 投机解码；可选 `DP=4 / TP=4 / EP=16`）
- **原始结构化数据归档**：[`docs/benchmarks/ascend_910c_dsv41_vs_vllm_ascend_20261206.json`](benchmarks/ascend_910c_dsv41_vs_vllm_ascend_20261206.json)
- **四宫格矢量对比图**：[`docs/benchmarks/ascend_910c_dsv41_vs_vllm_ascend_20261206.svg`](benchmarks/ascend_910c_dsv41_vs_vllm_ascend_20261206.svg)

---

## 1. 四宫格全景对比图

![zstep vs vllm-ascend on 16x Huawei Ascend 910C](benchmarks/ascend_910c_dsv41_vs_vllm_ascend_20261206.svg)

---

## 2. 同口径 `3×256` 无缓存服务演化对标（`C=10`, `128-in / 100-out`, `--no-enable-prefix-caching`, `K=4`）

| 阶段 / 引擎版本 | 3 轮中位 Mean TPOT (`ms`) | 单轮最优 TPOT (`ms`) | 3 轮中位输出吞吐 (`tok/s`) | 单轮峰值吞吐 (`tok/s`) | 每 Die 空闲 HBM (`GiB`) | 相对 `vllm-ascend` 收益 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`vllm-ascend` (`v0.30.0-a3`)** | `33.07` | — | `279.56` | — | — | `1.00×` 基准 |
| `zstep` PR `#160`（Prefill `NPUGraph`） | `35.30` | — | `251.40` | — | — | `-10.07%` 吞吐 |
| `zstep` PR `#162`（`--spec-mixed-prefill` 双区混跑图） | `32.94` | `32.79` (P50) | `280.87` | — | — | **`+0.47%` 吞吐 / `-0.39%` TPOT**（`0` Eager 步） |
| `zstep` PR `#164`（5 个融合 Ascend C 算子 + SWA 修正） | `30.59` | `29.79` | `296.47` | `304.52` | `6.59 / 61.27` | **`+6.05%` 吞吐 / `-7.50%` TPOT** |
| `zstep` PR `#166`（全路径 4 槽 `HCCS P2P` + `vb=5`） | `29.63` | `28.87` | `305.32` | `315.06` | `6.38 / 61.27` | **`+9.21%` 中位 / `+12.70%` 峰值吞吐** |
| `zstep` PR `#170`（P2P 安全 `_aux_stream` 重叠 + `tier=256`） | `28.81` | `27.99` | `316.19` | `323.56` | `6.66 / 61.27` | **`+13.10%` 中位 / `+15.74%` 峰值吞吐**（TPOT `-12.88%`） |
| `zstep` PR `#172`（原生 `MegaMoE W4A8` + `DSpark` 快路径） | `26.75` | `26.44` | `338.34` | `341.49` | `20.81 / 61.27` | `+21.03%` 中位 / `+22.15%` 峰值吞吐，TPOT `-19.11%`，整机省 `+226.4 GiB` HBM |
| **`zstep` PR `#175`（`DSpark W4A8` + 融合 `swa_mla_kv_gather` + `HostDramKvTier` + `FlashOffloading`）** | **`26.30`** | **`26.05`** | **`341.07`** | **`345.99`** | **`21.92 / 61.27`** | **`+22.00%` 中位 / `+23.76%` 峰值吞吐，TPOT `-20.47%`（峰值 `-21.23%`），整机省 `+244.2 GiB` HBM** |

---

## 3. 全并发档位扩展（`B=1` 单流交互 → `4K` 长上下文 → `B=384` 批处理吞吐）

| 负载档位 | 配置模式 | 输出吞吐 (`tok/s`) | 延迟指标 | 说明 |
| :--- | :--- | :---: | :---: | :--- |
| **`B=1` 初始基线（PR `#136`）** | `TP8×EP2` MXFP4 Eager | `4.22` | TPOT `237.1 ms` | 首版真权重 E2E 打通 |
| **`B=1` 单流交互（PR `#157/#160`）** | `DP2/TP8/EP16` + `DSpark` + Prefill 图 | **`42.83`** | **TPOT `23.35 ms` / TTFT `109.7 ms`** | 单流 **`10.15×`** 跃迁；Prefill 图较 Eager 快 **`3.17×`** |
| **`B=4` 在线并发（PR `#160`）** | `DP4/TP4/EP16` (`K=3`) | **`142.50`** | TTFT `130.6 ms` | DP 均衡 `SlotPool` |
| **`B=16` 在线并发（PR `#160`）** | `DP2/TP8/EP16` (`K=4`) | **`375.60`** | TPOT `34.63 ms` | 100% `NPUGraph` 命中 |
| **`B=32` 在线并发（PR `#160`）** | `DP2/TP8/EP16` (`K=5`) | **`584.30`** | TPOT `42.58 ms` | 零 Eager 回退 |
| **`B=64` 高并发服务（PR `#160`）** | `DP4/TP4/EP16` (`K=3`) | **`856.80`** | P50 TPOT `53.90 ms` / TTFT `1,646.6 ms` | P99 ITL `397.9 ms` |
| **`B=384` 大批吞吐（PR `#139`）** | `DP2×TP8 + EP16` (`spec=none`) | **`1,059.10` E2E / `1,319.60` 稳态解码** | — | **`384/384` 序列隔离精确通过** |
| **`4,210` tok 长上下文（PR `#157/#160`）** | `tier=8192 NPUGraph` | — | **TPOT `28.68 ms`** | 较 `96–114 ms` Eager 提速 **`~3.66×`** |
| **`HostDramKvTier` 跨请求缓存（PR `#175`）** | `20` HBM 页 + `128` DRAM 块（`DP=2`） | — | **预填充 `460.1 → 267.2 ms` (`1.72×`)** | `26` 页驱逐重载 **100% 逐 bit 精确一致**；`int8` 编码省 `1.99×` |
| **`FlashOffloading` 3K 大海捞针（PR `#175`）** | `12` 热页（`1,536` tok）< `2,985` tok | `DP=2` 并发 `5,970` tok `2.46 s` E2E | `dirty_evictions_d2h = 0` | 仅卸载 `320 KiB/页`（缩小 **`19.2×`**），**100% 三针召回** |
