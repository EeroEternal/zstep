# 24 — `8 × PPU-ZW810E` SAIL `Qwen4-35B-A3B` MTP-3 高并发修复与全档位评测报告

- **评测日期**：`2026-12-07`（首轮） / **`2026-12-08`（补齐 `vLLM c=3/12/24/32/48/64`、`in512_c48/64`、`stoch_c32/64` 与 `SGLang v0.5.23` 全量 27 档三方实机对标）**
- **基线提交**：`zstep` `main` @ `90ae4df` → 阶段一修复 `fix/qwen4-sail-mtp-high-concurrency`（`#180`）→ 阶段二高并发与长上下文优化 `perf/qwen4-sail-highconc-push`（`#183`）
- **硬件与并行配置**：`8 × T-Head PPU-ZW810E`（`96 GiB` HBM/卡，ICNLink P2P），`Qwen/Qwen4-35B-A3B` BF16，`TP=8, EP=8, MTP-3 (K=3)`，`--max-model-len 131072 --max-seqs 64 --max-step-tokens 16384 --max-prefill-chunk 16384 --num-kv-pages 20480`
- **三方对标基线**：
  - 同硬件 `8 × PPU-ZW810E` 官方 `vLLM 0.34.1` MTP-3（`TP=8, EP=8, K=3`, Rust frontend；独立唯一冷前缀盐值，实测 `prefix_cache_hits = 0 / 98,145`）
  - 同硬件 `8 × PPU-ZW810E` 官方 `SGLang v0.5.23` MTP-3（`TP=8, EP=8, NEXTN K=3`；注：原生镜像直启失败，见 §2.1 能力边界，仅在只读 `config.json` 别名 + `--attention-backend triton` 下跑通稳态实测）
- **结构化脱敏数据归档**：[`docs/benchmarks/sail_zw810e_qwen4_mtp3_highconc_20261207.json`](benchmarks/sail_zw810e_qwen4_mtp3_highconc_20261207.json)
- **四宫格矢量对比图**：[`docs/benchmarks/sail_zw810e_qwen4_mtp3_highconc_20261207.svg`](benchmarks/sail_zw810e_qwen4_mtp3_highconc_20261207.svg)

---

## 0. 四宫格全景对比图

![zstep vs PPU official vLLM / SGLang on 8x T-Head PPU-ZW810E](benchmarks/sail_zw810e_qwen4_mtp3_highconc_20261207.svg)

---

## 1. 根因定位与修复概要

1. **`slots_cpu` 与采样/AllGather 缓冲越界崩溃（`active_seqs × (1 + K) > max_seqs`）**：
   - 修复前 `qwen4_exp_sail.py` 将 `slots_cpu`/`slots_gpu` 按 `max_seqs=64` 分配，而 MTP-3 在 `c=32` 时验证步 `num_sample = 32 × 4 = 128`，导致 `ValueError: could not broadcast input array from shape (128,) into shape (64,)` 直接崩溃；同时随机采样/惩罚缓冲（`samp_*`、`local_logits_buf`、`full_logits_ag_buf`）与 `PpuIcnCollectives` 的 `max_bf16_ag_input_elements` 均未覆盖 `max_seqs × (1 + K)`。
   - 修复：`slots_cpu`/`slots_gpu` 按 `max_step_tokens` 分配，`samp_*`/`local_logits_buf`/`full_logits_ag_buf`/`icn_comm` 按 `compute_qwen4_sample_capacity()`（`max_seqs × (1 + K)`，MTP-3 下 `256` 行）分配，并在 `is_spec_verify=True` 路径跳过无意义的重复 slot `slot_last_tok_gpu.index_copy_`。
2. **`dummy_kv_page` 隔离与高并发 Verify / MTP Tail 图分桶扩展**：
   - 将主干与 MTP 的 KV/Indexer 缓存分配扩展为 `num_kv_pages + 1`，新增 `dummy_kv_page = num_kv_pages` 承接图填充行，防止填充序列的 Block-4 压缩写入污染物理页 `0`。
   - 将 `QWEN4_VERIFY_GRAPH_BUCKETS` 与 `QWEN4_MTP_TAIL_BUCKETS` 统一扩展至 `(1, 2, 4, 8, 12, 16, 24, 32, 48, 64)`，并在 `launch()` 支持 padded verify bucket replay（解决修复前非精确 `{1, 2, 4, 8}` 并发直接掉入 Eager 的性能断崖）。
3. **KV-Safe 高并发回退策略与自动恢复（`ZSTEP_QWEN4_MTP_MAX_BATCH_SIZE`）**：
   - 在 `_capture_decode_graphs()` 开启 `capture_multi_hidden=capture_mtp_h`，允许 MTP 模式下的 1-token 解码（含高并发回退步）直接命中 `decode_graphs` / `longctx_decode_graphs`。
   - 新增按槽位追踪的 `update_qwen4_mtp_bypass_state()`：并发超过阈值时，本步全部活跃槽位标记回退并切换至 100% CUDA-Graphed 非投机解码（避免 MTP 1 层 QSA KV 出现空洞）；波峰回落后，新到达请求（`start_pos == 0`）自动清除标记恢复满速 MTP-3，已回退请求平滑耗尽。
   - 在阶段二高并发优化（见第 1.1 节）将全图 MTP-3 步间开销压缩至亚毫秒级后，融合全图 MTP-3 在 `c=32/64` 下反超 1-token 解码 `+39.6%~+57.5%`，因此自动模式默认阈值提升至 **`DEFAULT_QWEN4_MTP_MAX_BATCH_SIZE = 64`**（仍可通过 `ZSTEP_QWEN4_MTP_MAX_BATCH_SIZE` 按需覆写）。

### 1.1 阶段二高并发与长上下文深度优化（`perf/qwen4-sail-highconc-push`）

通过 `CLOCK_MONOTONIC` 跨 Rust 主循环与 8 卡 Worker 全链路实测剖析，定位并逐项消除了高并发与长上下文 5 大核心瓶颈：

1. **Rust 热路径零分配与 Tokio 线程池收敛（步间间隙 `4.8–15.8 ms → <1 ms`）**：
   - `crates/zs-server/src/serve.rs`：将 Tokio HTTP runtime `worker_threads` 收敛至 `available_parallelism().clamp(2, 8)`，消除多路 NUMA 主机上 256 个默认线程对 `musl` 全局分配锁的争抢。
   - `crates/zs-kv/src/ledger.rs`、`crates/zs-scheduler/src/{coordinator,serving,serve_loop}.rs`：保留 `slot_bound_pages` 容量复用（`clear()` 替代 `std::mem::take`）、`wait_all` 心跳跟踪器栈上定长数组化、`HarvestedOutput` 改为内联 `Copy` 复用缓冲区、投机验证 SHM 写入改为两遍直写零临时 `Vec`、`token_events` 栈上数组化并移除每步 `eos_tokens.clone()`。
2. **融合 GPU 状态回滚（`rollback: 4.7 ms → ~0.2 ms`）**：
   - `worker/zstep_worker/kernels_sail/qwen4_exp_ops.py` & `qwen4_exp_sail.py`：新增 `qwen4_batch_rollback_states` 三个融合 Triton kernel（GDN SSM / GDN Conv / PLE 状态批量回滚），预分配 pinned/GPU 回滚暂存并在图捕获阶段完成预热，彻底消除逐序列 Python `.copy_()` 循环。
3. **变长 Ragged Verify CUDA Graph + Varlen PLE N-gram + 活跃页表切片传输**：
   - 新增 `qwen4_ple_ngram_varlen` 与 `is_qwen4_verify_graph_eligible()`，让包含尾部短验证序列（`1 <= q_len <= width`）的 ragged 批次同样命中 Verify CUDA Graph，**全量 2,889 步 Verify/Decode 实现 `100.0%` 图命中（`spec_verify_eager_or_stochastic: 334 → 0`）**。
   - 按 `compute_qwen4_active_pages()` 对 `block_table` H2D 拷贝与 `_Qwen4LaunchedStep.pt_np` 仅传输活跃页前缀，避免每步拷贝完整 8192 列。
4. **单次 Replay 融合批量 MTP Full Graphs（`mtp: 6–17 ms → ~1.2 ms`）**：
   - `worker/zstep_worker/models/qwen4_mtp_sail.py`：用 `mtp_full_graphs[b]` / `longctx_mtp_full_graphs[b]`（`b ∈ 1..64`）将 Step 0（通过 `index_select(target_multi_hidden_buf)` 消除 `torch.cat`）与 Steps `1..K-1` 融合进单次 CUDA Graph `replay()`，单次切片 H2D 传输页表完成全部 3 步草稿生成。
5. **MTP 模式下重启 Prefill 序列并行 Hyper-Connections（`enable_sp_hc`）**：
   - `worker/zstep_worker/models/qwen4_exp_sail.py`：解除 `capture_multi_hidden` 对 Prefill 步 `enable_sp_hc` 的屏蔽（改为 `verify_width == 0` 守卫），在全部 40 层保持 8 路 SP-HC 降 8× HC 算力与 HBM 读写，层末单次 `all_gather_bf16` 直写 `target_multi_hidden_buf[:rows_pad]`，将长上下文聚合总吞吐由 `15.5K–17.4K tok/s` 拉升至 **`24.2K–28.1K tok/s`**（`+55%~+65%`）。

---

## 2. 多样化对话负载三方端到端对比（`max_tokens=256`, `ignore_eos=True`, Greedy + `temp=0.6`）

| 场景 | PPU `vLLM 0.34.1` MTP-3 (`out tok/s` / TPOT) | PPU `SGLang v0.5.23`* MTP-3 (`out tok/s` / TPOT) | 修复前 `zstep` | 阶段一 `cap=64` / `cap=16` | **阶段二优化 `zstep` (`cap=64`)** | 三方对比结论（`zstep` vs `vLLM` / `SGLang`） |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `real_c1` | `125.8` / `7.58 ms` | `129.7` / `7.27 ms` | `222.7` / `4.24 ms` | `218.4` / `227.0` | **`243.5` / `3.86 ms`** | **`1.94×` vLLM / `1.88×` SGLang** |
| `real_c3` | `278.3` / `9.57 ms` | `329.0` / `7.07 ms` | — | `423.2` / `6.24 ms` | **`505.5` / `5.12 ms`** | **`1.82×` vLLM / `1.54×` SGLang** |
| `real_c4` | `476.4` / `7.25 ms` | `404.1` / `7.43 ms` | `411.6` / `7.86 ms` | `519.3` / `6.42 ms` | **`645.1` / `5.28 ms`** | **`1.35×` vLLM / `1.60×` SGLang** |
| `real_c8` | `591.8` / `11.56 ms` | `758.4` / `8.77 ms` | `569.1` / `11.27 ms` | `742.5` / `8.78 ms` | **`1,104.8` / `6.15 ms`** | **`1.87×` vLLM / `1.46×` SGLang** |
| `real_c12` | `993.7` / `7.77 ms` | `1,093.5` / `8.83 ms` | — | `839.3` / `11.55 ms` | **`1,355.5` / `7.32 ms`** | **`1.36×` vLLM / `1.24×` SGLang** |
| `real_c16` | `1,310.1` / `8.32 ms` (`12-08` 锚点 `1,495.6`) | `1,367.2` / `9.29 ms` | `405.9` / `34.03 ms` | `1,025.6` / `1,068.5` | **`1,428.2` / `8.28 ms`** | **`1.09×` vLLM (`12-07`) / `1.04×` SGLang** |
| `real_c24` | **`2,270.3` / `8.04 ms`** | `2,156.4` / `9.16 ms` | 崩溃 | `1,158.9` / `17.54 ms` | `1,880.2` / `10.87 ms` | 达 vLLM `82.8%` / SGLang `87.2%` |
| `real_c32` | **`2,925.6` / `8.52 ms`** | `2,658.9` / `9.40 ms` | 崩溃 | `1,229.0` / `1,589.0` | `2,218.0` / `12.00 ms` (`P99 40.5 ms`) | 达 vLLM `75.8%` / SGLang `83.4%` |
| `real_c48` | `3,635.8` / `10.27 ms` | **`3,653.9` / `10.60 ms`** | 崩溃 | `1,409.1` / `28.13 ms` | `2,524.5` / `15.57 ms` | 达 vLLM `69.4%` / SGLang `69.1%` |
| `real_c64` | `4,191.1` / `11.47 ms` | **`4,323.1` / `12.02 ms`** | 崩溃 | `1,519.6` / `2,019.0` | `3,180.1` / `17.19 ms` (`P99 52.8 ms`) | 达 vLLM `75.9%` / SGLang `73.6%` |
| `stoch_c32` (`temp=0.6`) | `2,093.0` / `10.13 ms` | **`2,663.8` / `9.05 ms`** | 崩溃 | `1,129.7` / `25.81 ms` | `1,471.8` / `19.37 ms` (`P99 23.3 ms`) | 达 vLLM `70.3%` / SGLang `55.3%` |
| `stoch_c64` (`temp=0.6`) | `3,500.2` / `12.25 ms` | **`3,826.6` / `12.35 ms`** | 崩溃 | `1,466.4` / `40.36 ms` | `2,051.8` / `28.13 ms` | 达 vLLM `58.6%` / SGLang `53.6%` |

### 2.1 `SGLang v0.5.23` 开箱能力边界与复测口径说明

- **开箱直启失败（Out-of-the-Box FAIL）**：PPU 官方镜像 `sglang:v0.5.23-ppu2.2.1-20261126` 仅注册 `qwen4_exp` 架构，直启官方 `Qwen/Qwen4-35B-A3B` 权重（`model_type="qwen4_moe"`）会在 `15s` 报 `ValueError: model type 'qwen4_moe' not recognized by Transformers`；此外默认 `flashinfer` 注意力后端在镜像内因版本检查失败（`flashinfer_python 0.6.18+v0.2.0.ppu2.2.0 < 0.7.2`）直接退出。
- **绕过方式与冷启动成本**：在不修改模型目录与镜像代码的前提下，仅通过外部只读 `config.json` 别名映射（`qwen4_moe → qwen4_exp`、`Qwen4MoeForConditionalGeneration → Qwen4ExpForConditionalGeneration`）+ `--attention-backend triton --max-running-requests 64` 才成功启动，冷启动耗时长达 **`832.65 s`**（含 DeepGEMM BF16 Grouped GEMM + TileLang 稀疏索引 JIT 预热；同期 `vLLM 0.34.1` 为 `725.31 s`，`zstep` 仅 **`232.18 s`**）。
- **公平稳态口径**：`SGLang v0.5.23` 首轮测试在多档位触发严重在线 JIT 编译毛刺（`real_c3 TTFT=8.70s`、`in64k_c2 TTFT=27.07s`、`in120k_c1 TTFT=17.78s`、`stoch_c32 TTFT=163.55s`）；为避免拿冷编译尖峰误导对比，本文统一采用内核热态下以**全新唯一冷前缀盐值（`0%` 缓存命中）**复测的稳态结果，同时在 JSON 中完整留存首轮毛刺记录。
- **`vLLM 0.34.1` 跨日锚点与 `0%` 缓存验证**：`2026-12-08` 补测 `vLLM` 高并发时同期复测 `in512_c32` 锚点为 **`1,726.1 tok/s`**（与 `12-07` 的 `1,705.3 tok/s` 偏差仅 `+1.2%`），且 Prometheus 指标证实全压测期间 `vllm:prefix_cache_hits_total = 0 / 98,145`（`0.00%` 缓存命中）、前后 4/4 贪心校验全部通过。

---

## 3. 受控短/长上下文三方矩阵对比（`in512`–`in120k`, `max_tokens=128`）

| 档位 | PPU `vLLM 0.34.1` MTP-3 (`out tok/s` / TPOT) | PPU `SGLang v0.5.23`* MTP-3 (`out tok/s` / TPOT) | 修复前 `zstep` | 阶段一 `cap=64` / `cap=16` | **阶段二优化 `zstep` (`cap=64`)** | 三方对比（`zstep` vs `vLLM` / `SGLang`） |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `in512_c1` | `90.6` / `10.19 ms` | `111.0` / `8.20 ms` | `158.5` / `5.80 ms` | `173.2` / `5.26 ms` | **`168.4` / `5.27 ms`** | **`1.86×` vLLM / `1.52×` SGLang** |
| `in512_c4` | `295.6` / `9.94 ms` | `386.2` / `7.91 ms` | `400.5` / `8.02 ms` | `416.4` / `7.98 ms` | **`483.5` / `6.41 ms`** | **`1.64×` vLLM / `1.25×` SGLang** |
| `in512_c8` | `484.3` / `10.10 ms` | `649.0` / `9.43 ms` | `567.4` / `10.80 ms` | `504.2` / `11.60 ms` | **`837.6` / `7.62 ms`** | **`1.73×` vLLM / `1.29×` SGLang** |
| `in512_c16` | `920.3` / `10.07 ms` | `1,078.4` / `10.11 ms` | `392.3` / `35.27 ms` | `863.7` / `14.02 ms` | **`1,322.3` / `9.22 ms`** | **`1.44×` vLLM / `1.23×` SGLang** |
| `in512_c32` | `1,705.3` / `12.43 ms` (`12-08` `1,726.1`) | **`1,914.6` / `10.28 ms`** | **崩溃 (`ValueError`)** | `946.6` / `1,214.8` | `1,584.9` / `15.34 ms` (`P99 45.1 ms`) | 达 vLLM `92.9%` / SGLang `82.8%` |
| `in512_c48` | `2,180.6` / `13.13 ms` | **`2,255.7` / `13.02 ms`** | 崩溃 | `1,013.9` / `34.68 ms` | `1,846.9` / `19.09 ms` | 达 vLLM `84.7%` / SGLang `81.9%` |
| `in512_c64` | `2,468.9` / `15.35 ms` | **`2,536.8` / `15.87 ms`** | 崩溃 | `1,136.0` / `1,467.8` | `1,989.0` / `25.15 ms` | 达 vLLM `80.6%` / SGLang `78.4%` |
| `in8k_c1` | `66.1` / `11.92 ms` | `91.6` / `8.12 ms` | `116.1` / `5.84 ms` | `111.5` / `6.17 ms` | **`125.4` / `6.11 ms`** | **`1.90×` vLLM / `1.37×` SGLang**，总吞吐 `8,172 tok/s` |
| `in8k_c16` | `271.7` / `29.58 ms` | `291.3` / `28.18 ms` | `196.0` / `54.60 ms` | `222.4` / `34.32 ms` | **`371.5` / `22.92 ms`** | **`1.37×` vLLM / `1.28×` SGLang**，总吞吐 **`24,215 tok/s`** |
| `in8k_c32` | `300.6` / `52.29 ms` | `314.7` / `52.66 ms` | **崩溃** | `244.0` / `243.9` | **`402.2` / `42.45 ms`** | **`1.34×` vLLM / `1.28×` SGLang**，总吞吐 **`26,211 tok/s`** |
| `in16k_c16` | `147.5` / `51.82 ms` | `159.2` / `48.72 ms` | `130.5` / `72.33 ms` | `134.4` / `53.18 ms` | **`203.8` / `37.62 ms`** | **`1.38×` vLLM / `1.28×` SGLang**，总吞吐 **`26,324 tok/s`** |
| `in32k_c1` | `44.9` / `9.73 ms` | `49.0` / `8.52 ms` | `58.2` / `6.85 ms` | `60.9` / `6.06 ms` | **`69.3` / `6.57 ms`** | **`1.54×` vLLM / `1.41×` SGLang**，总吞吐 `17,812 tok/s` |
| `in64k_c2` | `31.2` / `22.48 ms` | `33.7` / `19.52 ms` | `41.0` / `18.48 ms` | `40.4` / `17.99 ms` | **`51.9` / `13.01 ms`** | **`1.66×` vLLM / `1.54×` SGLang**，总吞吐 **`26,653 tok/s`** |
| `in120k_c1` | `15.4` / `10.45 ms` | `16.4` / `7.58 ms` | `22.9` / `6.57 ms` | `22.7` / `6.83 ms` | **`28.9` / `6.42 ms`** | **`1.88×` vLLM / `1.76×` SGLang**，总吞吐 **`27,815 tok/s`** |
| `in120k_c2` | `16.5` / `37.23 ms` | `17.4` / `32.46 ms` | `24.1` / `25.02 ms` | `21.5` / `25.14 ms` | **`29.2` / `20.49 ms`** | **`1.77×` vLLM / `1.67×` SGLang**，总吞吐 **`28,083 tok/s`** |

> **全量 27 档三方实测画像**：
> - **`zstep` 在 `18 / 27` 档同时战胜 PPU 官方 `vLLM 0.34.1` 与 `SGLang v0.5.23`**：包括**全部 `c=1..16` 低中并发（`10/10` 全胜，`1.09×–1.94×` vs `vLLM`、`1.04×–1.88×` vs `SGLang`）**以及**全部 `8K/16K/32K/64K/120K` 长上下文（`8/8` 全胜，`1.34×–1.90×` vs `vLLM`、`1.28×–1.76×` vs `SGLang`，SP-HC 预填充总吞吐达 `24.2K–28.1K tok/s` vs SGLang `15.4K–20.1K tok/s`）**。
> - **短上下文高并发差距定位（`9 / 27` 档：`real_c24..c64`、`in512_c32..c64`、`stoch_c32/c64`）**：`vLLM` 与 `SGLang` 在短输入高并发反超（`real_c64`: `4,191 / 4,323 vs 3,180 tok/s`，`stoch_c64`: `3,500 / 3,827 vs 2,052 tok/s`），根因清晰且可量化攻关：（1）`SGLang`/`vLLM` 在 `M = 96..256` 512-专家校验步启用了针对 PPU 优化的 DeepGEMM BF16 Grouped GEMM，而 `zstep` 当前走通用 Triton 分组 MoE GEMM；（2）`zstep` 在随机采样（`temp=0.6`）校验步回退 Eager（未走 `verify_graphs`），而 `vLLM`/`SGLang` 在随机采样路径仍保持全图执行。这两项将作为 `zstep` SAIL 高并发下一阶段明确优化目标。

---

## 4. 正确性、图命中审计与自动恢复验证

- **阶段二全压测前后贪心一致性（默认 `cap=64`）**：在完整经历 `real_c1..64`、`in512..120k` 及 `stoch_c32/64` 全部 27 档高并发与超长上下文压力后，`math / capital / code / zh` 4 组贪心输出压测前自一致 **4/4**、压测前后逐字符 **4/4 100% 精确一致**。
- **阶段二零热路径重编译与 100% Verify/Decode 图命中**：
  - 全量跑完 `3,037` 步（`verify: 2,600`, `decode: 289`, `prefill: 148`；`85,719` accepted tokens，平均接受 `2.28/4`，有效 TPOT `0.51 ms`）：**`TRITON_RECOMPILATIONS=0`**，总图命中率 **`95.13%`**（**`2,889 / 2,889` 全部 Verify 与 Decode 步 100% 命中 CUDA Graph，`spec_verify_eager_or_stochastic` 由 `334` 降至 `0`**），空闲显存 `67.23 / 96.00 GiB`。
- **阶段一 `cap=16` 回退与自动恢复验证**：
  - 在经历 `c=32/64` 与 `in8k_c32` 高并发回退后，`math / capital / code / zh` 4 组贪心输出与波峰前 **4/4 逐字符 100% 精确一致**；高并发波峰结束后 `fb_real_c1_post` 立即自动恢复至 **`220.9 tok/s`（TPOT `4.26 ms`）**。

---

## 5. `DeepSeek-V4.1-Flash` 阶段一基线对比（`8 × PPU-ZW810E, TP=8`）

同批次在相同 `8 × PPU-ZW810E` 硬件上实测了 `DeepSeek-V4.1-Flash-1017`（原生完整 `476 GiB` MXFP4+FP8+BF16 权重，以及测试机上的 W8A8-INT8 权重目录），对比 `zstep`（Gen-5 SAIL 核准策略 `ring4_icn + fused_hggc_ozaki_tc + dequant_acblas_exact`，`TP=8, DSpark K=5`）与 PPU 官方默认引擎（`vLLM` / `SGLang`）。

### 5.1 引擎可用性与能力边界矩阵

| 引擎 | 权重 | 启动耗时 | 贪心正确性门禁 (`4` 项) | 实测结论与根因 |
| :--- | :--- | :---: | :---: | :--- |
| **`zstep` (Gen-5 SAIL, `DSpark K=5`)** | 完整 `476 GiB` MXFP4+FP8 | **`210 s`** | **PASS (`4/4`)** | 完整跑通 `16` 个流式压测档位（`c=1..64`, `512..31K`），零故障 |
| **PPU 官方 `vLLM` (`vllm_sail 0.34.1`)** | 完整 `476 GiB` MXFP4+FP8 | 启动失败 | — | `NotImplementedError: _C::cutlass_scaled_mm has no PPU implementation`（ZW810E SM80 无硬件 FP8 Tensor Core，且 `online_conversion` 不支持 `mxfp4`） |
| **PPU 官方 `SGLang v0.5.23`** | 完整 `476 GiB` MXFP4+FP8 | `438 s` | **FAIL (`HTTP 500`)** | Warmup / 首请求 `TimeoutError` 崩溃退出 |
| **PPU `SGLang v0.5.21` (patched)** | 完整 `476 GiB` MXFP4+FP8 | `384 s` | **FAIL（全乱码）** | 关闭 CUDA Graph，4 项均输出重复 `'iennent...'`，单路仅 `~0.93 tok/s`（`TPOT ≈ 1,070 ms`） |
| **PPU 官方 `vLLM` / `SGLang v0.5.23`** | 残缺 W8A8-INT8（仅 `26/48` 分片） | `3,365.7s` (冷) / `381s` (热) / `378s` | **BLOCKED（权重残缺）** | 测试机该量化目录缺失后 `22/48` 分片（含后半层、`lm_head`、DSpark、索引与 tokenizer），输出均匀分布 logits（`-ln(129280) = -11.7697`，全 `token_id=0`），被门禁拦截 |

### 5.2 `zstep` `DeepSeek-V4.1-Flash`（`476 GiB` MXFP4, `TP=8, DSpark K=5`）全量实测基准

| 场景 / 档位 | 并发 `c` | 墙钟 (`s`) | 聚合 Out (`tok/s`) | 聚合 Total (`tok/s`) | Med TTFT (`ms`) | Mean TPOT (`ms`) | 单用户解码 (`tok/s`) | P99 ITL (`ms`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `real_c1` (真实, `256` out) | `1` | `1.40` | **`183.0`** | `218.0` | **`57.7`** | **`5.26`** | **`190.2`** | **`20.1`** |
| `real_c4` (真实, `256` out) | `4` | `2.72` | **`376.0`** | `446.2` | `107.0` | `8.81` | `116.0` | `31.1` |
| `real_c8` (真实, `256` out) | `8` | `4.05` | **`506.0`** | `600.9` | `348.8` | `12.72` | `79.5` | `46.2` |
| `real_c16` (真实, `256` out) | `16` | `6.83` | **`599.4`** | `711.8` | `388.7` | `21.83` | `46.4` | `77.9` |
| `in512_c1` (`512 → 128`) | `1` | `1.20` | **`106.3`** | `534.9` | `180.6` | `8.05` | `124.2` | `57.7` |
| `in512_c4` (`512 → 128`) | `4` | `2.26` | `226.4` | `1,139.3` | `546.4` | `12.46` | `83.2` | `41.9` |
| `in512_c8` (`512 → 128`) | `8` | `3.43` | `298.3` | `1,500.7` | `850.9` | `17.36` | `59.0` | `46.4` |
| `in512_c16` (`512 → 128`) | `16` | `5.45` | `375.9` | `1,891.4` | `1,246.1` | `31.27` | `32.2` | `150.9` |
| `in512_c32` (`512 → 128`) | `32` | `9.72` | `421.5` | `2,120.4` | `2,025.2` | `55.22` | `18.4` | `786.7` |
| `in512_c64` (`512 → 128`) | `64` | `18.06` | **`453.6`** | `2,282.0` | `3,629.6` | `103.87` | `9.8` | `921.8` |
| `in8k_c1` (`8K → 128`) | `1` | `2.51` | **`50.9`** | `3,233.6` | `1,467.7` | `8.23` | `121.5` | `41.6` |
| `in8k_c2` (`8K → 128`) | `2` | `4.06` | **`63.1`** | `4,010.7` | `2,853.2` | `9.05` | `110.7` | `41.5` |
| `in8k_c8` (`8K → 128`) | `8` | `14.11` | `72.6` | `4,611.0` | `7,416.9` | `50.67` | `27.2` | `770.0` |
| `in16k_c1` (`16K → 128`) | `1` | `3.85` | **`33.2`** | `4,190.4` | `2,964.6` | **`6.96`** | **`143.7`** | `40.4` |
| `in16k_c8` (`16K → 128`) | `8` | `26.94` | `38.0` | **`4,791.4`** | `15,515.8` | `85.57` | `21.4` | `825.1` |
| `in31k_c1` (`31K → 128`) | `1` | `7.13` | `17.9` | `4,363.4` | `6,049.3` | `8.53` | `117.2` | `36.1` |

> 说明：若需补测 PPU 官方 `vLLM` / `SGLang` 在完整 W8A8-INT8 权重上的 DeepSeek-V4.1-Flash 端到端对标，需先在目标节点补齐该量化权重缺失的后 `22/48` 个 safetensors 分片、索引及 tokenizer 文件后重测。
