# 24 — `8 × PPU-ZW810E` SAIL `Qwen4-35B-A3B` MTP-3 高并发修复与全档位评测报告

- **评测日期**：`2026-12-07`
- **基线提交**：`zstep` `main` @ `90ae4df` → 修复分支 `fix/qwen4-sail-mtp-high-concurrency`
- **硬件与并行配置**：`8 × T-Head PPU-ZW810E`（`96 GiB` HBM/卡，ICNLink P2P），`Qwen/Qwen4-35B-A3B` BF16，`TP=8, EP=8, MTP-3 (K=3)`，`--max-model-len 131072 --max-seqs 64 --max-step-tokens 16384 --max-prefill-chunk 16384 --num-kv-pages 20480`
- **对标基线**：同硬件 `8 × PPU-ZW810E` 官方 `vLLM` MTP-3（`TP=8, EP=8, K=3`）
- **结构化脱敏数据归档**：[`docs/benchmarks/sail_zw810e_qwen4_mtp3_highconc_20261207.json`](benchmarks/sail_zw810e_qwen4_mtp3_highconc_20261207.json)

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
   - 基于 8× PPU-ZW810E 实测交叉点，自动模式默认阈值设为 **`DEFAULT_QWEN4_MTP_MAX_BATCH_SIZE = 16`**（用户仍可通过 `ZSTEP_QWEN4_MTP_MAX_BATCH_SIZE=32/64` 按需开启高并发全图 MTP-3）。

---

## 2. 多样化对话负载端到端对比（`max_tokens=256`, `ignore_eos=True`, Greedy）

| 场景 | PPU vLLM MTP-3 (`tok/s` / TPOT) | 修复前 `zstep` (`tok/s` / TPOT) | 修复后 `cap=64` 全图 MTP-3 | 修复后 `cap=16` 默认回退 | 关键收益 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `real_c1` | `125.8` / `7.58 ms` | `222.7` / `4.24 ms` | `218.4` / `4.33 ms` | **`227.0` / `4.16 ms`** | **`1.80×`** vLLM |
| `real_c3` | — | — | **`423.2` / `6.24 ms`** | — | Padded bucket `3→4` 全图命中 |
| `real_c4` | `476.4` / `7.25 ms` | `411.6` / `7.86 ms` | **`519.3` / `6.42 ms`** | 同 `cap=64` | 较修复前 **`+26.2%`**，反超 vLLM **`1.09×`** |
| `real_c8` | `591.8` / `11.56 ms` (warm) | `569.1` / `11.27 ms` | **`742.5` / `8.78 ms`** | 同 `cap=64` | 较修复前 **`+30.5%`**，反超 vLLM **`1.25×`** |
| `real_c12` | — | — | **`839.3` / `11.55 ms`** | 同 `cap=64` | 新增 `B=12` 图分桶命中 |
| `real_c16` | `1,310.1` / `8.32 ms` | `405.9` / `34.03 ms` | `1,025.6` / `12.60 ms` | **`1,068.5` / `11.95 ms`** | 较修复前 **`2.63×`**（TPOT `-64.9%`） |
| `real_c24` | — | 崩溃 | `1,158.9` / `17.54 ms` | 自动回退图解码 | `24/24 ok` |
| `real_c32` | — | 崩溃 | `1,229.0` / `21.46 ms` (`P99 99.6 ms`) | **`1,589.0` / `18.91 ms` (`P99 24.6 ms`)** | 回退较全图 MTP-3 **`+29.3%`**，P99 ITL 降 **`4.0×`** |
| `real_c48` | — | 崩溃 | `1,409.1` / `28.13 ms` | 自动回退图解码 | `48/48 ok` |
| `real_c64` | — | 崩溃 | `1,519.6` / `35.44 ms` (`P99 139.0 ms`) | **`2,019.0` / `30.19 ms` (`P99 41.8 ms`)** | 回退较全图 MTP-3 **`+32.9%`**，P99 ITL 降 **`3.3×`** |
| `stoch_c32` (`temp=0.6`) | — | 崩溃 | **`1,129.7` / `25.81 ms`** (`P99 30.4 ms`) | — | 验证 `128` 行随机采样缓冲无越界 |
| `stoch_c64` (`temp=0.6`) | — | 崩溃 | **`1,466.4` / `40.36 ms`** (`P99 54.6 ms`) | — | 验证 `256` 行随机采样缓冲无越界 |

---

## 3. 受控短/长上下文矩阵对比（`in512`–`in120k`, `max_tokens=128`）

| 档位 | PPU vLLM MTP-3 (`out tok/s` / TPOT) | 修复前 `zstep` (`out tok/s` / TPOT) | 修复后 `cap=64` | 修复后 `cap=16` 默认 | 说明 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `in512_c1` | `90.6` / `10.19 ms` | `158.5` / `5.80 ms` | **`173.2` / `5.26 ms`** | 同 `cap=64` | **`1.91×`** vLLM |
| `in512_c4` | `295.6` / `9.94 ms` | `400.5` / `8.02 ms` | **`416.4` / `7.98 ms`** | 同 `cap=64` | **`1.41×`** vLLM |
| `in512_c8` | `484.3` / `10.10 ms` | `567.4` / `10.80 ms` | **`504.2` / `11.60 ms`** | 同 `cap=64` | **`1.04×`** vLLM |
| `in512_c16` | `920.3` / `10.07 ms` | `392.3` / `35.27 ms` | **`863.7` / `14.02 ms`** | 同 `cap=64` | 较修复前 **`2.20×`**（TPOT `-60.2%`） |
| `in512_c32` | `1,705.3` / `12.43 ms` | **崩溃 (`ValueError`)** | `946.6` / `24.32 ms` | **`1,214.8` / `19.73 ms`** | 崩溃清零；回退较全图 MTP-3 **`+28.3%`** |
| `in512_c48` | — | 崩溃 | `1,013.9` / `34.68 ms` | 自动回退图解码 | `48/48 ok` |
| `in512_c64` | — | 崩溃 | `1,136.0` / `39.91 ms` | **`1,467.8` / `33.07 ms`** | 回退较全图 MTP-3 **`+29.2%`** |
| `in8k_c1` | `66.1` / `11.92 ms` | `116.1` / `5.84 ms` | **`111.5` / `6.17 ms`** | 同 `cap=64` | **`1.69×`** vLLM |
| `in8k_c16` | `271.7` / `29.58 ms` | `196.0` / `54.60 ms` | **`222.4` / `34.32 ms`** | 同 `cap=64` | 较修复前 **`+13.5%`**，TPOT **`-37.1%`** |
| `in8k_c32` | `300.6` / `52.29 ms` | **崩溃** | `244.0` / `59.81 ms` | **`243.9` / `59.42 ms`** | `32/32 ok`，总吞吐 `15,528 tok/s` |
| `in16k_c16` | `147.5` / `51.82 ms` | `130.5` / `72.33 ms` | **`134.4` / `53.18 ms`** | 同 `cap=64` | TPOT 较修复前 **`-26.5%`** |
| `in32k_c1` | `44.9` / `9.73 ms` | `58.2` / `6.85 ms` | **`60.9` / `6.06 ms`** | 同 `cap=64` | **`1.36×`** vLLM |
| `in64k_c2` | `31.2` / `22.48 ms` | `41.0` / `18.48 ms` | **`40.4` / `17.99 ms`** | 同 `cap=64` | **`1.29×`** vLLM |
| `in120k_c1` | `15.4` / `10.45 ms` | `22.9` / `6.57 ms` | **`22.7` / `6.83 ms`** | 同 `cap=64` | **`1.47×`** vLLM |
| `in120k_c2` | `16.5` / `37.23 ms` | `24.1` / `25.02 ms` | **`21.5` / `25.14 ms`** | 同 `cap=64` | **`1.30×`** vLLM |

---

## 4. 正确性、图命中审计与自动恢复验证

- **波峰前后贪心一致性（`cap=16`）**：在经历 `c=32/64` 与 `in8k_c32` 高并发回退后，`math / capital / code / zh` 4 组贪心输出与波峰前 **4/4 逐字符 100% 精确一致**。
- **低并发自动恢复**：高并发回退波峰结束后，`fb_real_c1_post` 立即自动恢复至 **`220.9 tok/s`（TPOT `4.26 ms`）**（波峰前 `227.0 tok/s`，`TPOT 4.16 ms`）。
- **零热路径重编译与高图命中率**：
  - `cap=64` 全量跑完 `3,226` 步（`89,385` accepted tokens，平均接受 `2.27/4`）：`TRITON_RECOMPILATIONS=0`，`verify/decode` 覆盖全部新增分桶 `1, 2, 4, 8, 12, 16, 24, 32, 48, 64`，空闲显存 `67.27 / 96.00 GiB`。
  - `cap=16` 默认配置跑完 `1,573` 步：`TRITON_RECOMPILATIONS=0`，**总图命中率 `95.04%`**（全部 `888` 步高并发回退 `decode` **100% 命中 `decode_graphs` `[32, 64]`**），冷启动由 `53.45s` 缩短至 **`47.05s`**（`-6.4s`）。
