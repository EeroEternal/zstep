namespace {

__global__ void dsv41_router_topk_kernel(
    const void* __restrict__ logits,
    const float* __restrict__ bias,
    float* __restrict__ out_weights,
    int32_t* __restrict__ out_indices,
    int num_experts,
    int top_k,
    float route_scale,
    int logits_mode) {
    __shared__ float s_raw[384];
    __shared__ float s_biased[384];
    __shared__ float s_sel_val[8];
    __shared__ int32_t s_sel_idx[8];

    const int64_t row = blockIdx.x;
    const int tid = threadIdx.x;

    for (int e = tid; e < num_experts; e += blockDim.x) {
        float x;
        if (logits_mode == 1) {
            x = __bfloat162float(static_cast<const __nv_bfloat16*>(logits)[row * num_experts + e]);
        } else if (logits_mode == 2) {
            const float* lf = static_cast<const float*>(logits) + row * (2 * num_experts);
            x = lf[e] + lf[num_experts + e];
        } else {
            x = static_cast<const float*>(logits)[row * num_experts + e];
        }
        // Numerically stable sqrt(softplus(x)) = sqrt(log(1 + exp(x)))
        const float sp = (x > 20.0f) ? x : log1pf(expf(x));
        const float score = sqrtf(fmaxf(sp, 0.0f));
        s_raw[e] = score;
        s_biased[e] = score + bias[e];
    }
    __syncthreads();

    // Thread-0 / single-warp exact top-k over <= 384 experts (`(val DESC, idx ASC)`).
    if (tid < 32) {
        const int lane = tid;
        for (int k = 0; k < top_k; ++k) {
            float best_v = -1.0e38f;
            int32_t best_i = -1;
            for (int e = lane; e < num_experts; e += 32) {
                const float v = s_biased[e];
                if (best_i < 0 || v > best_v || (v == best_v && e < best_i)) {
                    best_v = v;
                    best_i = e;
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xFFFFFFFFU, best_v, off);
                const int32_t oi = __shfl_xor_sync(0xFFFFFFFFU, best_i, off);
                if (oi >= 0 && (best_i < 0 || ov > best_v || (ov == best_v && oi < best_i))) {
                    best_v = ov;
                    best_i = oi;
                }
            }
            if (lane == 0) {
                s_sel_idx[k] = best_i;
                s_sel_val[k] = s_raw[best_i];
                s_biased[best_i] = -1.0e38f;
            }
            __syncwarp();
        }
        if (lane == 0) {
            float w_sum = 0.0f;
            for (int k = 0; k < top_k; ++k) w_sum += s_sel_val[k];
            const float inv = (top_k > 1) ? (route_scale / (w_sum + 1.0e-20f)) : route_scale;
            for (int k = 0; k < top_k; ++k) {
                out_indices[row * top_k + k] = s_sel_idx[k];
                out_weights[row * top_k + k] = s_sel_val[k] * inv;
            }
        }
    }
}

__constant__ float kFp4Lut[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

__device__ __forceinline__ float dot32_fp4_u4(const uint4& w_u4, const float* s_x32) {
    const uint32_t words[4] = {w_u4.x, w_u4.y, w_u4.z, w_u4.w};
    float acc = 0.0f;
    #pragma unroll
    for (int wi = 0; wi < 4; ++wi) {
        uint32_t w = words[wi];
        const float* x8 = s_x32 + wi * 8;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            const uint32_t byte_v = (w >> (b * 8)) & 0xFFU;
            acc += kFp4Lut[byte_v & 0xFU] * x8[2 * b + 0];
            acc += kFp4Lut[byte_v >> 4] * x8[2 * b + 1];
        }
    }
    return acc;
}

// `w13_packed`: `[num_experts, 2 * inter_per_rank, hidden_dim / 2]` uint8
// `w13_scale`:  `[num_experts, 2 * inter_per_rank, hidden_dim / 32]` uint8 (UE8M0)
// Grid: `(rows * top_k, cdiv(inter_per_rank, warps_per_block))`, 1 warp per `(gate, up)` row pair!
__global__ void mxfp4_moe_gemv_gate_up_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w13_packed,
    const uint8_t* __restrict__ w13_scale,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    __nv_bfloat16* __restrict__ out_inter,
    int top_k,
    int inter_per_rank,
    int hidden_dim,
    float swiglu_limit) {
    extern __shared__ float s_x[];
    const int pair_idx = blockIdx.x;
    const int token_idx = pair_idx / top_k;
    const int expert_id = topk_ids[pair_idx];
    if (expert_id < 0) return;

    const __nv_bfloat16* x_row = x + static_cast<int64_t>(token_idx) * hidden_dim;
    for (int j = threadIdx.x; j < hidden_dim; j += blockDim.x) {
        s_x[j] = __bfloat162float(x_row[j]);
    }
    __syncthreads();

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps_per_block = blockDim.x >> 5;
    const int out_col = blockIdx.y * warps_per_block + warp;
    if (out_col >= inter_per_rank) return;

    const int num_k_groups = hidden_dim >> 5;  // 5120 / 32 = 160
    const int64_t expert_rows = 2 * static_cast<int64_t>(inter_per_rank);
    const int64_t row_gate = static_cast<int64_t>(expert_id) * expert_rows + out_col;
    const int64_t row_up = row_gate + inter_per_rank;

    const uint4* w_gate_u4 = reinterpret_cast<const uint4*>(
        w13_packed + row_gate * (hidden_dim >> 1));
    const uint4* w_up_u4 = reinterpret_cast<const uint4*>(
        w13_packed + row_up * (hidden_dim >> 1));
    const uint8_t* s_gate = w13_scale + row_gate * num_k_groups;
    const uint8_t* s_up = w13_scale + row_up * num_k_groups;

    float gate_acc = 0.0f;
    float up_acc = 0.0f;
    for (int kg = lane; kg < num_k_groups; kg += 32) {
        const float* x32 = s_x + kg * 32;
        gate_acc += dot32_fp4_u4(w_gate_u4[kg], x32) * ue8m0_to_f32(s_gate[kg]);
        up_acc += dot32_fp4_u4(w_up_u4[kg], x32) * ue8m0_to_f32(s_up[kg]);
    }
    gate_acc = warp_sum(gate_acc);
    up_acc = warp_sum(up_acc);

    if (lane == 0) {
        if (swiglu_limit > 0.0f) {
            up_acc = fminf(fmaxf(up_acc, -swiglu_limit), swiglu_limit);
            gate_acc = fminf(gate_acc, swiglu_limit);
        }
        const float silu_g = gate_acc / (1.0f + expf(-gate_acc));
        const float val = (silu_g * up_acc) * topk_weights[pair_idx];
        out_inter[static_cast<int64_t>(pair_idx) * inter_per_rank + out_col] =
            __float2bfloat16(val);
    }
}

// `inter`: `[rows * top_k, inter_per_rank]` BF16 (`inter_per_rank = 288 = 9 * 32`)
// `w2_packed`: `[num_experts, hidden_dim, inter_per_rank / 2]` uint8
// `w2_scale`:  `[num_experts, hidden_dim, inter_per_rank / 32]` uint8
// Each 8-lane subwarp reduces `9` groups of `32` elements across all `top_k` experts for 1 output dim!
__global__ void mxfp4_moe_gemv_down_combine_kernel(
    const __nv_bfloat16* __restrict__ inter,
    const uint8_t* __restrict__ w2_packed,
    const uint8_t* __restrict__ w2_scale,
    const int32_t* __restrict__ topk_ids,
    const __nv_bfloat16* __restrict__ shared_out,
    __nv_bfloat16* __restrict__ out,
    int top_k,
    int hidden_dim,
    int inter_per_rank) {
    extern __shared__ float s_inter[];
    const int token_idx = blockIdx.x;
    const int total_inter = top_k * inter_per_rank;
    const __nv_bfloat16* inter_base = inter + static_cast<int64_t>(token_idx) * total_inter;
    for (int j = threadIdx.x; j < total_inter; j += blockDim.x) {
        s_inter[j] = __bfloat162float(inter_base[j]);
    }
    __syncthreads();

    // 8 threads per output row (`sub_lane = tid & 7`, `sub_id = tid >> 3`)
    const int sub_lane = threadIdx.x & 7;
    const int sub_id = threadIdx.x >> 3;
    const int subs_per_block = blockDim.x >> 3;
    const int out_col = blockIdx.y * subs_per_block + sub_id;
    if (out_col >= hidden_dim) return;

    const int num_k_groups = inter_per_rank >> 5;  // 288 / 32 = 9
    float total_acc = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        const int expert_id = topk_ids[token_idx * top_k + k];
        if (expert_id < 0) continue;
        const int64_t w_row = static_cast<int64_t>(expert_id) * hidden_dim + out_col;
        const uint4* w_u4 = reinterpret_cast<const uint4*>(
            w2_packed + w_row * (inter_per_rank >> 1));
        const uint8_t* s_u8 = w2_scale + w_row * num_k_groups;
        const float* x_k = s_inter + k * inter_per_rank;
        for (int kg = sub_lane; kg < num_k_groups; kg += 8) {
            total_acc += dot32_fp4_u4(w_u4[kg], x_k + kg * 32) * ue8m0_to_f32(s_u8[kg]);
        }
    }
    #pragma unroll
    for (int mask = 4; mask > 0; mask >>= 1) {
        total_acc += __shfl_xor_sync(0xFFFFFFFFU, total_acc, mask);
    }
    if (sub_lane == 0) {
        const int64_t out_idx = static_cast<int64_t>(token_idx) * hidden_dim + out_col;
        const float sh = __bfloat162float(shared_out[out_idx]);
        out[out_idx] = __float2bfloat16(total_acc + sh);
    }
}

__global__ void moe_align_block_size_kernel(
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ sorted_pair_ids,
    int32_t* __restrict__ expert_ids_per_tile,
    int32_t* __restrict__ num_valid_tiles_out,
    int64_t num_pairs,
    int64_t max_padded_slots,
    int num_experts,
    int block_m) {
    __shared__ int s_counts[512];
    __shared__ int s_warp_sums[16];
    __shared__ int s_tile_offsets[513];
    __shared__ int s_cursor[512];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    s_counts[tid] = 0;
    __syncthreads();

    for (int64_t i = tid; i < num_pairs; i += 512) {
        const int e = topk_ids[i];
        if (e >= 0 && e < num_experts) {
            atomicAdd(&s_counts[e], 1);
        }
    }
    __syncthreads();

    const int tiles = (tid < num_experts) ? ((s_counts[tid] + block_m - 1) / block_m) : 0;
    int incl = tiles;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int up = __shfl_up_sync(0xFFFFFFFFU, incl, off);
        if (lane >= off) incl += up;
    }
    if (lane == 31) s_warp_sums[warp] = incl;
    __syncthreads();

    if (warp == 0) {
        int w = (lane < 16) ? s_warp_sums[lane] : 0;
        #pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            const int up = __shfl_up_sync(0xFFFFFFFFU, w, off);
            if (lane >= off) w += up;
        }
        if (lane < 16) s_warp_sums[lane] = w;
    }
    __syncthreads();

    const int excl = incl - tiles + (warp > 0 ? s_warp_sums[warp - 1] : 0);
    if (tid < num_experts) {
        s_tile_offsets[tid] = excl;
    }
    if (tid == 511) {
        const int total_tiles = excl + tiles;
        s_tile_offsets[num_experts] = total_tiles;
        num_valid_tiles_out[0] = total_tiles;
    }
    __syncthreads();

    const int total_tiles = s_tile_offsets[num_experts];
    const int64_t clear_slots = min(max_padded_slots, static_cast<int64_t>(total_tiles) * block_m);
    for (int64_t idx = tid; idx < clear_slots; idx += 512) {
        sorted_pair_ids[idx] = -1;
    }
    if (tid < num_experts) {
        const int t_lo = s_tile_offsets[tid];
        const int t_hi = s_tile_offsets[tid + 1];
        for (int t = t_lo; t < t_hi; ++t) {
            expert_ids_per_tile[t] = tid;
        }
        s_cursor[tid] = t_lo * block_m;
    }
    __syncthreads();

    for (int64_t i = tid; i < num_pairs; i += 512) {
        const int e = topk_ids[i];
        if (e >= 0 && e < num_experts) {
            const int dst = atomicAdd(&s_cursor[e], 1);
            if (dst < max_padded_slots) {
                sorted_pair_ids[dst] = static_cast<int32_t>(i);
            }
        }
    }
}

// Single-CTA SMEM EP MoE metadata fusion for Qwen4 (replaces counts.zero_ + count + prefix_tiles +
// fill_tiles + scatter_pairs with 1 kernel, cutting 4 CUDA Graph nodes per MoE layer = 172 nodes/step).
__global__ void moe_ep_align_block_size_kernel(
    const int32_t* __restrict__ topk_ids,
    const int32_t* __restrict__ expert_to_local,
    int32_t* __restrict__ sorted_pair_ids,
    int32_t* __restrict__ expert_ids_per_tile,
    int32_t* __restrict__ pair_to_slot,
    int32_t* __restrict__ num_valid_tiles_out,
    int64_t num_pairs,
    int64_t max_padded_slots,
    int64_t max_tiles,
    int num_global_experts,
    int num_local_experts,
    int block_m) {
    __shared__ int s_counts[512];
    __shared__ int s_warp_sums[16];
    __shared__ int s_tile_offsets[513];
    __shared__ int s_cursor[512];
    __shared__ int s_e2l[512];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const bool use_smem_e2l = num_global_experts <= 512;

    s_counts[tid] = 0;
    if (use_smem_e2l) {
        s_e2l[tid] = (tid < num_global_experts) ? expert_to_local[tid] : -1;
    }
    __syncthreads();

    for (int64_t i = tid; i < num_pairs; i += 512) {
        const int eg = topk_ids[i];
        int el = -1;
        if (eg >= 0 && eg < num_global_experts) {
            el = use_smem_e2l ? s_e2l[eg] : expert_to_local[eg];
        }
        if (el >= 0 && el < num_local_experts) {
            atomicAdd(&s_counts[el], 1);
        }
    }
    __syncthreads();

    const int tiles = (tid < num_local_experts) ? ((s_counts[tid] + block_m - 1) / block_m) : 0;
    int incl = tiles;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int up = __shfl_up_sync(0xFFFFFFFFU, incl, off);
        if (lane >= off) incl += up;
    }
    if (lane == 31) s_warp_sums[warp] = incl;
    __syncthreads();

    if (warp == 0) {
        int w = (lane < 16) ? s_warp_sums[lane] : 0;
        #pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            const int up = __shfl_up_sync(0xFFFFFFFFU, w, off);
            if (lane >= off) w += up;
        }
        if (lane < 16) s_warp_sums[lane] = w;
    }
    __syncthreads();

    const int excl = incl - tiles + (warp > 0 ? s_warp_sums[warp - 1] : 0);
    if (tid < num_local_experts) {
        s_tile_offsets[tid] = excl;
    }
    if (tid == 511) {
        const int total_tiles = excl + tiles;
        s_tile_offsets[num_local_experts] = total_tiles;
        num_valid_tiles_out[0] = total_tiles;
    }
    __syncthreads();

    const int total_tiles = s_tile_offsets[num_local_experts];
    const int64_t clear_slots = min(max_padded_slots, static_cast<int64_t>(total_tiles) * block_m);
    if ((reinterpret_cast<std::uintptr_t>(sorted_pair_ids) & 15U) == 0U) {
        const int64_t clear_vecs = clear_slots >> 2;
        int4* dst_v = reinterpret_cast<int4*>(sorted_pair_ids);
        const int4 neg1 = make_int4(-1, -1, -1, -1);
        for (int64_t v = tid; v < clear_vecs; v += 512) {
            dst_v[v] = neg1;
        }
        for (int64_t idx = (clear_vecs << 2) + tid; idx < clear_slots; idx += 512) {
            sorted_pair_ids[idx] = -1;
        }
    } else {
        for (int64_t idx = tid; idx < clear_slots; idx += 512) {
            sorted_pair_ids[idx] = -1;
        }
    }
    if (tid < num_local_experts) {
        const int t_lo = s_tile_offsets[tid];
        const int t_hi = min(static_cast<int>(max_tiles), s_tile_offsets[tid + 1]);
        for (int t = t_lo; t < t_hi; ++t) {
            expert_ids_per_tile[t] = tid;
        }
        s_cursor[tid] = t_lo * block_m;
    }
    __syncthreads();

    for (int64_t i = tid; i < num_pairs; i += 512) {
        const int eg = topk_ids[i];
        int el = -1;
        if (eg >= 0 && eg < num_global_experts) {
            el = use_smem_e2l ? s_e2l[eg] : expert_to_local[eg];
        }
        if (el >= 0 && el < num_local_experts) {
            const int dst = atomicAdd(&s_cursor[el], 1);
            if (dst < max_padded_slots) {
                sorted_pair_ids[dst] = static_cast<int32_t>(i);
                pair_to_slot[i] = dst;
            } else {
                pair_to_slot[i] = -1;
            }
        } else {
            pair_to_slot[i] = -1;
        }
    }
}

// ---------------------------------------------------------------------------
// 5. Stateless Engram V2 4-Gram Hash + Sharded FP8+UE8M0 Lookup Kernel
// ---------------------------------------------------------------------------

__device__ __forceinline__ float e4m3fn_byte_to_f32(uint8_t b) {
    const uint32_t sign = static_cast<uint32_t>(b & 0x80U) << 24;
    const uint32_t exp = (b >> 3) & 0xFU;
    const uint32_t mant = b & 0x7U;
    if (exp == 0U) {
        if (mant == 0U) return __uint_as_float(sign);
        const float val = static_cast<float>(mant) * 0.001953125f;  // 2^-9
        return __uint_as_float(sign | __float_as_uint(val));
    }
    if (exp == 15U && mant == 7U) {
        return 0.0f;
    }
    const uint32_t f_bits = sign | ((exp + 120U) << 23) | (mant << 20);
    return __uint_as_float(f_bits);
}

// 1 block per sequence or per token: binary-searches `query_start_loc` for each token `t`,
// forms exact 4-gram lookback from `prev_window[seq, 0..2]` + `token_ids[seq_start..t]`,
// computes 24 hash IDs (`3` n-gram orders * `8` heads), and dequantizes owned rows to BF16!
__global__ void engram_lookup_dequant_kernel(
    const int32_t* __restrict__ token_ids,
    const int32_t* __restrict__ prev_window,
    const int32_t* __restrict__ query_start_loc,
    const int64_t* __restrict__ token_map,
    const int64_t* __restrict__ multipliers,
    const int64_t* __restrict__ primes,
    const int64_t* __restrict__ offsets,
    const uint8_t* __restrict__ weight_fp8,
    const uint8_t* __restrict__ scale_u8,
    __nv_bfloat16* __restrict__ out_bf16,
    int num_seqs,
    int64_t vocab_start_idx,
    int64_t vocab_end_idx,
    int64_t pad_compressed_id) {
    __shared__ int64_t s_hashes[24];
    const int tok_row = blockIdx.x;
    const int tid = threadIdx.x;

    if (tid == 0) {
        // Binary search `seq_idx` such that `qsl[seq_idx] <= tok_row < qsl[seq_idx + 1]`
        int lo = 0;
        int hi = num_seqs - 1;
        while (lo < hi) {
            const int mid = (lo + hi + 1) >> 1;
            if (query_start_loc[mid] <= tok_row) {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        const int seq_idx = lo;
        const int seq_begin = query_start_loc[seq_idx];
        const int rel = tok_row - seq_begin;

        int64_t comp_toks[4];
        bool blocked = false;
        #pragma unroll
        for (int shift = 0; shift < 4; ++shift) {
            int32_t raw_tok;
            if (rel - shift >= 0) {
                raw_tok = token_ids[tok_row - shift];
            } else {
                const int win_idx = 3 + (rel - shift);  // rel - shift in {-3, -2, -1} -> {0, 1, 2}
                raw_tok = (win_idx >= 0) ? prev_window[seq_idx * 3 + win_idx] : -1;
            }
            int64_t src = (raw_tok < 0) ? -1LL : token_map[raw_tok];
            if (src < 0) blocked = true;
            comp_toks[shift] = blocked ? pad_compressed_id : src;
        }

        uint64_t rolling = static_cast<uint64_t>(comp_toks[0] * multipliers[0]);
        #pragma unroll
        for (int ng = 1; ng < 4; ++ng) {
            const uint64_t prod = static_cast<uint64_t>(comp_toks[ng] * multipliers[ng]);
            rolling ^= prod;
            // Python `%` on signed int64 in `engram.py`: note `tokens >= 0` and `multipliers > 0`
            // bounded by `(INT64_MAX // vocab_size) // 2`, so `prod` and `rolling` are strictly >= 0!
            const int64_t r_pos = static_cast<int64_t>(rolling & 0x7FFFFFFFFFFFFFFFULL);
            #pragma unroll
            for (int h = 0; h < 8; ++h) {
                const int col = (ng - 1) * 8 + h;
                const int64_t p = primes[col];
                s_hashes[col] = (r_pos % p) + offsets[col];
            }
        }
    }
    __syncthreads();

    // 24 cols * 256 head_dim = 6144 outputs per token
    __nv_bfloat16* row_out = out_bf16 + static_cast<int64_t>(tok_row) * 6144;
    for (int idx = tid; idx < 6144; idx += blockDim.x) {
        const int col = idx >> 8;     // / 256
        const int d = idx & 255;      // % 256
        const int64_t h_id = s_hashes[col];
        if (h_id >= vocab_start_idx && h_id < vocab_end_idx) {
            const int64_t local_r = h_id - vocab_start_idx;
            const float v = e4m3fn_byte_to_f32(weight_fp8[local_r * 256 + d]);
            const float s = ue8m0_to_f32(scale_u8[local_r * 8 + (d >> 5)]);
            row_out[idx] = __float2bfloat16(v * s);
        } else {
            row_out[idx] = __float2bfloat16(0.0f);
        }
    }
}

// ---------------------------------------------------------------------------
// 6. Native TP=8 Sparse MQA (`h_local = 8, d = 512`, Fused `attn_sink`, Split-K)
// ---------------------------------------------------------------------------

// Stage 1 (or single-pass when `split_k == 1`): 256 threads per block, each thread owns `2` dims
// (`2*tid, 2*tid + 1`) across all `8` heads in registers!
__global__ void sparse_attn_tp8_stage1_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ kv_arena,
    const float* __restrict__ attn_sink,
    const int32_t* __restrict__ topk_idxs,
    float* __restrict__ partial_acc,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    __nv_bfloat16* __restrict__ out,
    int max_topk,
    int split_k,
    float sm_scale) {
    __shared__ float s_warp_dots[8][8];
    __shared__ float s_alpha[8];
    __shared__ float s_weight[8];
    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ int32_t s_slot;

    const int row = blockIdx.x;
    const int sp = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    float q0[8], q1[8];
    float acc0[8], acc1[8];
    #pragma unroll
    for (int h = 0; h < 8; ++h) {
        const __nv_bfloat162 qv = *reinterpret_cast<const __nv_bfloat162*>(
            q + (static_cast<int64_t>(row) * 8 + h) * 512 + 2 * tid);
        const float2 qf = __bfloat1622float2(qv);
        q0[h] = qf.x;
        q1[h] = qf.y;
        acc0[h] = 0.0f;
        acc1[h] = 0.0f;
    }
    if (tid < 8) {
        s_m[tid] = -1.0e30f;
        s_l[tid] = 0.0f;
    }
    __syncthreads();

    const int chunk = (max_topk + split_k - 1) / split_k;
    const int t_start = sp * chunk;
    const int t_end = min(max_topk, t_start + chunk);
    const int32_t* row_idxs = topk_idxs + static_cast<int64_t>(row) * max_topk;

    for (int t = t_start; t < t_end; ++t) {
        if (tid == 0) {
            s_slot = row_idxs[t];
        }
        __syncthreads();
        const int32_t slot = s_slot;
        if (slot < 0) continue;

        const __nv_bfloat162 kv_v = *reinterpret_cast<const __nv_bfloat162*>(
            kv_arena + static_cast<int64_t>(slot) * 512 + 2 * tid);
        const float2 kvf = __bfloat1622float2(kv_v);

        #pragma unroll
        for (int h = 0; h < 8; ++h) {
            const float ws = warp_sum(q0[h] * kvf.x + q1[h] * kvf.y);
            if (lane == 0) s_warp_dots[warp][h] = ws;
        }
        __syncthreads();

        if (tid < 8) {
            const float score =
                (s_warp_dots[0][tid] + s_warp_dots[1][tid] + s_warp_dots[2][tid] + s_warp_dots[3][tid]
                 + s_warp_dots[4][tid] + s_warp_dots[5][tid] + s_warp_dots[6][tid] + s_warp_dots[7][tid])
                * sm_scale;
            const float m_prev = s_m[tid];
            const float m_new = fmaxf(m_prev, score);
            const float alpha = expf(m_prev - m_new);
            const float w = expf(score - m_new);
            s_m[tid] = m_new;
            s_l[tid] = s_l[tid] * alpha + w;
            s_alpha[tid] = alpha;
            s_weight[tid] = w;
        }
        __syncthreads();

        #pragma unroll
        for (int h = 0; h < 8; ++h) {
            const float a = s_alpha[h];
            const float w = s_weight[h];
            acc0[h] = acc0[h] * a + w * kvf.x;
            acc1[h] = acc1[h] * a + w * kvf.y;
        }
        __syncthreads();
    }

    if (split_k == 1) {
        if (tid < 8) {
            const float denom = s_l[tid] + expf(attn_sink[tid] - s_m[tid]);
            s_alpha[tid] = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
        }
        __syncthreads();
        #pragma unroll
        for (int h = 0; h < 8; ++h) {
            const float inv = s_alpha[h];
            *reinterpret_cast<__nv_bfloat162*>(
                out + (static_cast<int64_t>(row) * 8 + h) * 512 + 2 * tid) =
                __floats2bfloat162_rn(acc0[h] * inv, acc1[h] * inv);
        }
    } else {
        const int64_t base_part = (static_cast<int64_t>(row) * split_k + sp) * 8;
        if (tid < 8) {
            partial_m[base_part + tid] = s_m[tid];
            partial_l[base_part + tid] = s_l[tid];
        }
        #pragma unroll
        for (int h = 0; h < 8; ++h) {
            float* p_dst = partial_acc + (base_part + h) * 512 + 2 * tid;
            p_dst[0] = acc0[h];
            p_dst[1] = acc1[h];
        }
    }
}

__global__ void sparse_attn_tp8_reduce_kernel(
    const float* __restrict__ partial_acc,
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    const float* __restrict__ attn_sink,
    __nv_bfloat16* __restrict__ out,
    int split_k) {
    __shared__ float s_m_max[8];
    __shared__ float s_inv_denom[8];
    __shared__ float s_scales[8][8];  // [sp][h], split_k <= 8

    const int row = blockIdx.x;
    const int tid = threadIdx.x;

    if (tid < 8) {
        const int h = tid;
        float mmax = -1.0e30f;
        for (int sp = 0; sp < split_k; ++sp) {
            mmax = fmaxf(mmax, partial_m[(static_cast<int64_t>(row) * split_k + sp) * 8 + h]);
        }
        s_m_max[h] = mmax;
        float l_sum = 0.0f;
        for (int sp = 0; sp < split_k; ++sp) {
            const int64_t idx = (static_cast<int64_t>(row) * split_k + sp) * 8 + h;
            const float sc = expf(partial_m[idx] - mmax);
            s_scales[sp][h] = sc;
            l_sum += partial_l[idx] * sc;
        }
        l_sum += expf(attn_sink[h] - mmax);
        s_inv_denom[h] = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    }
    __syncthreads();

    #pragma unroll
    for (int h = 0; h < 8; ++h) {
        float a0 = 0.0f;
        float a1 = 0.0f;
        for (int sp = 0; sp < split_k; ++sp) {
            const float sc = s_scales[sp][h];
            const float* p_src = partial_acc
                + ((static_cast<int64_t>(row) * split_k + sp) * 8 + h) * 512 + 2 * tid;
            a0 += p_src[0] * sc;
            a1 += p_src[1] * sc;
        }
        const float inv = s_inv_denom[h];
        *reinterpret_cast<__nv_bfloat162*>(
            out + (static_cast<int64_t>(row) * 8 + h) * 512 + 2 * tid) =
            __floats2bfloat162_rn(a0 * inv, a1 * inv);
    }
}

// ---------------------------------------------------------------------------
// 7. Fused QKV/O Epilogues, Chunked MXFP4->BF16 Dequant, Fused Engram & Paged Indexer
// ---------------------------------------------------------------------------

// Fuses `mhc_pre` + `RMSNorm` + `UE8M0(block=32)` activation quantization in one pass.
__global__ void mhc_pre_rmsnorm_quant_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ pre_mix,
    const __nv_bfloat16* __restrict__ norm_weight,
    __nv_bfloat16* __restrict__ normed_out,
    __nv_bfloat16* __restrict__ quant_out,
    int dim,
    int write_normed,
    float norm_eps) {
    __shared__ float s_warp[8];
    const int64_t row = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const float p0 = pre_mix[row * 4 + 0];
    const float p1 = pre_mix[row * 4 + 1];
    const float p2 = pre_mix[row * 4 + 2];
    const float p3 = pre_mix[row * 4 + 3];
    const __nv_bfloat16* rx0 = x + (row * 4 + 0) * dim;
    const __nv_bfloat16* rx1 = x + (row * 4 + 1) * dim;
    const __nv_bfloat16* rx2 = x + (row * 4 + 2) * dim;
    const __nv_bfloat16* rx3 = x + (row * 4 + 3) * dim;

    float sq_sum = 0.0f;
    for (int j = tid; j < dim; j += 256) {
        const float x0 = __bfloat162float(rx0[j]);
        const float x1 = __bfloat162float(rx1[j]);
        const float x2 = __bfloat162float(rx2[j]);
        const float x3 = __bfloat162float(rx3[j]);
        const float c_bf16 = __bfloat162float(
            __float2bfloat16(p0 * x0 + p1 * x1 + p2 * x2 + p3 * x3));
        sq_sum += c_bf16 * c_bf16;
    }
    sq_sum = warp_sum(sq_sum);
    if (lane == 0) s_warp[warp] = sq_sum;
    __syncthreads();
    if (warp == 0) {
        float bsq = (lane < 8) ? s_warp[lane] : 0.0f;
        bsq = warp_sum(bsq);
        if (lane == 0) s_warp[0] = rsqrtf(bsq / static_cast<float>(dim) + norm_eps);
    }
    __syncthreads();
    const float inv_rms = s_warp[0];

    __nv_bfloat16* n_row = write_normed ? (normed_out + row * dim) : nullptr;
    __nv_bfloat16* q_row = quant_out + row * dim;
    for (int base = 0; base < dim; base += 256) {
        const int j = base + tid;
        if (j < dim) {
            const float x0 = __bfloat162float(rx0[j]);
            const float x1 = __bfloat162float(rx1[j]);
            const float x2 = __bfloat162float(rx2[j]);
            const float x3 = __bfloat162float(rx3[j]);
            const float c_bf16 = __bfloat162float(
                __float2bfloat16(p0 * x0 + p1 * x1 + p2 * x2 + p3 * x3));
            const __nv_bfloat16 n_bf =
                __float2bfloat16(c_bf16 * inv_rms * __bfloat162float(norm_weight[j]));
            if (n_row != nullptr) {
                n_row[j] = n_bf;
            }
            const float v = __bfloat162float(n_bf);
            const float amax = fmaxf(warp_max(fabsf(v)), 1.0e-4f);
            const float s = fast_round_pow2_scale(amax, 1.0f / 448.0f);
            const float q = round_via_e4m3fn(fminf(fmaxf(v / s, -448.0f), 448.0f));
            q_row[j] = __float2bfloat16(q * s);
        }
    }
}

// Fuses `RMSNorm(qr)` + `UE8M0(qr)` + `RMSNorm(wkv)` + `RoPE(wkv)` + `UE8M0(wkv)` + `kv_arena` store!
__global__ void fused_qkv_a_epilogue_bf16_kernel(
    const __nv_bfloat16* __restrict__ qkv_a,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ kv_norm_w,
    const float* __restrict__ cos_sin,
    const int32_t* __restrict__ positions,
    const int64_t* __restrict__ swa_write_slots,
    __nv_bfloat16* __restrict__ qr_unquant_out,
    __nv_bfloat16* __restrict__ qr_quant_out,
    __nv_bfloat16* __restrict__ kv_arena,
    int q_rank,
    int kv_dim,
    int rope_dim,
    int write_qr_unquant,
    int64_t layer_swa_base,
    float eps) {
    __shared__ float s_warp_q[8];
    __shared__ float s_warp_kv[8];
    __shared__ __nv_bfloat16 s_kv[512];

    const int64_t row = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int stride = q_rank + kv_dim;
    const __nv_bfloat16* row_in = qkv_a + row * stride;

    float sq_q = 0.0f;
    for (int j = tid; j < q_rank; j += 256) {
        const float v = __bfloat162float(row_in[j]);
        sq_q += v * v;
    }
    float sq_kv = 0.0f;
    for (int j = tid; j < kv_dim; j += 256) {
        const float v = __bfloat162float(row_in[q_rank + j]);
        sq_kv += v * v;
    }
    sq_q = warp_sum(sq_q);
    sq_kv = warp_sum(sq_kv);
    if (lane == 0) {
        s_warp_q[warp] = sq_q;
        s_warp_kv[warp] = sq_kv;
    }
    __syncthreads();
    if (warp == 0) {
        float bq = (lane < 8) ? s_warp_q[lane] : 0.0f;
        float bkv = (lane < 8) ? s_warp_kv[lane] : 0.0f;
        bq = warp_sum(bq);
        bkv = warp_sum(bkv);
        if (lane == 0) {
            s_warp_q[0] = rsqrtf(bq / static_cast<float>(q_rank) + eps);
            s_warp_kv[0] = rsqrtf(bkv / static_cast<float>(kv_dim) + eps);
        }
    }
    __syncthreads();
    const float inv_q = s_warp_q[0];
    const float inv_kv = s_warp_kv[0];

    __nv_bfloat16* qr_u = write_qr_unquant ? (qr_unquant_out + row * q_rank) : nullptr;
    __nv_bfloat16* qr_q = qr_quant_out + row * q_rank;
    for (int base = 0; base < q_rank; base += 256) {
        const int j = base + tid;
        if (j < q_rank) {
            const __nv_bfloat16 bf = __float2bfloat16(
                __bfloat162float(row_in[j]) * inv_q * __bfloat162float(q_norm_w[j]));
            if (qr_u != nullptr) {
                qr_u[j] = bf;
            }
            const float v = __bfloat162float(bf);
            const float amax = fmaxf(warp_max(fabsf(v)), 1.0e-4f);
            const float s = fast_round_pow2_scale(amax, 1.0f / 448.0f);
            const float q = round_via_e4m3fn(fminf(fmaxf(v / s, -448.0f), 448.0f));
            qr_q[j] = __float2bfloat16(q * s);
        }
    }

    for (int j = tid; j < kv_dim; j += 256) {
        s_kv[j] = __float2bfloat16(
            __bfloat162float(row_in[q_rank + j]) * inv_kv * __bfloat162float(kv_norm_w[j]));
    }
    __syncthreads();

    const int pos = positions[row];
    const int half_rd = rope_dim >> 1;
    const int nope_kv = kv_dim - rope_dim;
    if (pos >= 0 && tid < half_rd) {
        const float* cs = cos_sin + static_cast<int64_t>(pos) * rope_dim;
        const float re = __bfloat162float(s_kv[nope_kv + 2 * tid + 0]);
        const float im = __bfloat162float(s_kv[nope_kv + 2 * tid + 1]);
        const float c = cs[2 * tid + 0];
        const float s = cs[2 * tid + 1];
        s_kv[nope_kv + 2 * tid + 0] = __float2bfloat16(re * c - im * s);
        s_kv[nope_kv + 2 * tid + 1] = __float2bfloat16(re * s + im * c);
    }
    __syncthreads();

    const int64_t dst_slot = layer_swa_base + swa_write_slots[row];
    __nv_bfloat16* kv_dst = kv_arena + dst_slot * kv_dim;
    for (int base = 0; base < kv_dim; base += 256) {
        const int j = base + tid;
        if (j < kv_dim) {
            const float v = __bfloat162float(s_kv[j]);
            const float amax = fmaxf(warp_max(fabsf(v)), 1.0e-4f);
            const float s = fast_round_pow2_scale(amax, 1.0f / 448.0f);
            const float q = round_via_e4m3fn(fminf(fmaxf(v / s, -448.0f), 448.0f));
            kv_dst[j] = __float2bfloat16(q * s);
        }
    }
}

// Gen-6 bit-exact epilogue: fuses `rmsnorm_bf16(qr)` + `act_quant_ue8m0(qr)` on separate `wq_a` output.
__global__ void fused_qr_norm_quant_bf16_kernel(
    __nv_bfloat16* __restrict__ qr_inout,
    const __nv_bfloat16* __restrict__ q_norm_w,
    __nv_bfloat16* __restrict__ qr_quant_out,
    int q_rank,
    int write_unquant,
    float eps) {
    __shared__ float s_warp[8];
    const int64_t row = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    __nv_bfloat16* row_in = qr_inout + row * q_rank;

    float sq = 0.0f;
    for (int j = tid; j < q_rank; j += 256) {
        const float v = __bfloat162float(row_in[j]);
        sq += v * v;
    }
    sq = warp_sum(sq);
    if (lane == 0) s_warp[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float bq = (lane < 8) ? s_warp[lane] : 0.0f;
        bq = warp_sum(bq);
        if (lane == 0) s_warp[0] = rsqrtf(bq / static_cast<float>(q_rank) + eps);
    }
    __syncthreads();
    const float inv_q = s_warp[0];

    __nv_bfloat16* qr_q = qr_quant_out + row * q_rank;
    for (int base = 0; base < q_rank; base += 256) {
        const int j = base + tid;
        if (j < q_rank) {
            const __nv_bfloat16 bf = __float2bfloat16(
                __bfloat162float(row_in[j]) * inv_q * __bfloat162float(q_norm_w[j]));
            if (write_unquant) {
                row_in[j] = bf;
            }
            const float v = __bfloat162float(bf);
            const float amax = fmaxf(warp_max(fabsf(v)), 1.0e-4f);
            const float s = fast_round_pow2_scale(amax, 1.0f / 448.0f);
            const float q = round_via_e4m3fn(fminf(fmaxf(v / s, -448.0f), 448.0f));
            qr_q[j] = __float2bfloat16(q * s);
        }
    }
}

// Gen-6 bit-exact epilogue: fuses `rmsnorm(wkv)` + `RoPE(wkv)` + `UE8M0(wkv)` + `kv_arena` scatter.
__global__ void fused_kv_norm_rope_quant_store_bf16_kernel(
    const __nv_bfloat16* __restrict__ wkv_in,
    const __nv_bfloat16* __restrict__ kv_norm_w,
    const float* __restrict__ cos_sin,
    const int32_t* __restrict__ positions,
    const int64_t* __restrict__ swa_write_slots,
    __nv_bfloat16* __restrict__ kv_arena,
    int kv_dim,
    int rope_dim,
    int64_t layer_swa_base,
    float eps) {
    __shared__ float s_warp[8];
    __shared__ __nv_bfloat16 s_kv[512];
    const int64_t row = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const __nv_bfloat16* row_in = wkv_in + row * kv_dim;

    float sq = 0.0f;
    for (int j = tid; j < kv_dim; j += 256) {
        const float v = __bfloat162float(row_in[j]);
        sq += v * v;
    }
    sq = warp_sum(sq);
    if (lane == 0) s_warp[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float bkv = (lane < 8) ? s_warp[lane] : 0.0f;
        bkv = warp_sum(bkv);
        if (lane == 0) s_warp[0] = rsqrtf(bkv / static_cast<float>(kv_dim) + eps);
    }
    __syncthreads();
    const float inv_kv = s_warp[0];

    for (int j = tid; j < kv_dim; j += 256) {
        s_kv[j] = __float2bfloat16(
            __bfloat162float(row_in[j]) * inv_kv * __bfloat162float(kv_norm_w[j]));
    }
    __syncthreads();

    const int pos = positions[row];
    const int half_rd = rope_dim >> 1;
    const int nope_kv = kv_dim - rope_dim;
    if (pos >= 0 && tid < half_rd) {
        const float* cs = cos_sin + static_cast<int64_t>(pos) * rope_dim;
        const float re = __bfloat162float(s_kv[nope_kv + 2 * tid + 0]);
        const float im = __bfloat162float(s_kv[nope_kv + 2 * tid + 1]);
        const float c = cs[2 * tid + 0];
        const float s = cs[2 * tid + 1];
        s_kv[nope_kv + 2 * tid + 0] = __float2bfloat16(re * c - im * s);
        s_kv[nope_kv + 2 * tid + 1] = __float2bfloat16(re * s + im * c);
    }
    __syncthreads();

    const int64_t dst_slot = layer_swa_base + swa_write_slots[row];
    __nv_bfloat16* kv_dst = kv_arena + dst_slot * kv_dim;
    for (int base = 0; base < kv_dim; base += 256) {
        const int j = base + tid;
        if (j < kv_dim) {
            const float v = __bfloat162float(s_kv[j]);
            const float amax = fmaxf(warp_max(fabsf(v)), 1.0e-4f);
            const float s = fast_round_pow2_scale(amax, 1.0f / 448.0f);
            const float q = round_via_e4m3fn(fminf(fmaxf(v / s, -448.0f), 448.0f));
            kv_dst[j] = __float2bfloat16(q * s);
        }
    }
}

// Gen-6 zero-alloc SWA top-k slot offset fill: replaces `torch.where` + `.copy_()` per layer.
__global__ void fill_layer_swa_topk_i32_kernel(
    const int32_t* __restrict__ base_swa_win_slots,
    int32_t* __restrict__ out_topk,
    int64_t rows,
    int width,
    int out_stride,
    int32_t layer_swa_base) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = rows * width;
    if (idx >= total) return;
    const int64_t row = idx / width;
    const int col = static_cast<int>(idx - row * width);
    const int32_t v = base_swa_win_slots[idx];
    out_topk[row * out_stride + col] = (v >= 0) ? (layer_swa_base + v) : -1;
}

// Splits `q_and_idx` (`[rows, 4608]` = `8*512 + 4*128`), applies RoPE(64) to both,
// and FP4(block=32, UE8M0) quantizes `q_idx` into `q_idx_out`!
__global__ void fused_q_idx_epilogue_bf16_kernel(
    const __nv_bfloat16* __restrict__ q_and_idx,
    const float* __restrict__ cos_sin,
    const int32_t* __restrict__ positions,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ q_idx_out) {
    __shared__ __nv_bfloat16 s_qi[512];
    const int64_t row = blockIdx.x;
    const int tid = threadIdx.x;
    const __nv_bfloat16* in_row = q_and_idx + row * 4608;
    __nv_bfloat16* out_q = q_out + row * 4096;
    const int pos = positions[row];
    const float* cs = (pos >= 0) ? (cos_sin + static_cast<int64_t>(pos) * 64) : nullptr;

    // 1. Copy `q` nope (`8 * 448 = 3584` BF16 elements)
    for (int idx = tid; idx < 3584; idx += 256) {
        const int h = idx / 448;
        const int d = idx - h * 448;
        out_q[h * 512 + d] = in_row[h * 512 + d];
    }
    // 2. Rotate `q` rope (`8 * 32 = 256` pairs -> 1 pair per thread!)
    {
        const int h = tid >> 5;
        const int p = tid & 31;
        const int off = h * 512 + 448 + 2 * p;
        const __nv_bfloat16 b0 = in_row[off + 0];
        const __nv_bfloat16 b1 = in_row[off + 1];
        if (cs != nullptr) {
            const float re = __bfloat162float(b0);
            const float im = __bfloat162float(b1);
            const float c = cs[2 * p + 0];
            const float s = cs[2 * p + 1];
            out_q[off + 0] = __float2bfloat16(re * c - im * s);
            out_q[off + 1] = __float2bfloat16(re * s + im * c);
        } else {
            out_q[off + 0] = b0;
            out_q[off + 1] = b1;
        }
    }

    // 3. Load & rotate `q_idx` (`4 * 128 = 512` BF16 elements at `in_row + 4096`)
    {
        const int h_n = tid >> 6;
        const int d_n = tid & 63;
        s_qi[h_n * 128 + d_n] = in_row[4096 + h_n * 128 + d_n];
    }
    if (tid < 128) {
        const int h_r = tid >> 5;
        const int p_r = tid & 31;
        const int local_off = h_r * 128 + 64 + 2 * p_r;
        const __nv_bfloat16 b0 = in_row[4096 + local_off + 0];
        const __nv_bfloat16 b1 = in_row[4096 + local_off + 1];
        if (cs != nullptr) {
            const float re = __bfloat162float(b0);
            const float im = __bfloat162float(b1);
            const float c = cs[2 * p_r + 0];
            const float s = cs[2 * p_r + 1];
            s_qi[local_off + 0] = __float2bfloat16(re * c - im * s);
            s_qi[local_off + 1] = __float2bfloat16(re * s + im * c);
        } else {
            s_qi[local_off + 0] = b0;
            s_qi[local_off + 1] = b1;
        }
    }
    __syncthreads();

    // 4. FP4(block=32, UE8M0) quantize `s_qi` -> `q_idx_out`
    __nv_bfloat16* out_qi = q_idx_out + row * 512;
    for (int base = 0; base < 512; base += 256) {
        const int j = base + tid;
        const float v = __bfloat162float(s_qi[j]);
        const float amax = fmaxf(warp_max(fabsf(v)), 6.0f * 1.1754943508222875e-38f);
        const float s = fast_round_pow2_scale(amax, 1.0f / 6.0f);
        const float q = round_via_e2m1fn(fminf(fmaxf(v / s, -6.0f), 6.0f));
        out_qi[j] = __float2bfloat16(q * s);
    }
}

// In-place inverse RoPE(64) + UE8M0(block=32) quantization on `attn_o` (`[rows, 8, 512]` BF16).
__global__ void fused_inv_rope_act_quant_bf16_kernel(
    __nv_bfloat16* __restrict__ attn_o,
    const float* __restrict__ cos_sin,
    const int32_t* __restrict__ positions,
    int num_heads,
    int head_dim,
    int rope_dim) {
    __shared__ __nv_bfloat16 s_h[512];
    const int64_t row = blockIdx.x;
    const int h = blockIdx.y;
    const int tid = threadIdx.x;
    __nv_bfloat16* h_ptr = attn_o + (row * num_heads + h) * head_dim;

    for (int j = tid; j < head_dim; j += 256) {
        s_h[j] = h_ptr[j];
    }
    __syncthreads();

    const int pos = positions[row];
    const int half_rd = rope_dim >> 1;
    const int nope_dim = head_dim - rope_dim;
    if (pos >= 0 && tid < half_rd) {
        const float* cs = cos_sin + static_cast<int64_t>(pos) * rope_dim;
        const float re = __bfloat162float(s_h[nope_dim + 2 * tid + 0]);
        const float im = __bfloat162float(s_h[nope_dim + 2 * tid + 1]);
        const float c = cs[2 * tid + 0];
        const float s = -cs[2 * tid + 1];
        s_h[nope_dim + 2 * tid + 0] = __float2bfloat16(re * c - im * s);
        s_h[nope_dim + 2 * tid + 1] = __float2bfloat16(re * s + im * c);
    }
    __syncthreads();

    for (int base = 0; base < head_dim; base += 256) {
        const int j = base + tid;
        if (j < head_dim) {
            const float v = __bfloat162float(s_h[j]);
            const float amax = fmaxf(warp_max(fabsf(v)), 1.0e-4f);
            const float s = fast_round_pow2_scale(amax, 1.0f / 448.0f);
            const float q = round_via_e4m3fn(fminf(fmaxf(v / s, -448.0f), 448.0f));
            h_ptr[j] = __float2bfloat16(q * s);
        }
    }
}

// Device-gated tile input gather for `dequant_acblas` prefill MoE (zero `.item()`).
__global__ void moe_gather_tile_inputs_bf16_kernel(
    const uint4* __restrict__ x_u4,
    const int32_t* __restrict__ sorted_pair_ids,
    const int32_t* __restrict__ num_valid_tiles,
    uint4* __restrict__ tile_a_u4,
    int tile_offset,
    int block_m,
    int top_k,
    int hidden_u4) {
    const int local_t = blockIdx.x;
    const int m = blockIdx.y;
    const int tile_id = tile_offset + local_t;
    uint4* dst = tile_a_u4 + (static_cast<int64_t>(local_t) * block_m + m) * hidden_u4;

    int32_t pair = -1;
    if (tile_id < num_valid_tiles[0]) {
        pair = sorted_pair_ids[tile_id * block_m + m];
    }
    if (pair < 0) {
        const uint4 zero_u4{0U, 0U, 0U, 0U};
        for (int j = threadIdx.x; j < hidden_u4; j += blockDim.x) {
            dst[j] = zero_u4;
        }
    } else {
        const int tok = pair / top_k;
        const uint4* src = x_u4 + static_cast<int64_t>(tok) * hidden_u4;
        for (int j = threadIdx.x; j < hidden_u4; j += blockDim.x) {
            dst[j] = src[j];
        }
    }
}

// Vectorized 128-bit MXFP4 (`E2M1` + `UE8M0`) -> BF16 batch dequantization for active tiles.
__global__ void dequant_mxfp4_tiles_bf16_kernel(
    const uint8_t* __restrict__ w_packed,
    const uint8_t* __restrict__ w_scale,
    const int32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ num_valid_tiles,
    __nv_bfloat16* __restrict__ out_bf16,
    int tile_offset,
    int chunk_tiles,
    int n_rows,
    int k_cols) {
    const int local_t = blockIdx.y;
    const int tile_id = tile_offset + local_t;
    if (local_t >= chunk_tiles || tile_id >= num_valid_tiles[0]) return;

    const int expert_id = expert_ids[tile_id];
    const int k_groups = k_cols >> 5;
    const int total_groups = n_rows * k_groups;

    const uint4* exp_w_u4 = reinterpret_cast<const uint4*>(
        w_packed + static_cast<int64_t>(expert_id) * n_rows * (k_cols >> 1));
    const uint8_t* exp_s = w_scale + static_cast<int64_t>(expert_id) * total_groups;
    uint4* dst_u4 = reinterpret_cast<uint4*>(
        out_bf16 + static_cast<int64_t>(local_t) * n_rows * k_cols);

    for (int g = blockIdx.x * blockDim.x + threadIdx.x;
         g < total_groups;
         g += gridDim.x * blockDim.x) {
        const uint4 pk = exp_w_u4[g];
        const float sc = ue8m0_to_f32(exp_s[g]);
        const uint32_t words[4] = {pk.x, pk.y, pk.z, pk.w};
        #pragma unroll
        for (int wi = 0; wi < 4; ++wi) {
            uint4 out_vec;
            __nv_bfloat162* p2 = reinterpret_cast<__nv_bfloat162*>(&out_vec);
            const uint32_t w = words[wi];
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                const uint32_t bv = (w >> (b * 8)) & 0xFFU;
                p2[b] = __floats2bfloat162_rn(
                    kFp4Lut[bv & 0xFU] * sc,
                    kFp4Lut[bv >> 4] * sc);
            }
            dst_u4[g * 4 + wi] = out_vec;
        }
    }
}

// Fuses clamped SwiGLU + routed expert weight + `UE8M0(block=32)` on `[chunk_tiles, block_m, 2*inter]` FP32.
__global__ void moe_tile_swiglu_quant_bf16_kernel(
    const float* __restrict__ tile_gu,
    const int32_t* __restrict__ sorted_pair_ids,
    const int32_t* __restrict__ num_valid_tiles,
    const float* __restrict__ topk_weights,
    __nv_bfloat16* __restrict__ tile_inter_out,
    int tile_offset,
    int block_m,
    int inter_dim,
    float swiglu_limit,
    int do_ue8m0) {
    const int tm = blockIdx.x;
    const int local_t = tm / block_m;
    const int m = tm - local_t * block_m;
    const int tile_id = tile_offset + local_t;
    const int groups_per_row = inter_dim >> 5;
    const int grp = blockIdx.y * 8 + (threadIdx.x >> 5);
    if (grp >= groups_per_row) return;
    const int lane = threadIdx.x & 31;
    const int col = grp * 32 + lane;

    __nv_bfloat16* dst_row = tile_inter_out + static_cast<int64_t>(tm) * inter_dim;
    int32_t pair = -1;
    if (tile_id < num_valid_tiles[0]) {
        pair = sorted_pair_ids[tile_id * block_m + m];
    }
    if (pair < 0) {
        dst_row[col] = __float2bfloat16(0.0f);
        return;
    }

    const float* gu_row = tile_gu + static_cast<int64_t>(tm) * (2 * inter_dim);
    float g = gu_row[col];
    float u = gu_row[inter_dim + col];
    if (swiglu_limit > 0.0f) {
        g = fminf(g, swiglu_limit);
        u = fminf(fmaxf(u, -swiglu_limit), swiglu_limit);
    }
    const float wt = topk_weights[pair];
    const __nv_bfloat16 bf = __float2bfloat16(((g / (1.0f + expf(-g))) * u) * wt);
    if (!do_ue8m0) {
        dst_row[col] = bf;
        return;
    }
    const float v = __bfloat162float(bf);
    const float amax = fmaxf(warp_max(fabsf(v)), 1.0e-4f);
    const float s = fast_round_pow2_scale(amax, 1.0f / 448.0f);
    const float q = round_via_e4m3fn(fminf(fmaxf(v / s, -448.0f), 448.0f));
    dst_row[col] = __float2bfloat16(q * s);
}

// Scatters valid `[chunk_tiles, block_m, hidden_dim]` down-projection rows into `pair_out`.
__global__ void moe_scatter_tile_outputs_bf16_kernel(
    const uint4* __restrict__ tile_dn_u4,
    const int32_t* __restrict__ sorted_pair_ids,
    const int32_t* __restrict__ num_valid_tiles,
    uint4* __restrict__ pair_out_u4,
    int tile_offset,
    int block_m,
    int hidden_u4) {
    const int local_t = blockIdx.x;
    const int m = blockIdx.y;
    const int tile_id = tile_offset + local_t;
    if (tile_id >= num_valid_tiles[0]) return;
    const int32_t pair = sorted_pair_ids[tile_id * block_m + m];
    if (pair < 0) return;

    const uint4* src = tile_dn_u4 + (static_cast<int64_t>(local_t) * block_m + m) * hidden_u4;
    uint4* dst = pair_out_u4 + static_cast<int64_t>(pair) * hidden_u4;
    for (int j = threadIdx.x; j < hidden_u4; j += blockDim.x) {
        dst[j] = src[j];
    }
}

// Vectorized `uint4` (`8` BF16 elements/thread) combine of `shared_out + sum_{k} pair_out[row*top_k+k]`.
__global__ void moe_combine_pairs_shared_bf16_kernel(
    const uint4* __restrict__ pair_out_u4,
    const uint4* __restrict__ shared_out_u4,
    uint4* __restrict__ out_u4,
    int top_k,
    int hidden_u4) {
    const int64_t row = blockIdx.x;
    const int col_u4 = blockIdx.y * blockDim.x + threadIdx.x;
    if (col_u4 >= hidden_u4) return;

    float acc[8];
    unpack_bf16x8(shared_out_u4[row * hidden_u4 + col_u4], acc);
    for (int k = 0; k < top_k; ++k) {
        float pv[8];
        unpack_bf16x8(pair_out_u4[(row * top_k + k) * hidden_u4 + col_u4], pv);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[i] += pv[i];
        }
    }
    out_u4[row * hidden_u4 + col_u4] = pack_bf16x8(acc);
}

// Fuses 14 PyTorch Engram post-projection RMS/dot/sqrt-gate/residual ops into 1 HGGC pass (`45x` faster).
__global__ void engram_gated_residual_bf16_kernel(
    __nv_bfloat16* __restrict__ h_stream,
    const __nv_bfloat16* __restrict__ kv_proj,
    const float* __restrict__ qk_prod,
    int hidden_size,
    float norm_eps) {
    __shared__ float s_h_sq[8];
    __shared__ float s_k_sq[8];
    __shared__ float s_dot[8];
    __shared__ float s_gate;

    const int64_t row = blockIdx.x;
    const int c = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    __nv_bfloat16* h_row = h_stream + (row * 4 + c) * hidden_size;
    const __nv_bfloat16* k_row = kv_proj + row * (5 * hidden_size) + c * hidden_size;
    const __nv_bfloat16* v_row = kv_proj + row * (5 * hidden_size) + 4 * hidden_size;
    const float* qk_row = qk_prod + c * hidden_size;

    float h_sq = 0.0f, k_sq = 0.0f, dot = 0.0f;
    for (int d = tid; d < hidden_size; d += 256) {
        const float hv = __bfloat162float(h_row[d]);
        const float kv = __bfloat162float(k_row[d]);
        h_sq += hv * hv;
        k_sq += kv * kv;
        dot += hv * qk_row[d] * kv;
    }
    h_sq = warp_sum(h_sq);
    k_sq = warp_sum(k_sq);
    dot = warp_sum(dot);
    if (lane == 0) {
        s_h_sq[warp] = h_sq;
        s_k_sq[warp] = k_sq;
        s_dot[warp] = dot;
    }
    __syncthreads();
    if (tid == 0) {
        float th = 0.0f, tk = 0.0f, td = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            th += s_h_sq[w];
            tk += s_k_sq[w];
            td += s_dot[w];
        }
        const float inv_d = 1.0f / static_cast<float>(hidden_size);
        const float rstd = rsqrtf(th * inv_d + norm_eps) * rsqrtf(tk * inv_d + norm_eps);
        const float sc_dot = td * rstd * sqrtf(inv_d);
        const float signed_sqrt = copysignf(sqrtf(fmaxf(fabsf(sc_dot), 1.0e-6f)), sc_dot);
        s_gate = 1.0f / (1.0f + expf(-signed_sqrt));
    }
    __syncthreads();
    const float g = s_gate;
    for (int d = tid; d < hidden_size; d += 256) {
        h_row[d] = __float2bfloat16(__bfloat162float(h_row[d]) + g * __bfloat162float(v_row[d]));
    }
}

// Paged Indexer scoring directly over `indexer_k_cache` (`0` `index_select`, early-exit past `comp_len`!).
// `q_idx`: `[rows, 4, 128]` BF16, `w_idx`: `[rows, 4]` BF16, `k_cache`: `[num_pages, lat_pp, 128]` BF16.
__global__ void indexer_paged_score_bf16_kernel(
    const __nv_bfloat16* __restrict__ q_idx,
    const __nv_bfloat16* __restrict__ w_idx,
    const __nv_bfloat16* __restrict__ k_cache,
    const int32_t* __restrict__ mla_bt,
    const int64_t* __restrict__ row_seq_ids,
    const int32_t* __restrict__ positions,
    float* __restrict__ scores_out,
    float weight_scale,
    int compress_ratio,
    int lat_pp,
    int bt_width,
    int eff_max_c) {
    __shared__ float s_q[4][128];
    __shared__ float s_w[4];

    const int64_t row = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int c_base = blockIdx.y * 8;
    const int c = c_base + warp;
    const int comp_len = (positions[row] + 1) / compress_ratio;

    if (c_base >= comp_len) {
        if (lane == 0 && c < eff_max_c) {
            scores_out[row * eff_max_c + c] = 0.0f;
        }
        return;
    }

    const __nv_bfloat16* q_row = q_idx + row * 512;
    for (int i = tid; i < 512; i += 256) {
        s_q[i >> 7][i & 127] = __bfloat162float(q_row[i]);
    }
    if (tid < 4) {
        s_w[tid] = __bfloat162float(w_idx[row * 4 + tid]) * weight_scale;
    }
    __syncthreads();

    if (c >= eff_max_c) return;
    if (c >= comp_len) {
        if (lane == 0) scores_out[row * eff_max_c + c] = 0.0f;
        return;
    }

    const int64_t seq_id = row_seq_ids[row];
    const int page_col = c / lat_pp;
    const int32_t phys_page =
        (page_col < bt_width) ? mla_bt[seq_id * bt_width + page_col] : 0;
    if (phys_page <= 0) {
        if (lane == 0) scores_out[row * eff_max_c + c] = 0.0f;
        return;
    }

    const int in_page = c - page_col * lat_pp;
    const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(
        k_cache + (static_cast<int64_t>(phys_page) * lat_pp + in_page) * 128);
    const float2 kv01 = __bfloat1622float2(k2[2 * lane + 0]);
    const float2 kv23 = __bfloat1622float2(k2[2 * lane + 1]);
    const int d0 = 4 * lane;

    float d_h0 = warp_sum(
        s_q[0][d0 + 0] * kv01.x + s_q[0][d0 + 1] * kv01.y
        + s_q[0][d0 + 2] * kv23.x + s_q[0][d0 + 3] * kv23.y);
    float d_h1 = warp_sum(
        s_q[1][d0 + 0] * kv01.x + s_q[1][d0 + 1] * kv01.y
        + s_q[1][d0 + 2] * kv23.x + s_q[1][d0 + 3] * kv23.y);
    float d_h2 = warp_sum(
        s_q[2][d0 + 0] * kv01.x + s_q[2][d0 + 1] * kv01.y
        + s_q[2][d0 + 2] * kv23.x + s_q[2][d0 + 3] * kv23.y);
    float d_h3 = warp_sum(
        s_q[3][d0 + 0] * kv01.x + s_q[3][d0 + 1] * kv01.y
        + s_q[3][d0 + 2] * kv23.x + s_q[3][d0 + 3] * kv23.y);

    if (lane == 0) {
        // Match BF16 BMM output rounding before FP32 ReLU * scaled weight sum
        const float r0 = fmaxf(__bfloat162float(__float2bfloat16(d_h0)), 0.0f);
        const float r1 = fmaxf(__bfloat162float(__float2bfloat16(d_h1)), 0.0f);
        const float r2 = fmaxf(__bfloat162float(__float2bfloat16(d_h2)), 0.0f);
        const float r3 = fmaxf(__bfloat162float(__float2bfloat16(d_h3)), 0.0f);
        scores_out[row * eff_max_c + c] =
            r0 * s_w[0] + r1 * s_w[1] + r2 * s_w[2] + r3 * s_w[3];
    }
}

// Fast exact Top-512 + ascending sort + MLA arena slot gather for `eff_max_c <= 2048` (`block = 512`).
__global__ void indexer_topk512_slots_kernel(
    const float* __restrict__ scores_red,
    const int32_t* __restrict__ mla_bt,
    const int64_t* __restrict__ row_seq_ids,
    const int32_t* __restrict__ positions,
    int32_t* __restrict__ shared_full_topk,
    int compress_ratio,
    int lat_pp,
    int bt_width,
    int eff_max_c,
    int mla_arena_base) {
    __shared__ float s_val[2048];
    __shared__ int32_t s_idx[2048];

    const int64_t row = blockIdx.x;
    const int tid = threadIdx.x;  // 0..511
    const int comp_len = (positions[row] + 1) / compress_ratio;
    const int64_t seq_id = row_seq_ids[row];
    int32_t* out_topk = shared_full_topk + row * 640 + 128;

    // Exact O(1) fast path when `comp_len <= 512`: all reachable indices `0..comp_len-1` are in Top-512!
    if (comp_len <= 512) {
        int32_t slot = -1;
        if (tid < comp_len && tid < eff_max_c) {
            const float sc = scores_red[row * eff_max_c + tid];
            if (sc > -1.0e19f) {
                const int p_col = tid / lat_pp;
                const int32_t phys_p =
                    (p_col < bt_width) ? mla_bt[seq_id * bt_width + p_col] : 0;
                if (phys_p > 0) {
                    slot = mla_arena_base + phys_p * lat_pp + (tid - p_col * lat_pp);
                }
            }
        }
        out_topk[tid] = slot;
        return;
    }

    // General exact 2048-element parallel bitonic Top-512 + 512-element ascending index sort
    const float* row_sc = scores_red + row * eff_max_c;
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int c = u * 512 + tid;
        s_val[c] = (c < eff_max_c && c < comp_len) ? row_sc[c] : -1.0e30f;
        s_idx[c] = c;
    }
    __syncthreads();

    for (int k = 2; k <= 2048; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            #pragma unroll
            for (int pass = 0; pass < 2; ++pass) {
                const int pair_id = pass * 512 + tid;
                const int low = pair_id & (j - 1);
                const int i = ((pair_id - low) << 1) + low;
                const int ixj = i ^ j;
                const float vi = s_val[i];
                const float vx = s_val[ixj];
                const int32_t ii = s_idx[i];
                const int32_t ix = s_idx[ixj];
                // Primary direction (`(i & k) == 0`): `(val DESC, idx ASC)`
                const bool i_worse = (vi < vx) || (vi == vx && ii > ix);
                const bool x_worse = (vx < vi) || (vx == vi && ix > ii);
                const bool do_swap = ((i & k) == 0) ? i_worse : x_worse;
                if (do_swap) {
                    s_val[i] = vx;
                    s_idx[i] = ix;
                    s_val[ixj] = vi;
                    s_idx[ixj] = ii;
                }
            }
            __syncthreads();
        }
    }

    // Sort top 512 selected entries ascending by `s_idx`
    for (int k = 2; k <= 512; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            if (tid < 256) {
                const int low = tid & (j - 1);
                const int i = ((tid - low) << 1) + low;
                const int ixj = i ^ j;
                const int32_t ii = s_idx[i];
                const int32_t ix = s_idx[ixj];
                const bool do_swap = ((i & k) == 0) ? (ii > ix) : (ii < ix);
                if (do_swap) {
                    const float vi = s_val[i];
                    s_val[i] = s_val[ixj];
                    s_val[ixj] = vi;
                    s_idx[i] = ix;
                    s_idx[ixj] = ii;
                }
            }
            __syncthreads();
        }
    }

    const int k_pick = min(512, eff_max_c);
    int32_t slot = -1;
    if (tid < k_pick) {
        const int32_t c = s_idx[tid];
        const float v = s_val[tid];
        if (c >= 0 && c < comp_len && v > -1.0e19f) {
            const int p_col = c / lat_pp;
            const int32_t phys_p =
                (p_col < bt_width) ? mla_bt[seq_id * bt_width + p_col] : 0;
            if (phys_p > 0) {
                slot = mla_arena_base + phys_p * lat_pp + (c - p_col * lat_pp);
            }
        }
    }
    out_topk[tid] = slot;
}

// ---------------------------------------------------------------------------
// 8. Generation-4 Kernels: Fused ICNLink AR+mHC_post, 1-Pass Vectorized mHC,
//    Fused cr=2 Compressor, and Zero-Host-Stall Fused DSpark Prep
// ---------------------------------------------------------------------------

__device__ __forceinline__ void apply_mhc_post_u4_vec(
    const uint4& sub_packed,
    const uint4* __restrict__ res_u4,
    const float* __restrict__ post_mix,
    const float* __restrict__ comb_mix,
    uint4* __restrict__ out_u4,
    int64_t vec_idx,
    int vecs_per_row) {
    const int64_t row = vec_idx / vecs_per_row;
    const int64_t col_u4 = vec_idx - row * vecs_per_row;
    const float ps0 = post_mix[row * 4 + 0];
    const float ps1 = post_mix[row * 4 + 1];
    const float ps2 = post_mix[row * 4 + 2];
    const float ps3 = post_mix[row * 4 + 3];
    const float* cb = comb_mix + row * 16;

    float sv[8], rv0[8], rv1[8], rv2[8], rv3[8];
    unpack_bf16x8(sub_packed, sv);
    unpack_bf16x8(res_u4[(row * 4 + 0) * vecs_per_row + col_u4], rv0);
    unpack_bf16x8(res_u4[(row * 4 + 1) * vecs_per_row + col_u4], rv1);
    unpack_bf16x8(res_u4[(row * 4 + 2) * vecs_per_row + col_u4], rv2);
    unpack_bf16x8(res_u4[(row * 4 + 3) * vecs_per_row + col_u4], rv3);

    float o0[8], o1[8], o2[8], o3[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        o0[k] = ps0 * sv[k] + cb[0] * rv0[k] + cb[4] * rv1[k] + cb[8] * rv2[k] + cb[12] * rv3[k];
        o1[k] = ps1 * sv[k] + cb[1] * rv0[k] + cb[5] * rv1[k] + cb[9] * rv2[k] + cb[13] * rv3[k];
        o2[k] = ps2 * sv[k] + cb[2] * rv0[k] + cb[6] * rv1[k] + cb[10] * rv2[k] + cb[14] * rv3[k];
        o3[k] = ps3 * sv[k] + cb[3] * rv0[k] + cb[7] * rv1[k] + cb[11] * rv2[k] + cb[15] * rv3[k];
    }
    out_u4[(row * 4 + 0) * vecs_per_row + col_u4] = pack_bf16x8(o0);
    out_u4[(row * 4 + 1) * vecs_per_row + col_u4] = pack_bf16x8(o1);
    out_u4[(row * 4 + 2) * vecs_per_row + col_u4] = pack_bf16x8(o2);
    out_u4[(row * 4 + 3) * vecs_per_row + col_u4] = pack_bf16x8(o3);
}

}  // namespace
