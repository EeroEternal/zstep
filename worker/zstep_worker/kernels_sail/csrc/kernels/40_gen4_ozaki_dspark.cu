namespace {

__global__ void mhc_post_vec_bf16_kernel(
    const uint4* __restrict__ sub_u4,
    const uint4* __restrict__ res_u4,
    const float* __restrict__ post_mix,
    const float* __restrict__ comb_mix,
    uint4* __restrict__ out_u4,
    int vecs_per_row) {
    const int64_t row = blockIdx.x;
    for (int c = blockIdx.y * blockDim.x + threadIdx.x;
         c < vecs_per_row;
         c += gridDim.y * blockDim.x) {
        const int64_t vec_idx = row * vecs_per_row + c;
        apply_mhc_post_u4_vec(
            sub_u4[vec_idx], res_u4, post_mix, comb_mix, out_u4, vec_idx, vecs_per_row);
    }
}

__global__ void icn_allreduce_mhc_post_bf16_kernel(
    const uint4* __restrict__ input,
    const uint4* __restrict__ res_u4,
    const float* __restrict__ post_mix,
    const float* __restrict__ comb_mix,
    uint4* __restrict__ out_u4,
    uint64_t* __restrict__ control,
    const std::uintptr_t* __restrict__ peer_ptrs,
    const volatile uint64_t* __restrict__ abort_ptr,
    int64_t slot_stride_bytes,
    int64_t oneshot_max_vecs,
    int64_t num_vecs,
    int vecs_per_row,
    int rank,
    int world_size) {
    __shared__ unsigned long long s_step;
    __shared__ int s_abort;
    __shared__ char* s_peers[kMaxRanks];

    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int gdim = gridDim.x;
    if (tid < world_size) {
        s_peers[tid] = reinterpret_cast<char*>(peer_ptrs[tid]);
    }
    if (tid == 0) {
        const unsigned long long next = static_cast<unsigned long long>(control[bid] + 1ULL);
        control[bid] = next;
        s_step = next;
        s_abort = 0;
    }
    __syncthreads();

    const unsigned long long step = s_step;
    const int slot = static_cast<int>((step - 1ULL) & (kRingSlots - 1));
    char* my_base = s_peers[rank];

    if (world_size == 2) {
        const int peer = rank ^ 1;
        if (step > kRingSlots) {
            const unsigned long long min_done = step - kRingSlots;
            if (tid == 0) {
                if (!spin_wait_flag(
                        flag_slot_ptr(my_base, kDoneFlagsBase, slot, bid, 0, peer),
                        min_done,
                        abort_ptr)) {
                    s_abort = 1;
                }
            }
            __syncthreads();
            if (s_abort) return;
        }

        const int64_t slot_off = kDataBaseOffset + static_cast<int64_t>(slot) * slot_stride_bytes;
        uint4* __restrict__ peer_dst = reinterpret_cast<uint4*>(s_peers[peer] + slot_off);
        for (int64_t idx = static_cast<int64_t>(bid) * blockDim.x + tid;
             idx < num_vecs;
             idx += static_cast<int64_t>(gdim) * blockDim.x) {
            peer_dst[idx] = input[idx];
        }
        __syncthreads();
        __threadfence_system();
        if (tid == 0) {
            atomicExch(flag_slot_ptr(s_peers[peer], kReadyFlagsBase, slot, bid, 0, rank), step);
            if (!spin_wait_flag(
                    flag_slot_ptr(my_base, kReadyFlagsBase, slot, bid, 0, peer),
                    step,
                    abort_ptr)) {
                s_abort = 1;
            }
        }
        __syncthreads();
        if (s_abort) return;
        __threadfence_system();

        const uint4* __restrict__ my_inbox = reinterpret_cast<const uint4*>(my_base + slot_off);
        for (int64_t idx = static_cast<int64_t>(bid) * blockDim.x + tid;
             idx < num_vecs;
             idx += static_cast<int64_t>(gdim) * blockDim.x) {
            float a[8], b[8];
            unpack_bf16x8(input[idx], a);
            unpack_bf16x8(__ldcv(my_inbox + idx), b);
            #pragma unroll
            for (int k = 0; k < 8; ++k) a[k] += b[k];
            const uint4 packed = pack_bf16x8(a);
            apply_mhc_post_u4_vec(packed, res_u4, post_mix, comb_mix, out_u4, idx, vecs_per_row);
        }
        __syncthreads();
        __threadfence_system();
        if (tid == 0) {
            atomicExch(flag_slot_ptr(s_peers[peer], kDoneFlagsBase, slot, bid, 0, rank), step);
        }
        return;
    }

    if (step > kRingSlots) {
        const unsigned long long min_done = step - kRingSlots;
        if (tid < world_size) {
            if (!spin_wait_flag(
                    flag_slot_ptr(my_base, kDoneFlagsBase, slot, bid, 0, tid),
                    min_done,
                    abort_ptr)) {
                s_abort = 1;
            }
        }
        __syncthreads();
        if (s_abort) return;
    }

    const int64_t slot_off = kDataBaseOffset + static_cast<int64_t>(slot) * slot_stride_bytes;
    const int64_t rank_inbox_stride = slot_stride_bytes / (2 * world_size);

    if (num_vecs <= oneshot_max_vecs) {
        for (int step_p = 0; step_p < world_size; ++step_p) {
            int p = rank + step_p;
            if (p >= world_size) p -= world_size;
            uint4* __restrict__ dst = reinterpret_cast<uint4*>(
                s_peers[p] + slot_off + static_cast<int64_t>(rank) * rank_inbox_stride);
            for (int64_t idx = static_cast<int64_t>(bid) * blockDim.x + tid;
                 idx < num_vecs;
                 idx += static_cast<int64_t>(gdim) * blockDim.x) {
                dst[idx] = input[idx];
            }
        }
        __syncthreads();
        __threadfence_system();
        if (tid < world_size) {
            atomicExch(flag_slot_ptr(s_peers[tid], kReadyFlagsBase, slot, bid, 0, rank), step);
            if (!spin_wait_flag(
                    flag_slot_ptr(my_base, kReadyFlagsBase, slot, bid, 0, tid),
                    step,
                    abort_ptr)) {
                s_abort = 1;
            }
        }
        __syncthreads();
        if (s_abort) return;
        __threadfence_system();

        for (int64_t idx = static_cast<int64_t>(bid) * blockDim.x + tid;
             idx < num_vecs;
             idx += static_cast<int64_t>(gdim) * blockDim.x) {
            float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            for (int src = 0; src < world_size; ++src) {
                const uint4* src_buf = reinterpret_cast<const uint4*>(
                    my_base + slot_off + static_cast<int64_t>(src) * rank_inbox_stride);
                float vals[8];
                unpack_bf16x8(__ldcv(src_buf + idx), vals);
                #pragma unroll
                for (int k = 0; k < 8; ++k) acc[k] += vals[k];
            }
            const uint4 packed = pack_bf16x8(acc);
            apply_mhc_post_u4_vec(packed, res_u4, post_mix, comb_mix, out_u4, idx, vecs_per_row);
        }
    } else {
        const int64_t chunk_vecs = (num_vecs + world_size - 1) / world_size;
        for (int step_p = 0; step_p < world_size; ++step_p) {
            int p = rank + step_p;
            if (p >= world_size) p -= world_size;
            const int64_t p_start = static_cast<int64_t>(p) * chunk_vecs;
            const int64_t p_end = min(num_vecs, p_start + chunk_vecs);
            uint4* __restrict__ dst = reinterpret_cast<uint4*>(
                s_peers[p] + slot_off + static_cast<int64_t>(rank) * rank_inbox_stride);
            for (int64_t local_i = static_cast<int64_t>(bid) * blockDim.x + tid;
                 p_start + local_i < p_end;
                 local_i += static_cast<int64_t>(gdim) * blockDim.x) {
                dst[local_i] = input[p_start + local_i];
            }
        }
        __syncthreads();
        __threadfence_system();
        if (tid < world_size) {
            atomicExch(flag_slot_ptr(s_peers[tid], kReadyFlagsBase, slot, bid, 0, rank), step);
            if (!spin_wait_flag(
                    flag_slot_ptr(my_base, kReadyFlagsBase, slot, bid, 0, tid),
                    step,
                    abort_ptr)) {
                s_abort = 1;
            }
        }
        __syncthreads();
        if (s_abort) return;
        __threadfence_system();

        const int64_t my_start = static_cast<int64_t>(rank) * chunk_vecs;
        const int64_t my_end = min(num_vecs, my_start + chunk_vecs);
        const int64_t ag_base_off = slot_off + slot_stride_bytes / 2;
        for (int64_t local_i = static_cast<int64_t>(bid) * blockDim.x + tid;
             my_start + local_i < my_end;
             local_i += static_cast<int64_t>(gdim) * blockDim.x) {
            float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            for (int src = 0; src < world_size; ++src) {
                const uint4* src_buf = reinterpret_cast<const uint4*>(
                    my_base + slot_off + static_cast<int64_t>(src) * rank_inbox_stride);
                float vals[8];
                unpack_bf16x8(__ldcv(src_buf + local_i), vals);
                #pragma unroll
                for (int k = 0; k < 8; ++k) acc[k] += vals[k];
            }
            const uint4 packed = pack_bf16x8(acc);
            for (int step_p = 1; step_p < world_size; ++step_p) {
                int p = rank + step_p;
                if (p >= world_size) p -= world_size;
                uint4* __restrict__ ag_dst = reinterpret_cast<uint4*>(
                    s_peers[p] + ag_base_off + static_cast<int64_t>(rank) * rank_inbox_stride);
                ag_dst[local_i] = packed;
            }
            apply_mhc_post_u4_vec(
                packed, res_u4, post_mix, comb_mix, out_u4, my_start + local_i, vecs_per_row);
        }

        __syncthreads();
        __threadfence_system();
        if (tid < world_size) {
            atomicExch(flag_slot_ptr(s_peers[tid], kReadyFlagsBase, slot, bid, 1, rank), step);
            if (!spin_wait_flag(
                    flag_slot_ptr(my_base, kReadyFlagsBase, slot, bid, 1, tid),
                    step,
                    abort_ptr)) {
                s_abort = 1;
            }
        }
        __syncthreads();
        if (s_abort) return;
        __threadfence_system();

        for (int step_s = 1; step_s < world_size; ++step_s) {
            int src = rank + step_s;
            if (src >= world_size) src -= world_size;
            const int64_t s_start = static_cast<int64_t>(src) * chunk_vecs;
            const int64_t s_end = min(num_vecs, s_start + chunk_vecs);
            const uint4* ag_src = reinterpret_cast<const uint4*>(
                my_base + ag_base_off + static_cast<int64_t>(src) * rank_inbox_stride);
            for (int64_t local_i = static_cast<int64_t>(bid) * blockDim.x + tid;
                 s_start + local_i < s_end;
                 local_i += static_cast<int64_t>(gdim) * blockDim.x) {
                const uint4 packed = __ldcv(ag_src + local_i);
                apply_mhc_post_u4_vec(
                    packed, res_u4, post_mix, comb_mix, out_u4, s_start + local_i, vecs_per_row);
            }
        }
    }

    __syncthreads();
    __threadfence_system();
    if (tid < world_size) {
        atomicExch(flag_slot_ptr(s_peers[tid], kDoneFlagsBase, slot, bid, 0, rank), step);
    }
}

// 16-lane warp-parallel Sinkhorn (`lane 0..15` holds `comb[r][c]`, zero shared memory).
__device__ __forceinline__ void run_sinkhorn_warp32(
    const float* s_raw_mixes,
    const float* hc_scale,
    const float* hc_base,
    float* pre_out,
    float* post_out,
    float* comb_out,
    float hc_eps,
    int sinkhorn_iters,
    int lane) {
    if (lane < 4) {
        pre_out[lane] =
            (1.0f / (1.0f + expf(-(s_raw_mixes[lane] * hc_scale[0] + hc_base[lane])))) + hc_eps;
        post_out[lane] =
            2.0f / (1.0f + expf(-(s_raw_mixes[lane + 4] * hc_scale[1] + hc_base[lane + 4])));
    }
    float val = (lane < 16) ? (s_raw_mixes[8 + lane] * hc_scale[2] + hc_base[8 + lane]) : 0.0f;
    float rmax = fmaxf(val, __shfl_xor_sync(0xFFFFFFFFU, val, 1));
    rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFU, rmax, 2));
    float c_val = (lane < 16) ? expf(val - rmax) : 0.0f;
    float rsum = c_val + __shfl_xor_sync(0xFFFFFFFFU, c_val, 1);
    rsum += __shfl_xor_sync(0xFFFFFFFFU, rsum, 2);
    c_val = (lane < 16) ? (c_val / rsum + hc_eps) : 0.0f;

    float csum = c_val + __shfl_xor_sync(0xFFFFFFFFU, c_val, 4);
    csum += __shfl_xor_sync(0xFFFFFFFFU, csum, 8);
    c_val = (lane < 16) ? (c_val / (csum + hc_eps)) : 0.0f;

    for (int iter = 0; iter < sinkhorn_iters - 1; ++iter) {
        float rs = c_val + __shfl_xor_sync(0xFFFFFFFFU, c_val, 1);
        rs += __shfl_xor_sync(0xFFFFFFFFU, rs, 2);
        c_val = (lane < 16) ? (c_val / (rs + hc_eps)) : 0.0f;

        float cs = c_val + __shfl_xor_sync(0xFFFFFFFFU, c_val, 4);
        cs += __shfl_xor_sync(0xFFFFFFFFU, cs, 8);
        c_val = (lane < 16) ? (c_val / (cs + hc_eps)) : 0.0f;
    }
    if (lane < 16) {
        comb_out[lane] = c_val;
    }
}

// Single-kernel 128-bit vectorized Split-K mHC + self-resetting arrival counter + warp Sinkhorn.
__global__ void mhc_vec_single_splitk_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ hc_fn,
    const float* __restrict__ hc_scale,
    const float* __restrict__ hc_base,
    float* __restrict__ partial_out,
    int32_t* __restrict__ splitk_counters,
    float* __restrict__ pre_out,
    float* __restrict__ post_out,
    float* __restrict__ comb_out,
    int split_k,
    float norm_eps,
    float hc_eps,
    int sinkhorn_iters) {
    constexpr int kHcDim = 20480;
    constexpr int kVecs = kHcDim / 8;  // 2560 uint4s per row
    constexpr int kMixHc = 24;
    __shared__ float s_warp[8][kMixHc + 1];
    __shared__ float s_mixes[kMixHc];
    __shared__ int s_is_last;

    const int64_t row = blockIdx.x;
    const int sk = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const int vecs_per_split = kVecs / split_k;
    const int v_start = sk * vecs_per_split;
    const int v_end = v_start + vecs_per_split;
    const uint4* row_x_u4 = reinterpret_cast<const uint4*>(x + row * kHcDim);

    float sq = 0.0f;
    float dots[kMixHc];
    #pragma unroll
    for (int m = 0; m < kMixHc; ++m) dots[m] = 0.0f;

    for (int v = v_start + tid; v < v_end; v += 256) {
        float xv[8];
        unpack_bf16x8(row_x_u4[v], xv);
        #pragma unroll
        for (int i = 0; i < 8; ++i) sq += xv[i] * xv[i];
        const int col_base = v * 8;
        #pragma unroll
        for (int m = 0; m < kMixHc; ++m) {
            const float4* fn_f4 = reinterpret_cast<const float4*>(hc_fn + m * kHcDim + col_base);
            const float4 f0 = fn_f4[0];
            const float4 f1 = fn_f4[1];
            dots[m] += xv[0] * f0.x + xv[1] * f0.y + xv[2] * f0.z + xv[3] * f0.w
                     + xv[4] * f1.x + xv[5] * f1.y + xv[6] * f1.z + xv[7] * f1.w;
        }
    }

    sq = warp_sum(sq);
    if (lane == 0) s_warp[warp][0] = sq;
    #pragma unroll
    for (int m = 0; m < kMixHc; ++m) {
        const float ms = warp_sum(dots[m]);
        if (lane == 0) s_warp[warp][1 + m] = ms;
    }
    __syncthreads();

    if (split_k <= 1) {
        if (tid < kMixHc + 1) {
            float sum_v = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) sum_v += s_warp[w][tid];
            s_warp[0][tid] = sum_v;
        }
        __syncthreads();
        if (tid < kMixHc) {
            const float inv_rms = rsqrtf(s_warp[0][0] * (1.0f / 20480.0f) + norm_eps);
            s_mixes[tid] = s_warp[0][1 + tid] * inv_rms;
        }
        __syncthreads();
        if (warp == 0) {
            run_sinkhorn_warp32(
                s_mixes,
                hc_scale,
                hc_base,
                pre_out + row * 4,
                post_out + row * 4,
                comb_out + row * 16,
                hc_eps,
                sinkhorn_iters,
                lane);
        }
        return;
    }

    if (tid < kMixHc + 1) {
        float sum_v = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) sum_v += s_warp[w][tid];
        volatile float* dst = reinterpret_cast<volatile float*>(
            partial_out + (row * split_k + sk) * (kMixHc + 1));
        dst[tid] = sum_v;
    }
    __syncthreads();
    __threadfence();

    if (tid == 0) {
        const int prev = atomicAdd(&splitk_counters[row], 1);
        if (prev == split_k - 1) {
            atomicExch(&splitk_counters[row], 0);
            s_is_last = 1;
        } else {
            s_is_last = 0;
        }
    }
    __syncthreads();
    if (!s_is_last) return;
    __threadfence();

    if (tid < kMixHc + 1) {
        float acc = 0.0f;
        for (int s = 0; s < split_k; ++s) {
            const volatile float* src = reinterpret_cast<const volatile float*>(
                partial_out + (row * split_k + s) * (kMixHc + 1));
            acc += src[tid];
        }
        s_warp[0][tid] = acc;
    }
    __syncthreads();
    if (tid < kMixHc) {
        const float inv_rms = rsqrtf(s_warp[0][0] * (1.0f / 20480.0f) + norm_eps);
        s_mixes[tid] = s_warp[0][1 + tid] * inv_rms;
    }
    __syncthreads();
    if (warp == 0) {
        run_sinkhorn_warp32(
            s_mixes,
            hc_scale,
            hc_base,
            pre_out + row * 4,
            post_out + row * 4,
            comb_out + row * 16,
            hc_eps,
            sinkhorn_iters,
            lane);
    }
}

// Vectorized RMS + Ozaki 2x24 `[rows, 48]` projection sum + warp-parallel Sinkhorn for prefill.
__global__ void mhc_sinkhorn_ozaki_vec_kernel(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ ozaki_proj,
    const float* __restrict__ hc_scale,
    const float* __restrict__ hc_base,
    float* __restrict__ pre_out,
    float* __restrict__ post_out,
    float* __restrict__ comb_out,
    float norm_eps,
    float hc_eps,
    int sinkhorn_iters) {
    constexpr int kHcDim = 20480;
    constexpr int kVecs = kHcDim / 8;
    __shared__ float s_warp_sq[8];
    __shared__ float s_mixes[24];

    const int64_t row = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const uint4* row_x_u4 = reinterpret_cast<const uint4*>(x + row * kHcDim);

    float sq = 0.0f;
    for (int v = tid; v < kVecs; v += 256) {
        float xv[8];
        unpack_bf16x8(row_x_u4[v], xv);
        #pragma unroll
        for (int i = 0; i < 8; ++i) sq += xv[i] * xv[i];
    }
    sq = warp_sum(sq);
    if (lane == 0) s_warp_sq[warp] = sq;
    __syncthreads();

    if (tid < 24) {
        float total_sq = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) total_sq += s_warp_sq[w];
        const float inv_rms = rsqrtf(total_sq * (1.0f / 20480.0f) + norm_eps);
        const float* pr = ozaki_proj + row * 48;
        s_mixes[tid] = (pr[tid] + pr[24 + tid]) * inv_rms;
    }
    __syncthreads();
    if (warp == 0) {
        run_sinkhorn_warp32(
            s_mixes,
            hc_scale,
            hc_base,
            pre_out + row * 4,
            post_out + row * 4,
            comb_out + row * 16,
            hc_eps,
            sinkhorn_iters,
            lane);
    }
}

// Pass A of fused `cr=2` Compressor: stores trailing `<= 16` even positions per sequence into `comp_state`.
// `comp_state`: `[max_seqs + 2, 8, 2, 512]` FP32; `kv_gate`: `[rows, 1024]` (`is_ozaki2 == 0`) or `[rows, 2048]` (`is_ozaki2 == 1`).
__global__ void compressor_cr2_write_ring_kernel(
    const float* __restrict__ kv_gate,
    int is_ozaki2,
    float* __restrict__ comp_state,
    const int32_t* __restrict__ positions,
    const int64_t* __restrict__ mla_write_pages,
    const int64_t* __restrict__ row_comp_slots,
    const int64_t* __restrict__ row_seq_ids,
    const int32_t* __restrict__ qsl_gpu,
    int uniform_width) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    if (uniform_width == 0 && qsl_gpu != nullptr) {
        const int64_t seq_id = row_seq_ids[row];
        const int seq_end = qsl_gpu[seq_id + 1];
        if (row < seq_end - 16) {
            return;
        }
    }
    const int32_t pos = positions[row];
    const bool valid_even = ((pos & 1) == 0) && (mla_write_pages[row] > 0);
    const int64_t c_slot = valid_even ? row_comp_slots[row] : 0LL;
    if (c_slot <= 0) return;

    const int64_t ring_idx = (pos >> 1) & 7;
    float* dst_kv = comp_state + ((c_slot * 8 + ring_idx) * 2 + 0) * 512;
    float* dst_sc = comp_state + ((c_slot * 8 + ring_idx) * 2 + 1) * 512;

    if (is_ozaki2) {
        const float* r_ptr = kv_gate + static_cast<int64_t>(row) * 2048;
        for (int d = tid; d < 512; d += 256) {
            dst_kv[d] = r_ptr[d] + r_ptr[1024 + d];
            dst_sc[d] = r_ptr[512 + d] + r_ptr[1536 + d];
        }
    } else {
        const float* r_ptr = kv_gate + static_cast<int64_t>(row) * 1024;
        for (int d = tid; d < 512; d += 256) {
            dst_kv[d] = r_ptr[d];
            dst_sc[d] = r_ptr[512 + d];
        }
    }
}

// Pass B of fused `cr=2` Compressor: reads `prev_kv, prev_sc`, pools 2-way softmax -> BF16 -> RMSNorm!
__global__ void compressor_cr2_pool_rmsnorm_kernel(
    const float* __restrict__ kv_gate,
    int is_ozaki2,
    const float* __restrict__ comp_state,
    const int32_t* __restrict__ positions,
    const int64_t* __restrict__ mla_write_pages,
    const int64_t* __restrict__ row_comp_slots,
    const int64_t* __restrict__ row_seq_ids,
    const int32_t* __restrict__ qsl_gpu,
    const __nv_bfloat16* __restrict__ norm_weight,
    __nv_bfloat16* __restrict__ latent_out,
    int32_t* __restrict__ group_pos_out,
    int64_t* __restrict__ mla_in_page_slots_out,
    int uniform_width,
    int lat_pp,
    float norm_eps) {
    __shared__ float s_warp_sq[8];
    __shared__ __nv_bfloat16 s_pooled[512];

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const int32_t pos = positions[row];
    const int64_t mla_page = mla_write_pages[row];
    const bool is_odd = ((pos & 1) == 1) && (mla_page > 0);
    const int32_t grp_pos = (pos > 0) ? (pos - 1) : 0;

    if (tid == 0) {
        group_pos_out[row] = grp_pos;
        mla_in_page_slots_out[row] = is_odd
            ? (mla_page * lat_pp + static_cast<int64_t>((grp_pos % 128) >> 1))
            : 0LL;
    }

    bool use_prev_row = false;
    if (uniform_width == 0 && qsl_gpu != nullptr) {
        const int64_t seq_id = row_seq_ids[row];
        const int seq_beg = qsl_gpu[seq_id];
        use_prev_row = (row > seq_beg);
    }

    const int64_t ring_idx = (pos >> 1) & 7;
    const int64_t state_slot =
        (uniform_width == 0) ? row_comp_slots[row] : (is_odd ? row_comp_slots[row] : 0LL);
    const float* st_kv = comp_state + ((state_slot * 8 + ring_idx) * 2 + 0) * 512;
    const float* st_sc = comp_state + ((state_slot * 8 + ring_idx) * 2 + 1) * 512;

    float sq_sum = 0.0f;
    for (int d = tid; d < 512; d += 256) {
        float c_kv, c_sc, p_kv, p_sc;
        if (is_ozaki2) {
            const float* cur_p = kv_gate + static_cast<int64_t>(row) * 2048;
            c_kv = cur_p[d] + cur_p[1024 + d];
            c_sc = cur_p[512 + d] + cur_p[1536 + d];
            if (use_prev_row) {
                const float* prv_p = kv_gate + static_cast<int64_t>(row - 1) * 2048;
                p_kv = prv_p[d] + prv_p[1024 + d];
                p_sc = prv_p[512 + d] + prv_p[1536 + d];
            } else {
                p_kv = st_kv[d];
                p_sc = st_sc[d];
            }
        } else {
            const float* cur_p = kv_gate + static_cast<int64_t>(row) * 1024;
            c_kv = cur_p[d];
            c_sc = cur_p[512 + d];
            if (use_prev_row) {
                const float* prv_p = kv_gate + static_cast<int64_t>(row - 1) * 1024;
                p_kv = prv_p[d];
                p_sc = prv_p[512 + d];
            } else {
                p_kv = st_kv[d];
                p_sc = st_sc[d];
            }
        }
        const float m_max = fmaxf(p_sc, c_sc);
        const float e0 = expf(p_sc - m_max);
        const float e1 = expf(c_sc - m_max);
        const float denom = fmaxf(e0 + e1, 1.0e-30f);
        const __nv_bfloat16 bf = __float2bfloat16((p_kv * e0 + c_kv * e1) / denom);
        s_pooled[d] = bf;
        const float fv = __bfloat162float(bf);
        sq_sum += fv * fv;
    }

    sq_sum = warp_sum(sq_sum);
    if (lane == 0) s_warp_sq[warp] = sq_sum;
    __syncthreads();
    if (warp == 0) {
        float bsq = (lane < 8) ? s_warp_sq[lane] : 0.0f;
        bsq = warp_sum(bsq);
        if (lane == 0) s_warp_sq[0] = rsqrtf(bsq * (1.0f / 512.0f) + norm_eps);
    }
    __syncthreads();

    const float inv_rms = s_warp_sq[0];
    __nv_bfloat16* out_row = latent_out + static_cast<int64_t>(row) * 512;
    for (int d = tid; d < 512; d += 256) {
        out_row[d] = __float2bfloat16(
            __bfloat162float(s_pooled[d]) * inv_rms * __bfloat162float(norm_weight[d]));
    }
}

// GPU-resident DSpark target verification + draft input staging (zero host sync!).
__global__ void dspark_sail_verify_prep_kernel(
    const int32_t* __restrict__ out_top2_tokens,
    const int32_t* __restrict__ verify_token_ids,
    const int32_t* __restrict__ verify_positions,
    const int64_t* __restrict__ verify_swa_slots,
    const int64_t* __restrict__ seq_meta,
    int32_t* __restrict__ out_acc_lens,
    int64_t* __restrict__ ctx_swa_slots,
    int32_t* __restrict__ draft_tokens,
    int32_t* __restrict__ draft_positions,
    int32_t* __restrict__ draft_last_ctx_pos,
    int b,
    int width,
    int k,
    int32_t noise_token_id) {
    const int s = static_cast<int>(threadIdx.x + blockIdx.x * blockDim.x);
    if (s >= b) return;

    const int64_t ql64 = seq_meta[s * 2 + 0];
    const int64_t max_ctx = seq_meta[s * 2 + 1];
    const int v_base = s * width;
    const int d_base = s * k;

    if (ql64 <= 0) {
        out_acc_lens[s] = 0;
        for (int j = 0; j < width; ++j) {
            ctx_swa_slots[v_base + j] = 0LL;
        }
        draft_tokens[d_base] = 0;
        for (int j = 1; j < k; ++j) {
            draft_tokens[d_base + j] = noise_token_id;
        }
        for (int j = 0; j < k; ++j) {
            draft_positions[d_base + j] = j + 1;
        }
        draft_last_ctx_pos[s] = -1;
        return;
    }

    const int ql = (ql64 > width) ? width : static_cast<int>(ql64);
    int acc = 1;
    for (int j = 1; j < ql; ++j) {
        const int32_t prev_pred = out_top2_tokens[(v_base + j - 1) * 2 + 0];
        const int32_t cur_inp = verify_token_ids[v_base + j];
        if (prev_pred != cur_inp) {
            break;
        }
        acc = j + 1;
    }
    out_acc_lens[s] = acc;

    for (int j = 0; j < width; ++j) {
        const int32_t p_val = verify_positions[v_base + j];
        if (j < acc && p_val >= 0 && static_cast<int64_t>(p_val) < max_ctx) {
            ctx_swa_slots[v_base + j] = verify_swa_slots[v_base + j];
        } else {
            ctx_swa_slots[v_base + j] = 0LL;
        }
    }

    const int32_t last_p = verify_positions[v_base + acc - 1];
    const int32_t anchor = out_top2_tokens[(v_base + acc - 1) * 2 + 0];
    const int64_t pos_next = static_cast<int64_t>(last_p) + 1LL;

    draft_last_ctx_pos[s] = last_p;
    draft_tokens[d_base] = anchor;
    for (int j = 1; j < k; ++j) {
        draft_tokens[d_base + j] = noise_token_id;
    }

    if (pos_next >= max_ctx) {
        for (int j = 0; j < k; ++j) {
            draft_positions[d_base + j] = j + 1;
        }
        return;
    }

    for (int j = 0; j < k; ++j) {
        const int64_t q_pos = pos_next + j;
        const int64_t clamped = (q_pos < max_ctx) ? q_pos : (max_ctx - 1LL);
        draft_positions[d_base + j] = static_cast<int32_t>(clamped >= 0 ? clamped : (j + 1));
    }
}

// Fuses `RMSNorm + RoPE(64) + UE8M0(block=32) + kv_arena` store for DSpark MTP context KV,
// cleanly skipping rejected/padded rows (`ctx_swa_slots[row] <= 0`)!
__global__ void fused_mtp_ctx_kv_epilogue_bf16_kernel(
    const __nv_bfloat16* __restrict__ kv_in,
    const __nv_bfloat16* __restrict__ kv_norm_w,
    const float* __restrict__ cos_sin,
    const int32_t* __restrict__ positions,
    const int64_t* __restrict__ ctx_swa_slots,
    __nv_bfloat16* __restrict__ kv_arena,
    int kv_dim,
    int rope_dim,
    int64_t layer_swa_base,
    float eps) {
    __shared__ float s_warp_kv[8];
    __shared__ __nv_bfloat16 s_kv[512];

    const int64_t row = blockIdx.x;
    const int64_t slot = ctx_swa_slots[row];
    if (slot <= 0) return;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const __nv_bfloat16* row_in = kv_in + row * kv_dim;

    float sq_kv = 0.0f;
    for (int j = tid; j < kv_dim; j += 256) {
        const float v = __bfloat162float(row_in[j]);
        sq_kv += v * v;
    }
    sq_kv = warp_sum(sq_kv);
    if (lane == 0) s_warp_kv[warp] = sq_kv;
    __syncthreads();
    if (warp == 0) {
        float bkv = (lane < 8) ? s_warp_kv[lane] : 0.0f;
        bkv = warp_sum(bkv);
        if (lane == 0) s_warp_kv[0] = rsqrtf(bkv / static_cast<float>(kv_dim) + eps);
    }
    __syncthreads();
    const float inv_kv = s_warp_kv[0];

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

    __nv_bfloat16* kv_dst = kv_arena + (layer_swa_base + slot) * kv_dim;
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

__device__ __forceinline__ float init_fp4_lut_reg(int lane) {
    const uint32_t idx = static_cast<uint32_t>(lane & 15);
    const uint32_t mag = idx & 7U;
    const uint32_t sign = (idx & 8U) << 28;
    const uint32_t abs_bits =
        (mag == 0U) ? 0U : ((mag + 252U - (mag == 1U ? 1U : 0U)) << 22);
    return __uint_as_float(sign | abs_bits);
}

__device__ __forceinline__ void dot32_fp4_x4_shfl(
    const uint4& wg0,
    const uint4& wu0,
    const uint4& wg1,
    const uint4& wu1,
    const float4* s_x_f4,
    float lut_reg,
    float& dg0,
    float& du0,
    float& dg1,
    float& du1) {
    dg0 = 0.0f;
    du0 = 0.0f;
    dg1 = 0.0f;
    du1 = 0.0f;
    const uint32_t wg0_w[4] = {wg0.x, wg0.y, wg0.z, wg0.w};
    const uint32_t wu0_w[4] = {wu0.x, wu0.y, wu0.z, wu0.w};
    const uint32_t wg1_w[4] = {wg1.x, wg1.y, wg1.z, wg1.w};
    const uint32_t wu1_w[4] = {wu1.x, wu1.y, wu1.z, wu1.w};
    #pragma unroll
    for (int wi = 0; wi < 4; ++wi) {
        const float4 xf0 = s_x_f4[2 * wi + 0];
        const float4 xf1 = s_x_f4[2 * wi + 1];
        const float xv[8] = {xf0.x, xf0.y, xf0.z, xf0.w, xf1.x, xf1.y, xf1.z, xf1.w};
        const uint32_t g0w = wg0_w[wi];
        const uint32_t u0w = wu0_w[wi];
        const uint32_t g1w = wg1_w[wi];
        const uint32_t u1w = wu1_w[wi];
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            const float x_ev = xv[2 * b + 0];
            const float x_od = xv[2 * b + 1];
            const uint32_t bg0 = (g0w >> (b * 8)) & 0xFFU;
            const uint32_t bu0 = (u0w >> (b * 8)) & 0xFFU;
            const uint32_t bg1 = (g1w >> (b * 8)) & 0xFFU;
            const uint32_t bu1 = (u1w >> (b * 8)) & 0xFFU;
            dg0 += __shfl_sync(0xFFFFFFFFU, lut_reg, bg0 & 0xFU) * x_ev
                 + __shfl_sync(0xFFFFFFFFU, lut_reg, bg0 >> 4) * x_od;
            du0 += __shfl_sync(0xFFFFFFFFU, lut_reg, bu0 & 0xFU) * x_ev
                 + __shfl_sync(0xFFFFFFFFU, lut_reg, bu0 >> 4) * x_od;
            dg1 += __shfl_sync(0xFFFFFFFFU, lut_reg, bg1 & 0xFU) * x_ev
                 + __shfl_sync(0xFFFFFFFFU, lut_reg, bg1 >> 4) * x_od;
            du1 += __shfl_sync(0xFFFFFFFFU, lut_reg, bu1 & 0xFU) * x_ev
                 + __shfl_sync(0xFFFFFFFFU, lut_reg, bu1 >> 4) * x_od;
        }
    }
}

__global__ void mxfp4_moe_gemv_gate_up_fast_kernel(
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

    const uint4* x_u4 = reinterpret_cast<const uint4*>(
        x + static_cast<int64_t>(token_idx) * hidden_dim);
    float4* s_x_f4 = reinterpret_cast<float4*>(s_x);
    const int hidden_u4 = hidden_dim >> 3;
    for (int j = threadIdx.x; j < hidden_u4; j += blockDim.x) {
        float xv[8];
        unpack_bf16x8(x_u4[j], xv);
        s_x_f4[2 * j + 0] = make_float4(xv[0], xv[1], xv[2], xv[3]);
        s_x_f4[2 * j + 1] = make_float4(xv[4], xv[5], xv[6], xv[7]);
    }
    __syncthreads();

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps_per_block = blockDim.x >> 5;
    const int col0 = (blockIdx.y * warps_per_block + warp) * 2;
    if (col0 >= inter_per_rank) return;
    const int col1 = col0 + 1;

    const float lut_reg = init_fp4_lut_reg(lane);
    const int num_k_groups = hidden_dim >> 5;
    const int64_t expert_rows = 2 * static_cast<int64_t>(inter_per_rank);
    const int64_t rg0 = static_cast<int64_t>(expert_id) * expert_rows + col0;
    const int64_t ru0 = rg0 + inter_per_rank;
    const int64_t rg1 = rg0 + 1;
    const int64_t ru1 = ru0 + 1;

    const uint4* wg0_u4 = reinterpret_cast<const uint4*>(w13_packed + rg0 * (hidden_dim >> 1));
    const uint4* wu0_u4 = reinterpret_cast<const uint4*>(w13_packed + ru0 * (hidden_dim >> 1));
    const uint4* wg1_u4 = reinterpret_cast<const uint4*>(w13_packed + rg1 * (hidden_dim >> 1));
    const uint4* wu1_u4 = reinterpret_cast<const uint4*>(w13_packed + ru1 * (hidden_dim >> 1));
    const uint8_t* sg0 = w13_scale + rg0 * num_k_groups;
    const uint8_t* su0 = w13_scale + ru0 * num_k_groups;
    const uint8_t* sg1 = w13_scale + rg1 * num_k_groups;
    const uint8_t* su1 = w13_scale + ru1 * num_k_groups;

    float g0_acc = 0.0f, u0_acc = 0.0f, g1_acc = 0.0f, u1_acc = 0.0f;
    for (int kg = lane; kg < num_k_groups; kg += 32) {
        float dg0, du0, dg1, du1;
        dot32_fp4_x4_shfl(
            wg0_u4[kg],
            wu0_u4[kg],
            wg1_u4[kg],
            wu1_u4[kg],
            s_x_f4 + kg * 8,
            lut_reg,
            dg0,
            du0,
            dg1,
            du1);
        g0_acc += dg0 * ue8m0_to_f32(sg0[kg]);
        u0_acc += du0 * ue8m0_to_f32(su0[kg]);
        g1_acc += dg1 * ue8m0_to_f32(sg1[kg]);
        u1_acc += du1 * ue8m0_to_f32(su1[kg]);
    }
    g0_acc = warp_sum(g0_acc);
    u0_acc = warp_sum(u0_acc);
    g1_acc = warp_sum(g1_acc);
    u1_acc = warp_sum(u1_acc);

    if (lane == 0) {
        const float wt = topk_weights[pair_idx];
        if (swiglu_limit > 0.0f) {
            u0_acc = fminf(fmaxf(u0_acc, -swiglu_limit), swiglu_limit);
            g0_acc = fminf(g0_acc, swiglu_limit);
            u1_acc = fminf(fmaxf(u1_acc, -swiglu_limit), swiglu_limit);
            g1_acc = fminf(g1_acc, swiglu_limit);
        }
        const float v0 = ((g0_acc / (1.0f + expf(-g0_acc))) * u0_acc) * wt;
        const float v1 = ((g1_acc / (1.0f + expf(-g1_acc))) * u1_acc) * wt;
        __nv_bfloat16* dst = out_inter + static_cast<int64_t>(pair_idx) * inter_per_rank;
        dst[col0] = __float2bfloat16(v0);
        dst[col1] = __float2bfloat16(v1);
    }
}

__global__ void mxfp4_moe_gemv_down_combine_fast_kernel(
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
    __shared__ int32_t s_eids[8];

    const int token_idx = blockIdx.x;
    const int tid = threadIdx.x;
    if (tid < top_k) {
        s_eids[tid] = topk_ids[token_idx * top_k + tid];
    }
    const int total_inter = top_k * inter_per_rank;
    const uint4* inter_u4 = reinterpret_cast<const uint4*>(
        inter + static_cast<int64_t>(token_idx) * total_inter);
    float4* s_inter_f4 = reinterpret_cast<float4*>(s_inter);
    const int total_inter_u4 = total_inter >> 3;
    for (int j = tid; j < total_inter_u4; j += blockDim.x) {
        float iv[8];
        unpack_bf16x8(inter_u4[j], iv);
        s_inter_f4[2 * j + 0] = make_float4(iv[0], iv[1], iv[2], iv[3]);
        s_inter_f4[2 * j + 1] = make_float4(iv[4], iv[5], iv[6], iv[7]);
    }
    __syncthreads();

    const int lane = tid & 31;
    const int sub_lane = tid & 7;
    const int sub_id = tid >> 3;
    const int subs_per_block = blockDim.x >> 3;
    const int warp_col_base = (blockIdx.y * subs_per_block + ((tid >> 5) << 2)) * 2;
    if (warp_col_base >= hidden_dim) return;

    const int col0 = (blockIdx.y * subs_per_block + sub_id) * 2;
    const int col1 = col0 + 1;
    const float lut_reg = init_fp4_lut_reg(lane);

    const int num_k_groups = inter_per_rank >> 5;  // 9
    const int total_groups = top_k * num_k_groups;
    const int total_padded = (total_groups + 7) & ~7;
    const int row_bytes = inter_per_rank >> 1;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (int g_base = 0; g_base < total_padded; g_base += 8) {
        const int g = g_base + sub_lane;
        uint4 w0_u4{0U, 0U, 0U, 0U};
        uint4 w1_u4{0U, 0U, 0U, 0U};
        float sc0 = 0.0f;
        float sc1 = 0.0f;
        const float4* x_f4 = s_inter_f4;
        if (g < total_groups && col0 < hidden_dim) {
            const int k = (num_k_groups == 9) ? ((g * 57) >> 9) : (g / num_k_groups);
            const int kg = g - k * num_k_groups;
            const int eid = s_eids[k];
            if (eid >= 0) {
                const int64_t wr0 = static_cast<int64_t>(eid) * hidden_dim + col0;
                const int64_t wr1 = wr0 + 1;
                w0_u4 = reinterpret_cast<const uint4*>(w2_packed + wr0 * row_bytes)[kg];
                w1_u4 = reinterpret_cast<const uint4*>(w2_packed + wr1 * row_bytes)[kg];
                sc0 = ue8m0_to_f32(w2_scale[wr0 * num_k_groups + kg]);
                sc1 = ue8m0_to_f32(w2_scale[wr1 * num_k_groups + kg]);
                x_f4 = s_inter_f4 + (k * inter_per_rank + kg * 32) / 4;
            }
        }
        const uint32_t w0w[4] = {w0_u4.x, w0_u4.y, w0_u4.z, w0_u4.w};
        const uint32_t w1w[4] = {w1_u4.x, w1_u4.y, w1_u4.z, w1_u4.w};
        float d0 = 0.0f;
        float d1 = 0.0f;
        #pragma unroll
        for (int wi = 0; wi < 4; ++wi) {
            const float4 xf0 = x_f4[2 * wi + 0];
            const float4 xf1 = x_f4[2 * wi + 1];
            const float xv[8] = {xf0.x, xf0.y, xf0.z, xf0.w, xf1.x, xf1.y, xf1.z, xf1.w};
            const uint32_t u0 = w0w[wi];
            const uint32_t u1 = w1w[wi];
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                const uint32_t b0 = (u0 >> (b * 8)) & 0xFFU;
                const uint32_t b1 = (u1 >> (b * 8)) & 0xFFU;
                d0 += __shfl_sync(0xFFFFFFFFU, lut_reg, b0 & 0xFU) * xv[2 * b + 0]
                    + __shfl_sync(0xFFFFFFFFU, lut_reg, b0 >> 4) * xv[2 * b + 1];
                d1 += __shfl_sync(0xFFFFFFFFU, lut_reg, b1 & 0xFU) * xv[2 * b + 0]
                    + __shfl_sync(0xFFFFFFFFU, lut_reg, b1 >> 4) * xv[2 * b + 1];
            }
        }
        acc0 += d0 * sc0;
        acc1 += d1 * sc1;
    }
    #pragma unroll
    for (int mask = 4; mask > 0; mask >>= 1) {
        acc0 += __shfl_xor_sync(0xFFFFFFFFU, acc0, mask);
        acc1 += __shfl_xor_sync(0xFFFFFFFFU, acc1, mask);
    }
    if (sub_lane == 0 && col0 < hidden_dim) {
        const int64_t out_idx = static_cast<int64_t>(token_idx) * hidden_dim + col0;
        out[out_idx + 0] = __float2bfloat16(acc0 + __bfloat162float(shared_out[out_idx + 0]));
        out[out_idx + 1] = __float2bfloat16(acc1 + __bfloat162float(shared_out[out_idx + 1]));
    }
}

__global__ void dequant_mxfp4_tiles_bf16_fast_kernel(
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
    const int lane = threadIdx.x & 31;
    const float lut_reg = init_fp4_lut_reg(lane);

    const uint4* exp_w_u4 = reinterpret_cast<const uint4*>(
        w_packed + static_cast<int64_t>(expert_id) * n_rows * (k_cols >> 1));
    const uint8_t* exp_s = w_scale + static_cast<int64_t>(expert_id) * total_groups;
    uint4* dst_u4 = reinterpret_cast<uint4*>(
        out_bf16 + static_cast<int64_t>(local_t) * n_rows * k_cols);

    const int warp_base = blockIdx.x * blockDim.x + (threadIdx.x & ~31);
    for (int gb = warp_base; gb < total_groups; gb += gridDim.x * blockDim.x) {
        const int g = gb + lane;
        uint4 pk{0U, 0U, 0U, 0U};
        float sc = 0.0f;
        if (g < total_groups) {
            pk = exp_w_u4[g];
            sc = ue8m0_to_f32(exp_s[g]);
        }
        const uint32_t words[4] = {pk.x, pk.y, pk.z, pk.w};
        #pragma unroll
        for (int wi = 0; wi < 4; ++wi) {
            uint4 out_vec;
            __nv_bfloat162* p2 = reinterpret_cast<__nv_bfloat162*>(&out_vec);
            const uint32_t w = words[wi];
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                const uint32_t bv = (w >> (b * 8)) & 0xFFU;
                const float v0 = __shfl_sync(0xFFFFFFFFU, lut_reg, bv & 0xFU) * sc;
                const float v1 = __shfl_sync(0xFFFFFFFFU, lut_reg, bv >> 4) * sc;
                p2[b] = __floats2bfloat162_rn(v0, v1);
            }
            if (g < total_groups) {
                dst_u4[g * 4 + wi] = out_vec;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 9. Generation-5 Long-Context Kernels: Exact Radix Candidate-Block Selector
//    and Arbitrary-Context Exact Radix Top-512 + Ascending MLA Slot Gather
//    (100% CUDA-Graph-safe, zero SMEM O(C) limit, warp-uniform histogram)
// ---------------------------------------------------------------------------

__device__ __forceinline__ uint32_t float_to_sortable_u32(float v) {
    if (!(v == v)) v = -1.0e38f;
    if (v == 0.0f) v = 0.0f;
    const uint32_t u = __float_as_uint(v);
    const uint32_t mask = (u & 0x80000000U) ? 0xFFFFFFFFU : 0x80000000U;
    return u ^ mask;
}

__device__ __forceinline__ float load_masked_indexer_score(
    const float* __restrict__ row_sc,
    const uint32_t* __restrict__ row_cand_mask,
    int c,
    int comp_len,
    int use_cand_mask,
    int cand_block_size,
    int mask_words) {
    if (c >= comp_len) return -1.0e30f;
    if (use_cand_mask) {
        const int blk = (cand_block_size == 8) ? (c >> 3) : (c / cand_block_size);
        const int w = blk >> 5;
        const bool allowed =
            (w < mask_words) && (((row_cand_mask[w] >> (blk & 31)) & 1U) != 0U);
        if (!allowed) return -1.0e20f;
    }
    return row_sc[c];
}

// Computes exact top-`topk_blocks` candidate block bitmask (`block_size=8`, `num_blk <= 8192`).
// Grid: `rows` CTAs, Block: `512` threads. Output: `cand_blk_mask_u32[row, mask_words]`.
__global__ void indexer_candidate_blocks_kernel(
    const float* __restrict__ scores_red,
    const int32_t* __restrict__ positions,
    uint32_t* __restrict__ cand_blk_mask_u32,
    int compress_ratio,
    int eff_max_c,
    int block_size,
    int topk_blocks,
    int mask_words) {
    __shared__ uint32_t s_blk_u32[8192];
    __shared__ int s_hist[2048];
    __shared__ int s_warp_cnt[16];
    __shared__ int s_warp_off[16];
    __shared__ int s_chosen_bin;
    __shared__ int s_chosen_cnt;
    __shared__ int s_rem_after;
    __shared__ int s_chunk_eq_total;

    const int64_t row = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    uint32_t* row_mask = cand_blk_mask_u32 + row * mask_words;
    for (int w = tid; w < mask_words; w += 512) {
        row_mask[w] = 0U;
    }

    const int comp_len = max(0, (positions[row] + 1) / compress_ratio);
    const int active_n = min(comp_len, eff_max_c);
    const int num_blk = (eff_max_c + block_size - 1) / block_size;
    if (active_n <= 0 || num_blk <= 0) return;

    const int active_blks = min(num_blk, (active_n + block_size - 1) / block_size);
    const int last_blk = (comp_len > 0) ? ((comp_len - 1) / block_size) : 0;
    const float* row_sc = scores_red + row * eff_max_c;
    const uint32_t valid_min_u = float_to_sortable_u32(-1.0e29f);

    // Gen-7: Coalesced float4 block-max for block_size==8 + 11-bit early-exit exact radix!
    if (block_size == 8) {
        const int full_blks = active_n >> 3;
        // 2 threads per 8-float block: 256 blocks per 512-thread sweep, 100% coalesced float4 loads!
        for (int b_base = 0; b_base < full_blks; b_base += 256) {
            const int blk = b_base + (tid >> 1);
            const int half = tid & 1;
            float m4 = -1.0e30f;
            if (blk < full_blks) {
                const float4 v = reinterpret_cast<const float4*>(row_sc)[blk * 2 + half];
                m4 = fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w));
            }
            const float m8 = fmaxf(m4, __shfl_xor_sync(0xFFFFFFFFU, m4, 1));
            if (half == 0 && blk < full_blks) {
                const float bmax = (blk == last_blk) ? 1.0e30f : m8;
                s_blk_u32[blk] = float_to_sortable_u32(bmax);
            }
        }
        if (tid == 0 && active_blks > full_blks) {
            const int blk = full_blks;
            float bmax = (blk == last_blk) ? 1.0e30f : -1.0e30f;
            if (blk != last_blk) {
                for (int c = blk * 8; c < active_n; ++c) {
                    bmax = fmaxf(bmax, row_sc[c]);
                }
            }
            s_blk_u32[blk] = float_to_sortable_u32(bmax);
        }
    } else {
        for (int b = tid; b < active_blks; b += 512) {
            float bmax;
            if (b == last_blk) {
                bmax = 1.0e30f;
            } else {
                bmax = -1.0e30f;
                const int c_lo = b * block_size;
                const int c_hi = min(active_n, c_lo + block_size);
                for (int c = c_lo; c < c_hi; ++c) {
                    bmax = fmaxf(bmax, row_sc[c]);
                }
            }
            s_blk_u32[b] = float_to_sortable_u32(bmax);
        }
    }
    __syncthreads();

    if (active_blks <= topk_blocks) {
        for (int b_base = 0; b_base < active_blks; b_base += 512) {
            const int b = b_base + tid;
            const bool keep = (b < active_blks) && (s_blk_u32[b] > valid_min_u);
            const uint32_t keep_mask = __ballot_sync(0xFFFFFFFFU, keep);
            if (lane == 0) {
                const int word_idx = (b_base >> 5) + warp;
                if (word_idx < mask_words) {
                    row_mask[word_idx] = keep_mask;
                }
            }
        }
        return;
    }

    uint32_t prefix = 0U;
    int rem = topk_blocks;
    const int shifts[3] = {21, 10, 0};
    const int nbins_arr[3] = {2048, 2048, 1024};
    const uint32_t bmasks[3] = {0x7FFU, 0x7FFU, 0x3FFU};
    const uint32_t pmasks[3] = {0U, ~0U << 21, ~0U << 10};

    for (int pass = 0; pass < 3; ++pass) {
        const int shift = shifts[pass];
        const int nbins = nbins_arr[pass];
        const uint32_t bmask = bmasks[pass];
        const uint32_t prefix_mask = pmasks[pass];
        for (int i = tid; i < nbins; i += 512) {
            s_hist[i] = 0;
        }
        __syncthreads();

        for (int b_base = 0; b_base < active_blks; b_base += 512) {
            const int b = b_base + tid;
            const bool in_bounds = b < active_blks;
            const uint32_t u = in_bounds ? s_blk_u32[b] : 0U;
            const bool active = in_bounds && ((u & prefix_mask) == prefix);
            const int bin = static_cast<int>((u >> shift) & bmask);
            const int b0 = __shfl_sync(0xFFFFFFFFU, bin, 0);
            const uint32_t same = __ballot_sync(0xFFFFFFFFU, active && (bin == b0));
            if (same == 0xFFFFFFFFU) {
                if (lane == 0) {
                    atomicAdd(&s_hist[b0], 32);
                }
            } else if (active) {
                atomicAdd(&s_hist[bin], 1);
            }
        }
        __syncthreads();

        if (tid == 0) {
            int acc = 0;
            int chosen = 0;
            int chosen_cnt = 0;
            for (int bin = nbins - 1; bin >= 0; --bin) {
                const int cnt = s_hist[bin];
                if (acc + cnt >= rem) {
                    chosen = bin;
                    chosen_cnt = cnt;
                    break;
                }
                acc += cnt;
            }
            s_chosen_bin = chosen;
            s_chosen_cnt = chosen_cnt;
            s_rem_after = rem - acc;
        }
        __syncthreads();

        prefix |= (static_cast<uint32_t>(s_chosen_bin) << shift);
        rem = s_rem_after;
        if (s_chosen_cnt <= rem) {
            break;
        }
    }

    const uint32_t thresh_u = prefix;
    int tie_rem = rem;
    const uint32_t lower_mask = (lane == 0) ? 0U : ((1U << lane) - 1U);

    for (int b_base = 0; b_base < active_blks; b_base += 512) {
        const int b = b_base + tid;
        const bool in_bounds = b < active_blks;
        const uint32_t u = in_bounds ? s_blk_u32[b] : 0U;
        const bool is_gt = in_bounds && (u > thresh_u) && (u > valid_min_u);
        const bool is_eq = in_bounds && (u == thresh_u) && (u > valid_min_u);

        const uint32_t eq_ballot = __ballot_sync(0xFFFFFFFFU, is_eq);
        if (lane == 0) s_warp_cnt[warp] = __popc(eq_ballot);
        __syncthreads();
        if (tid == 0) {
            int run = 0;
            for (int w = 0; w < 16; ++w) {
                const int c = s_warp_cnt[w];
                s_warp_off[w] = run;
                run += c;
            }
            s_chunk_eq_total = run;
        }
        __syncthreads();

        const int local_eq_rank = s_warp_off[warp] + __popc(eq_ballot & lower_mask);
        const bool keep = is_gt || (is_eq && (local_eq_rank < tie_rem));
        const uint32_t keep_mask = __ballot_sync(0xFFFFFFFFU, keep);
        if (lane == 0) {
            const int word_idx = (b_base >> 5) + warp;
            if (word_idx < mask_words) {
                row_mask[word_idx] = keep_mask;
            }
        }
        __syncthreads();
        tie_rem = max(0, tie_rem - s_chunk_eq_total);
    }
}

// Exact Radix Top-512 + strictly-ascending index collection (zero bitonic sort needed!) + MLA slot gather.
// Works for arbitrary `eff_max_c` with optional `cand_blk_mask_u32`. Grid: `rows`, Block: `512`.
__global__ void indexer_longctx_topk512_slots_kernel(
    const float* __restrict__ scores_red,
    const uint32_t* __restrict__ cand_blk_mask_u32,
    const int32_t* __restrict__ mla_bt,
    const int64_t* __restrict__ row_seq_ids,
    const int32_t* __restrict__ positions,
    int32_t* __restrict__ shared_full_topk,
    int compress_ratio,
    int lat_pp,
    int bt_width,
    int eff_max_c,
    int mla_arena_base,
    int use_cand_mask,
    int cand_block_size,
    int mask_words) {
    __shared__ int s_hist[2048];
    __shared__ int32_t s_idx[512];
    __shared__ int s_warp_eq[16];
    __shared__ int s_warp_eq_off[16];
    __shared__ int s_warp_tk[16];
    __shared__ int s_warp_tk_off[16];
    __shared__ int s_chosen_bin;
    __shared__ int s_chosen_cnt;
    __shared__ int s_rem_after;
    __shared__ int s_chunk_eq_total;
    __shared__ int s_chunk_tk_total;

    const int64_t row = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int comp_len = max(0, (positions[row] + 1) / compress_ratio);
    const int active_n = min(comp_len, eff_max_c);
    const int64_t seq_id = row_seq_ids[row];
    const float* row_sc = scores_red + row * eff_max_c;
    const uint32_t* row_cand =
        (use_cand_mask && cand_blk_mask_u32 != nullptr) ? (cand_blk_mask_u32 + row * mask_words) : nullptr;
    int32_t* out_topk = shared_full_topk + row * 640 + 128;

    // Exact O(1) fast path when `active_n <= 512`
    if (active_n <= 512) {
        int32_t slot = -1;
        if (tid < active_n) {
            const float sc = load_masked_indexer_score(
                row_sc, row_cand, tid, comp_len, use_cand_mask, cand_block_size, mask_words);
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

    // Gen-6 R2: 11-bit + 11-bit + conditional 10-bit exact radix top-512 (2 passes for >99% rows)
    uint32_t prefix = 0U;
    int rem = 512;
    const int shifts[3] = {21, 10, 0};
    const int nbins_arr[3] = {2048, 2048, 1024};
    const uint32_t bmasks[3] = {0x7FFU, 0x7FFU, 0x3FFU};
    const uint32_t pmasks[3] = {0U, ~0U << 21, ~0U << 10};

    for (int pass = 0; pass < 3; ++pass) {
        const int shift = shifts[pass];
        const int nbins = nbins_arr[pass];
        const uint32_t bmask = bmasks[pass];
        const uint32_t prefix_mask = pmasks[pass];
        for (int b = tid; b < nbins; b += 512) {
            s_hist[b] = 0;
        }
        __syncthreads();

        for (int c_base = 0; c_base < active_n; c_base += 512) {
            const int c = c_base + tid;
            const bool in_bounds = c < active_n;
            const float sc = in_bounds
                ? load_masked_indexer_score(
                    row_sc, row_cand, c, comp_len, use_cand_mask, cand_block_size, mask_words)
                : -1.0e30f;
            const uint32_t u = in_bounds ? float_to_sortable_u32(sc) : 0U;
            const bool active = in_bounds && ((u & prefix_mask) == prefix);
            const int bin = static_cast<int>((u >> shift) & bmask);
            const int b0 = __shfl_sync(0xFFFFFFFFU, bin, 0);
            const uint32_t same = __ballot_sync(0xFFFFFFFFU, active && (bin == b0));
            if (same == 0xFFFFFFFFU) {
                if (lane == 0) {
                    atomicAdd(&s_hist[b0], 32);
                }
            } else if (active) {
                atomicAdd(&s_hist[bin], 1);
            }
        }
        __syncthreads();

        if (tid == 0) {
            int acc = 0;
            int chosen = 0;
            int chosen_cnt = 0;
            for (int bin = nbins - 1; bin >= 0; --bin) {
                const int cnt = s_hist[bin];
                if (acc + cnt >= rem) {
                    chosen = bin;
                    chosen_cnt = cnt;
                    break;
                }
                acc += cnt;
            }
            s_chosen_bin = chosen;
            s_chosen_cnt = chosen_cnt;
            s_rem_after = rem - acc;
        }
        __syncthreads();

        prefix |= (static_cast<uint32_t>(s_chosen_bin) << shift);
        rem = s_rem_after;
        if (s_chosen_cnt <= rem) {
            break;
        }
    }

    const uint32_t thresh_u = prefix;
    const uint32_t valid_min_u = float_to_sortable_u32(-1.0e19f);
    const uint32_t lower_mask = (lane == 0) ? 0U : ((1U << lane) - 1U);
    s_idx[tid] = -1;
    __syncthreads();

    int out_cnt = 0;
    int tie_rem = rem;
    for (int c_base = 0; c_base < active_n && out_cnt < 512; c_base += 512) {
        const int c = c_base + tid;
        const bool in_bounds = c < active_n;
        const float sc = in_bounds
            ? load_masked_indexer_score(
                row_sc, row_cand, c, comp_len, use_cand_mask, cand_block_size, mask_words)
            : -1.0e30f;
        const uint32_t u = in_bounds ? float_to_sortable_u32(sc) : 0U;
        const bool is_gt = in_bounds && (u > thresh_u);
        const bool is_eq = in_bounds && (u == thresh_u);

        const uint32_t eq_ballot = __ballot_sync(0xFFFFFFFFU, is_eq);
        if (lane == 0) s_warp_eq[warp] = __popc(eq_ballot);
        __syncthreads();
        if (tid == 0) {
            int run = 0;
            for (int w = 0; w < 16; ++w) {
                const int v = s_warp_eq[w];
                s_warp_eq_off[w] = run;
                run += v;
            }
            s_chunk_eq_total = run;
        }
        __syncthreads();

        const int local_eq_rank = s_warp_eq_off[warp] + __popc(eq_ballot & lower_mask);
        const bool take = is_gt || (is_eq && (local_eq_rank < tie_rem));

        const uint32_t tk_ballot = __ballot_sync(0xFFFFFFFFU, take);
        if (lane == 0) s_warp_tk[warp] = __popc(tk_ballot);
        __syncthreads();
        if (tid == 0) {
            int run = 0;
            for (int w = 0; w < 16; ++w) {
                const int v = s_warp_tk[w];
                s_warp_tk_off[w] = run;
                run += v;
            }
            s_chunk_tk_total = run;
        }
        __syncthreads();

        if (take) {
            const int dst_pos = out_cnt + s_warp_tk_off[warp] + __popc(tk_ballot & lower_mask);
            if (dst_pos < 512) {
                s_idx[dst_pos] = (u > valid_min_u) ? c : -1;
            }
        }
        out_cnt += s_chunk_tk_total;
        tie_rem = max(0, tie_rem - s_chunk_eq_total);
        __syncthreads();
    }

    const int32_t c_pick = s_idx[tid];
    int32_t slot = -1;
    if (c_pick >= 0 && c_pick < comp_len) {
        const int p_col = c_pick / lat_pp;
        const int32_t phys_p =
            (p_col < bt_width) ? mla_bt[seq_id * bt_width + p_col] : 0;
        if (phys_p > 0) {
            slot = mla_arena_base + phys_p * lat_pp + (c_pick - p_col * lat_pp);
        }
    }
    out_topk[tid] = slot;
}

// Gen-6: bitwise-OR `cand_blk_mask_u32` across `[rows, mask_words]` and compact active block IDs
// in ascending order into `active_blk_ids_out` + `num_active_blks_out[0]`.
__global__ void cand_mask_tile_union_compact_kernel(
    const uint32_t* __restrict__ cand_blk_mask_u32,
    int32_t* __restrict__ active_blk_ids_out,
    int32_t* __restrict__ num_active_blks_out,
    int rows,
    int mask_words,
    int num_blk) {
    __shared__ uint32_t s_union[256];
    const int tid = threadIdx.x;
    for (int w = tid; w < mask_words; w += blockDim.x) {
        uint32_t acc = 0U;
        for (int r = 0; r < rows; ++r) {
            acc |= cand_blk_mask_u32[static_cast<int64_t>(r) * mask_words + w];
        }
        s_union[w] = acc;
    }
    __syncthreads();
    if (tid == 0) {
        int out_n = 0;
        for (int w = 0; w < mask_words; ++w) {
            uint32_t m = s_union[w];
            while (m != 0U) {
                const int bit = __ffs(static_cast<int>(m)) - 1;
                const int blk = (w << 5) + bit;
                if (blk < num_blk) {
                    active_blk_ids_out[out_n++] = blk;
                }
                m &= (m - 1U);
            }
        }
        num_active_blks_out[0] = out_n;
    }
}

__device__ __forceinline__ float load_compact_masked_indexer_score(
    const float* __restrict__ row_sc,
    const uint32_t* __restrict__ row_cand,
    int ci,
    int orig_blk,
    int orig_c,
    int comp_len,
    int mask_words) {
    if (orig_c >= comp_len) return -1.0e20f;
    if (row_cand != nullptr) {
        const int w = orig_blk >> 5;
        if (w >= mask_words || ((row_cand[w] >> (orig_blk & 31)) & 1U) == 0U) {
            return -1.0e20f;
        }
    }
    return row_sc[ci];
}

// Gen-6: Exact radix top-512 over compact candidate-block scores (`[rows, compact_c]`).
__global__ void indexer_longctx_topk512_compact_slots_kernel(
    const float* __restrict__ scores_red,
    const uint32_t* __restrict__ cand_blk_mask_u32,
    const int32_t* __restrict__ active_blk_ids,
    const int32_t* __restrict__ mla_bt,
    const int64_t* __restrict__ row_seq_ids,
    const int32_t* __restrict__ positions,
    int32_t* __restrict__ shared_full_topk,
    int compress_ratio,
    int lat_pp,
    int bt_width,
    int compact_c,
    int mla_arena_base,
    int cand_block_size,
    int mask_words) {
    __shared__ int s_hist[16][256];
    __shared__ int32_t s_idx[512];
    __shared__ int s_warp_eq[16];
    __shared__ int s_warp_eq_off[16];
    __shared__ int s_warp_tk[16];
    __shared__ int s_warp_tk_off[16];
    __shared__ int s_chosen_bin;
    __shared__ int s_rem_after;
    __shared__ int s_chunk_eq_total;
    __shared__ int s_chunk_tk_total;

    const int64_t row = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int comp_len = max(0, (positions[row] + 1) / compress_ratio);
    const int64_t seq_id = row_seq_ids[row];
    const float* row_sc = scores_red + row * compact_c;
    const uint32_t* row_cand =
        (cand_blk_mask_u32 != nullptr) ? (cand_blk_mask_u32 + row * mask_words) : nullptr;
    int32_t* out_topk = shared_full_topk + row * 640 + 128;

    if (compact_c <= 512) {
        int32_t slot = -1;
        if (tid < compact_c) {
            const int orig_blk = active_blk_ids[tid / cand_block_size];
            const int orig_c = orig_blk * cand_block_size + (tid % cand_block_size);
            const float sc = load_compact_masked_indexer_score(
                row_sc, row_cand, tid, orig_blk, orig_c, comp_len, mask_words);
            if (sc > -1.0e19f) {
                const int p_col = orig_c / lat_pp;
                const int32_t phys_p =
                    (p_col < bt_width) ? mla_bt[seq_id * bt_width + p_col] : 0;
                if (phys_p > 0) {
                    slot = mla_arena_base + phys_p * lat_pp + (orig_c - p_col * lat_pp);
                }
            }
        }
        out_topk[tid] = slot;
        return;
    }

    uint32_t prefix = 0U;
    int rem = 512;
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - 8 * pass;
        const uint32_t prefix_mask = (pass == 0) ? 0U : (~0U << (shift + 8));
        for (int b = lane; b < 256; b += 32) {
            s_hist[warp][b] = 0;
        }
        __syncthreads();

        for (int c_base = 0; c_base < compact_c; c_base += 512) {
            const int ci = c_base + tid;
            const bool in_bounds = ci < compact_c;
            float sc = -1.0e30f;
            if (in_bounds) {
                const int orig_blk = active_blk_ids[ci / cand_block_size];
                const int orig_c = orig_blk * cand_block_size + (ci % cand_block_size);
                sc = load_compact_masked_indexer_score(
                    row_sc, row_cand, ci, orig_blk, orig_c, comp_len, mask_words);
            }
            const uint32_t u = in_bounds ? float_to_sortable_u32(sc) : 0U;
            const bool active = in_bounds && ((u & prefix_mask) == prefix);
            const int bin = static_cast<int>((u >> shift) & 0xFFU);
            const int b0 = __shfl_sync(0xFFFFFFFFU, bin, 0);
            const uint32_t same = __ballot_sync(0xFFFFFFFFU, active && (bin == b0));
            if (same == 0xFFFFFFFFU) {
                if (lane == 0) {
                    s_hist[warp][b0] += 32;
                }
            } else if (active) {
                atomicAdd(&s_hist[warp][bin], 1);
            }
        }
        __syncthreads();

        if (tid < 256) {
            int sum_bin = 0;
            #pragma unroll
            for (int w = 0; w < 16; ++w) {
                sum_bin += s_hist[w][tid];
            }
            s_hist[0][tid] = sum_bin;
        }
        __syncthreads();

        if (tid == 0) {
            int acc = 0;
            int chosen = 0;
            for (int bin = 255; bin >= 0; --bin) {
                const int cnt = s_hist[0][bin];
                if (acc + cnt >= rem) {
                    chosen = bin;
                    break;
                }
                acc += cnt;
            }
            s_chosen_bin = chosen;
            s_rem_after = rem - acc;
        }
        __syncthreads();

        prefix |= (static_cast<uint32_t>(s_chosen_bin) << shift);
        rem = s_rem_after;
    }

    const uint32_t thresh_u = prefix;
    const uint32_t valid_min_u = float_to_sortable_u32(-1.0e19f);
    const uint32_t lower_mask = (lane == 0) ? 0U : ((1U << lane) - 1U);
    s_idx[tid] = -1;
    __syncthreads();

    int out_cnt = 0;
    int tie_rem = rem;
    for (int c_base = 0; c_base < compact_c && out_cnt < 512; c_base += 512) {
        const int ci = c_base + tid;
        const bool in_bounds = ci < compact_c;
        int orig_c = -1;
        float sc = -1.0e30f;
        if (in_bounds) {
            const int orig_blk = active_blk_ids[ci / cand_block_size];
            orig_c = orig_blk * cand_block_size + (ci % cand_block_size);
            sc = load_compact_masked_indexer_score(
                row_sc, row_cand, ci, orig_blk, orig_c, comp_len, mask_words);
        }
        const uint32_t u = in_bounds ? float_to_sortable_u32(sc) : 0U;
        const bool is_gt = in_bounds && (u > thresh_u);
        const bool is_eq = in_bounds && (u == thresh_u);

        const uint32_t eq_ballot = __ballot_sync(0xFFFFFFFFU, is_eq);
        if (lane == 0) s_warp_eq[warp] = __popc(eq_ballot);
        __syncthreads();
        if (tid == 0) {
            int run = 0;
            for (int w = 0; w < 16; ++w) {
                const int v = s_warp_eq[w];
                s_warp_eq_off[w] = run;
                run += v;
            }
            s_chunk_eq_total = run;
        }
        __syncthreads();

        const int local_eq_rank = s_warp_eq_off[warp] + __popc(eq_ballot & lower_mask);
        const bool take = is_gt || (is_eq && (local_eq_rank < tie_rem));

        const uint32_t tk_ballot = __ballot_sync(0xFFFFFFFFU, take);
        if (lane == 0) s_warp_tk[warp] = __popc(tk_ballot);
        __syncthreads();
        if (tid == 0) {
            int run = 0;
            for (int w = 0; w < 16; ++w) {
                const int v = s_warp_tk[w];
                s_warp_tk_off[w] = run;
                run += v;
            }
            s_chunk_tk_total = run;
        }
        __syncthreads();

        if (take) {
            const int dst_pos = out_cnt + s_warp_tk_off[warp] + __popc(tk_ballot & lower_mask);
            if (dst_pos < 512) {
                s_idx[dst_pos] = (u > valid_min_u) ? orig_c : -1;
            }
        }
        out_cnt += s_chunk_tk_total;
        tie_rem = max(0, tie_rem - s_chunk_eq_total);
        __syncthreads();
    }

    const int32_t c_pick = s_idx[tid];
    int32_t slot = -1;
    if (c_pick >= 0 && c_pick < comp_len) {
        const int p_col = c_pick / lat_pp;
        const int32_t phys_p =
            (p_col < bt_width) ? mla_bt[seq_id * bt_width + p_col] : 0;
        if (phys_p > 0) {
            slot = mla_arena_base + phys_p * lat_pp + (c_pick - p_col * lat_pp);
        }
    }
    out_topk[tid] = slot;
}

}  // namespace

// ---------------------------------------------------------------------------
// Host Launch Wrappers
// ---------------------------------------------------------------------------

std::uintptr_t register_mapped_host_cuda(std::uintptr_t host_address, int64_t bytes) {
    void* host_ptr = reinterpret_cast<void*>(host_address);
    ZSTEP_SAIL_CUDA_CHECK(cudaHostRegister(
        host_ptr,
        static_cast<size_t>(bytes),
        cudaHostRegisterMapped | cudaHostRegisterPortable));
    void* dev_ptr = nullptr;
    ZSTEP_SAIL_CUDA_CHECK(cudaHostGetDevicePointer(&dev_ptr, host_ptr, 0));
    return reinterpret_cast<std::uintptr_t>(dev_ptr);
}

void unregister_mapped_host_cuda(std::uintptr_t host_address) {
    (void)cudaHostUnregister(reinterpret_cast<void*>(host_address));
}

int64_t enable_peer_access_cuda(int peer_device) {
    int cur = -1;
    ZSTEP_SAIL_CUDA_CHECK(cudaGetDevice(&cur));
    if (cur == peer_device) return 1;
    int can = 0;
    ZSTEP_SAIL_CUDA_CHECK(cudaDeviceCanAccessPeer(&can, cur, peer_device));
    if (!can) return 0;
    cudaError_t err = cudaDeviceEnablePeerAccess(peer_device, 0);
    if (err == cudaErrorPeerAccessAlreadyEnabled) {
        (void)cudaGetLastError();
        return 1;
    }
    ZSTEP_SAIL_CUDA_CHECK(err);
    return 1;
}

torch::Tensor alloc_ipc_buffer_cuda(int64_t bytes, torch::Tensor out_ptr_u64) {
    TORCH_CHECK(out_ptr_u64.scalar_type() == at::kLong && out_ptr_u64.numel() >= 1, "out_ptr_u64");
    void* dev_ptr = nullptr;
    ZSTEP_SAIL_CUDA_CHECK(cudaMalloc(&dev_ptr, static_cast<size_t>(bytes)));
    ZSTEP_SAIL_CUDA_CHECK(cudaMemset(dev_ptr, 0, static_cast<size_t>(bytes)));
    ZSTEP_SAIL_CUDA_CHECK(cudaDeviceSynchronize());
    cudaIpcMemHandle_t handle{};
    cudaError_t err = cudaIpcGetMemHandle(&handle, dev_ptr);
    if (err != cudaSuccess) {
        (void)cudaFree(dev_ptr);
        ZSTEP_SAIL_CUDA_CHECK(err);
    }
    auto handle_t = torch::empty({static_cast<int64_t>(sizeof(cudaIpcMemHandle_t))}, torch::kUInt8);
    std::memcpy(handle_t.data_ptr<uint8_t>(), &handle, sizeof(cudaIpcMemHandle_t));
    out_ptr_u64.data_ptr<int64_t>()[0] =
        static_cast<int64_t>(reinterpret_cast<std::uintptr_t>(dev_ptr));
    return handle_t;
}

std::uintptr_t open_ipc_handle_cuda(torch::Tensor handle_u8) {
    TORCH_CHECK(
        handle_u8.scalar_type() == at::kByte &&
            handle_u8.numel() == static_cast<int64_t>(sizeof(cudaIpcMemHandle_t)),
        "invalid handle_u8");
    cudaIpcMemHandle_t handle{};
    std::memcpy(&handle, handle_u8.data_ptr<uint8_t>(), sizeof(cudaIpcMemHandle_t));
    void* peer_ptr = nullptr;
    ZSTEP_SAIL_CUDA_CHECK(
        cudaIpcOpenMemHandle(&peer_ptr, handle, cudaIpcMemLazyEnablePeerAccess));
    return reinterpret_cast<std::uintptr_t>(peer_ptr);
}

void close_ipc_handle_cuda(std::uintptr_t ptr) {
    if (ptr != 0) {
        (void)cudaIpcCloseMemHandle(reinterpret_cast<void*>(ptr));
    }
}

void free_ipc_buffer_cuda(std::uintptr_t ptr) {
    if (ptr != 0) {
        (void)cudaFree(reinterpret_cast<void*>(ptr));
    }
}

