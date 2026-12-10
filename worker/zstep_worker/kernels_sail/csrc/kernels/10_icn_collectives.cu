namespace {

__global__ void icn_allreduce_bf16_kernel(
    const uint4* __restrict__ input,
    uint4* __restrict__ output,
    uint64_t* __restrict__ control,
    const std::uintptr_t* __restrict__ peer_ptrs,
    const volatile uint64_t* __restrict__ abort_ptr,
    int64_t slot_stride_bytes,
    int64_t oneshot_max_vecs,
    int64_t num_vecs,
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

    // Fast 1-hop direct peer push for TP=2 (no self-copy, single barrier, 1x inbox stride).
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
            output[idx] = pack_bf16x8(a);
        }
        __syncthreads();
        __threadfence_system();
        if (tid == 0) {
            atomicExch(flag_slot_ptr(s_peers[peer], kDoneFlagsBase, slot, bid, 0, rank), step);
        }
        return;
    }

    // Ring backpressure across > kRingSlots steps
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
        // One-Shot Push: contiguous 128-bit burst per peer (staggered order avoids incast).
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
            output[idx] = pack_bf16x8(acc);
        }
    } else {
        // Two-Shot Staggered 128-Bit Burst Reduce-Scatter + AllGather over ICNLink.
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

        // Reduce our slice `rank` in FP32 into `output[my_start .. my_end]`
        const int64_t my_start = static_cast<int64_t>(rank) * chunk_vecs;
        const int64_t my_end = min(num_vecs, my_start + chunk_vecs);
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
            output[my_start + local_i] = pack_bf16x8(acc);
        }

        // Shot 2: contiguous 128-bit burst write of reduced slice to each peer (staggered order)
        const int64_t ag_base_off = slot_off + slot_stride_bytes / 2;
        for (int step_p = 1; step_p < world_size; ++step_p) {
            int p = rank + step_p;
            if (p >= world_size) p -= world_size;
            uint4* __restrict__ ag_dst = reinterpret_cast<uint4*>(
                s_peers[p] + ag_base_off + static_cast<int64_t>(rank) * rank_inbox_stride);
            for (int64_t local_i = static_cast<int64_t>(bid) * blockDim.x + tid;
                 my_start + local_i < my_end;
                 local_i += static_cast<int64_t>(gdim) * blockDim.x) {
                ag_dst[local_i] = output[my_start + local_i];
            }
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
                output[s_start + local_i] = __ldcv(ag_src + local_i);
            }
        }
    }

    __syncthreads();
    __threadfence_system();
    if (tid < world_size) {
        atomicExch(flag_slot_ptr(s_peers[tid], kDoneFlagsBase, slot, bid, 0, rank), step);
    }
}

__global__ void icn_allreduce_f32_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    uint64_t* __restrict__ control,
    const std::uintptr_t* __restrict__ peer_ptrs,
    const volatile uint64_t* __restrict__ abort_ptr,
    int64_t slot_stride_bytes,
    int64_t oneshot_max_floats,
    int64_t numel,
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

    if ((numel & 3LL) == 0LL) {
        const int64_t num_vecs = numel >> 2;
        const int64_t oneshot_max_vecs = oneshot_max_floats >> 2;
        const uint4* __restrict__ in_u4 = reinterpret_cast<const uint4*>(input);
        uint4* __restrict__ out_u4 = reinterpret_cast<uint4*>(output);

        if (num_vecs <= oneshot_max_vecs) {
            for (int step_p = 0; step_p < world_size; ++step_p) {
                int p = rank + step_p;
                if (p >= world_size) p -= world_size;
                uint4* __restrict__ dst = reinterpret_cast<uint4*>(
                    s_peers[p] + slot_off + static_cast<int64_t>(rank) * rank_inbox_stride);
                for (int64_t idx = static_cast<int64_t>(bid) * blockDim.x + tid;
                     idx < num_vecs;
                     idx += static_cast<int64_t>(gdim) * blockDim.x) {
                    dst[idx] = in_u4[idx];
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
                float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
                for (int src = 0; src < world_size; ++src) {
                    const uint4* src_buf = reinterpret_cast<const uint4*>(
                        my_base + slot_off + static_cast<int64_t>(src) * rank_inbox_stride);
                    const uint4 v = __ldcv(src_buf + idx);
                    acc0 += __uint_as_float(v.x);
                    acc1 += __uint_as_float(v.y);
                    acc2 += __uint_as_float(v.z);
                    acc3 += __uint_as_float(v.w);
                }
                uint4 packed;
                packed.x = __float_as_uint(acc0);
                packed.y = __float_as_uint(acc1);
                packed.z = __float_as_uint(acc2);
                packed.w = __float_as_uint(acc3);
                out_u4[idx] = packed;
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
                    dst[local_i] = in_u4[p_start + local_i];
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
            for (int64_t local_i = static_cast<int64_t>(bid) * blockDim.x + tid;
                 my_start + local_i < my_end;
                 local_i += static_cast<int64_t>(gdim) * blockDim.x) {
                float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
                for (int src = 0; src < world_size; ++src) {
                    const uint4* src_buf = reinterpret_cast<const uint4*>(
                        my_base + slot_off + static_cast<int64_t>(src) * rank_inbox_stride);
                    const uint4 v = __ldcv(src_buf + local_i);
                    acc0 += __uint_as_float(v.x);
                    acc1 += __uint_as_float(v.y);
                    acc2 += __uint_as_float(v.z);
                    acc3 += __uint_as_float(v.w);
                }
                uint4 packed;
                packed.x = __float_as_uint(acc0);
                packed.y = __float_as_uint(acc1);
                packed.z = __float_as_uint(acc2);
                packed.w = __float_as_uint(acc3);
                out_u4[my_start + local_i] = packed;
            }

            const int64_t ag_base_off = slot_off + slot_stride_bytes / 2;
            for (int step_p = 1; step_p < world_size; ++step_p) {
                int p = rank + step_p;
                if (p >= world_size) p -= world_size;
                uint4* __restrict__ ag_dst = reinterpret_cast<uint4*>(
                    s_peers[p] + ag_base_off + static_cast<int64_t>(rank) * rank_inbox_stride);
                for (int64_t local_i = static_cast<int64_t>(bid) * blockDim.x + tid;
                     my_start + local_i < my_end;
                     local_i += static_cast<int64_t>(gdim) * blockDim.x) {
                    ag_dst[local_i] = out_u4[my_start + local_i];
                }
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
                    out_u4[s_start + local_i] = __ldcv(ag_src + local_i);
                }
            }
        }
    } else if (numel <= oneshot_max_floats) {
        for (int64_t idx = static_cast<int64_t>(bid) * blockDim.x + tid;
             idx < numel;
             idx += static_cast<int64_t>(gdim) * blockDim.x) {
            const float v = input[idx];
            for (int p = 0; p < world_size; ++p) {
                volatile float* dst = reinterpret_cast<volatile float*>(
                    s_peers[p] + slot_off + static_cast<int64_t>(rank) * rank_inbox_stride);
                dst[idx] = v;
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

        for (int64_t idx = static_cast<int64_t>(bid) * blockDim.x + tid;
             idx < numel;
             idx += static_cast<int64_t>(gdim) * blockDim.x) {
            float acc = 0.0f;
            for (int src = 0; src < world_size; ++src) {
                const volatile float* src_buf = reinterpret_cast<const volatile float*>(
                    my_base + slot_off + static_cast<int64_t>(src) * rank_inbox_stride);
                acc += src_buf[idx];
            }
            output[idx] = acc;
        }
    } else {
        const int64_t chunk = (numel + world_size - 1) / world_size;
        for (int p = 0; p < world_size; ++p) {
            const int64_t p_start = static_cast<int64_t>(p) * chunk;
            const int64_t p_end = min(numel, p_start + chunk);
            volatile float* dst = reinterpret_cast<volatile float*>(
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

        const int64_t my_start = static_cast<int64_t>(rank) * chunk;
        const int64_t my_end = min(numel, my_start + chunk);
        const int64_t ag_base_off = slot_off + slot_stride_bytes / 2;
        for (int64_t local_i = static_cast<int64_t>(bid) * blockDim.x + tid;
             my_start + local_i < my_end;
             local_i += static_cast<int64_t>(gdim) * blockDim.x) {
            float acc = 0.0f;
            for (int src = 0; src < world_size; ++src) {
                const volatile float* src_buf = reinterpret_cast<const volatile float*>(
                    my_base + slot_off + static_cast<int64_t>(src) * rank_inbox_stride);
                acc += src_buf[local_i];
            }
            output[my_start + local_i] = acc;
            for (int p = 0; p < world_size; ++p) {
                if (p != rank) {
                    volatile float* ag_dst = reinterpret_cast<volatile float*>(
                        s_peers[p] + ag_base_off + static_cast<int64_t>(rank) * rank_inbox_stride);
                    ag_dst[local_i] = acc;
                }
            }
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

        for (int src = 0; src < world_size; ++src) {
            if (src == rank) continue;
            const int64_t s_start = static_cast<int64_t>(src) * chunk;
            const int64_t s_end = min(numel, s_start + chunk);
            const volatile float* ag_src = reinterpret_cast<const volatile float*>(
                my_base + ag_base_off + static_cast<int64_t>(src) * rank_inbox_stride);
            for (int64_t local_i = static_cast<int64_t>(bid) * blockDim.x + tid;
                 s_start + local_i < s_end;
                 local_i += static_cast<int64_t>(gdim) * blockDim.x) {
                output[s_start + local_i] = ag_src[local_i];
            }
        }
    }

    __syncthreads();
    __threadfence_system();
    if (tid < world_size) {
        atomicExch(flag_slot_ptr(s_peers[tid], kDoneFlagsBase, slot, bid, 0, rank), step);
    }
}

__global__ void icn_allgather_bf16_kernel(
    const uint4* __restrict__ input,
    uint4* __restrict__ output,
    uint64_t* __restrict__ control,
    const std::uintptr_t* __restrict__ peer_ptrs,
    const volatile uint64_t* __restrict__ abort_ptr,
    int64_t slot_stride_bytes,
    int64_t outer_rows,
    int64_t vecs_per_row,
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
    const int64_t rank_inbox_stride = slot_stride_bytes / world_size;
    const int64_t total_in_vecs = outer_rows * vecs_per_row;

    for (int64_t idx = static_cast<int64_t>(bid) * blockDim.x + tid;
         idx < total_in_vecs;
         idx += static_cast<int64_t>(gdim) * blockDim.x) {
        const uint4 v = input[idx];
        const int64_t r = idx / vecs_per_row;
        const int64_t c = idx - r * vecs_per_row;
        output[(r * world_size + rank) * vecs_per_row + c] = v;
        for (int p = 0; p < world_size; ++p) {
            if (p != rank) {
                uint4* dst = reinterpret_cast<uint4*>(
                    s_peers[p] + slot_off + static_cast<int64_t>(rank) * rank_inbox_stride);
                st_volatile_u4(dst + idx, v);
            }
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

    for (int src = 0; src < world_size; ++src) {
        if (src == rank) continue;
        const uint4* src_buf = reinterpret_cast<const uint4*>(
            my_base + slot_off + static_cast<int64_t>(src) * rank_inbox_stride);
        for (int64_t idx = static_cast<int64_t>(bid) * blockDim.x + tid;
             idx < total_in_vecs;
             idx += static_cast<int64_t>(gdim) * blockDim.x) {
            const int64_t r = idx / vecs_per_row;
            const int64_t c = idx - r * vecs_per_row;
            output[(r * world_size + src) * vecs_per_row + c] = ld_volatile_u4(src_buf + idx);
        }
    }

    __syncthreads();
    __threadfence_system();
    if (tid < world_size) {
        atomicExch(flag_slot_ptr(s_peers[tid], kDoneFlagsBase, slot, bid, 0, rank), step);
    }
}

// ---------------------------------------------------------------------------
// 2. Deterministic Local Top-2 + ICNLink P2P Top-2 Gather + Device Token Ops
// ---------------------------------------------------------------------------

struct alignas(8) ValIdxPair {
    float val;
    int32_t tok;
};

struct alignas(16) Top2Acc {
    float v1;
    int32_t i1;
    float v2;
    int32_t i2;
};

__device__ __forceinline__ void merge_candidate(Top2Acc& acc, float v, int32_t idx) {
    if (idx < 0) return;
    if (acc.i1 < 0 || v > acc.v1 || (v == acc.v1 && idx < acc.i1)) {
        acc.v2 = acc.v1;
        acc.i2 = acc.i1;
        acc.v1 = v;
        acc.i1 = idx;
    } else if (acc.i2 < 0 || v > acc.v2 || (v == acc.v2 && idx < acc.i2)) {
        acc.v2 = v;
        acc.i2 = idx;
    }
}

__device__ __forceinline__ void merge_top2(Top2Acc& acc, const Top2Acc& other) {
    merge_candidate(acc, other.v1, other.i1);
    merge_candidate(acc, other.v2, other.i2);
}

__device__ __forceinline__ void warp_reduce_top2(Top2Acc& acc, int active_lanes = 32) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        if (off < active_lanes) {
            Top2Acc other;
            other.v1 = __shfl_xor_sync(0xFFFFFFFFU, acc.v1, off);
            other.i1 = __shfl_xor_sync(0xFFFFFFFFU, acc.i1, off);
            other.v2 = __shfl_xor_sync(0xFFFFFFFFU, acc.v2, off);
            other.i2 = __shfl_xor_sync(0xFFFFFFFFU, acc.i2, off);
            merge_top2(acc, other);
        }
    }
}

__global__ void local_top2_bf16_kernel(
    const __nv_bfloat16* __restrict__ logits,
    float* __restrict__ out_top2_vals,
    int32_t* __restrict__ out_top2_ids,
    int64_t stride_row,
    int vocab_per_rank) {
    __shared__ Top2Acc s_warp[16];
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const __nv_bfloat16* row_ptr = logits + row * stride_row;

    Top2Acc acc{-1.0e38f, -1, -1.0e38f, -1};
    const bool aligned16 = (reinterpret_cast<std::uintptr_t>(row_ptr) & 15U) == 0U;
    if (aligned16) {
        const int num_vecs = vocab_per_rank >> 3;
        const uint4* vec_ptr = reinterpret_cast<const uint4*>(row_ptr);
        for (int vidx = tid; vidx < num_vecs; vidx += 512) {
            float vals[8];
            unpack_bf16x8(vec_ptr[vidx], vals);
            const int base_col = vidx << 3;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float v = vals[j];
                if (acc.i2 < 0 || v >= acc.v2) {
                    merge_candidate(acc, v, base_col + j);
                }
            }
        }
        for (int col = (num_vecs << 3) + tid; col < vocab_per_rank; col += 512) {
            const float v = __bfloat162float(row_ptr[col]);
            if (acc.i2 < 0 || v >= acc.v2) {
                merge_candidate(acc, v, col);
            }
        }
    } else {
        for (int col = tid; col < vocab_per_rank; col += 512) {
            const float v = __bfloat162float(row_ptr[col]);
            if (acc.i2 < 0 || v >= acc.v2) {
                merge_candidate(acc, v, col);
            }
        }
    }

    warp_reduce_top2(acc, 32);
    if (lane == 0) {
        s_warp[warp] = acc;
    }
    __syncthreads();

    if (warp == 0) {
        Top2Acc w_acc = (lane < 16) ? s_warp[lane] : Top2Acc{-1.0e38f, -1, -1.0e38f, -1};
        warp_reduce_top2(w_acc, 16);
        if (lane == 0) {
            out_top2_vals[row * 2 + 0] = w_acc.v1;
            out_top2_vals[row * 2 + 1] = w_acc.v2;
            out_top2_ids[row * 2 + 0] = w_acc.i1;
            out_top2_ids[row * 2 + 1] = w_acc.i2;
        }
    }
}

__global__ void icn_tp8_top2_gather_kernel(
    const float* __restrict__ local_top2_vals,
    const int32_t* __restrict__ local_top2_ids,
    int32_t* __restrict__ out_top2_tokens,
    uint32_t* __restrict__ out_top2_logit_bits,
    uint64_t* __restrict__ step_counter,
    const std::uintptr_t* __restrict__ peer_ptrs,
    const volatile uint64_t* __restrict__ abort_ptr,
    int64_t ipc_base_offset,
    int64_t num_rows,
    int64_t max_rows_per_step,
    int rank,
    int world_size,
    int vocab_per_rank) {
    // Dedicated Top-2 region at `peer_ptrs[p] + ipc_base_offset`:
    // [0..4096): ready flags (4 slots * 8 peers * 64B)
    // [4096..8192): done flags (4 slots * 8 peers * 64B)
    // [8192..): 4 slots * 8 ranks * (max_rows_per_step * 2) * sizeof(ValIdxPair)
    __shared__ unsigned long long s_step;
    __shared__ int s_abort;
    __shared__ char* s_peers[kMaxRanks];

    const int tid = threadIdx.x;
    if (tid < world_size) {
        s_peers[tid] = reinterpret_cast<char*>(peer_ptrs[tid]) + ipc_base_offset;
    }
    if (tid == 0) {
        const unsigned long long next = static_cast<unsigned long long>(step_counter[0] + 1ULL);
        step_counter[0] = next;
        s_step = next;
        s_abort = 0;
    }
    __syncthreads();

    const unsigned long long step = s_step;
    const int slot = static_cast<int>((step - 1ULL) & (kRingSlots - 1));
    char* my_top2_base = s_peers[rank];

    auto top2_ready_ptr = [](char* base, int sl, int pr) {
        return reinterpret_cast<unsigned long long*>(base + (sl * kMaxRanks + pr) * 64);
    };
    auto top2_done_ptr = [](char* base, int sl, int pr) {
        return reinterpret_cast<unsigned long long*>(base + 4096 + (sl * kMaxRanks + pr) * 64);
    };

    if (step > kRingSlots) {
        const unsigned long long min_done = step - kRingSlots;
        if (tid < world_size) {
            if (!spin_wait_flag(top2_done_ptr(my_top2_base, slot, tid), min_done, abort_ptr)) {
                s_abort = 1;
            }
        }
        __syncthreads();
        if (s_abort) return;
    }

    const int64_t pairs_per_rank = max_rows_per_step * 2;
    const int64_t slot_pair_off = static_cast<int64_t>(slot) * (kMaxRanks * pairs_per_rank);
    const int base_tok = rank * vocab_per_rank;

    for (int64_t r = tid; r < num_rows; r += blockDim.x) {
        const float v0 = local_top2_vals[r * 2 + 0];
        const int32_t t0 = base_tok + local_top2_ids[r * 2 + 0];
        const float v1 = local_top2_vals[r * 2 + 1];
        const int32_t t1 = base_tok + local_top2_ids[r * 2 + 1];
        for (int p = 0; p < world_size; ++p) {
            volatile ValIdxPair* dst =
                reinterpret_cast<volatile ValIdxPair*>(s_peers[p] + 8192) + slot_pair_off
                + static_cast<int64_t>(rank) * pairs_per_rank + r * 2;
            dst[0].val = v0;
            dst[0].tok = t0;
            dst[1].val = v1;
            dst[1].tok = t1;
        }
    }
    __syncthreads();
    __threadfence_system();
    if (tid < world_size) {
        atomicExch(top2_ready_ptr(s_peers[tid], slot, rank), step);
        if (!spin_wait_flag(top2_ready_ptr(my_top2_base, slot, tid), step, abort_ptr)) {
            s_abort = 1;
        }
    }
    __syncthreads();
    if (s_abort) return;

    const volatile ValIdxPair* my_slot_pairs =
        reinterpret_cast<const volatile ValIdxPair*>(my_top2_base + 8192) + slot_pair_off;
    for (int64_t r = tid; r < num_rows; r += blockDim.x) {
        Top2Acc acc{-1.0e38f, -1, -1.0e38f, -1};
        for (int src = 0; src < world_size; ++src) {
            const int64_t base_idx = static_cast<int64_t>(src) * pairs_per_rank + r * 2;
            merge_candidate(acc, my_slot_pairs[base_idx + 0].val, my_slot_pairs[base_idx + 0].tok);
            merge_candidate(acc, my_slot_pairs[base_idx + 1].val, my_slot_pairs[base_idx + 1].tok);
        }
        out_top2_tokens[r * 2 + 0] = acc.i1;
        out_top2_tokens[r * 2 + 1] = acc.i2;
        out_top2_logit_bits[r * 2 + 0] = __float_as_uint(acc.v1);
        out_top2_logit_bits[r * 2 + 1] = __float_as_uint(acc.v2);
    }
    __syncthreads();
    __threadfence_system();
    if (tid < world_size) {
        atomicExch(top2_done_ptr(s_peers[tid], slot, rank), step);
    }
}

__global__ void decode_prepare_tokens_kernel(
    int32_t* __restrict__ dec_tokens,
    int32_t* __restrict__ dec_lookback,
    const int32_t* __restrict__ slot_last_tok,
    const int32_t* __restrict__ slot_lookback,
    const int32_t* __restrict__ dec_req_slots,
    const int32_t* __restrict__ dec_mode,
    int bucket,
    int max_seqs) {
    if (dec_mode[0] == 0) return;
    const int i = threadIdx.x;
    if (i < bucket) {
        const int slot = dec_req_slots[i];
        if (slot >= 0 && slot < max_seqs) {
            dec_tokens[i] = slot_last_tok[slot];
            dec_lookback[i * 3 + 0] = slot_lookback[slot * 3 + 0];
            dec_lookback[i * 3 + 1] = slot_lookback[slot * 3 + 1];
            dec_lookback[i * 3 + 2] = slot_lookback[slot * 3 + 2];
        }
    }
}

__global__ void decode_commit_tokens_kernel(
    int32_t* __restrict__ slot_last_tok,
    int32_t* __restrict__ slot_lookback,
    const int32_t* __restrict__ dec_tokens,
    const int32_t* __restrict__ dec_lookback,
    const int32_t* __restrict__ dec_req_slots,
    const int32_t* __restrict__ sampled_tokens,
    int num_active,
    int max_seqs) {
    const int i = threadIdx.x;
    if (i < num_active) {
        const int slot = dec_req_slots[i];
        if (slot >= 0 && slot < max_seqs) {
            const int32_t cur_tok = dec_tokens[i];
            const int32_t lb1 = dec_lookback[i * 3 + 1];
            const int32_t lb2 = dec_lookback[i * 3 + 2];
            slot_lookback[slot * 3 + 0] = lb1;
            slot_lookback[slot * 3 + 1] = lb2;
            slot_lookback[slot * 3 + 2] = cur_tok;
            slot_last_tok[slot] = sampled_tokens[i * 2 + 0];
        }
    }
}

// ---------------------------------------------------------------------------
// 2b. Topology-Aware Pure-ICN 2x4 Hierarchical + 4-Ring Full-Duplex AllReduce
//     (Zero SYS/PCIe/UPI traffic, Zero PCCL/NCCL, Exact FP32, CUDA-Graph-Safe)
// ---------------------------------------------------------------------------
// PPU-ZW810E 8-PPU Rear-Group physical ICN links (`ppu-smi topo -m`):
//   Quad 0 = {0,1,2,3}, Quad 1 = {4,5,6,7} (fully connected intra-quad ICN1/ICN2)
//   Inter-quad bridges: 0<->4 (ICN1), 1<->5 (ICN1), 2<->6 (ICN2), 3<->7 (ICN2)
//   Disjoint Hamiltonian Rings (100% of all 6 physical ICN ports per PPU):
//     Ring 0 (ICN2 CW):  0 -> 1 -> 2 -> 6 -> 5 -> 4 -> 7 -> 3 -> 0
//     Ring 1 (ICN2 CCW): 0 -> 3 -> 7 -> 4 -> 5 -> 6 -> 2 -> 1 -> 0
//     Ring 2 (ICN1 CW):  0 -> 2 -> 3 -> 1 -> 5 -> 7 -> 6 -> 4 -> 0
//     Ring 3 (ICN1 CCW): 0 -> 4 -> 6 -> 7 -> 5 -> 1 -> 3 -> 2 -> 0

__device__ __constant__ int kIcnRingPos[4][8] = {
    {0, 1, 2, 7, 5, 4, 3, 6},
    {0, 7, 6, 1, 3, 4, 5, 2},
    {0, 3, 1, 2, 7, 4, 6, 5},
    {0, 5, 7, 6, 1, 4, 2, 3},
};
__device__ __constant__ int kIcnRingNext[4][8] = {
    {1, 2, 6, 0, 7, 4, 5, 3},
    {3, 0, 1, 7, 5, 6, 2, 4},
    {2, 5, 3, 1, 0, 7, 4, 6},
    {4, 3, 0, 2, 6, 1, 7, 5},
};
__device__ __constant__ int kIcnRingPrev[4][8] = {
    {3, 0, 1, 7, 5, 6, 2, 4},
    {1, 2, 6, 0, 7, 4, 5, 3},
    {4, 3, 0, 2, 6, 1, 7, 5},
    {2, 5, 3, 1, 0, 7, 4, 6},
};

__device__ __forceinline__ void icn_hier_slice_w1122(
    int64_t num_vecs, int k, int64_t& beg, int64_t& end) {
    const int w0 = (k == 0) ? 0 : ((k == 1) ? 1 : ((k == 2) ? 2 : 4));
    const int w1 = (k == 0) ? 1 : ((k == 1) ? 2 : ((k == 2) ? 4 : 6));
    beg = (w0 * num_vecs) / 6;
    end = (w1 * num_vecs) / 6;
}

__device__ __forceinline__ void icn_map_block_to_ring4(
    int bid,
    int gdim,
    int64_t num_vecs,
    int& ring_id,
    int& local_bid,
    int& ring_blks,
    int64_t& ring_beg,
    int64_t& ring_end) {
    const int b0 = (gdim * 2) / 6;
    const int b1 = (gdim * 4) / 6;
    const int b2 = (gdim * 5) / 6;
    const int64_t v0 = (num_vecs * 2) / 6;
    const int64_t v1 = (num_vecs * 4) / 6;
    const int64_t v2 = (num_vecs * 5) / 6;
    if (bid < b0) {
        ring_id = 0;
        local_bid = bid;
        ring_blks = b0;
        ring_beg = 0;
        ring_end = v0;
    } else if (bid < b1) {
        ring_id = 1;
        local_bid = bid - b0;
        ring_blks = b1 - b0;
        ring_beg = v0;
        ring_end = v1;
    } else if (bid < b2) {
        ring_id = 2;
        local_bid = bid - b1;
        ring_blks = b2 - b1;
        ring_beg = v1;
        ring_end = v2;
    } else {
        ring_id = 3;
        local_bid = bid - b2;
        ring_blks = gdim - b2;
        ring_beg = v2;
        ring_end = num_vecs;
    }
}

// Medium-payload (64 KiB < nbytes <= 512 KiB) 2x4 Quad + Bridge Pure-ICN BF16 AllReduce (exact FP32).
__global__ void hier_icn_allreduce_bf16_kernel(
    const uint4* __restrict__ input,
    uint4* __restrict__ output,
    uint64_t* __restrict__ control,
    const std::uintptr_t* __restrict__ peer_ptrs,
    const volatile uint64_t* __restrict__ abort_ptr,
    int64_t slot_stride_bytes,
    int64_t num_vecs,
    int rank) {
    __shared__ unsigned long long s_step;
    __shared__ int s_abort;
    __shared__ char* s_peers[8];

    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int gdim = gridDim.x;
    const int quad = rank >> 2;
    const int lr = rank & 3;
    const int qbase = quad << 2;
    const int partner = rank ^ 4;

    if (tid < 8) {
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

    if (step > kRingSlots) {
        const unsigned long long min_done = step - kRingSlots;
        if (tid < 4 && tid != lr) {
            if (!spin_wait_flag(
                    flag_slot_ptr(my_base, kDoneFlagsBase, slot, bid, 0, tid),
                    min_done,
                    abort_ptr)) {
                s_abort = 1;
            }
        } else if (tid == 4) {
            if (!spin_wait_flag(
                    flag_slot_ptr(my_base, kDoneFlagsBase, slot, bid, 0, 4),
                    min_done,
                    abort_ptr)) {
                s_abort = 1;
            }
        }
        __syncthreads();
        if (s_abort) return;
    }

    const int64_t slot_off = kDataBaseOffset + static_cast<int64_t>(slot) * slot_stride_bytes;
    const int64_t inbox_stride = slot_stride_bytes / (2 * kMaxRanks);
    const int64_t ag_base_off = slot_off + slot_stride_bytes / 2;

    // Phase 1: Intra-Quad Reduce-Scatter (block-striped across 3 direct intra-quad ICN peers)
    const int perm = bid % 3;
    for (int s = 0; s < 3; ++s) {
        const int k = (lr + 1 + ((perm + s) % 3)) & 3;
        int64_t k_beg, k_end;
        icn_hier_slice_w1122(num_vecs, k, k_beg, k_end);
        const int64_t k_len = k_end - k_beg;
        uint4* __restrict__ dst = reinterpret_cast<uint4*>(
            s_peers[qbase + k] + slot_off + static_cast<int64_t>(lr) * inbox_stride);
        for (int64_t i = static_cast<int64_t>(bid) * blockDim.x + tid;
             i < k_len;
             i += static_cast<int64_t>(gdim) * blockDim.x) {
            dst[i] = input[k_beg + i];
        }
    }
    __syncthreads();
    __threadfence_system();
    if (tid < 4 && tid != lr) {
        atomicExch(flag_slot_ptr(s_peers[qbase + tid], kReadyFlagsBase, slot, bid, 0, lr), step);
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

    // Phase 2: Intra-quad FP32 reduce + fused exact-FP32 push to direct inter-quad ICN partner
    int64_t my_beg, my_end;
    icn_hier_slice_w1122(num_vecs, lr, my_beg, my_end);
    const int64_t my_len = my_end - my_beg;
    const uint4* src0 = reinterpret_cast<const uint4*>(
        my_base + slot_off + static_cast<int64_t>((lr + 1) & 3) * inbox_stride);
    const uint4* src1 = reinterpret_cast<const uint4*>(
        my_base + slot_off + static_cast<int64_t>((lr + 2) & 3) * inbox_stride);
    const uint4* src2 = reinterpret_cast<const uint4*>(
        my_base + slot_off + static_cast<int64_t>((lr + 3) & 3) * inbox_stride);
    uint4* __restrict__ p_dst = reinterpret_cast<uint4*>(
        s_peers[partner] + slot_off + 4 * inbox_stride);
    uint4* __restrict__ self_save = reinterpret_cast<uint4*>(
        my_base + slot_off + 5 * inbox_stride);
    for (int64_t i = static_cast<int64_t>(bid) * blockDim.x + tid;
         i < my_len;
         i += static_cast<int64_t>(gdim) * blockDim.x) {
        float acc[8], v0[8], v1[8], v2[8];
        unpack_bf16x8(input[my_beg + i], acc);
        unpack_bf16x8(__ldcv(src0 + i), v0);
        unpack_bf16x8(__ldcv(src1 + i), v1);
        unpack_bf16x8(__ldcv(src2 + i), v2);
        #pragma unroll
        for (int c = 0; c < 8; ++c) acc[c] += v0[c] + v1[c] + v2[c];
        uint4 u0, u1;
        std::memcpy(&u0, acc, 16);
        std::memcpy(&u1, acc + 4, 16);
        self_save[2 * i + 0] = u0;
        self_save[2 * i + 1] = u1;
        p_dst[2 * i + 0] = u0;
        p_dst[2 * i + 1] = u1;
    }
    __syncthreads();
    __threadfence_system();
    if (tid == 0) {
        atomicExch(flag_slot_ptr(s_peers[partner], kReadyFlagsBase, slot, bid, 0, 4), step);
        if (!spin_wait_flag(
                flag_slot_ptr(my_base, kReadyFlagsBase, slot, bid, 0, 4),
                step,
                abort_ptr)) {
            s_abort = 1;
        }
    }
    __syncthreads();
    if (s_abort) return;
    __threadfence_system();

    // Phase 3: Inter-quad exact FP32 sum + fused intra-quad AllGather push
    const int k0 = (lr + 1 + perm) & 3;
    const int k1 = (lr + 1 + ((perm + 1) % 3)) & 3;
    const int k2 = (lr + 1 + ((perm + 2) % 3)) & 3;
    uint4* __restrict__ ag0 = reinterpret_cast<uint4*>(
        s_peers[qbase + k0] + ag_base_off + static_cast<int64_t>(lr) * inbox_stride);
    uint4* __restrict__ ag1 = reinterpret_cast<uint4*>(
        s_peers[qbase + k1] + ag_base_off + static_cast<int64_t>(lr) * inbox_stride);
    uint4* __restrict__ ag2 = reinterpret_cast<uint4*>(
        s_peers[qbase + k2] + ag_base_off + static_cast<int64_t>(lr) * inbox_stride);
    const uint4* partner_in = reinterpret_cast<const uint4*>(
        my_base + slot_off + 4 * inbox_stride);
    const uint4* self_in = reinterpret_cast<const uint4*>(
        my_base + slot_off + 5 * inbox_stride);
    for (int64_t i = static_cast<int64_t>(bid) * blockDim.x + tid;
         i < my_len;
         i += static_cast<int64_t>(gdim) * blockDim.x) {
        uint4 a0u = self_in[2 * i + 0];
        uint4 a1u = self_in[2 * i + 1];
        uint4 b0u = __ldcv(partner_in + 2 * i + 0);
        uint4 b1u = __ldcv(partner_in + 2 * i + 1);
        float a[8], b[8], acc[8];
        std::memcpy(a, &a0u, 16);
        std::memcpy(a + 4, &a1u, 16);
        std::memcpy(b, &b0u, 16);
        std::memcpy(b + 4, &b1u, 16);
        #pragma unroll
        for (int c = 0; c < 8; ++c) acc[c] = a[c] + b[c];
        const uint4 out_v = pack_bf16x8(acc);
        output[my_beg + i] = out_v;
        ag0[i] = out_v;
        ag1[i] = out_v;
        ag2[i] = out_v;
    }
    __syncthreads();
    __threadfence_system();
    if (tid < 4 && tid != lr) {
        atomicExch(flag_slot_ptr(s_peers[qbase + tid], kReadyFlagsBase, slot, bid, 1, lr), step);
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

    for (int s = 0; s < 3; ++s) {
        const int k = (lr + 1 + s) & 3;
        int64_t k_beg, k_end;
        icn_hier_slice_w1122(num_vecs, k, k_beg, k_end);
        const int64_t k_len = k_end - k_beg;
        const uint4* ag_src = reinterpret_cast<const uint4*>(
            my_base + ag_base_off + static_cast<int64_t>(k) * inbox_stride);
        for (int64_t i = static_cast<int64_t>(bid) * blockDim.x + tid;
             i < k_len;
             i += static_cast<int64_t>(gdim) * blockDim.x) {
            output[k_beg + i] = __ldcv(ag_src + i);
        }
    }

    __syncthreads();
    __threadfence_system();
    if (tid < 4 && tid != lr) {
        atomicExch(flag_slot_ptr(s_peers[qbase + tid], kDoneFlagsBase, slot, bid, 0, lr), step);
    } else if (tid == 4) {
        atomicExch(flag_slot_ptr(s_peers[partner], kDoneFlagsBase, slot, bid, 0, 4), step);
    }
}

// Large-payload (> 512 KiB) 4-Ring Full-Duplex ICN2+ICN1 BF16 AllReduce (exact FP32 RS accumulation).
__global__ void ring4_icn_allreduce_bf16_kernel(
    const uint4* __restrict__ input,
    uint4* __restrict__ output,
    uint64_t* __restrict__ control,
    const std::uintptr_t* __restrict__ peer_ptrs,
    const volatile uint64_t* __restrict__ abort_ptr,
    int64_t slot_stride_bytes,
    int64_t num_vecs,
    int rank) {
    __shared__ unsigned long long s_step;
    __shared__ int s_abort;
    __shared__ char* s_my_base;
    __shared__ char* s_next_base;
    __shared__ char* s_prev_base;

    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int gdim = gridDim.x;

    int ring_id, local_bid, ring_blks;
    int64_t ring_beg, ring_end;
    icn_map_block_to_ring4(
        bid, gdim, num_vecs, ring_id, local_bid, ring_blks, ring_beg, ring_end);
    const int rpos = kIcnRingPos[ring_id][rank];
    const int next_p = kIcnRingNext[ring_id][rank];
    const int prev_p = kIcnRingPrev[ring_id][rank];

    if (tid == 0) {
        const unsigned long long next = static_cast<unsigned long long>(control[bid] + 1ULL);
        control[bid] = next;
        s_step = next;
        s_abort = 0;
        s_my_base = reinterpret_cast<char*>(peer_ptrs[rank]);
        s_next_base = reinterpret_cast<char*>(peer_ptrs[next_p]);
        s_prev_base = reinterpret_cast<char*>(peer_ptrs[prev_p]);
    }
    __syncthreads();

    const unsigned long long step = s_step;
    const int slot = static_cast<int>((step - 1ULL) & (kRingSlots - 1));
    char* my_base = s_my_base;
    char* next_base = s_next_base;
    char* prev_base = s_prev_base;

    if (step > kRingSlots) {
        if (tid == 0) {
            if (!spin_wait_flag(
                    flag_slot_ptr(my_base, kDoneFlagsBase, slot, bid, 0, 0),
                    step - kRingSlots,
                    abort_ptr)) {
                s_abort = 1;
            }
        }
        __syncthreads();
        if (s_abort) return;
    }

    const int64_t ring_len = ring_end - ring_beg;
    const int64_t blk_beg = ring_beg + (ring_len * local_bid) / ring_blks;
    const int64_t blk_end = ring_beg + (ring_len * (local_bid + 1)) / ring_blks;
    const int64_t blk_len = blk_end - blk_beg;

    const int64_t slot_off = kDataBaseOffset + static_cast<int64_t>(slot) * slot_stride_bytes;
    const int64_t blk_region_stride = (slot_stride_bytes / gdim) & ~63LL;
    const int64_t sub_buf_stride = (blk_region_stride / 14) & ~63LL;
    char* my_blk_buf = my_base + slot_off + static_cast<int64_t>(bid) * blk_region_stride;
    char* next_blk_buf = next_base + slot_off + static_cast<int64_t>(bid) * blk_region_stride;

    unsigned long long* next_ready = flag_slot_ptr(next_base, kReadyFlagsBase, slot, bid, 0, 0);
    unsigned long long* my_ready = flag_slot_ptr(my_base, kReadyFlagsBase, slot, bid, 0, 0);
    const unsigned long long base_sig = (step - 1ULL) * 14ULL;

    // 7 Reduce-Scatter steps in exact FP32
    for (int s = 0; s < 7; ++s) {
        const int seg = (rpos - s + 8) & 7;
        const int64_t seg_beg = blk_beg + (blk_len * seg) / 8;
        const int64_t seg_end = blk_beg + (blk_len * (seg + 1)) / 8;
        const int64_t seg_len = seg_end - seg_beg;
        uint4* __restrict__ dst = reinterpret_cast<uint4*>(
            next_blk_buf + static_cast<int64_t>(s) * sub_buf_stride);
        if (s == 0) {
            for (int64_t i = tid; i < seg_len; i += blockDim.x) {
                float v[8];
                unpack_bf16x8(input[seg_beg + i], v);
                uint4 u0, u1;
                std::memcpy(&u0, v, 16);
                std::memcpy(&u1, v + 4, 16);
                dst[2 * i + 0] = u0;
                dst[2 * i + 1] = u1;
            }
        } else {
            const uint4* src = reinterpret_cast<const uint4*>(
                my_blk_buf + static_cast<int64_t>(s - 1) * sub_buf_stride);
            for (int64_t i = tid; i < seg_len; i += blockDim.x) {
                uint4 r0 = __ldcv(src + 2 * i + 0);
                uint4 r1 = __ldcv(src + 2 * i + 1);
                float a[8], b[8];
                std::memcpy(a, &r0, 16);
                std::memcpy(a + 4, &r1, 16);
                unpack_bf16x8(input[seg_beg + i], b);
                #pragma unroll
                for (int c = 0; c < 8; ++c) a[c] += b[c];
                uint4 u0, u1;
                std::memcpy(&u0, a, 16);
                std::memcpy(&u1, a + 4, 16);
                dst[2 * i + 0] = u0;
                dst[2 * i + 1] = u1;
            }
        }
        __syncthreads();
        __threadfence_system();
        if (tid == 0) {
            const unsigned long long sig = base_sig + static_cast<unsigned long long>(s + 1);
            atomicExch(next_ready, sig);
            if (!spin_wait_flag(my_ready, sig, abort_ptr)) {
                s_abort = 1;
            }
        }
        __syncthreads();
        if (s_abort) return;
        __threadfence_system();
    }

    // Final reduce + 7 BF16 AllGather steps
    for (int s = 0; s < 7; ++s) {
        const int seg = (rpos + 1 - s + 8) & 7;
        const int64_t seg_beg = blk_beg + (blk_len * seg) / 8;
        const int64_t seg_end = blk_beg + (blk_len * (seg + 1)) / 8;
        const int64_t seg_len = seg_end - seg_beg;
        uint4* __restrict__ dst = reinterpret_cast<uint4*>(
            next_blk_buf + static_cast<int64_t>(7 + s) * sub_buf_stride);
        if (s == 0) {
            const uint4* src = reinterpret_cast<const uint4*>(my_blk_buf + 6 * sub_buf_stride);
            for (int64_t i = tid; i < seg_len; i += blockDim.x) {
                uint4 r0 = __ldcv(src + 2 * i + 0);
                uint4 r1 = __ldcv(src + 2 * i + 1);
                float a[8], b[8];
                std::memcpy(a, &r0, 16);
                std::memcpy(a + 4, &r1, 16);
                unpack_bf16x8(input[seg_beg + i], b);
                #pragma unroll
                for (int c = 0; c < 8; ++c) a[c] += b[c];
                const uint4 fin = pack_bf16x8(a);
                output[seg_beg + i] = fin;
                dst[i] = fin;
            }
        } else {
            const uint4* src = reinterpret_cast<const uint4*>(
                my_blk_buf + static_cast<int64_t>(7 + s - 1) * sub_buf_stride);
            for (int64_t i = tid; i < seg_len; i += blockDim.x) {
                const uint4 fin = __ldcv(src + i);
                output[seg_beg + i] = fin;
                dst[i] = fin;
            }
        }
        __syncthreads();
        __threadfence_system();
        if (tid == 0) {
            const unsigned long long sig = base_sig + static_cast<unsigned long long>(8 + s);
            atomicExch(next_ready, sig);
            if (!spin_wait_flag(my_ready, sig, abort_ptr)) {
                s_abort = 1;
            }
        }
        __syncthreads();
        if (s_abort) return;
        __threadfence_system();
    }

    {
        const int seg = (rpos + 2) & 7;
        const int64_t seg_beg = blk_beg + (blk_len * seg) / 8;
        const int64_t seg_end = blk_beg + (blk_len * (seg + 1)) / 8;
        const int64_t seg_len = seg_end - seg_beg;
        const uint4* src = reinterpret_cast<const uint4*>(my_blk_buf + 13 * sub_buf_stride);
        for (int64_t i = tid; i < seg_len; i += blockDim.x) {
            output[seg_beg + i] = __ldcv(src + i);
        }
    }

    __syncthreads();
    __threadfence_system();
    if (tid == 0) {
        atomicExch(flag_slot_ptr(prev_base, kDoneFlagsBase, slot, bid, 0, 0), step);
    }
}

// Large-payload (> 256 KiB) 4-Ring Full-Duplex ICN2+ICN1 FP32 AllReduce (exact FP32, CUDA-Graph-Safe).
__global__ void ring4_icn_allreduce_f32_kernel(
    const uint4* __restrict__ input,
    uint4* __restrict__ output,
    uint64_t* __restrict__ control,
    const std::uintptr_t* __restrict__ peer_ptrs,
    const volatile uint64_t* __restrict__ abort_ptr,
    int64_t slot_stride_bytes,
    int64_t num_vecs,
    int rank) {
    __shared__ unsigned long long s_step;
    __shared__ int s_abort;
    __shared__ char* s_my_base;
    __shared__ char* s_next_base;
    __shared__ char* s_prev_base;

    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int gdim = gridDim.x;

    int ring_id, local_bid, ring_blks;
    int64_t ring_beg, ring_end;
    icn_map_block_to_ring4(
        bid, gdim, num_vecs, ring_id, local_bid, ring_blks, ring_beg, ring_end);
    const int rpos = kIcnRingPos[ring_id][rank];
    const int next_p = kIcnRingNext[ring_id][rank];
    const int prev_p = kIcnRingPrev[ring_id][rank];

    if (tid == 0) {
        const unsigned long long next = static_cast<unsigned long long>(control[bid] + 1ULL);
        control[bid] = next;
        s_step = next;
        s_abort = 0;
        s_my_base = reinterpret_cast<char*>(peer_ptrs[rank]);
        s_next_base = reinterpret_cast<char*>(peer_ptrs[next_p]);
        s_prev_base = reinterpret_cast<char*>(peer_ptrs[prev_p]);
    }
    __syncthreads();

    const unsigned long long step = s_step;
    const int slot = static_cast<int>((step - 1ULL) & (kRingSlots - 1));
    char* my_base = s_my_base;
    char* next_base = s_next_base;
    char* prev_base = s_prev_base;

    if (step > kRingSlots) {
        if (tid == 0) {
            if (!spin_wait_flag(
                    flag_slot_ptr(my_base, kDoneFlagsBase, slot, bid, 0, 0),
                    step - kRingSlots,
                    abort_ptr)) {
                s_abort = 1;
            }
        }
        __syncthreads();
        if (s_abort) return;
    }

    const int64_t ring_len = ring_end - ring_beg;
    const int64_t blk_beg = ring_beg + (ring_len * local_bid) / ring_blks;
    const int64_t blk_end = ring_beg + (ring_len * (local_bid + 1)) / ring_blks;
    const int64_t blk_len = blk_end - blk_beg;

    const int64_t slot_off = kDataBaseOffset + static_cast<int64_t>(slot) * slot_stride_bytes;
    const int64_t blk_region_stride = (slot_stride_bytes / gdim) & ~63LL;
    const int64_t sub_buf_stride = (blk_region_stride / 14) & ~63LL;
    char* my_blk_buf = my_base + slot_off + static_cast<int64_t>(bid) * blk_region_stride;
    char* next_blk_buf = next_base + slot_off + static_cast<int64_t>(bid) * blk_region_stride;

    unsigned long long* next_ready = flag_slot_ptr(next_base, kReadyFlagsBase, slot, bid, 0, 0);
    unsigned long long* my_ready = flag_slot_ptr(my_base, kReadyFlagsBase, slot, bid, 0, 0);
    const unsigned long long base_sig = (step - 1ULL) * 14ULL;

    for (int s = 0; s < 7; ++s) {
        const int seg = (rpos - s + 8) & 7;
        const int64_t seg_beg = blk_beg + (blk_len * seg) / 8;
        const int64_t seg_end = blk_beg + (blk_len * (seg + 1)) / 8;
        const int64_t seg_len = seg_end - seg_beg;
        uint4* __restrict__ dst = reinterpret_cast<uint4*>(
            next_blk_buf + static_cast<int64_t>(s) * sub_buf_stride);
        if (s == 0) {
            for (int64_t i = tid; i < seg_len; i += blockDim.x) {
                dst[i] = input[seg_beg + i];
            }
        } else {
            const uint4* src = reinterpret_cast<const uint4*>(
                my_blk_buf + static_cast<int64_t>(s - 1) * sub_buf_stride);
            for (int64_t i = tid; i < seg_len; i += blockDim.x) {
                uint4 ru = __ldcv(src + i);
                uint4 iu = input[seg_beg + i];
                float a[4], b[4];
                std::memcpy(a, &ru, 16);
                std::memcpy(b, &iu, 16);
                #pragma unroll
                for (int c = 0; c < 4; ++c) a[c] += b[c];
                uint4 ou;
                std::memcpy(&ou, a, 16);
                dst[i] = ou;
            }
        }
        __syncthreads();
        __threadfence_system();
        if (tid == 0) {
            const unsigned long long sig = base_sig + static_cast<unsigned long long>(s + 1);
            atomicExch(next_ready, sig);
            if (!spin_wait_flag(my_ready, sig, abort_ptr)) {
                s_abort = 1;
            }
        }
        __syncthreads();
        if (s_abort) return;
        __threadfence_system();
    }

    for (int s = 0; s < 7; ++s) {
        const int seg = (rpos + 1 - s + 8) & 7;
        const int64_t seg_beg = blk_beg + (blk_len * seg) / 8;
        const int64_t seg_end = blk_beg + (blk_len * (seg + 1)) / 8;
        const int64_t seg_len = seg_end - seg_beg;
        uint4* __restrict__ dst = reinterpret_cast<uint4*>(
            next_blk_buf + static_cast<int64_t>(7 + s) * sub_buf_stride);
        if (s == 0) {
            const uint4* src = reinterpret_cast<const uint4*>(my_blk_buf + 6 * sub_buf_stride);
            for (int64_t i = tid; i < seg_len; i += blockDim.x) {
                uint4 ru = __ldcv(src + i);
                uint4 iu = input[seg_beg + i];
                float a[4], b[4];
                std::memcpy(a, &ru, 16);
                std::memcpy(b, &iu, 16);
                #pragma unroll
                for (int c = 0; c < 4; ++c) a[c] += b[c];
                uint4 ou;
                std::memcpy(&ou, a, 16);
                output[seg_beg + i] = ou;
                dst[i] = ou;
            }
        } else {
            const uint4* src = reinterpret_cast<const uint4*>(
                my_blk_buf + static_cast<int64_t>(7 + s - 1) * sub_buf_stride);
            for (int64_t i = tid; i < seg_len; i += blockDim.x) {
                const uint4 fin = __ldcv(src + i);
                output[seg_beg + i] = fin;
                dst[i] = fin;
            }
        }
        __syncthreads();
        __threadfence_system();
        if (tid == 0) {
            const unsigned long long sig = base_sig + static_cast<unsigned long long>(8 + s);
            atomicExch(next_ready, sig);
            if (!spin_wait_flag(my_ready, sig, abort_ptr)) {
                s_abort = 1;
            }
        }
        __syncthreads();
        if (s_abort) return;
        __threadfence_system();
    }

    {
        const int seg = (rpos + 2) & 7;
        const int64_t seg_beg = blk_beg + (blk_len * seg) / 8;
        const int64_t seg_end = blk_beg + (blk_len * (seg + 1)) / 8;
        const int64_t seg_len = seg_end - seg_beg;
        const uint4* src = reinterpret_cast<const uint4*>(my_blk_buf + 13 * sub_buf_stride);
        for (int64_t i = tid; i < seg_len; i += blockDim.x) {
            output[seg_beg + i] = __ldcv(src + i);
        }
    }

    __syncthreads();
    __threadfence_system();
    if (tid == 0) {
        atomicExch(flag_slot_ptr(prev_base, kDoneFlagsBase, slot, bid, 0, 0), step);
    }
}

// ---------------------------------------------------------------------------
// 3. RMSNorm + Hyper-Connections (mHC) + RoPE + Inplace Quant Kernels
// ---------------------------------------------------------------------------

}  // namespace
