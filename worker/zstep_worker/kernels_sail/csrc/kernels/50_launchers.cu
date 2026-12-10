void launch_icn_allreduce_bf16_cuda(
    const void* input_ptr,
    void* output_ptr,
    uint64_t* control_ptr,
    const std::uintptr_t* peer_ipc_ptrs,
    std::uintptr_t abort_dev_ptr,
    int64_t slot_stride_bytes,
    int64_t oneshot_max_bytes,
    int64_t num_vecs,
    int rank,
    int world_size,
    int blocks,
    int threads,
    std::uintptr_t stream_handle) {
    auto stream = reinterpret_cast<cudaStream_t>(stream_handle);
    icn_allreduce_bf16_kernel<<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const uint4*>(input_ptr),
        reinterpret_cast<uint4*>(output_ptr),
        control_ptr,
        peer_ipc_ptrs,
        reinterpret_cast<const volatile uint64_t*>(abort_dev_ptr),
        slot_stride_bytes,
        oneshot_max_bytes / 16,
        num_vecs,
        rank,
        world_size);
    ZSTEP_SAIL_CUDA_CHECK(cudaGetLastError());
}

void launch_icn_allreduce_f32_cuda(
    const float* input_ptr,
    float* output_ptr,
    uint64_t* control_ptr,
    const std::uintptr_t* peer_ipc_ptrs,
    std::uintptr_t abort_dev_ptr,
    int64_t slot_stride_bytes,
    int64_t oneshot_max_bytes,
    int64_t numel,
    int rank,
    int world_size,
    int blocks,
    int threads,
    std::uintptr_t stream_handle) {
    auto stream = reinterpret_cast<cudaStream_t>(stream_handle);
    icn_allreduce_f32_kernel<<<blocks, threads, 0, stream>>>(
        input_ptr,
        output_ptr,
        control_ptr,
        peer_ipc_ptrs,
        reinterpret_cast<const volatile uint64_t*>(abort_dev_ptr),
        slot_stride_bytes,
        oneshot_max_bytes / 4,
        numel,
        rank,
        world_size);
    ZSTEP_SAIL_CUDA_CHECK(cudaGetLastError());
}

void launch_icn_allgather_bf16_cuda(
    const void* input_ptr,
    void* output_ptr,
    uint64_t* control_ptr,
    const std::uintptr_t* peer_ipc_ptrs,
    std::uintptr_t abort_dev_ptr,
    int64_t slot_stride_bytes,
    int64_t outer_rows,
    int64_t vecs_per_row,
    int rank,
    int world_size,
    int blocks,
    int threads,
    std::uintptr_t stream_handle) {
    auto stream = reinterpret_cast<cudaStream_t>(stream_handle);
    icn_allgather_bf16_kernel<<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const uint4*>(input_ptr),
        reinterpret_cast<uint4*>(output_ptr),
        control_ptr,
        peer_ipc_ptrs,
        reinterpret_cast<const volatile uint64_t*>(abort_dev_ptr),
        slot_stride_bytes,
        outer_rows,
        vecs_per_row,
        rank,
        world_size);
    ZSTEP_SAIL_CUDA_CHECK(cudaGetLastError());
}

void launch_local_top2_bf16_cuda(
    const void* logits_bf16,
    float* out_top2_vals,
    int32_t* out_top2_ids,
    int64_t num_rows,
    int64_t stride_row,
    int vocab_per_rank,
    std::uintptr_t stream_handle) {
    auto stream = reinterpret_cast<cudaStream_t>(stream_handle);
    local_top2_bf16_kernel<<<static_cast<unsigned>(num_rows), 512, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(logits_bf16),
        out_top2_vals,
        out_top2_ids,
        stride_row,
        vocab_per_rank);
    ZSTEP_SAIL_CUDA_CHECK(cudaGetLastError());
}

void launch_icn_tp8_top2_gather_cuda(
    const float* local_top2_vals,
    const int32_t* local_top2_ids,
    int32_t* out_top2_tokens,
    uint32_t* out_top2_logit_bits,
    uint64_t* step_counter,
    const std::uintptr_t* peer_ipc_ptrs,
    std::uintptr_t abort_dev_ptr,
    int64_t ipc_base_offset,
    int64_t num_rows,
    int64_t max_rows_per_step,
    int rank,
    int world_size,
    int vocab_per_rank,
    std::uintptr_t stream_handle) {
    auto stream = reinterpret_cast<cudaStream_t>(stream_handle);
    icn_tp8_top2_gather_kernel<<<1, 256, 0, stream>>>(
        local_top2_vals,
        local_top2_ids,
        out_top2_tokens,
        out_top2_logit_bits,
        step_counter,
        peer_ipc_ptrs,
        reinterpret_cast<const volatile uint64_t*>(abort_dev_ptr),
        ipc_base_offset,
        num_rows,
        max_rows_per_step,
        rank,
        world_size,
        vocab_per_rank);
    ZSTEP_SAIL_CUDA_CHECK(cudaGetLastError());
}

void launch_decode_prepare_tokens_cuda(
    int32_t* dec_tokens,
    int32_t* dec_lookback,
    const int32_t* slot_last_tok,
    const int32_t* slot_lookback,
    const int32_t* dec_req_slots,
    const int32_t* dec_mode,
    int bucket,
    int max_seqs,
    std::uintptr_t stream_handle) {
    auto stream = reinterpret_cast<cudaStream_t>(stream_handle);
    decode_prepare_tokens_kernel<<<1, 128, 0, stream>>>(
        dec_tokens,
        dec_lookback,
        slot_last_tok,
        slot_lookback,
        dec_req_slots,
        dec_mode,
        bucket,
        max_seqs);
    ZSTEP_SAIL_CUDA_CHECK(cudaGetLastError());
}

void launch_decode_commit_tokens_cuda(
    int32_t* slot_last_tok,
    int32_t* slot_lookback,
    const int32_t* dec_tokens,
    const int32_t* dec_lookback,
    const int32_t* dec_req_slots,
    const int32_t* sampled_tokens,
    int num_active,
    int max_seqs,
    std::uintptr_t stream_handle) {
    auto stream = reinterpret_cast<cudaStream_t>(stream_handle);
    decode_commit_tokens_kernel<<<1, 128, 0, stream>>>(
        slot_last_tok,
        slot_lookback,
        dec_tokens,
        dec_lookback,
        dec_req_slots,
        sampled_tokens,
        num_active,
        max_seqs);
    ZSTEP_SAIL_CUDA_CHECK(cudaGetLastError());
}

void launch_rmsnorm_bf16_cuda(
    const void* x_ptr,
    const void* weight_ptr,
    void* out_ptr,
    int64_t rows,
    int dim,
    float eps,
    std::uintptr_t stream_handle) {
    auto stream = reinterpret_cast<cudaStream_t>(stream_handle);
    rmsnorm_bf16_kernel<<<static_cast<unsigned>(rows), 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_ptr),
        reinterpret_cast<const __nv_bfloat16*>(weight_ptr),
        reinterpret_cast<__nv_bfloat16*>(out_ptr),
        dim,
        eps);
    ZSTEP_SAIL_CUDA_CHECK(cudaGetLastError());
}

void launch_mhc_fused_mixes_bf16_cuda(
    const void* x_ptr,
    const float* hc_fn_ptr,
    const float* hc_scale_ptr,
    const float* hc_base_ptr,
    float* pre_out_ptr,
    float* post_out_ptr,
    float* comb_out_ptr,
    int64_t rows,
    float norm_eps,
    float hc_eps,
    int sinkhorn_iters,
    std::uintptr_t stream_handle) {
    auto stream = reinterpret_cast<cudaStream_t>(stream_handle);
    mhc_fused_mixes_bf16_kernel<<<static_cast<unsigned>(rows), 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_ptr),
        hc_fn_ptr,
        hc_scale_ptr,
        hc_base_ptr,
        pre_out_ptr,
        post_out_ptr,
        comb_out_ptr,
        norm_eps,
        hc_eps,
        sinkhorn_iters);
    ZSTEP_SAIL_CUDA_CHECK(cudaGetLastError());
}

void launch_mhc_fused_mixes_splitk_bf16_cuda(
    const void* x_ptr,
    const float* hc_fn_ptr,
    const float* hc_scale_ptr,
    const float* hc_base_ptr,
    float* partial_out_ptr,
    float* pre_out_ptr,
    float* post_out_ptr,
    float* comb_out_ptr,
    int64_t rows,
    int split_k,
    float norm_eps,
    float hc_eps,
    int sinkhorn_iters,
    std::uintptr_t stream_handle) {
    if (split_k <= 1) {
        launch_mhc_fused_mixes_bf16_cuda(
            x_ptr,
            hc_fn_ptr,
            hc_scale_ptr,
            hc_base_ptr,
            pre_out_ptr,
            post_out_ptr,
            comb_out_ptr,
            rows,
            norm_eps,
            hc_eps,
            sinkhorn_iters,
            stream_handle);
        return;
    }
    auto stream = reinterpret_cast<cudaStream_t>(stream_handle);
    dim3 grid(static_cast<unsigned>(rows), static_cast<unsigned>(split_k));
    mhc_splitk_stage1_bf16_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_ptr),
        hc_fn_ptr,
        partial_out_ptr,
        split_k);
    ZSTEP_SAIL_CUDA_CHECK(cudaGetLastError());
    mhc_splitk_reduce_sinkhorn_kernel<<<static_cast<unsigned>(rows), 32, 0, stream>>>(
        partial_out_ptr,
        hc_scale_ptr,
        hc_base_ptr,
        pre_out_ptr,
        post_out_ptr,
        comb_out_ptr,
        split_k,
        norm_eps,
        hc_eps,
        sinkhorn_iters);
    ZSTEP_SAIL_CUDA_CHECK(cudaGetLastError());
}

void launch_mhc_sinkhorn_from_proj_cuda(
    const void* x_ptr,
    const float* raw_proj_ptr,
    const float* hc_scale_ptr,
    const float* hc_base_ptr,
    float* pre_out_ptr,
    float* post_out_ptr,
    float* comb_out_ptr,
    int64_t rows,
    float norm_eps,
    float hc_eps,
    int sinkhorn_iters,
    std::uintptr_t stream_handle) {
    auto stream = reinterpret_cast<cudaStream_t>(stream_handle);
    mhc_sinkhorn_from_proj_kernel<<<static_cast<unsigned>(rows), 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_ptr),
        raw_proj_ptr,
        hc_scale_ptr,
        hc_base_ptr,
        pre_out_ptr,
        post_out_ptr,
        comb_out_ptr,
        norm_eps,
        hc_eps,
        sinkhorn_iters);
    ZSTEP_SAIL_CUDA_CHECK(cudaGetLastError());
}

void launch_mhc_pre_rmsnorm_bf16_cuda(
    const void* x_ptr,
    const float* pre_mix_ptr,
    const void* norm_weight_ptr,
    void* normed_out_ptr,
    void* aux_out_ptr,
    int64_t rows,
    int dim,
    int write_aux,
    float norm_eps,
    std::uintptr_t stream_handle) {
    auto stream = reinterpret_cast<cudaStream_t>(stream_handle);
    mhc_pre_rmsnorm_bf16_kernel<<<static_cast<unsigned>(rows), 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_ptr),
        pre_mix_ptr,
        reinterpret_cast<const __nv_bfloat16*>(norm_weight_ptr),
        reinterpret_cast<__nv_bfloat16*>(normed_out_ptr),
        reinterpret_cast<__nv_bfloat16*>(aux_out_ptr),
        dim,
        write_aux,
        norm_eps);
    ZSTEP_SAIL_CUDA_CHECK(cudaGetLastError());
}

void launch_mhc_post_bf16_cuda(
    const void* sub_out_ptr,
    const void* residual_ptr,
    const float* post_mix_ptr,
    const float* comb_mix_ptr,
    void* out_ptr,
    int64_t rows,
    int dim,
    std::uintptr_t stream_handle) {
    auto stream = reinterpret_cast<cudaStream_t>(stream_handle);
    const bool vec_mode = dim < 0;
    const int eff_dim = vec_mode ? (-dim) : dim;
    if (vec_mode && (eff_dim & 7) == 0) {
        const int vecs_per_row = eff_dim >> 3;
        const unsigned grid_y = static_cast<unsigned>((vecs_per_row + 255) / 256);
        dim3 grid(static_cast<unsigned>(rows), grid_y);
        mhc_post_vec_bf16_kernel<<<grid, 256, 0, stream>>>(
            reinterpret_cast<const uint4*>(sub_out_ptr),
            reinterpret_cast<const uint4*>(residual_ptr),
            post_mix_ptr,
            comb_mix_ptr,
            reinterpret_cast<uint4*>(out_ptr),
            vecs_per_row);
        ZSTEP_SAIL_CUDA_CHECK(cudaGetLastError());
        return;
    }
    const unsigned grid_y = static_cast<unsigned>((eff_dim + 255) / 256);
    dim3 grid(static_cast<unsigned>(rows), grid_y);
    mhc_post_bf16_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(sub_out_ptr),
        reinterpret_cast<const __nv_bfloat16*>(residual_ptr),
        post_mix_ptr,
        comb_mix_ptr,
        reinterpret_cast<__nv_bfloat16*>(out_ptr),
        eff_dim);
    ZSTEP_SAIL_CUDA_CHECK(cudaGetLastError());
}

void launch_act_quant_ue8m0_bf16_cuda(
    const void* src_ptr,
    void* dst_ptr,
    int64_t num_groups,
    std::uintptr_t stream_handle) {
    auto stream = reinterpret_cast<cudaStream_t>(stream_handle);
    constexpr int kWarpsPerBlock = 8;
    const unsigned blocks = static_cast<unsigned>((num_groups + kWarpsPerBlock - 1) / kWarpsPerBlock);
    act_quant_ue8m0_bf16_kernel<<<blocks, kWarpsPerBlock * 32, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(src_ptr),
        reinterpret_cast<__nv_bfloat16*>(dst_ptr),
        num_groups);
    ZSTEP_SAIL_CUDA_CHECK(cudaGetLastError());
}

void launch_inplace_act_quant_ue8m0_bf16_cuda(
    void* x_ptr,
    int64_t num_groups,
    std::uintptr_t stream_handle) {
    launch_act_quant_ue8m0_bf16_cuda(x_ptr, x_ptr, num_groups, stream_handle);
}

void launch_shared_swiglu_quant_bf16_cuda(
    const void* sh_gu_ptr,
    void* sh_act_out_ptr,
    int64_t rows,
    int inter_dim,
    float swiglu_limit,
    int do_ue8m0,
    std::uintptr_t stream_handle) {
    auto stream = reinterpret_cast<cudaStream_t>(stream_handle);
    const int groups_per_row = inter_dim / 32;
    const int64_t total_groups = rows * groups_per_row;
    constexpr int kWarpsPerBlock = 8;
    const unsigned blocks =
        static_cast<unsigned>((total_groups + kWarpsPerBlock - 1) / kWarpsPerBlock);
    shared_swiglu_quant_bf16_kernel<<<blocks, kWarpsPerBlock * 32, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(sh_gu_ptr),
        reinterpret_cast<__nv_bfloat16*>(sh_act_out_ptr),
        total_groups,
        groups_per_row,
        inter_dim,
        swiglu_limit,
        do_ue8m0);
    ZSTEP_SAIL_CUDA_CHECK(cudaGetLastError());
}

void launch_inplace_fp4_quant_bf16_cuda(
    void* x_ptr,
    int64_t num_groups,
    int block_size,
    int is_e4m3_scale,
    std::uintptr_t stream_handle) {
    auto stream = reinterpret_cast<cudaStream_t>(stream_handle);
    const int groups_per_warp = (block_size == 16) ? 2 : 1;
    constexpr int kWarpsPerBlock = 8;
    const int groups_per_block = kWarpsPerBlock * groups_per_warp;
    const unsigned blocks = static_cast<unsigned>((num_groups + groups_per_block - 1) / groups_per_block);
    inplace_fp4_quant_bf16_kernel<<<blocks, kWarpsPerBlock * 32, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(x_ptr),
        num_groups,
        block_size,
        is_e4m3_scale);
    ZSTEP_SAIL_CUDA_CHECK(cudaGetLastError());
}

void launch_rope_inplace_bf16_cuda(
    void* x_ptr,
    const float* cos_sin_ptr,
    const int32_t* positions_ptr,
    int64_t rows,
    int num_heads,
    int head_dim,
    int rope_dim,
    int inverse,
    std::uintptr_t stream_handle) {
    auto stream = reinterpret_cast<cudaStream_t>(stream_handle);
    const int threads = min(256, max(32, ((num_heads * (rope_dim / 2) + 31) / 32) * 32));
    rope_inplace_bf16_kernel<<<static_cast<unsigned>(rows), threads, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(x_ptr),
        cos_sin_ptr,
        positions_ptr,
        num_heads,
        head_dim,
        rope_dim,
        inverse);
    ZSTEP_SAIL_CUDA_CHECK(cudaGetLastError());
}

void launch_dsv41_router_topk_cuda(
    const void* logits_ptr,
    const float* bias_ptr,
    float* out_weights_ptr,
    int32_t* out_indices_ptr,
    int64_t rows,
    int num_experts,
    int top_k,
    float route_scale,
    int logits_is_bf16,
    std::uintptr_t stream_handle) {
    auto stream = reinterpret_cast<cudaStream_t>(stream_handle);
    dsv41_router_topk_kernel<<<static_cast<unsigned>(rows), 128, 0, stream>>>(
        logits_ptr,
        bias_ptr,
        out_weights_ptr,
        out_indices_ptr,
        num_experts,
        top_k,
        route_scale,
        logits_is_bf16);
    ZSTEP_SAIL_CUDA_CHECK(cudaGetLastError());
}

void launch_mxfp4_moe_gemv_gate_up_cuda(
    const void* x_ptr,
    const uint8_t* w13_packed_ptr,
    const uint8_t* w13_scale_ptr,
    const int32_t* topk_ids_ptr,
    const float* topk_weights_ptr,
    void* out_inter_ptr,
    int rows,
    int top_k,
    int inter_per_rank,
    int hidden_dim,
    float swiglu_limit,
    int threads,
    std::uintptr_t stream_handle) {
    auto stream = reinterpret_cast<cudaStream_t>(stream_handle);
    const bool fast_mode = threads < 0;
    const int eff_threads = fast_mode ? (-threads) : threads;
    const int warps = eff_threads >> 5;
    const size_t smem = static_cast<size_t>(hidden_dim) * sizeof(float);
    if (fast_mode && (inter_per_rank & 1) == 0 && (hidden_dim & 31) == 0) {
        const unsigned grid_y =
            static_cast<unsigned>(((inter_per_rank >> 1) + warps - 1) / warps);
        dim3 grid(static_cast<unsigned>(rows * top_k), grid_y);
        mxfp4_moe_gemv_gate_up_fast_kernel<<<grid, eff_threads, smem, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x_ptr),
            w13_packed_ptr,
            w13_scale_ptr,
            topk_ids_ptr,
            topk_weights_ptr,
            reinterpret_cast<__nv_bfloat16*>(out_inter_ptr),
            top_k,
            inter_per_rank,
            hidden_dim,
            swiglu_limit);
        ZSTEP_SAIL_CUDA_CHECK(cudaGetLastError());
        return;
    }
    const unsigned grid_y = static_cast<unsigned>((inter_per_rank + warps - 1) / warps);
    dim3 grid(static_cast<unsigned>(rows * top_k), grid_y);
    mxfp4_moe_gemv_gate_up_kernel<<<grid, eff_threads, smem, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_ptr),
        w13_packed_ptr,
        w13_scale_ptr,
        topk_ids_ptr,
        topk_weights_ptr,
        reinterpret_cast<__nv_bfloat16*>(out_inter_ptr),
        top_k,
        inter_per_rank,
        hidden_dim,
        swiglu_limit);
    ZSTEP_SAIL_CUDA_CHECK(cudaGetLastError());
}

void launch_mxfp4_moe_gemv_down_combine_cuda(
    const void* inter_ptr,
    const uint8_t* w2_packed_ptr,
    const uint8_t* w2_scale_ptr,
    const int32_t* topk_ids_ptr,
    const void* shared_out_ptr,
    void* out_ptr,
    int rows,
    int top_k,
    int hidden_dim,
    int inter_per_rank,
    int threads,
    std::uintptr_t stream_handle) {
    auto stream = reinterpret_cast<cudaStream_t>(stream_handle);
    const bool fast_mode = threads < 0;
    const int eff_threads = fast_mode ? (-threads) : threads;
    const int subs = eff_threads >> 3;
    const size_t smem = static_cast<size_t>(top_k * inter_per_rank) * sizeof(float);
    if (fast_mode && (hidden_dim & 7) == 0 && ((top_k * inter_per_rank) & 7) == 0) {
        const unsigned grid_y = static_cast<unsigned>(((hidden_dim >> 1) + subs - 1) / subs);
        dim3 grid(static_cast<unsigned>(rows), grid_y);
        mxfp4_moe_gemv_down_combine_fast_kernel<<<grid, eff_threads, smem, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(inter_ptr),
            w2_packed_ptr,
            w2_scale_ptr,
            topk_ids_ptr,
            reinterpret_cast<const __nv_bfloat16*>(shared_out_ptr),
            reinterpret_cast<__nv_bfloat16*>(out_ptr),
            top_k,
            hidden_dim,
            inter_per_rank);
        ZSTEP_SAIL_CUDA_CHECK(cudaGetLastError());
        return;
    }
    const unsigned grid_y = static_cast<unsigned>((hidden_dim + subs - 1) / subs);
    dim3 grid(static_cast<unsigned>(rows), grid_y);
    mxfp4_moe_gemv_down_combine_kernel<<<grid, eff_threads, smem, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(inter_ptr),
        w2_packed_ptr,
        w2_scale_ptr,
        topk_ids_ptr,
        reinterpret_cast<const __nv_bfloat16*>(shared_out_ptr),
        reinterpret_cast<__nv_bfloat16*>(out_ptr),
        top_k,
        hidden_dim,
        inter_per_rank);
    ZSTEP_SAIL_CUDA_CHECK(cudaGetLastError());
}

void launch_moe_align_block_size_cuda(
    const int32_t* topk_ids_ptr,
    int32_t* sorted_pair_ids_ptr,
    int32_t* expert_ids_per_tile_ptr,
    int32_t* num_valid_tiles_ptr,
    int64_t num_pairs,
    int64_t max_padded_slots,
    int num_experts,
    int block_m,
    std::uintptr_t stream_handle) {
    auto stream = reinterpret_cast<cudaStream_t>(stream_handle);
    moe_align_block_size_kernel<<<1, 512, 0, stream>>>(
        topk_ids_ptr,
        sorted_pair_ids_ptr,
        expert_ids_per_tile_ptr,
        num_valid_tiles_ptr,
        num_pairs,
        max_padded_slots,
        num_experts,
        block_m);
    ZSTEP_SAIL_CUDA_CHECK(cudaGetLastError());
}

void launch_moe_ep_align_block_size_cuda(
    const int32_t* topk_ids_ptr,
    const int32_t* expert_to_local_ptr,
    int32_t* sorted_pair_ids_ptr,
    int32_t* expert_ids_per_tile_ptr,
    int32_t* pair_to_slot_ptr,
    int32_t* num_valid_tiles_ptr,
    int64_t num_pairs,
    int64_t max_padded_slots,
    int64_t max_tiles,
    int num_global_experts,
    int num_local_experts,
    int block_m,
    std::uintptr_t stream_handle) {
    auto stream = reinterpret_cast<cudaStream_t>(stream_handle);
    moe_ep_align_block_size_kernel<<<1, 512, 0, stream>>>(
        topk_ids_ptr,
        expert_to_local_ptr,
        sorted_pair_ids_ptr,
        expert_ids_per_tile_ptr,
        pair_to_slot_ptr,
        num_valid_tiles_ptr,
        num_pairs,
        max_padded_slots,
        max_tiles,
        num_global_experts,
        num_local_experts,
        block_m);
    ZSTEP_SAIL_CUDA_CHECK(cudaGetLastError());
}

void launch_engram_lookup_dequant_cuda(
    const int32_t* token_ids_ptr,
    const int32_t* prev_window_ptr,
    const int32_t* query_start_loc_ptr,
    const int64_t* token_map_ptr,
    const int64_t* multipliers_ptr,
    const int64_t* primes_ptr,
    const int64_t* offsets_ptr,
    const uint8_t* weight_fp8_ptr,
    const uint8_t* scale_u8_ptr,
    void* out_bf16_ptr,
    int num_seqs,
    int total_tokens,
    int64_t vocab_start_idx,
    int64_t vocab_end_idx,
    int64_t pad_compressed_id,
    std::uintptr_t stream_handle) {
    auto stream = reinterpret_cast<cudaStream_t>(stream_handle);
    engram_lookup_dequant_kernel<<<static_cast<unsigned>(total_tokens), 256, 0, stream>>>(
        token_ids_ptr,
        prev_window_ptr,
        query_start_loc_ptr,
        token_map_ptr,
        multipliers_ptr,
        primes_ptr,
        offsets_ptr,
        weight_fp8_ptr,
        scale_u8_ptr,
        reinterpret_cast<__nv_bfloat16*>(out_bf16_ptr),
        num_seqs,
        vocab_start_idx,
        vocab_end_idx,
        pad_compressed_id);
    ZSTEP_SAIL_CUDA_CHECK(cudaGetLastError());
}

void launch_sparse_attn_tp8_bf16_cuda(
    const void* q_ptr,
    const void* kv_arena_ptr,
    const float* attn_sink_ptr,
    const int32_t* topk_idxs_ptr,
    float* partial_acc_ptr,
    float* partial_m_ptr,
    float* partial_l_ptr,
    void* out_ptr,
    int rows,
    int max_topk,
    float sm_scale,
    std::uintptr_t stream_handle) {
    auto stream = reinterpret_cast<cudaStream_t>(stream_handle);
    int split_k = 1;
    if (rows <= 8 && max_topk >= 256) {
        split_k = 8;
    } else if (rows <= 32 && max_topk >= 256) {
        split_k = 4;
    }
    dim3 grid(static_cast<unsigned>(rows), static_cast<unsigned>(split_k));
    sparse_attn_tp8_stage1_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(q_ptr),
        reinterpret_cast<const __nv_bfloat16*>(kv_arena_ptr),
        attn_sink_ptr,
        topk_idxs_ptr,
        partial_acc_ptr,
        partial_m_ptr,
        partial_l_ptr,
        reinterpret_cast<__nv_bfloat16*>(out_ptr),
        max_topk,
        split_k,
        sm_scale);
    ZSTEP_SAIL_CUDA_CHECK(cudaGetLastError());
    if (split_k > 1) {
        sparse_attn_tp8_reduce_kernel<<<static_cast<unsigned>(rows), 256, 0, stream>>>(
            partial_acc_ptr,
            partial_m_ptr,
            partial_l_ptr,
            attn_sink_ptr,
            reinterpret_cast<__nv_bfloat16*>(out_ptr),
            split_k);
        ZSTEP_SAIL_CUDA_CHECK(cudaGetLastError());
    }
}

void launch_mhc_pre_rmsnorm_quant_bf16_cuda(
    const void* x_ptr,
    const float* pre_mix_ptr,
    const void* norm_weight_ptr,
    void* normed_out_ptr,
    void* quant_out_ptr,
    int64_t rows,
    int dim,
    int write_normed,
    float norm_eps,
    std::uintptr_t stream_handle) {
    auto stream = reinterpret_cast<cudaStream_t>(stream_handle);
    mhc_pre_rmsnorm_quant_bf16_kernel<<<static_cast<unsigned>(rows), 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_ptr),
        pre_mix_ptr,
        reinterpret_cast<const __nv_bfloat16*>(norm_weight_ptr),
        reinterpret_cast<__nv_bfloat16*>(normed_out_ptr),
        reinterpret_cast<__nv_bfloat16*>(quant_out_ptr),
        dim,
        write_normed,
        norm_eps);
    ZSTEP_SAIL_CUDA_CHECK(cudaGetLastError());
}

void launch_fused_qkv_a_epilogue_bf16_cuda(
    const void* qkv_a_ptr,
    const void* q_norm_w_ptr,
    const void* kv_norm_w_ptr,
    const float* cos_sin_ptr,
    const int32_t* positions_ptr,
    const int64_t* swa_write_slots_ptr,
    void* qr_unquant_out_ptr,
    void* qr_quant_out_ptr,
    void* kv_arena_ptr,
    int64_t rows,
    int q_rank,
    int kv_dim,
    int rope_dim,
    int write_qr_unquant,
    int64_t layer_swa_base,
    float eps,
    std::uintptr_t stream_handle) {
    auto stream = reinterpret_cast<cudaStream_t>(stream_handle);
    fused_qkv_a_epilogue_bf16_kernel<<<static_cast<unsigned>(rows), 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(qkv_a_ptr),
        reinterpret_cast<const __nv_bfloat16*>(q_norm_w_ptr),
        reinterpret_cast<const __nv_bfloat16*>(kv_norm_w_ptr),
        cos_sin_ptr,
        positions_ptr,
        swa_write_slots_ptr,
        reinterpret_cast<__nv_bfloat16*>(qr_unquant_out_ptr),
        reinterpret_cast<__nv_bfloat16*>(qr_quant_out_ptr),
        reinterpret_cast<__nv_bfloat16*>(kv_arena_ptr),
        q_rank,
        kv_dim,
        rope_dim,
        write_qr_unquant,
        layer_swa_base,
        eps);
    ZSTEP_SAIL_CUDA_CHECK(cudaGetLastError());
}

void launch_fused_q_idx_epilogue_bf16_cuda(
    const void* q_and_idx_ptr,
    const float* cos_sin_ptr,
    const int32_t* positions_ptr,
    void* q_out_ptr,
    void* q_idx_out_ptr,
    int64_t rows,
    std::uintptr_t stream_handle) {
    auto stream = reinterpret_cast<cudaStream_t>(stream_handle);
    fused_q_idx_epilogue_bf16_kernel<<<static_cast<unsigned>(rows), 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(q_and_idx_ptr),
        cos_sin_ptr,
        positions_ptr,
        reinterpret_cast<__nv_bfloat16*>(q_out_ptr),
        reinterpret_cast<__nv_bfloat16*>(q_idx_out_ptr));
    ZSTEP_SAIL_CUDA_CHECK(cudaGetLastError());
}

void launch_fused_inv_rope_act_quant_bf16_cuda(
    void* attn_o_ptr,
    const float* cos_sin_ptr,
    const int32_t* positions_ptr,
    int64_t rows,
    int num_heads,
    int head_dim,
    int rope_dim,
    std::uintptr_t stream_handle) {
    auto stream = reinterpret_cast<cudaStream_t>(stream_handle);
    dim3 grid(static_cast<unsigned>(rows), static_cast<unsigned>(num_heads));
    fused_inv_rope_act_quant_bf16_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(attn_o_ptr),
        cos_sin_ptr,
        positions_ptr,
        num_heads,
        head_dim,
        rope_dim);
    ZSTEP_SAIL_CUDA_CHECK(cudaGetLastError());
}

void launch_moe_gather_tile_inputs_bf16_cuda(
    const void* x_ptr,
    const int32_t* sorted_pair_ids_ptr,
    const int32_t* num_valid_tiles_ptr,
    void* tile_a_ptr,
    int tile_offset,
    int chunk_tiles,
    int block_m,
    int top_k,
    int hidden_dim,
    std::uintptr_t stream_handle) {
    auto stream = reinterpret_cast<cudaStream_t>(stream_handle);
    dim3 grid(static_cast<unsigned>(chunk_tiles), static_cast<unsigned>(block_m));
    moe_gather_tile_inputs_bf16_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const uint4*>(x_ptr),
        sorted_pair_ids_ptr,
        num_valid_tiles_ptr,
        reinterpret_cast<uint4*>(tile_a_ptr),
        tile_offset,
        block_m,
        top_k,
        hidden_dim / 8);
    ZSTEP_SAIL_CUDA_CHECK(cudaGetLastError());
}

void launch_dequant_mxfp4_tiles_bf16_cuda(
    const uint8_t* w_packed_ptr,
    const uint8_t* w_scale_ptr,
    const int32_t* expert_ids_ptr,
    const int32_t* num_valid_tiles_ptr,
    void* out_bf16_ptr,
    int tile_offset,
    int chunk_tiles,
    int n_rows,
    int k_cols,
    std::uintptr_t stream_handle) {
    auto stream = reinterpret_cast<cudaStream_t>(stream_handle);
    const bool fast_mode = chunk_tiles < 0;
    const int eff_ct = fast_mode ? (-chunk_tiles) : chunk_tiles;
    const int total_groups = n_rows * (k_cols >> 5);
    const unsigned blocks_x = static_cast<unsigned>(min(256, (total_groups + 255) / 256));
    dim3 grid(blocks_x, static_cast<unsigned>(eff_ct));
    if (fast_mode) {
        dequant_mxfp4_tiles_bf16_fast_kernel<<<grid, 256, 0, stream>>>(
            w_packed_ptr,
            w_scale_ptr,
            expert_ids_ptr,
            num_valid_tiles_ptr,
            reinterpret_cast<__nv_bfloat16*>(out_bf16_ptr),
            tile_offset,
            eff_ct,
            n_rows,
            k_cols);
        ZSTEP_SAIL_CUDA_CHECK(cudaGetLastError());
        return;
    }
    dequant_mxfp4_tiles_bf16_kernel<<<grid, 256, 0, stream>>>(
        w_packed_ptr,
        w_scale_ptr,
        expert_ids_ptr,
        num_valid_tiles_ptr,
        reinterpret_cast<__nv_bfloat16*>(out_bf16_ptr),
        tile_offset,
        eff_ct,
        n_rows,
        k_cols);
    ZSTEP_SAIL_CUDA_CHECK(cudaGetLastError());
}

void launch_moe_tile_swiglu_quant_bf16_cuda(
    const void* tile_gu_ptr,
    const int32_t* sorted_pair_ids_ptr,
    const int32_t* num_valid_tiles_ptr,
    const float* topk_weights_ptr,
    void* tile_inter_out_ptr,
    int tile_offset,
    int chunk_tiles,
    int block_m,
    int inter_dim,
    float swiglu_limit,
    int do_ue8m0,
    std::uintptr_t stream_handle) {
    auto stream = reinterpret_cast<cudaStream_t>(stream_handle);
    const unsigned grid_y = static_cast<unsigned>(((inter_dim >> 5) + 7) / 8);
    dim3 grid(static_cast<unsigned>(chunk_tiles * block_m), grid_y);
    moe_tile_swiglu_quant_bf16_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const float*>(tile_gu_ptr),
        sorted_pair_ids_ptr,
        num_valid_tiles_ptr,
        topk_weights_ptr,
        reinterpret_cast<__nv_bfloat16*>(tile_inter_out_ptr),
        tile_offset,
        block_m,
        inter_dim,
        swiglu_limit,
        do_ue8m0);
    ZSTEP_SAIL_CUDA_CHECK(cudaGetLastError());
}

void launch_bmm_bf16_f32_nt_cuda(
    const void* a_bf16_ptr,
    const void* b_bf16_ptr,
    float* c_f32_ptr,
    int batch,
    int m,
    int n,
    int k) {
    const float alpha = 1.0f;
    const float beta = 0.0f;
    cublasHandle_t handle = at::cuda::getCurrentCUDABlasHandle();
    cublasStatus_t st = cublasGemmStridedBatchedEx(
        handle,
        CUBLAS_OP_T,
        CUBLAS_OP_N,
        n,
        m,
        k,
        &alpha,
        b_bf16_ptr,
        CUDA_R_16BF,
        k,
        static_cast<long long>(n) * k,
        a_bf16_ptr,
        CUDA_R_16BF,
        k,
        static_cast<long long>(m) * k,
        &beta,
        c_f32_ptr,
        CUDA_R_32F,
        n,
        static_cast<long long>(m) * n,
        batch,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    TORCH_CHECK(
        st == CUBLAS_STATUS_SUCCESS,
        "SAIL cublasGemmStridedBatchedEx failed with status ",
        static_cast<int>(st));
}

void launch_moe_scatter_tile_outputs_bf16_cuda(
    const void* tile_dn_ptr,
    const int32_t* sorted_pair_ids_ptr,
    const int32_t* num_valid_tiles_ptr,
    void* pair_out_ptr,
    int tile_offset,
    int chunk_tiles,
    int block_m,
    int hidden_dim,
    std::uintptr_t stream_handle) {
    auto stream = reinterpret_cast<cudaStream_t>(stream_handle);
    dim3 grid(static_cast<unsigned>(chunk_tiles), static_cast<unsigned>(block_m));
    moe_scatter_tile_outputs_bf16_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const uint4*>(tile_dn_ptr),
        sorted_pair_ids_ptr,
        num_valid_tiles_ptr,
        reinterpret_cast<uint4*>(pair_out_ptr),
        tile_offset,
        block_m,
        hidden_dim / 8);
    ZSTEP_SAIL_CUDA_CHECK(cudaGetLastError());
}

void launch_moe_combine_pairs_shared_bf16_cuda(
    const void* pair_out_ptr,
    const void* shared_out_ptr,
    void* out_ptr,
    int rows,
    int top_k,
    int hidden_dim,
    std::uintptr_t stream_handle) {
    auto stream = reinterpret_cast<cudaStream_t>(stream_handle);
    const int hidden_u4 = hidden_dim / 8;
    const unsigned grid_y = static_cast<unsigned>((hidden_u4 + 255) / 256);
    dim3 grid(static_cast<unsigned>(rows), grid_y);
    moe_combine_pairs_shared_bf16_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const uint4*>(pair_out_ptr),
        reinterpret_cast<const uint4*>(shared_out_ptr),
        reinterpret_cast<uint4*>(out_ptr),
        top_k,
        hidden_u4);
    ZSTEP_SAIL_CUDA_CHECK(cudaGetLastError());
}

void launch_engram_gated_residual_bf16_cuda(
    void* h_stream_ptr,
    const void* kv_proj_ptr,
    const float* qk_prod_ptr,
    int rows,
    int hidden_size,
    float norm_eps,
    std::uintptr_t stream_handle) {
    auto stream = reinterpret_cast<cudaStream_t>(stream_handle);
    dim3 grid(static_cast<unsigned>(rows), 4U);
    engram_gated_residual_bf16_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(h_stream_ptr),
        reinterpret_cast<const __nv_bfloat16*>(kv_proj_ptr),
        qk_prod_ptr,
        hidden_size,
        norm_eps);
    ZSTEP_SAIL_CUDA_CHECK(cudaGetLastError());
}

void launch_indexer_paged_score_bf16_cuda(
    const void* q_idx_ptr,
    const void* w_idx_ptr,
    const void* k_cache_ptr,
    const int32_t* mla_bt_ptr,
    const int64_t* row_seq_ids_ptr,
    const int32_t* positions_ptr,
    float* scores_out_ptr,
    int rows,
    float weight_scale,
    int compress_ratio,
    int lat_pp,
    int bt_width,
    int eff_max_c,
    std::uintptr_t stream_handle) {
    auto stream = reinterpret_cast<cudaStream_t>(stream_handle);
    const unsigned grid_y = static_cast<unsigned>((eff_max_c + 7) / 8);
    dim3 grid(static_cast<unsigned>(rows), grid_y);
    indexer_paged_score_bf16_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(q_idx_ptr),
        reinterpret_cast<const __nv_bfloat16*>(w_idx_ptr),
        reinterpret_cast<const __nv_bfloat16*>(k_cache_ptr),
        mla_bt_ptr,
        row_seq_ids_ptr,
        positions_ptr,
        scores_out_ptr,
        weight_scale,
        compress_ratio,
        lat_pp,
        bt_width,
        eff_max_c);
    ZSTEP_SAIL_CUDA_CHECK(cudaGetLastError());
}

void launch_indexer_topk512_slots_cuda(
    const float* scores_red_ptr,
    const int32_t* mla_bt_ptr,
    const int64_t* row_seq_ids_ptr,
    const int32_t* positions_ptr,
    int32_t* shared_full_topk_ptr,
    int rows,
    int compress_ratio,
    int lat_pp,
    int bt_width,
    int eff_max_c,
    int mla_arena_base,
    std::uintptr_t stream_handle) {
    auto stream = reinterpret_cast<cudaStream_t>(stream_handle);
    indexer_topk512_slots_kernel<<<static_cast<unsigned>(rows), 512, 0, stream>>>(
        scores_red_ptr,
        mla_bt_ptr,
        row_seq_ids_ptr,
        positions_ptr,
        shared_full_topk_ptr,
        compress_ratio,
        lat_pp,
        bt_width,
        eff_max_c,
        mla_arena_base);
    ZSTEP_SAIL_CUDA_CHECK(cudaGetLastError());
}

void launch_gemm_bf16_f32_nt_cuda(
    const void* a_bf16_ptr,
    const void* b_bf16_ptr,
    float* c_f32_ptr,
    int m,
    int n,
    int k) {
    const float alpha = 1.0f;
    const float beta = 0.0f;
    cublasHandle_t handle = at::cuda::getCurrentCUDABlasHandle();
    cublasStatus_t st = cublasGemmEx(
        handle,
        CUBLAS_OP_T,
        CUBLAS_OP_N,
        n,
        m,
        k,
        &alpha,
        b_bf16_ptr,
        CUDA_R_16BF,
        k,
        a_bf16_ptr,
        CUDA_R_16BF,
        k,
        &beta,
        c_f32_ptr,
        CUDA_R_32F,
        n,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    TORCH_CHECK(
        st == CUBLAS_STATUS_SUCCESS,
        "SAIL cublasGemmEx failed with status ",
        static_cast<int>(st));
}

void launch_icn_allreduce_mhc_post_bf16_cuda(
    const void* input_ptr,
    const void* residual_ptr,
    const float* post_mix_ptr,
    const float* comb_mix_ptr,
    void* out_ptr,
    uint64_t* control_ptr,
    const std::uintptr_t* peer_ipc_ptrs,
    std::uintptr_t abort_dev_ptr,
    int64_t slot_stride_bytes,
    int64_t oneshot_max_bytes,
    int64_t num_vecs,
    int vecs_per_row,
    int rank,
    int world_size,
    int blocks,
    int threads,
    std::uintptr_t stream_handle) {
    auto stream = reinterpret_cast<cudaStream_t>(stream_handle);
    icn_allreduce_mhc_post_bf16_kernel<<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const uint4*>(input_ptr),
        reinterpret_cast<const uint4*>(residual_ptr),
        post_mix_ptr,
        comb_mix_ptr,
        reinterpret_cast<uint4*>(out_ptr),
        control_ptr,
        peer_ipc_ptrs,
        reinterpret_cast<const volatile uint64_t*>(abort_dev_ptr),
        slot_stride_bytes,
        oneshot_max_bytes / 16,
        num_vecs,
        vecs_per_row,
        rank,
        world_size);
    ZSTEP_SAIL_CUDA_CHECK(cudaGetLastError());
}

void launch_mhc_vec_single_splitk_bf16_cuda(
    const void* x_ptr,
    const float* hc_fn_ptr,
    const float* hc_scale_ptr,
    const float* hc_base_ptr,
    float* partial_out_ptr,
    int32_t* splitk_counters_ptr,
    float* pre_out_ptr,
    float* post_out_ptr,
    float* comb_out_ptr,
    int64_t rows,
    int split_k,
    float norm_eps,
    float hc_eps,
    int sinkhorn_iters,
    std::uintptr_t stream_handle) {
    auto stream = reinterpret_cast<cudaStream_t>(stream_handle);
    const int eff_sk = max(1, split_k);
    dim3 grid(static_cast<unsigned>(rows), static_cast<unsigned>(eff_sk));
    mhc_vec_single_splitk_bf16_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_ptr),
        hc_fn_ptr,
        hc_scale_ptr,
        hc_base_ptr,
        partial_out_ptr,
        splitk_counters_ptr,
        pre_out_ptr,
        post_out_ptr,
        comb_out_ptr,
        eff_sk,
        norm_eps,
        hc_eps,
        sinkhorn_iters);
    ZSTEP_SAIL_CUDA_CHECK(cudaGetLastError());
}

void launch_mhc_sinkhorn_ozaki_vec_cuda(
    const void* x_ptr,
    const float* ozaki_proj_ptr,
    const float* hc_scale_ptr,
    const float* hc_base_ptr,
    float* pre_out_ptr,
    float* post_out_ptr,
    float* comb_out_ptr,
    int64_t rows,
    float norm_eps,
    float hc_eps,
    int sinkhorn_iters,
    std::uintptr_t stream_handle) {
    auto stream = reinterpret_cast<cudaStream_t>(stream_handle);
    mhc_sinkhorn_ozaki_vec_kernel<<<static_cast<unsigned>(rows), 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_ptr),
        ozaki_proj_ptr,
        hc_scale_ptr,
        hc_base_ptr,
        pre_out_ptr,
        post_out_ptr,
        comb_out_ptr,
        norm_eps,
        hc_eps,
        sinkhorn_iters);
    ZSTEP_SAIL_CUDA_CHECK(cudaGetLastError());
}

void launch_compressor_cr2_fused_cuda(
    const float* kv_gate_ptr,
    int is_ozaki2,
    float* comp_state_ptr,
    const int32_t* positions_ptr,
    const int64_t* mla_write_pages_ptr,
    const int64_t* row_comp_slots_ptr,
    const int64_t* row_seq_ids_ptr,
    const int32_t* qsl_ptr,
    const void* norm_weight_ptr,
    void* latent_out_ptr,
    int32_t* group_pos_out_ptr,
    int64_t* mla_in_page_slots_out_ptr,
    int rows,
    int uniform_width,
    int lat_pp,
    float norm_eps,
    std::uintptr_t stream_handle) {
    auto stream = reinterpret_cast<cudaStream_t>(stream_handle);
    if (uniform_width > 0) {
        compressor_cr2_write_ring_kernel<<<static_cast<unsigned>(rows), 256, 0, stream>>>(
            kv_gate_ptr,
            is_ozaki2,
            comp_state_ptr,
            positions_ptr,
            mla_write_pages_ptr,
            row_comp_slots_ptr,
            row_seq_ids_ptr,
            qsl_ptr,
            uniform_width);
        ZSTEP_SAIL_CUDA_CHECK(cudaGetLastError());
        compressor_cr2_pool_rmsnorm_kernel<<<static_cast<unsigned>(rows), 256, 0, stream>>>(
            kv_gate_ptr,
            is_ozaki2,
            comp_state_ptr,
            positions_ptr,
            mla_write_pages_ptr,
            row_comp_slots_ptr,
            row_seq_ids_ptr,
            qsl_ptr,
            reinterpret_cast<const __nv_bfloat16*>(norm_weight_ptr),
            reinterpret_cast<__nv_bfloat16*>(latent_out_ptr),
            group_pos_out_ptr,
            mla_in_page_slots_out_ptr,
            uniform_width,
            lat_pp,
            norm_eps);
        ZSTEP_SAIL_CUDA_CHECK(cudaGetLastError());
    } else {
        compressor_cr2_pool_rmsnorm_kernel<<<static_cast<unsigned>(rows), 256, 0, stream>>>(
            kv_gate_ptr,
            is_ozaki2,
            comp_state_ptr,
            positions_ptr,
            mla_write_pages_ptr,
            row_comp_slots_ptr,
            row_seq_ids_ptr,
            qsl_ptr,
            reinterpret_cast<const __nv_bfloat16*>(norm_weight_ptr),
            reinterpret_cast<__nv_bfloat16*>(latent_out_ptr),
            group_pos_out_ptr,
            mla_in_page_slots_out_ptr,
            uniform_width,
            lat_pp,
            norm_eps);
        ZSTEP_SAIL_CUDA_CHECK(cudaGetLastError());
        compressor_cr2_write_ring_kernel<<<static_cast<unsigned>(rows), 256, 0, stream>>>(
            kv_gate_ptr,
            is_ozaki2,
            comp_state_ptr,
            positions_ptr,
            mla_write_pages_ptr,
            row_comp_slots_ptr,
            row_seq_ids_ptr,
            qsl_ptr,
            uniform_width);
        ZSTEP_SAIL_CUDA_CHECK(cudaGetLastError());
    }
}

void launch_sparse_attn_tp8_reduce_cuda(
    const float* partial_acc_ptr,
    const float* partial_m_ptr,
    const float* partial_l_ptr,
    const float* attn_sink_ptr,
    void* out_ptr,
    int rows,
    int split_k,
    std::uintptr_t stream_handle) {
    auto stream = reinterpret_cast<cudaStream_t>(stream_handle);
    sparse_attn_tp8_reduce_kernel<<<static_cast<unsigned>(rows), 256, 0, stream>>>(
        partial_acc_ptr,
        partial_m_ptr,
        partial_l_ptr,
        attn_sink_ptr,
        reinterpret_cast<__nv_bfloat16*>(out_ptr),
        split_k);
    ZSTEP_SAIL_CUDA_CHECK(cudaGetLastError());
}

void launch_dspark_sail_verify_prep_cuda(
    const int32_t* out_top2_tokens_ptr,
    const int32_t* verify_token_ids_ptr,
    const int32_t* verify_positions_ptr,
    const int64_t* verify_swa_slots_ptr,
    const int64_t* seq_meta_ptr,
    int32_t* out_acc_lens_ptr,
    int64_t* ctx_swa_slots_ptr,
    int32_t* draft_tokens_ptr,
    int32_t* draft_positions_ptr,
    int32_t* draft_last_ctx_pos_ptr,
    int b,
    int width,
    int k,
    int32_t noise_token_id,
    std::uintptr_t stream_handle) {
    auto stream = reinterpret_cast<cudaStream_t>(stream_handle);
    const unsigned blocks = static_cast<unsigned>((b + 63) / 64);
    dspark_sail_verify_prep_kernel<<<blocks, 64, 0, stream>>>(
        out_top2_tokens_ptr,
        verify_token_ids_ptr,
        verify_positions_ptr,
        verify_swa_slots_ptr,
        seq_meta_ptr,
        out_acc_lens_ptr,
        ctx_swa_slots_ptr,
        draft_tokens_ptr,
        draft_positions_ptr,
        draft_last_ctx_pos_ptr,
        b,
        width,
        k,
        noise_token_id);
    ZSTEP_SAIL_CUDA_CHECK(cudaGetLastError());
}

void launch_fused_mtp_ctx_kv_epilogue_bf16_cuda(
    const void* kv_in_ptr,
    const void* kv_norm_w_ptr,
    const float* cos_sin_ptr,
    const int32_t* positions_ptr,
    const int64_t* ctx_swa_slots_ptr,
    void* kv_arena_ptr,
    int rows,
    int kv_dim,
    int rope_dim,
    int64_t layer_swa_base,
    float eps,
    std::uintptr_t stream_handle) {
    auto stream = reinterpret_cast<cudaStream_t>(stream_handle);
    fused_mtp_ctx_kv_epilogue_bf16_kernel<<<static_cast<unsigned>(rows), 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(kv_in_ptr),
        reinterpret_cast<const __nv_bfloat16*>(kv_norm_w_ptr),
        cos_sin_ptr,
        positions_ptr,
        ctx_swa_slots_ptr,
        reinterpret_cast<__nv_bfloat16*>(kv_arena_ptr),
        kv_dim,
        rope_dim,
        layer_swa_base,
        eps);
    ZSTEP_SAIL_CUDA_CHECK(cudaGetLastError());
}

void launch_indexer_candidate_blocks_cuda(
    const float* scores_red_ptr,
    const int32_t* positions_ptr,
    uint32_t* cand_blk_mask_ptr,
    int rows,
    int compress_ratio,
    int eff_max_c,
    int block_size,
    int topk_blocks,
    int mask_words,
    std::uintptr_t stream_handle) {
    if (rows <= 0) return;
    auto stream = reinterpret_cast<cudaStream_t>(stream_handle);
    indexer_candidate_blocks_kernel<<<static_cast<unsigned>(rows), 512, 0, stream>>>(
        scores_red_ptr,
        positions_ptr,
        cand_blk_mask_ptr,
        compress_ratio,
        eff_max_c,
        block_size,
        topk_blocks,
        mask_words);
    ZSTEP_SAIL_CUDA_CHECK(cudaGetLastError());
}

void launch_indexer_longctx_topk512_slots_cuda(
    const float* scores_red_ptr,
    const uint32_t* cand_blk_mask_ptr,
    const int32_t* mla_bt_ptr,
    const int64_t* row_seq_ids_ptr,
    const int32_t* positions_ptr,
    int32_t* shared_full_topk_ptr,
    int rows,
    int compress_ratio,
    int lat_pp,
    int bt_width,
    int eff_max_c,
    int mla_arena_base,
    int use_cand_mask,
    int cand_block_size,
    int mask_words,
    std::uintptr_t stream_handle) {
    if (rows <= 0) return;
    auto stream = reinterpret_cast<cudaStream_t>(stream_handle);
    indexer_longctx_topk512_slots_kernel<<<static_cast<unsigned>(rows), 512, 0, stream>>>(
        scores_red_ptr,
        cand_blk_mask_ptr,
        mla_bt_ptr,
        row_seq_ids_ptr,
        positions_ptr,
        shared_full_topk_ptr,
        compress_ratio,
        lat_pp,
        bt_width,
        eff_max_c,
        mla_arena_base,
        use_cand_mask,
        cand_block_size,
        mask_words);
    ZSTEP_SAIL_CUDA_CHECK(cudaGetLastError());
}

void launch_hier_icn_allreduce_bf16_cuda(
    const void* input_ptr,
    void* output_ptr,
    uint64_t* control_ptr,
    const std::uintptr_t* peer_ipc_ptrs,
    std::uintptr_t abort_dev_ptr,
    int64_t slot_stride_bytes,
    int64_t num_vecs,
    int rank,
    int blocks,
    int threads,
    std::uintptr_t stream_handle) {
    auto stream = reinterpret_cast<cudaStream_t>(stream_handle);
    hier_icn_allreduce_bf16_kernel<<<static_cast<unsigned>(blocks), static_cast<unsigned>(threads), 0, stream>>>(
        reinterpret_cast<const uint4*>(input_ptr),
        reinterpret_cast<uint4*>(output_ptr),
        control_ptr,
        peer_ipc_ptrs,
        reinterpret_cast<const volatile uint64_t*>(abort_dev_ptr),
        slot_stride_bytes,
        num_vecs,
        rank);
    ZSTEP_SAIL_CUDA_CHECK(cudaGetLastError());
}

void launch_ring4_icn_allreduce_bf16_cuda(
    const void* input_ptr,
    void* output_ptr,
    uint64_t* control_ptr,
    const std::uintptr_t* peer_ipc_ptrs,
    std::uintptr_t abort_dev_ptr,
    int64_t slot_stride_bytes,
    int64_t num_vecs,
    int rank,
    int blocks,
    int threads,
    std::uintptr_t stream_handle) {
    auto stream = reinterpret_cast<cudaStream_t>(stream_handle);
    ring4_icn_allreduce_bf16_kernel<<<static_cast<unsigned>(blocks), static_cast<unsigned>(threads), 0, stream>>>(
        reinterpret_cast<const uint4*>(input_ptr),
        reinterpret_cast<uint4*>(output_ptr),
        control_ptr,
        peer_ipc_ptrs,
        reinterpret_cast<const volatile uint64_t*>(abort_dev_ptr),
        slot_stride_bytes,
        num_vecs,
        rank);
    ZSTEP_SAIL_CUDA_CHECK(cudaGetLastError());
}

void launch_ring4_icn_allreduce_f32_cuda(
    const void* input_ptr,
    void* output_ptr,
    uint64_t* control_ptr,
    const std::uintptr_t* peer_ipc_ptrs,
    std::uintptr_t abort_dev_ptr,
    int64_t slot_stride_bytes,
    int64_t num_vecs,
    int rank,
    int blocks,
    int threads,
    std::uintptr_t stream_handle) {
    auto stream = reinterpret_cast<cudaStream_t>(stream_handle);
    ring4_icn_allreduce_f32_kernel<<<static_cast<unsigned>(blocks), static_cast<unsigned>(threads), 0, stream>>>(
        reinterpret_cast<const uint4*>(input_ptr),
        reinterpret_cast<uint4*>(output_ptr),
        control_ptr,
        peer_ipc_ptrs,
        reinterpret_cast<const volatile uint64_t*>(abort_dev_ptr),
        slot_stride_bytes,
        num_vecs,
        rank);
    ZSTEP_SAIL_CUDA_CHECK(cudaGetLastError());
}

void launch_fused_qr_norm_quant_bf16_cuda(
    void* qr_inout_ptr,
    const void* q_norm_w_ptr,
    void* qr_quant_out_ptr,
    int64_t rows,
    int q_rank,
    int write_unquant,
    float eps,
    std::uintptr_t stream_handle) {
    if (rows <= 0) return;
    auto stream = reinterpret_cast<cudaStream_t>(stream_handle);
    fused_qr_norm_quant_bf16_kernel<<<static_cast<unsigned>(rows), 256, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(qr_inout_ptr),
        reinterpret_cast<const __nv_bfloat16*>(q_norm_w_ptr),
        reinterpret_cast<__nv_bfloat16*>(qr_quant_out_ptr),
        q_rank,
        write_unquant,
        eps);
    ZSTEP_SAIL_CUDA_CHECK(cudaGetLastError());
}

void launch_fused_kv_norm_rope_quant_store_bf16_cuda(
    const void* wkv_in_ptr,
    const void* kv_norm_w_ptr,
    const float* cos_sin_ptr,
    const int32_t* positions_ptr,
    const int64_t* swa_write_slots_ptr,
    void* kv_arena_ptr,
    int64_t rows,
    int kv_dim,
    int rope_dim,
    int64_t layer_swa_base,
    float eps,
    std::uintptr_t stream_handle) {
    if (rows <= 0) return;
    auto stream = reinterpret_cast<cudaStream_t>(stream_handle);
    fused_kv_norm_rope_quant_store_bf16_kernel<<<static_cast<unsigned>(rows), 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(wkv_in_ptr),
        reinterpret_cast<const __nv_bfloat16*>(kv_norm_w_ptr),
        cos_sin_ptr,
        positions_ptr,
        swa_write_slots_ptr,
        reinterpret_cast<__nv_bfloat16*>(kv_arena_ptr),
        kv_dim,
        rope_dim,
        layer_swa_base,
        eps);
    ZSTEP_SAIL_CUDA_CHECK(cudaGetLastError());
}

void launch_fill_layer_swa_topk_i32_cuda(
    const int32_t* base_swa_win_slots_ptr,
    int32_t* out_topk_ptr,
    int64_t rows,
    int width,
    int out_stride,
    int32_t layer_swa_base,
    std::uintptr_t stream_handle) {
    const int64_t total = rows * width;
    if (total <= 0) return;
    auto stream = reinterpret_cast<cudaStream_t>(stream_handle);
    const unsigned blocks = static_cast<unsigned>((total + 255) / 256);
    fill_layer_swa_topk_i32_kernel<<<blocks, 256, 0, stream>>>(
        base_swa_win_slots_ptr,
        out_topk_ptr,
        rows,
        width,
        out_stride,
        layer_swa_base);
    ZSTEP_SAIL_CUDA_CHECK(cudaGetLastError());
}

void launch_cand_mask_tile_union_compact_cuda(
    const uint32_t* cand_blk_mask_ptr,
    int32_t* active_blk_ids_out_ptr,
    int32_t* num_active_blks_out_ptr,
    int rows,
    int mask_words,
    int num_blk,
    std::uintptr_t stream_handle) {
    auto stream = reinterpret_cast<cudaStream_t>(stream_handle);
    cand_mask_tile_union_compact_kernel<<<1, 256, 0, stream>>>(
        cand_blk_mask_ptr,
        active_blk_ids_out_ptr,
        num_active_blks_out_ptr,
        rows,
        mask_words,
        num_blk);
    ZSTEP_SAIL_CUDA_CHECK(cudaGetLastError());
}

void launch_indexer_longctx_topk512_compact_slots_cuda(
    const float* scores_red_ptr,
    const uint32_t* cand_blk_mask_ptr,
    const int32_t* active_blk_ids_ptr,
    const int32_t* mla_bt_ptr,
    const int64_t* row_seq_ids_ptr,
    const int32_t* positions_ptr,
    int32_t* shared_full_topk_ptr,
    int64_t rows,
    int compress_ratio,
    int lat_pp,
    int bt_width,
    int compact_c,
    int mla_arena_base,
    int cand_block_size,
    int mask_words,
    std::uintptr_t stream_handle) {
    if (rows <= 0) return;
    auto stream = reinterpret_cast<cudaStream_t>(stream_handle);
    indexer_longctx_topk512_compact_slots_kernel<<<static_cast<unsigned>(rows), 512, 0, stream>>>(
        scores_red_ptr,
        cand_blk_mask_ptr,
        active_blk_ids_ptr,
        mla_bt_ptr,
        row_seq_ids_ptr,
        positions_ptr,
        shared_full_topk_ptr,
        compress_ratio,
        lat_pp,
        bt_width,
        compact_c,
        mla_arena_base,
        cand_block_size,
        mask_words);
    ZSTEP_SAIL_CUDA_CHECK(cudaGetLastError());
}
