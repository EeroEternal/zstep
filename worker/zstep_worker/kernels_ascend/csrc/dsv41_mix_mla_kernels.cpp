// Copyright (c) 2026 zstep Contributors
// SPDX-License-Identifier: MIT
//
// Single-Kernel Mix (KERNEL_TYPE_MIX_AIC_1_2) Fused Sparse MLA Kernels
// for Huawei Ascend 910C (Atlas A3 / dav-2201):
//   1. dsv41_mix_seq_shared_mla     : Fuses KV gather + ND->NZ pack + QK Cube (Matmul<>)
//                                     + zero-stall vectorized attn_sink Softmax + PV Cube
//                                     (Fixpipe BF16) + fused inverse RoPE (last 64 dims)
//                                     into ONE NPUGraph-capturable MIX kernel.
//   2. dsv41_mix_sparse_prefill_mla : Persistent 3-slot KV ring + 2-slot matrix pipeline
//                                     for per-query paged sparse prefill (D=512, topk<=640,
//                                     H in {8, 16, 64}, attn_sink + optional inv_rope).

#define ASCENDC_CUBE_ONLY
#include "kernel_operator.h"
#include "lib/matmul_intf.h"

namespace {

constexpr int32_t MLA_D = 512;
constexpr int32_t MLA_K_MAX = 640;
constexpr int32_t MLA_M_MAX = 64;
constexpr int32_t MLA_GATHER_TILE = 32;

__aicore__ inline uint64_t MlaAlign512(uint64_t bytes)
{
    return (bytes + 511ULL) & ~511ULL;
}

template <typename T>
__aicore__ inline AscendC::LocalTensor<T> MlaUbAlloc(
    AscendC::TBuf<AscendC::TPosition::VECCALC>& ub,
    uint32_t count,
    uint32_t& byteOff)
{
    uint32_t bytes = ((count * static_cast<uint32_t>(sizeof(T)) + 31U) & ~31U);
    auto t = ub.Get<T>()[byteOff / static_cast<uint32_t>(sizeof(T))];
    byteOff += bytes;
    return t;
}

// ============================================================================
// Stage 0 Helper: Gather [B, K_seq, 512] BF16 -> [B, K_pad, 512] CubeFormat::NZ
// Uses all 2*n_aic AIV cores in parallel with 32-row UB tiles and stride=33
// (GATHER_TILE + 1) to avoid UB bank conflicts during ND->NZ transpose.
// ============================================================================
__aicore__ inline void mla_stage0_gather_kv_nz(
    GM_ADDR kv_arena_gm,
    GM_ADDR swa_rel_gm,
    GM_ADDR mla_slots_gm,
    GM_ADDR kv_nz_gm,
    int32_t B,
    int32_t W_ext,
    int32_t C_mla,
    int32_t K_pad,
    int64_t layer_swa_base,
    int32_t aiv_id,
    int32_t n_aiv,
    AscendC::LocalTensor<bfloat16_t>& kvBf0,
    AscendC::LocalTensor<bfloat16_t>& kvBf1,
    AscendC::LocalTensor<uint16_t>& nzU16_0,
    AscendC::LocalTensor<uint16_t>& nzU16_1,
    AscendC::LocalTensor<int32_t>& idxBuf)
{
    int32_t K_seq = W_ext + C_mla;
    int32_t tiles_per_seq = K_pad / MLA_GATHER_TILE;
    int32_t total_tiles = B * tiles_per_seq;
    if (aiv_id >= total_tiles) {
        return;
    }

    AscendC::GlobalTensor<bfloat16_t> kvG;
    AscendC::GlobalTensor<uint16_t> outNzG;
    AscendC::GlobalTensor<int32_t> swaG, mlaG;
    kvG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(kv_arena_gm));
    outNzG.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(kv_nz_gm));
    bool direct_seq = (swa_rel_gm == nullptr && mla_slots_gm == nullptr);
    if (!direct_seq) {
        if (W_ext > 0 && swa_rel_gm != nullptr) {
            swaG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(swa_rel_gm));
        }
        if (C_mla > 0 && mla_slots_gm != nullptr) {
            mlaG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(mla_slots_gm));
        }
    }

    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);

    int32_t iter = 0;
    for (int32_t tid = aiv_id; tid < total_tiles; tid += n_aiv, ++iter) {
        int32_t cur = iter & 1;
        event_t ev = (cur == 0) ? EVENT_ID0 : EVENT_ID1;
        auto& kvBf = (cur == 0) ? kvBf0 : kvBf1;
        auto& nzU16 = (cur == 0) ? nzU16_0 : nzU16_1;

        int32_t s = tid / tiles_per_seq;
        int32_t first = (tid % tiles_per_seq) * MLA_GATHER_TILE;
        int32_t valid_rows = K_seq - first;
        if (valid_rows > MLA_GATHER_TILE) {
            valid_rows = MLA_GATHER_TILE;
        }
        if (valid_rows < 0) {
            valid_rows = 0;
        }

        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(ev);

        if (valid_rows == 0) {
            AscendC::Duplicate(
                kvBf.ReinterpretCast<uint16_t>(),
                static_cast<uint16_t>(0),
                MLA_GATHER_TILE * MLA_D);
        } else if (direct_seq) {
            int64_t src_row0 = static_cast<int64_t>(s) * K_seq + first;
            AscendC::DataCopy(
                kvBf, kvG[src_row0 * MLA_D], static_cast<uint32_t>(valid_rows * MLA_D));
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(ev);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(ev);
            if (valid_rows < MLA_GATHER_TILE) {
                AscendC::Duplicate(
                    kvBf[valid_rows * MLA_D].ReinterpretCast<uint16_t>(),
                    static_cast<uint16_t>(0),
                    static_cast<uint32_t>((MLA_GATHER_TILE - valid_rows) * MLA_D));
                AscendC::PipeBarrier<PIPE_V>();
            }
        } else {
            int32_t swa_end = (first + valid_rows < W_ext) ? (first + valid_rows) : W_ext;
            int32_t swa_cnt = (first < W_ext) ? (swa_end - first) : 0;
            int32_t mla_start = (first > W_ext) ? (first - W_ext) : 0;
            int32_t mla_cnt = valid_rows - swa_cnt;

            if (swa_cnt > 0 && swa_rel_gm != nullptr) {
                int32_t pad8 = ((swa_cnt + 7) / 8) * 8;
                AscendC::DataCopyExtParams cp{1, static_cast<uint32_t>(swa_cnt * 4), 0, 0, 0};
                AscendC::DataCopyPadExtParams<int32_t> pad{
                    true, 0, static_cast<uint8_t>(pad8 - swa_cnt), 0};
                AscendC::DataCopyPad(
                    idxBuf, swaG[static_cast<int64_t>(s) * W_ext + first], cp, pad);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID2);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID2);
                for (int32_t t = 0; t < swa_cnt; ++t) {
                    int32_t rel = idxBuf.GetValue(t);
                    int64_t phys = (rel >= 0) ? (layer_swa_base + static_cast<int64_t>(rel)) : 0;
                    AscendC::DataCopy(kvBf[t * MLA_D], kvG[phys * MLA_D], MLA_D);
                }
            }
            if (mla_cnt > 0 && mla_slots_gm != nullptr) {
                int32_t pad8 = ((mla_cnt + 7) / 8) * 8;
                AscendC::DataCopyExtParams cp{1, static_cast<uint32_t>(mla_cnt * 4), 0, 0, 0};
                AscendC::DataCopyPadExtParams<int32_t> pad{
                    true, 0, static_cast<uint8_t>(pad8 - mla_cnt), 0};
                AscendC::DataCopyPad(
                    idxBuf, mlaG[static_cast<int64_t>(s) * C_mla + mla_start], cp, pad);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID2);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID2);
                for (int32_t t = 0; t < mla_cnt; ++t) {
                    int32_t slot = idxBuf.GetValue(t);
                    int64_t phys = (slot > 0) ? static_cast<int64_t>(slot) : 0;
                    AscendC::DataCopy(kvBf[(swa_cnt + t) * MLA_D], kvG[phys * MLA_D], MLA_D);
                }
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(ev);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(ev);
            if (valid_rows < MLA_GATHER_TILE) {
                AscendC::Duplicate(
                    kvBf[valid_rows * MLA_D].ReinterpretCast<uint16_t>(),
                    static_cast<uint16_t>(0),
                    static_cast<uint32_t>((MLA_GATHER_TILE - valid_rows) * MLA_D));
                AscendC::PipeBarrier<PIPE_V>();
            }
        }

        // ND [32, 512] -> CubeFormat::NZ [32 strips, 33 rows (bank-conflict free), 16 cols]
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ev);
        auto srcU16 = kvBf.ReinterpretCast<uint16_t>();
        for (uint32_t chunk = 0; chunk < MLA_D / 128; ++chunk) {
            AscendC::Copy(
                nzU16[chunk * 8 * (MLA_GATHER_TILE + 1) * 16],
                srcU16[chunk * 128],
                uint64_t{128},
                MLA_GATHER_TILE,
                AscendC::CopyRepeatParams{MLA_GATHER_TILE + 1, 1, 1, MLA_D / 16});
        }
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(ev);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(ev);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(ev);

        uint64_t seq_off = static_cast<uint64_t>(s) * K_pad * MLA_D;
        AscendC::DataCopy(
            outNzG[seq_off + static_cast<uint64_t>(first) * 16],
            nzU16,
            AscendC::DataCopyParams{
                static_cast<uint16_t>(MLA_D / 16),
                static_cast<uint16_t>(MLA_GATHER_TILE),
                1,
                static_cast<uint16_t>(K_pad - MLA_GATHER_TILE)});
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(ev);
    }

    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
}

// ============================================================================
// Stage 1 AIV Helper: Pure-Vector attn_sink Softmax on FP32 scores -> BF16 probs
// Zero V_S/S_V scalar pipeline stalls; processes a lane's slice of [w0..w0+w_cnt).
// ============================================================================
__aicore__ inline void mla_stage1_softmax_lane(
    AscendC::GlobalTensor<float>& scoresG,
    AscendC::GlobalTensor<bfloat16_t>& probsG,
    AscendC::GlobalTensor<uint8_t>& validG,
    const float* sink_arr,
    int32_t s,
    int32_t W,
    int32_t w0,
    int32_t w_cnt,
    int32_t H,
    int32_t K_seq,
    int32_t K_pad,
    float sm_scale,
    int32_t lane,
    AscendC::LocalTensor<float>& sFp32,
    AscendC::LocalTensor<bfloat16_t>& pOut,
    AscendC::LocalTensor<float>& foldFp32,
    AscendC::LocalTensor<uint8_t>& validU8,
    AscendC::LocalTensor<half>& validHalf,
    AscendC::LocalTensor<float>& validFp32,
    AscendC::LocalTensor<float>& maskAddFp32,
    AscendC::LocalTensor<float>& sinkVec,
    AscendC::LocalTensor<float>& rowMax,
    AscendC::LocalTensor<float>& rowSum,
    AscendC::LocalTensor<float>& sinkExp,
    AscendC::LocalTensor<float>& invDenom,
    AscendC::LocalTensor<float>& brcBuf)
{
    int32_t red_rep = K_pad / 64;
    uint8_t row_blk = static_cast<uint8_t>(K_pad / 8);
    int32_t k_u8_32 = ((K_seq + 31) / 32) * 32;
    AscendC::DataCopyExtParams valCp{1, static_cast<uint32_t>(K_seq), 0, 0, 0};
    AscendC::DataCopyPadExtParams<uint8_t> valPad{
        true, 0, static_cast<uint8_t>(k_u8_32 - K_seq), 0};

    int32_t wl_beg = 0;
    int32_t wl_end = 0;
    int32_t h0 = 0;
    int32_t hb = H;
    if (w_cnt >= 2) {
        int32_t split = (w_cnt + 1) / 2;
        if (lane == 0) {
            wl_beg = 0;
            wl_end = split;
        } else {
            wl_beg = split;
            wl_end = w_cnt;
        }
    } else {
        wl_beg = 0;
        wl_end = 1;
        int32_t h_split = (H + 1) / 2;
        if (lane == 0) {
            h0 = 0;
            hb = h_split;
        } else {
            h0 = h_split;
            hb = H - h_split;
        }
    }
    if (wl_beg >= wl_end || hb <= 0) {
        return;
    }

    for (int32_t hi = 0; hi < hb; ++hi) {
        sinkVec.SetValue(hi, sink_arr[h0 + hi]);
    }
    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID4);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID4);

    int32_t n_elems = hb * K_pad;
    uint8_t brc_rep = static_cast<uint8_t>((hb + 7) / 8);

    for (int32_t wl = wl_beg; wl < wl_end; ++wl) {
        int32_t row_off = wl * H + h0;
        int64_t bw_idx = static_cast<int64_t>(s) * W + (w0 + wl);

        AscendC::DataCopyPad(validU8, validG[bw_idx * K_seq], valCp, valPad);
        AscendC::DataCopy(
            sFp32, scoresG[static_cast<uint64_t>(row_off) * K_pad], static_cast<uint32_t>(n_elems));
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

        AscendC::Duplicate(validFp32, 0.0f, K_pad);
        AscendC::Cast(validHalf, validU8, AscendC::RoundMode::CAST_NONE, k_u8_32);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(validFp32, validHalf, AscendC::RoundMode::CAST_NONE, k_u8_32);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Adds(maskAddFp32, validFp32, -1.0f, K_pad);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(maskAddFp32, maskAddFp32, 1.0e30f, K_pad);

        AscendC::Muls(sFp32, sFp32, sm_scale, n_elems);
        AscendC::PipeBarrier<PIPE_V>();

        for (int32_t b = 0; b < red_rep; ++b) {
            AscendC::Mul(
                sFp32[b * 64],
                sFp32[b * 64],
                validFp32[b * 64],
                uint64_t{64},
                static_cast<uint8_t>(hb),
                {1, 1, 1, row_blk, row_blk, 0});
        }
        AscendC::PipeBarrier<PIPE_V>();
        for (int32_t b = 0; b < red_rep; ++b) {
            AscendC::Add(
                sFp32[b * 64],
                sFp32[b * 64],
                maskAddFp32[b * 64],
                uint64_t{64},
                static_cast<uint8_t>(hb),
                {1, 1, 1, row_blk, row_blk, 0});
        }
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::Muls(
            foldFp32, sFp32, 1.0f, uint64_t{64}, static_cast<uint8_t>(hb), {1, 1, 8, row_blk});
        AscendC::PipeBarrier<PIPE_V>();
        for (int32_t b = 1; b < red_rep; ++b) {
            AscendC::Max(
                foldFp32,
                foldFp32,
                sFp32[b * 64],
                uint64_t{64},
                static_cast<uint8_t>(hb),
                {1, 1, 1, 8, 8, row_blk});
            AscendC::PipeBarrier<PIPE_V>();
        }
        AscendC::WholeReduceMax(
            rowMax,
            foldFp32,
            uint64_t{64},
            static_cast<uint8_t>(hb),
            1,
            1,
            8,
            AscendC::ReduceOrder::ORDER_ONLY_VALUE);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::Max(rowMax, rowMax, sinkVec, static_cast<uint32_t>(hb));
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Sub(sinkExp, sinkVec, rowMax, static_cast<uint32_t>(hb));
        AscendC::Brcb(brcBuf, rowMax, brc_rep, {1, 8});
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Exp(sinkExp, sinkExp, static_cast<uint32_t>(hb));

        for (int32_t b = 0; b < red_rep; ++b) {
            AscendC::Sub(
                sFp32[b * 64],
                sFp32[b * 64],
                brcBuf,
                uint64_t{64},
                static_cast<uint8_t>(hb),
                {1, 1, 0, row_blk, row_blk, 1});
        }
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Exp(sFp32, sFp32, n_elems);
        AscendC::PipeBarrier<PIPE_V>();

        for (int32_t b = 0; b < red_rep; ++b) {
            AscendC::Mul(
                sFp32[b * 64],
                sFp32[b * 64],
                validFp32[b * 64],
                uint64_t{64},
                static_cast<uint8_t>(hb),
                {1, 1, 1, row_blk, row_blk, 0});
        }
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::Muls(
            foldFp32, sFp32, 1.0f, uint64_t{64}, static_cast<uint8_t>(hb), {1, 1, 8, row_blk});
        AscendC::PipeBarrier<PIPE_V>();
        for (int32_t b = 1; b < red_rep; ++b) {
            AscendC::Add(
                foldFp32,
                foldFp32,
                sFp32[b * 64],
                uint64_t{64},
                static_cast<uint8_t>(hb),
                {1, 1, 1, 8, 8, row_blk});
            AscendC::PipeBarrier<PIPE_V>();
        }
        AscendC::WholeReduceSum(
            rowSum, foldFp32, uint64_t{64}, static_cast<uint8_t>(hb), 1, 1, 8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(rowSum, rowSum, sinkExp, static_cast<uint32_t>(hb));
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Maxs(rowSum, rowSum, 1.0e-30f, static_cast<uint32_t>(hb));
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Reciprocal(invDenom, rowSum, static_cast<uint32_t>(hb));
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Brcb(brcBuf, invDenom, brc_rep, {1, 8});
        AscendC::PipeBarrier<PIPE_V>();

        for (int32_t b = 0; b < red_rep; ++b) {
            AscendC::Mul(
                sFp32[b * 64],
                sFp32[b * 64],
                brcBuf,
                uint64_t{64},
                static_cast<uint8_t>(hb),
                {1, 1, 0, row_blk, row_blk, 1});
        }
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::Cast(pOut, sFp32, AscendC::RoundMode::CAST_RINT, n_elems);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::DataCopy(
            probsG[static_cast<uint64_t>(row_off) * K_pad], pOut, static_cast<uint32_t>(n_elems));
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
    }
}

// ============================================================================
// Stage 1 AIV Epilogue Helper: Fused Inverse RoPE on last 64 dims in-place
// Matches `dsv41_rope_inplace(..., inverse=1)` bit-for-bit.
// ============================================================================
__aicore__ inline void mla_stage1_inv_rope_lane(
    AscendC::GlobalTensor<bfloat16_t>& outG,
    AscendC::GlobalTensor<float>& csG,
    AscendC::GlobalTensor<int32_t>& posG,
    int32_t row_base,
    int32_t w_cnt,
    int32_t H,
    int32_t lane,
    AscendC::LocalTensor<bfloat16_t>& xInBf16,
    AscendC::LocalTensor<bfloat16_t>& xOutBf16,
    AscendC::LocalTensor<float>& xFp32,
    AscendC::LocalTensor<float>& yFp32,
    AscendC::LocalTensor<float>& xSwapFp32,
    AscendC::LocalTensor<float>& cRepFp32,
    AscendC::LocalTensor<float>& sRepFp32,
    AscendC::LocalTensor<float>& signVec,
    AscendC::LocalTensor<uint32_t>& cDupOff,
    AscendC::LocalTensor<uint32_t>& sDupOff,
    AscendC::LocalTensor<uint32_t>& swapOff,
    AscendC::LocalTensor<float>& csFp32,
    AscendC::LocalTensor<int32_t>& posBuf)
{
    int32_t wl_beg = 0;
    int32_t wl_end = 0;
    int32_t h0 = 0;
    int32_t hb = H;
    if (w_cnt >= 2) {
        int32_t split = (w_cnt + 1) / 2;
        if (lane == 0) {
            wl_beg = 0;
            wl_end = split;
        } else {
            wl_beg = split;
            wl_end = w_cnt;
        }
    } else {
        wl_beg = 0;
        wl_end = 1;
        int32_t h_split = (H + 1) / 2;
        if (lane == 0) {
            h0 = 0;
            hb = h_split;
        } else {
            h0 = h_split;
            hb = H - h_split;
        }
    }
    if (wl_beg >= wl_end || hb <= 0) {
        return;
    }

    constexpr int32_t ROPE_COL = MLA_D - 64;
    for (int32_t wl = wl_beg; wl < wl_end; ++wl) {
        int32_t r = row_base + wl;
        AscendC::DataCopyExtParams pCp{1, 4, 0, 0, 0};
        AscendC::DataCopyPadExtParams<int32_t> pPad{true, 0, 7, 0};
        AscendC::DataCopyPad(posBuf, posG[r], pCp, pPad);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
        int32_t p = posBuf.GetValue(0);
        if (p < 0) {
            p = 0;
        }
        AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID1);

        AscendC::DataCopy(csFp32, csG[static_cast<int64_t>(p) * 64], 64);
        int64_t out_row0 = static_cast<int64_t>(r) * H + h0;
        AscendC::DataCopy(
            xInBf16,
            outG[out_row0 * MLA_D + ROPE_COL],
            AscendC::DataCopyParams{
                static_cast<uint16_t>(hb), 4, static_cast<uint16_t>((MLA_D - 64) / 16), 0});
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);

        AscendC::Gather(cRepFp32, csFp32, cDupOff, 0, 64);
        AscendC::Gather(sRepFp32, csFp32, sDupOff, 0, 64);
        AscendC::Cast(xFp32, xInBf16, AscendC::RoundMode::CAST_NONE, hb * 64);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(sRepFp32, sRepFp32, signVec, 64);
        AscendC::PipeBarrier<PIPE_V>();

        for (int32_t hi = 0; hi < hb; ++hi) {
            int32_t off64 = hi * 64;
            AscendC::Gather(xSwapFp32, xFp32[off64], swapOff, 0, 64);
            AscendC::Mul(yFp32[off64], xFp32[off64], cRepFp32, 64);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(xSwapFp32, xSwapFp32, sRepFp32, 64);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(yFp32[off64], yFp32[off64], xSwapFp32, 64);
            AscendC::PipeBarrier<PIPE_V>();
        }

        AscendC::Cast(xOutBf16, yFp32, AscendC::RoundMode::CAST_RINT, hb * 64);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
        AscendC::DataCopy(
            outG[out_row0 * MLA_D + ROPE_COL],
            xOutBf16,
            AscendC::DataCopyParams{
                static_cast<uint16_t>(hb), 4, 0, static_cast<uint16_t>((MLA_D - 64) / 16)});
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
    }
}

// ============================================================================
// Lossless BF16 Cube Matmul wrapper (AscendC Matmul<> API, dynamic SetOrgShape/SetTail)
// ============================================================================
struct MixMlaCubeOps {
    using QkA = AscendC::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, bfloat16_t>;
    using QkB = AscendC::MatmulType<AscendC::TPosition::GM, CubeFormat::NZ, bfloat16_t, true>;
    using QkC = AscendC::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, float>;

    using PvA = AscendC::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, bfloat16_t>;
    using PvB = AscendC::MatmulType<AscendC::TPosition::GM, CubeFormat::NZ, bfloat16_t, false>;
    using PvC = AscendC::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, bfloat16_t>;

    static constexpr MatmulShapeParams qkShape{MLA_M_MAX, MLA_K_MAX, MLA_D, 64, 128, 128};
    static constexpr auto qkCfg = GetMMConfig<MatmulConfigMode::CONFIG_NORM>(qkShape);
    static constexpr auto qkTiling = AscendC::GetMatmulApiTiling<QkA, QkB, QkC, QkC>(qkCfg);

    static constexpr MatmulShapeParams pvShape{MLA_M_MAX, MLA_D, MLA_K_MAX, 64, 128, 128};
    static constexpr auto pvCfg = GetMMConfig<MatmulConfigMode::CONFIG_NORM>(pvShape);
    static constexpr auto pvTiling = AscendC::GetMatmulApiTiling<PvA, PvB, PvC, PvC>(pvCfg);

    AscendC::TPipe pipe;
    AscendC::Matmul<QkA, QkB, QkC, QkC, qkTiling> mmQk;
    AscendC::Matmul<PvA, PvB, PvC, PvC, pvTiling> mmPv;

    __aicore__ inline void Init()
    {
        REGIST_MATMUL_OBJ(
            &pipe,
            static_cast<GM_ADDR>(nullptr),
            mmQk,
            static_cast<TCubeTiling*>(nullptr),
            mmPv,
            static_cast<TCubeTiling*>(nullptr));
    }

    __aicore__ inline void RunQk(
        __gm__ bfloat16_t* q_ptr,
        __gm__ bfloat16_t* kv_nz_ptr,
        __gm__ float* scores_ptr,
        int32_t m,
        int32_t k_pad)
    {
        AscendC::GlobalTensor<bfloat16_t> qG, kvG;
        AscendC::GlobalTensor<float> scG;
        qG.SetGlobalBuffer(q_ptr);
        kvG.SetGlobalBuffer(kv_nz_ptr);
        scG.SetGlobalBuffer(scores_ptr);
        mmQk.SetOrgShape(m, k_pad, MLA_D);
        mmQk.SetTail(m, k_pad, MLA_D);
        mmQk.SetTensorA(qG);
        mmQk.SetTensorB(kvG, true);
        mmQk.IterateAll(scG);
        mmQk.End();
    }

    __aicore__ inline void RunPv(
        __gm__ bfloat16_t* probs_ptr,
        __gm__ bfloat16_t* kv_nz_ptr,
        __gm__ bfloat16_t* out_ptr,
        int32_t m,
        int32_t k_pad,
        bool l2_write_disable)
    {
        AscendC::GlobalTensor<bfloat16_t> pG, kvG, oG;
        pG.SetGlobalBuffer(probs_ptr);
        kvG.SetGlobalBuffer(kv_nz_ptr);
        oG.SetGlobalBuffer(out_ptr);
        if (l2_write_disable) {
            oG.SetL2CacheHint<AscendC::CacheRwMode::WRITE>(
                AscendC::CacheMode::CACHE_MODE_DISABLE);
        }
        mmPv.SetOrgShape(m, MLA_D, k_pad);
        mmPv.SetTail(m, MLA_D, k_pad);
        mmPv.SetTensorA(pG);
        mmPv.SetTensorB(kvG, false);
        mmPv.IterateAll(oG);
        mmPv.End();
    }
};

// ============================================================================
// Wave-7c Helpers: Per-Query Paged Sparse Prefill MLA (Persistent 3-slot KV Ring)
// Supports optional fused SWA-base index assembly (`swa_base_gm + layer_swa_base`
// for `k < swa_len` + strided `topk_gm` for `k >= swa_len`) and vectorized masks.
// ============================================================================
__aicore__ inline void mla_sparse_gather_kv_nz_lane(
    AscendC::GlobalTensor<bfloat16_t>& kvG,
    AscendC::GlobalTensor<int32_t>& topkG,
    AscendC::GlobalTensor<int32_t>& swaBaseG,
    bool has_swa_base,
    int32_t swa_len,
    int32_t mla_stride,
    int64_t layer_swa_base,
    __gm__ bfloat16_t* kv_nz_slot,
    __gm__ float* mask_slot,
    int32_t q_idx,
    int32_t K_topk,
    int32_t K_pad,
    int32_t lane,
    AscendC::TBuf<AscendC::TPosition::VECCALC>& ub,
    uint32_t scratch_base)
{
    int32_t half_k = K_pad / 2;
    int32_t lane_beg = lane * half_k;
    int32_t valid_len = K_topk - lane_beg;
    if (valid_len > half_k) {
        valid_len = half_k;
    }
    if (valid_len < 0) {
        valid_len = 0;
    }

    uint32_t off = scratch_base;
    auto kvBf0 = MlaUbAlloc<bfloat16_t>(ub, MLA_GATHER_TILE * MLA_D, off);
    auto kvBf1 = MlaUbAlloc<bfloat16_t>(ub, MLA_GATHER_TILE * MLA_D, off);
    auto nzU16_0 = MlaUbAlloc<uint16_t>(ub, (MLA_GATHER_TILE + 1) * MLA_D, off);
    auto nzU16_1 = MlaUbAlloc<uint16_t>(ub, (MLA_GATHER_TILE + 1) * MLA_D, off);
    auto idxBuf = MlaUbAlloc<int32_t>(ub, MLA_K_MAX / 2, off);
    auto idxF32 = MlaUbAlloc<float>(ub, MLA_K_MAX / 2, off);
    auto cmpBits = MlaUbAlloc<uint8_t>(ub, 128, off);
    auto validF32 = MlaUbAlloc<float>(ub, MLA_K_MAX / 2, off);
    auto maskAddF32 = MlaUbAlloc<float>(ub, MLA_K_MAX / 2, off);
    auto flagBuf = MlaUbAlloc<float>(ub, 8, off);

    AscendC::GlobalTensor<uint16_t> outNzG;
    AscendC::GlobalTensor<float> maskG;
    outNzG.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(kv_nz_slot));
    maskG.SetGlobalBuffer(mask_slot);

    int32_t swa_cnt = 0;
    if (has_swa_base && swa_len > 0 && lane_beg < swa_len && valid_len > 0) {
        int32_t swa_end = lane_beg + valid_len;
        if (swa_end > swa_len) {
            swa_end = swa_len;
        }
        swa_cnt = swa_end - lane_beg;
    }
    int32_t mla_cnt = valid_len - swa_cnt;

    if (valid_len < half_k) {
        AscendC::Duplicate(idxBuf, int32_t{-1}, half_k);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID3);
    }

    bool full_valid = false;
    if (valid_len > 0) {
        if (!has_swa_base) {
            int32_t pad8 = ((valid_len + 7) / 8) * 8;
            AscendC::DataCopyExtParams cp{1, static_cast<uint32_t>(valid_len * 4), 0, 0, 0};
            AscendC::DataCopyPadExtParams<int32_t> pad{
                true, 0, static_cast<uint8_t>(pad8 - valid_len), -1};
            AscendC::DataCopyPad(
                idxBuf, topkG[static_cast<int64_t>(q_idx) * mla_stride + lane_beg], cp, pad);
        } else {
            if (swa_cnt > 0) {
                int32_t pad8 = ((swa_cnt + 7) / 8) * 8;
                AscendC::DataCopyExtParams cp{1, static_cast<uint32_t>(swa_cnt * 4), 0, 0, 0};
                AscendC::DataCopyPadExtParams<int32_t> pad{
                    true, 0, static_cast<uint8_t>(pad8 - swa_cnt), -1};
                AscendC::DataCopyPad(
                    idxBuf, swaBaseG[static_cast<int64_t>(q_idx) * swa_len + lane_beg], cp, pad);
            }
            if (mla_cnt > 0) {
                int32_t mla_off = (lane_beg > swa_len) ? (lane_beg - swa_len) : 0;
                int32_t pad8 = ((mla_cnt + 7) / 8) * 8;
                AscendC::DataCopyExtParams cp{1, static_cast<uint32_t>(mla_cnt * 4), 0, 0, 0};
                AscendC::DataCopyPadExtParams<int32_t> pad{
                    true, 0, static_cast<uint8_t>(pad8 - mla_cnt), -1};
                AscendC::DataCopyPad(
                    idxBuf[swa_cnt],
                    topkG[static_cast<int64_t>(q_idx) * mla_stride + mla_off],
                    cp,
                    pad);
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        if ((half_k % 64) == 0) {
            AscendC::Cast(idxF32, idxBuf, AscendC::RoundMode::CAST_NONE, half_k);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::CompareScalar(cmpBits, idxF32, 0.0f, AscendC::CMPMODE::GE, half_k);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            auto words = cmpBits.ReinterpretCast<uint32_t>();
            uint32_t all = ~uint32_t{0};
            for (int32_t i = 0; i < half_k / 32; ++i) {
                all &= words.GetValue(i);
            }
            full_valid = (valid_len == half_k) && (all == ~uint32_t{0});
            if (full_valid) {
                AscendC::Duplicate(validF32, 1.0f, half_k);
                AscendC::Duplicate(maskAddF32, 0.0f, half_k);
            } else {
                AscendC::Duplicate(idxF32, 1.0f, half_k);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Select(
                    validF32,
                    cmpBits,
                    idxF32,
                    0.0f,
                    AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE,
                    half_k);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Adds(maskAddF32, validF32, -1.0f, half_k);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Muls(maskAddF32, maskAddF32, 1.0e30f, half_k);
                AscendC::PipeBarrier<PIPE_V>();
            }
        } else {
            AscendC::Duplicate(validF32, 0.0f, half_k);
            AscendC::Duplicate(maskAddF32, -1.0e30f, half_k);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
    } else {
        AscendC::Duplicate(validF32, 0.0f, half_k);
        AscendC::Duplicate(maskAddF32, -1.0e30f, half_k);
        AscendC::PipeBarrier<PIPE_V>();
    }

    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);

    int32_t n_tiles = half_k / MLA_GATHER_TILE;
    for (int32_t tile = 0; tile < n_tiles; ++tile) {
        int32_t cur = tile & 1;
        event_t ev = (cur == 0) ? EVENT_ID0 : EVENT_ID1;
        auto& kvBf = (cur == 0) ? kvBf0 : kvBf1;
        auto& nzU16 = (cur == 0) ? nzU16_0 : nzU16_1;
        int32_t local_first = tile * MLA_GATHER_TILE;

        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(ev);
        uint32_t invalid_mask = 0;
        const bool tile_uniform_swa = has_swa_base && (local_first + MLA_GATHER_TILE <= swa_cnt);
        const bool tile_uniform_mla = (!has_swa_base) || (local_first >= swa_cnt);
        if (full_valid && (tile_uniform_swa || tile_uniform_mla)) {
            const int64_t tile_base = tile_uniform_swa ? layer_swa_base : int64_t{0};
            #pragma unroll 16
            for (int32_t t = 0; t < MLA_GATHER_TILE; ++t) {
                int64_t phys = static_cast<int64_t>(idxBuf.GetValue(local_first + t)) + tile_base;
                AscendC::DataCopy(kvBf[t * MLA_D], kvG[phys * MLA_D], MLA_D);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(ev);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(ev);
        } else if (full_valid) {
            #pragma unroll 16
            for (int32_t t = 0; t < MLA_GATHER_TILE; ++t) {
                int32_t lk = local_first + t;
                int32_t slot = idxBuf.GetValue(lk);
                int64_t phys = (lk < swa_cnt)
                    ? (static_cast<int64_t>(slot) + layer_swa_base)
                    : static_cast<int64_t>(slot);
                AscendC::DataCopy(kvBf[t * MLA_D], kvG[phys * MLA_D], MLA_D);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(ev);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(ev);
        } else {
            for (int32_t t = 0; t < MLA_GATHER_TILE; ++t) {
                int32_t lk = local_first + t;
                if (lk < valid_len) {
                    int32_t slot = idxBuf.GetValue(lk);
                    if (slot >= 0) {
                        int64_t phys = (has_swa_base && lk < swa_cnt)
                            ? (static_cast<int64_t>(slot) + layer_swa_base)
                            : static_cast<int64_t>(slot);
                        AscendC::DataCopy(kvBf[t * MLA_D], kvG[phys * MLA_D], MLA_D);
                        if ((half_k % 64) != 0) {
                            validF32.SetValue(lk, 1.0f);
                            maskAddF32.SetValue(lk, 0.0f);
                        }
                    } else {
                        invalid_mask |= (uint32_t{1} << t);
                    }
                } else {
                    invalid_mask |= (uint32_t{1} << t);
                }
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(ev);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(ev);
        }

        // ND [32, 512] -> CubeFormat::NZ [32 strips, 33 rows (bank-conflict free), 16 cols]
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ev);
        if (!full_valid && invalid_mask == ~uint32_t{0}) {
            // All 32 slots invalid: zero NZ directly and skip 4x ND->NZ Copy transpose.
            AscendC::Duplicate(
                nzU16, static_cast<uint16_t>(0), (MLA_GATHER_TILE + 1) * MLA_D);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(ev);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(ev);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(ev);
        } else {
            if (!full_valid && invalid_mask != 0) {
                for (int32_t t = 0; t < MLA_GATHER_TILE; ++t) {
                    if (invalid_mask & (uint32_t{1} << t)) {
                        AscendC::Duplicate(
                            kvBf[t * MLA_D].ReinterpretCast<uint16_t>(),
                            static_cast<uint16_t>(0),
                            MLA_D);
                    }
                }
                AscendC::PipeBarrier<PIPE_V>();
            }
            auto srcU16 = kvBf.ReinterpretCast<uint16_t>();
            for (uint32_t chunk = 0; chunk < MLA_D / 128; ++chunk) {
                AscendC::Copy(
                    nzU16[chunk * 8 * (MLA_GATHER_TILE + 1) * 16],
                    srcU16[chunk * 128],
                    uint64_t{128},
                    MLA_GATHER_TILE,
                    AscendC::CopyRepeatParams{MLA_GATHER_TILE + 1, 1, 1, MLA_D / 16});
            }
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(ev);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(ev);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(ev);
        }

        AscendC::DataCopy(
            outNzG[static_cast<uint64_t>(lane_beg + local_first) * 16],
            nzU16,
            AscendC::DataCopyParams{
                static_cast<uint16_t>(MLA_D / 16),
                static_cast<uint16_t>(MLA_GATHER_TILE),
                1,
                static_cast<uint16_t>(K_pad - MLA_GATHER_TILE)});
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(ev);
    }

    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);

    flagBuf.SetValue(0, full_valid ? 1.0f : 0.0f);
    if (full_valid) {
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID2);
        AscendC::DataCopy(maskG[2 * K_pad + lane * 8], flagBuf, 8);
    } else {
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID2);
        AscendC::DataCopy(maskG[lane_beg], validF32, static_cast<uint32_t>(half_k));
        AscendC::DataCopy(maskG[K_pad + lane_beg], maskAddF32, static_cast<uint32_t>(half_k));
        AscendC::DataCopy(maskG[2 * K_pad + lane * 8], flagBuf, 8);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void mla_sparse_softmax_lane(
    __gm__ float* scores_ptr,
    __gm__ float* mask_ptr,
    __gm__ bfloat16_t* probs_ptr,
    const float* sink_arr,
    int32_t H,
    int32_t K_pad,
    float sm_scale,
    int32_t lane,
    AscendC::TBuf<AscendC::TPosition::VECCALC>& ub,
    uint32_t scratch_base)
{
    int32_t h_split = (H + 1) / 2;
    int32_t h_beg = (lane == 0) ? 0 : h_split;
    int32_t h_end = (lane == 0) ? h_split : H;
    if (h_beg >= h_end) {
        return;
    }

    uint32_t off = scratch_base;
    auto sFp32 = MlaUbAlloc<float>(ub, 16 * MLA_K_MAX, off);
    auto pOut = MlaUbAlloc<bfloat16_t>(ub, 16 * MLA_K_MAX, off);
    auto foldFp32 = MlaUbAlloc<float>(ub, 16 * 64, off);
    auto validFp32 = MlaUbAlloc<float>(ub, MLA_K_MAX, off);
    auto maskAddFp32 = MlaUbAlloc<float>(ub, MLA_K_MAX, off);
    auto flagBuf = MlaUbAlloc<float>(ub, 16, off);
    auto sinkVec = MlaUbAlloc<float>(ub, 16, off);
    auto rowMax = MlaUbAlloc<float>(ub, 16, off);
    auto rowSum = MlaUbAlloc<float>(ub, 16, off);
    auto sinkExp = MlaUbAlloc<float>(ub, 16, off);
    auto invDenom = MlaUbAlloc<float>(ub, 16, off);
    auto brcBuf = MlaUbAlloc<float>(ub, 16 * 8, off);

    AscendC::GlobalTensor<float> scoresG, maskG;
    AscendC::GlobalTensor<bfloat16_t> probsG;
    scoresG.SetGlobalBuffer(scores_ptr);
    maskG.SetGlobalBuffer(mask_ptr);
    probsG.SetGlobalBuffer(probs_ptr);

    AscendC::DataCopy(flagBuf, maskG[2 * K_pad], 16);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID3);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID3);
    bool all_valid = (flagBuf.GetValue(0) > 0.5f) && (flagBuf.GetValue(8) > 0.5f);
    if (!all_valid) {
        AscendC::DataCopy(validFp32, maskG[0], static_cast<uint32_t>(K_pad));
        AscendC::DataCopy(maskAddFp32, maskG[K_pad], static_cast<uint32_t>(K_pad));
    }

    int32_t red_rep = K_pad / 64;
    uint8_t row_blk = static_cast<uint8_t>(K_pad / 8);

    for (int32_t h0 = h_beg; h0 < h_end; h0 += 16) {
        int32_t hb = h_end - h0;
        if (hb > 16) {
            hb = 16;
        }
        int32_t n_elems = hb * K_pad;
        uint8_t brc_rep = static_cast<uint8_t>((hb + 7) / 8);

        for (int32_t hi = 0; hi < hb; ++hi) {
            sinkVec.SetValue(hi, sink_arr[h0 + hi]);
        }
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID4);
        AscendC::DataCopy(
            sFp32, scoresG[static_cast<uint64_t>(h0) * K_pad], static_cast<uint32_t>(n_elems));
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID4);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

        AscendC::Muls(sFp32, sFp32, sm_scale, n_elems);
        AscendC::PipeBarrier<PIPE_V>();

        if (!all_valid) {
            for (int32_t b = 0; b < red_rep; ++b) {
                AscendC::Mul(
                    sFp32[b * 64],
                    sFp32[b * 64],
                    validFp32[b * 64],
                    uint64_t{64},
                    static_cast<uint8_t>(hb),
                    {1, 1, 1, row_blk, row_blk, 0});
            }
            AscendC::PipeBarrier<PIPE_V>();
            for (int32_t b = 0; b < red_rep; ++b) {
                AscendC::Add(
                    sFp32[b * 64],
                    sFp32[b * 64],
                    maskAddFp32[b * 64],
                    uint64_t{64},
                    static_cast<uint8_t>(hb),
                    {1, 1, 1, row_blk, row_blk, 0});
            }
            AscendC::PipeBarrier<PIPE_V>();
        }

        AscendC::Muls(
            foldFp32, sFp32, 1.0f, uint64_t{64}, static_cast<uint8_t>(hb), {1, 1, 8, row_blk});
        AscendC::PipeBarrier<PIPE_V>();
        for (int32_t b = 1; b < red_rep; ++b) {
            AscendC::Max(
                foldFp32,
                foldFp32,
                sFp32[b * 64],
                uint64_t{64},
                static_cast<uint8_t>(hb),
                {1, 1, 1, 8, 8, row_blk});
            AscendC::PipeBarrier<PIPE_V>();
        }
        AscendC::WholeReduceMax(
            rowMax,
            foldFp32,
            uint64_t{64},
            static_cast<uint8_t>(hb),
            1,
            1,
            8,
            AscendC::ReduceOrder::ORDER_ONLY_VALUE);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::Max(rowMax, rowMax, sinkVec, static_cast<uint32_t>(hb));
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Sub(sinkExp, sinkVec, rowMax, static_cast<uint32_t>(hb));
        AscendC::Brcb(brcBuf, rowMax, brc_rep, {1, 8});
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Exp(sinkExp, sinkExp, static_cast<uint32_t>(hb));

        for (int32_t b = 0; b < red_rep; ++b) {
            AscendC::Sub(
                sFp32[b * 64],
                sFp32[b * 64],
                brcBuf,
                uint64_t{64},
                static_cast<uint8_t>(hb),
                {1, 1, 0, row_blk, row_blk, 1});
        }
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Exp(sFp32, sFp32, n_elems);
        AscendC::PipeBarrier<PIPE_V>();

        if (!all_valid) {
            for (int32_t b = 0; b < red_rep; ++b) {
                AscendC::Mul(
                    sFp32[b * 64],
                    sFp32[b * 64],
                    validFp32[b * 64],
                    uint64_t{64},
                    static_cast<uint8_t>(hb),
                    {1, 1, 1, row_blk, row_blk, 0});
            }
            AscendC::PipeBarrier<PIPE_V>();
        }

        AscendC::Muls(
            foldFp32, sFp32, 1.0f, uint64_t{64}, static_cast<uint8_t>(hb), {1, 1, 8, row_blk});
        AscendC::PipeBarrier<PIPE_V>();
        for (int32_t b = 1; b < red_rep; ++b) {
            AscendC::Add(
                foldFp32,
                foldFp32,
                sFp32[b * 64],
                uint64_t{64},
                static_cast<uint8_t>(hb),
                {1, 1, 1, 8, 8, row_blk});
            AscendC::PipeBarrier<PIPE_V>();
        }
        AscendC::WholeReduceSum(
            rowSum, foldFp32, uint64_t{64}, static_cast<uint8_t>(hb), 1, 1, 8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(rowSum, rowSum, sinkExp, static_cast<uint32_t>(hb));
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Maxs(rowSum, rowSum, 1.0e-30f, static_cast<uint32_t>(hb));
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Reciprocal(invDenom, rowSum, static_cast<uint32_t>(hb));
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Brcb(brcBuf, invDenom, brc_rep, {1, 8});
        AscendC::PipeBarrier<PIPE_V>();

        for (int32_t b = 0; b < red_rep; ++b) {
            AscendC::Mul(
                sFp32[b * 64],
                sFp32[b * 64],
                brcBuf,
                uint64_t{64},
                static_cast<uint8_t>(hb),
                {1, 1, 0, row_blk, row_blk, 1});
        }
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::Cast(pOut, sFp32, AscendC::RoundMode::CAST_RINT, n_elems);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::DataCopy(
            probsG[static_cast<uint64_t>(h0) * K_pad], pOut, static_cast<uint32_t>(n_elems));
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void mla_sparse_inv_rope_lane(
    AscendC::GlobalTensor<bfloat16_t>& outG,
    AscendC::GlobalTensor<float>& csG,
    AscendC::GlobalTensor<int32_t>& posG,
    int32_t q_idx,
    int32_t H,
    int32_t lane,
    AscendC::LocalTensor<float>& signVec,
    AscendC::LocalTensor<uint32_t>& cDupOff,
    AscendC::LocalTensor<uint32_t>& sDupOff,
    AscendC::LocalTensor<uint32_t>& swapOff,
    AscendC::LocalTensor<int32_t>& posBuf,
    AscendC::TBuf<AscendC::TPosition::VECCALC>& ub,
    uint32_t scratch_base)
{
    int32_t h_split = (H + 1) / 2;
    int32_t h_beg = (lane == 0) ? 0 : h_split;
    int32_t h_end = (lane == 0) ? h_split : H;
    if (h_beg >= h_end) {
        return;
    }

    uint32_t off = scratch_base;
    auto xInBf16 = MlaUbAlloc<bfloat16_t>(ub, 16 * 64, off);
    auto xOutBf16 = MlaUbAlloc<bfloat16_t>(ub, 16 * 64, off);
    auto xFp32 = MlaUbAlloc<float>(ub, 16 * 64, off);
    auto yFp32 = MlaUbAlloc<float>(ub, 16 * 64, off);
    auto xSwapFp32 = MlaUbAlloc<float>(ub, 64, off);
    auto cRepFp32 = MlaUbAlloc<float>(ub, 64, off);
    auto sRepFp32 = MlaUbAlloc<float>(ub, 64, off);
    auto csFp32 = MlaUbAlloc<float>(ub, 64, off);

    AscendC::DataCopyExtParams pCp{1, 4, 0, 0, 0};
    AscendC::DataCopyPadExtParams<int32_t> pPad{true, 0, 7, 0};
    AscendC::DataCopyPad(posBuf, posG[q_idx], pCp, pPad);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
    int32_t p = posBuf.GetValue(0);
    if (p < 0) {
        p = 0;
    }
    AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID1);

    AscendC::DataCopy(csFp32, csG[static_cast<int64_t>(p) * 64], 64);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
    AscendC::Gather(cRepFp32, csFp32, cDupOff, 0, 64);
    AscendC::Gather(sRepFp32, csFp32, sDupOff, 0, 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mul(sRepFp32, sRepFp32, signVec, 64);
    AscendC::PipeBarrier<PIPE_V>();

    constexpr int32_t ROPE_COL = MLA_D - 64;
    for (int32_t h0 = h_beg; h0 < h_end; h0 += 16) {
        int32_t hb = h_end - h0;
        if (hb > 16) {
            hb = 16;
        }
        int64_t out_row0 = static_cast<int64_t>(q_idx) * H + h0;
        AscendC::DataCopy(
            xInBf16,
            outG[out_row0 * MLA_D + ROPE_COL],
            AscendC::DataCopyParams{
                static_cast<uint16_t>(hb), 4, static_cast<uint16_t>((MLA_D - 64) / 16), 0});
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);

        AscendC::Cast(xFp32, xInBf16, AscendC::RoundMode::CAST_NONE, hb * 64);
        AscendC::PipeBarrier<PIPE_V>();
        for (int32_t hi = 0; hi < hb; ++hi) {
            int32_t off64 = hi * 64;
            AscendC::Gather(xSwapFp32, xFp32[off64], swapOff, 0, 64);
            AscendC::Mul(yFp32[off64], xFp32[off64], cRepFp32, 64);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(xSwapFp32, xSwapFp32, sRepFp32, 64);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(yFp32[off64], yFp32[off64], xSwapFp32, 64);
            AscendC::PipeBarrier<PIPE_V>();
        }
        AscendC::Cast(xOutBf16, yFp32, AscendC::RoundMode::CAST_RINT, hb * 64);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
        AscendC::DataCopy(
            outG[out_row0 * MLA_D + ROPE_COL],
            xOutBf16,
            AscendC::DataCopyParams{
                static_cast<uint16_t>(hb), 4, 0, static_cast<uint16_t>((MLA_D - 64) / 16)});
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}

} // namespace

extern "C" __global__ __aicore__ void dsv41_mix_seq_shared_mla(
    GM_ADDR q_gm,
    GM_ADDR kv_arena_gm,
    GM_ADDR swa_rel_gm,
    GM_ADDR mla_slots_gm,
    GM_ADDR valid_gm,
    GM_ADDR sink_gm,
    GM_ADDR cos_sin_gm,
    GM_ADDR positions_gm,
    GM_ADDR out_gm,
    GM_ADDR ws_gm,
    int32_t B,
    int32_t W,
    int32_t H,
    int32_t W_ext,
    int32_t C_mla,
    int64_t layer_swa_base,
    float sm_scale,
    int32_t apply_q_rope)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    AscendC::InitSocState();

    int32_t K_seq = W_ext + C_mla;
    if (B <= 0 || W <= 0 || H <= 0 || H > 16 || K_seq <= 0 || K_seq > MLA_K_MAX) {
        return;
    }
    int32_t K_pad = ((K_seq + 63) / 64) * 64;
    int32_t n_aic = static_cast<int32_t>(AscendC::GetBlockNum());
    int32_t core = static_cast<int32_t>(AscendC::GetBlockIdx());
    int32_t aiv_id = core;
    if ASCEND_IS_AIV {
        core /= 2;
    }
    int32_t lane = static_cast<int32_t>(AscendC::GetSubBlockIdx());

    // 512B-aligned static workspace partitioning
    uint64_t kv_nz_bytes = MlaAlign512(
        static_cast<uint64_t>(B) * static_cast<uint64_t>(K_pad) * MLA_D * sizeof(bfloat16_t));
    uint64_t scores_slot_bytes = MlaAlign512(
        static_cast<uint64_t>(MLA_M_MAX) * static_cast<uint64_t>(K_pad) * sizeof(float));
    uint64_t probs_slot_bytes = MlaAlign512(
        static_cast<uint64_t>(MLA_M_MAX) * static_cast<uint64_t>(K_pad) * sizeof(bfloat16_t));
    uint64_t slot_stride = scores_slot_bytes + probs_slot_bytes;
    uint64_t core_ws_base = kv_nz_bytes + static_cast<uint64_t>(core) * 2ULL * slot_stride;

    // Dynamic query-tile partitioning across all `n_aic` Cube cores
    int32_t max_w_tile = MLA_M_MAX / H;
    if (max_w_tile < 1) {
        max_w_tile = 1;
    }
    int32_t target_chunks = (n_aic + B - 1) / B;
    if (target_chunks < 1) {
        target_chunks = 1;
    }
    if (target_chunks > W) {
        target_chunks = W;
    }
    int32_t w_tile = (W + target_chunks - 1) / target_chunks;
    if (w_tile > max_w_tile) {
        w_tile = max_w_tile;
    }
    if (w_tile < 1) {
        w_tile = 1;
    }
    int32_t w_chunks = (W + w_tile - 1) / w_tile;
    int32_t total_tasks = B * w_chunks;
    int32_t steps = (core < total_tasks)
        ? ((total_tasks - core + n_aic - 1) / n_aic)
        : 0;
    bool has_cs_pos = (cos_sin_gm != nullptr && positions_gm != nullptr);
    bool has_inv_rope = has_cs_pos && (apply_q_rope != 2);
    bool has_q_rope = has_cs_pos && (apply_q_rope != 0);
    bool l2_write_disable =
        (static_cast<uint64_t>(B) * static_cast<uint64_t>(W) * H * MLA_D * 2ULL)
        > (16ULL * 1024ULL * 1024ULL);

    __gm__ uint8_t* ws_u8 = reinterpret_cast<__gm__ uint8_t*>(ws_gm);
    __gm__ bfloat16_t* kv_nz_ptr = reinterpret_cast<__gm__ bfloat16_t*>(ws_u8);

    if ASCEND_IS_AIV {
        // Stage 0: All 2*n_aic AIV lanes gather & pack [B, K_pad, 512] into CubeFormat::NZ
        {
            AscendC::TPipe pipe0;
            AscendC::TBuf<AscendC::TPosition::VECCALC> ub0;
            pipe0.InitBuffer(ub0, 148 * 1024);
            uint32_t off0 = 0;
            auto kvBf0 = MlaUbAlloc<bfloat16_t>(ub0, MLA_GATHER_TILE * MLA_D, off0);
            auto kvBf1 = MlaUbAlloc<bfloat16_t>(ub0, MLA_GATHER_TILE * MLA_D, off0);
            auto nzU16_0 = MlaUbAlloc<uint16_t>(ub0, (MLA_GATHER_TILE + 1) * MLA_D, off0);
            auto nzU16_1 = MlaUbAlloc<uint16_t>(ub0, (MLA_GATHER_TILE + 1) * MLA_D, off0);
            auto idxBuf = MlaUbAlloc<int32_t>(ub0, MLA_GATHER_TILE, off0);
            mla_stage0_gather_kv_nz(
                kv_arena_gm,
                swa_rel_gm,
                mla_slots_gm,
                ws_gm,
                B,
                W_ext,
                C_mla,
                K_pad,
                layer_swa_base,
                aiv_id,
                n_aic * 2,
                kvBf0,
                kvBf1,
                nzU16_0,
                nzU16_1,
                idxBuf);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
        // Optional fused Stage-0 forward Q-RoPE across all 2*n_aic AIV cores before SyncAll
        if (has_q_rope) {
            int32_t total_q_rows = B * W;
            int32_t n_aiv = n_aic * 2;
            if (aiv_id < total_q_rows) {
                AscendC::TPipe pipeQ;
                AscendC::TBuf<AscendC::TPosition::VECCALC> ubQ;
                pipeQ.InitBuffer(ubQ, 24 * 1024);
                uint32_t offQ = 0;
                auto qInBf16 = MlaUbAlloc<bfloat16_t>(ubQ, 16 * 64, offQ);
                auto qOutBf16 = MlaUbAlloc<bfloat16_t>(ubQ, 16 * 64, offQ);
                auto qFp32 = MlaUbAlloc<float>(ubQ, 16 * 64, offQ);
                auto qYFp32 = MlaUbAlloc<float>(ubQ, 16 * 64, offQ);
                auto qSwapFp32 = MlaUbAlloc<float>(ubQ, 64, offQ);
                auto cRepQ = MlaUbAlloc<float>(ubQ, 64, offQ);
                auto sRepQ = MlaUbAlloc<float>(ubQ, 64, offQ);
                auto signQ = MlaUbAlloc<float>(ubQ, 64, offQ);
                auto cDupQ = MlaUbAlloc<uint32_t>(ubQ, 64, offQ);
                auto sDupQ = MlaUbAlloc<uint32_t>(ubQ, 64, offQ);
                auto swapQ = MlaUbAlloc<uint32_t>(ubQ, 64, offQ);
                auto csQ = MlaUbAlloc<float>(ubQ, 64, offQ);
                auto posQ = MlaUbAlloc<int32_t>(ubQ, 8, offQ);

                for (int32_t k = 0; k < 32; ++k) {
                    int32_t i0 = 2 * k;
                    int32_t i1 = i0 + 1;
                    cDupQ.SetValue(i0, static_cast<uint32_t>(i0 * 4));
                    cDupQ.SetValue(i1, static_cast<uint32_t>(i0 * 4));
                    sDupQ.SetValue(i0, static_cast<uint32_t>(i1 * 4));
                    sDupQ.SetValue(i1, static_cast<uint32_t>(i1 * 4));
                    swapQ.SetValue(i0, static_cast<uint32_t>(i1 * 4));
                    swapQ.SetValue(i1, static_cast<uint32_t>(i0 * 4));
                    signQ.SetValue(i0, -1.0f);
                    signQ.SetValue(i1, 1.0f);
                }
                AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID3);
                AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID3);

                AscendC::GlobalTensor<bfloat16_t> qG;
                AscendC::GlobalTensor<float> csQG;
                AscendC::GlobalTensor<int32_t> posQG;
                qG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(q_gm));
                csQG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(cos_sin_gm));
                posQG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(positions_gm));

                constexpr int32_t ROPE_COL = MLA_D - 64;
                AscendC::DataCopyExtParams pCp{1, 4, 0, 0, 0};
                AscendC::DataCopyPadExtParams<int32_t> pPad{true, 0, 7, 0};
                for (int32_t r = aiv_id; r < total_q_rows; r += n_aiv) {
                    AscendC::DataCopyPad(posQ, posQG[r], pCp, pPad);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
                    int32_t p = posQ.GetValue(0);
                    if (p < 0) {
                        p = 0;
                    }
                    AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID1);

                    AscendC::DataCopy(csQ, csQG[static_cast<int64_t>(p) * 64], 64);
                    int64_t q_row0 = static_cast<int64_t>(r) * H;
                    AscendC::DataCopy(
                        qInBf16,
                        qG[q_row0 * MLA_D + ROPE_COL],
                        AscendC::DataCopyParams{
                            static_cast<uint16_t>(H), 4, static_cast<uint16_t>((MLA_D - 64) / 16), 0});
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);

                    AscendC::Gather(cRepQ, csQ, cDupQ, 0, 64);
                    AscendC::Gather(sRepQ, csQ, sDupQ, 0, 64);
                    AscendC::Cast(qFp32, qInBf16, AscendC::RoundMode::CAST_NONE, H * 64);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Mul(sRepQ, sRepQ, signQ, 64);
                    AscendC::PipeBarrier<PIPE_V>();

                    for (int32_t hi = 0; hi < H; ++hi) {
                        int32_t off64 = hi * 64;
                        AscendC::Gather(qSwapFp32, qFp32[off64], swapQ, 0, 64);
                        AscendC::Mul(qYFp32[off64], qFp32[off64], cRepQ, 64);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Mul(qSwapFp32, qSwapFp32, sRepQ, 64);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Add(qYFp32[off64], qYFp32[off64], qSwapFp32, 64);
                        AscendC::PipeBarrier<PIPE_V>();
                    }
                    AscendC::Cast(qOutBf16, qYFp32, AscendC::RoundMode::CAST_RINT, H * 64);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
                    AscendC::DataCopy(
                        qG[q_row0 * MLA_D + ROPE_COL],
                        qOutBf16,
                        AscendC::DataCopyParams{
                            static_cast<uint16_t>(H), 4, 0, static_cast<uint16_t>((MLA_D - 64) / 16)});
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
                }
                AscendC::PipeBarrier<PIPE_ALL>();
            }
        }
        // Global barrier: kv_nz (and optional rotated Q) visible to all AIC cores
        AscendC::SyncAll<false>();

        if (steps <= 0) {
            return;
        }

        // Stage 1 AIV UB (fits cleanly in 192 KiB UB: ~115 KB total)
        AscendC::TPipe pipe1;
        AscendC::TBuf<AscendC::TPosition::VECCALC> ub1;
        pipe1.InitBuffer(ub1, 144 * 1024);
        uint32_t off1 = 0;
        auto sFp32 = MlaUbAlloc<float>(ub1, 16 * MLA_K_MAX, off1);
        auto pOut = MlaUbAlloc<bfloat16_t>(ub1, 16 * MLA_K_MAX, off1);
        auto foldFp32 = MlaUbAlloc<float>(ub1, 16 * 64, off1);
        auto validU8 = MlaUbAlloc<uint8_t>(ub1, MLA_K_MAX, off1);
        auto validHalf = MlaUbAlloc<half>(ub1, MLA_K_MAX, off1);
        auto validFp32 = MlaUbAlloc<float>(ub1, MLA_K_MAX, off1);
        auto maskAddFp32 = MlaUbAlloc<float>(ub1, MLA_K_MAX, off1);
        auto sinkAll = MlaUbAlloc<float>(ub1, 16, off1);
        auto sinkVec = MlaUbAlloc<float>(ub1, 16, off1);
        auto rowMax = MlaUbAlloc<float>(ub1, 16, off1);
        auto rowSum = MlaUbAlloc<float>(ub1, 16, off1);
        auto sinkExp = MlaUbAlloc<float>(ub1, 16, off1);
        auto invDenom = MlaUbAlloc<float>(ub1, 16, off1);
        auto brcBuf = MlaUbAlloc<float>(ub1, 16 * 8, off1);
        auto xInBf16 = MlaUbAlloc<bfloat16_t>(ub1, 16 * 64, off1);
        auto xOutBf16 = MlaUbAlloc<bfloat16_t>(ub1, 16 * 64, off1);
        auto xFp32 = MlaUbAlloc<float>(ub1, 16 * 64, off1);
        auto yFp32 = MlaUbAlloc<float>(ub1, 16 * 64, off1);
        auto xSwapFp32 = MlaUbAlloc<float>(ub1, 64, off1);
        auto cRepFp32 = MlaUbAlloc<float>(ub1, 64, off1);
        auto sRepFp32 = MlaUbAlloc<float>(ub1, 64, off1);
        auto signVec = MlaUbAlloc<float>(ub1, 64, off1);
        auto cDupOff = MlaUbAlloc<uint32_t>(ub1, 64, off1);
        auto sDupOff = MlaUbAlloc<uint32_t>(ub1, 64, off1);
        auto swapOff = MlaUbAlloc<uint32_t>(ub1, 64, off1);
        auto csFp32 = MlaUbAlloc<float>(ub1, 64, off1);
        auto posBuf = MlaUbAlloc<int32_t>(ub1, 8, off1);

        AscendC::GlobalTensor<float> sinkG, csG;
        AscendC::GlobalTensor<uint8_t> validG;
        AscendC::GlobalTensor<bfloat16_t> outG;
        AscendC::GlobalTensor<int32_t> posG;
        sinkG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(sink_gm));
        validG.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(valid_gm));
        outG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out_gm));
        if (has_inv_rope) {
            csG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(cos_sin_gm));
            posG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(positions_gm));
            for (int32_t k = 0; k < 32; ++k) {
                int32_t i0 = 2 * k;
                int32_t i1 = i0 + 1;
                cDupOff.SetValue(i0, static_cast<uint32_t>(i0 * 4));
                cDupOff.SetValue(i1, static_cast<uint32_t>(i0 * 4));
                sDupOff.SetValue(i0, static_cast<uint32_t>(i1 * 4));
                sDupOff.SetValue(i1, static_cast<uint32_t>(i1 * 4));
                swapOff.SetValue(i0, static_cast<uint32_t>(i1 * 4));
                swapOff.SetValue(i1, static_cast<uint32_t>(i0 * 4));
                signVec.SetValue(i0, 1.0f);
                signVec.SetValue(i1, -1.0f);
            }
            AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID3);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID3);
        }

        AscendC::DataCopyExtParams sinkCp{1, static_cast<uint32_t>(H * 4), 0, 0, 0};
        AscendC::DataCopyPadExtParams<float> sinkPad{false, 0, 0, 0};
        AscendC::DataCopyPad(sinkAll, sinkG[0], sinkCp, sinkPad);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        float sink_arr[16];
        for (int32_t h = 0; h < H; ++h) {
            sink_arr[h] = sinkAll.GetValue(h);
        }

        for (int32_t step = 0; step < steps; ++step) {
            int32_t tid = core + step * n_aic;
            int32_t s = tid / w_chunks;
            int32_t wc = tid % w_chunks;
            int32_t w0 = wc * w_tile;
            int32_t w_cnt = W - w0;
            if (w_cnt > w_tile) {
                w_cnt = w_tile;
            }
            uint64_t slot_off = core_ws_base + static_cast<uint64_t>(step & 1) * slot_stride;
            AscendC::GlobalTensor<float> scoresG;
            AscendC::GlobalTensor<bfloat16_t> probsG;
            scoresG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ws_u8 + slot_off));
            probsG.SetGlobalBuffer(
                reinterpret_cast<__gm__ bfloat16_t*>(ws_u8 + slot_off + scores_slot_bytes));

            if (step >= 2) {
                AscendC::CrossCoreWaitFlag(11);
                if (has_inv_rope) {
                    int32_t prev_tid = core + (step - 2) * n_aic;
                    int32_t ps = prev_tid / w_chunks;
                    int32_t pwc = prev_tid % w_chunks;
                    int32_t pw0 = pwc * w_tile;
                    int32_t pw_cnt = W - pw0;
                    if (pw_cnt > w_tile) {
                        pw_cnt = w_tile;
                    }
                    mla_stage1_inv_rope_lane(
                        outG, csG, posG, ps * W + pw0, pw_cnt, H, lane,
                        xInBf16, xOutBf16, xFp32, yFp32, xSwapFp32, cRepFp32, sRepFp32,
                        signVec, cDupOff, sDupOff, swapOff, csFp32, posBuf);
                }
            }

            // Wait for AIC QK(step) -> scoresG ready
            AscendC::CrossCoreWaitFlag(9);

            mla_stage1_softmax_lane(
                scoresG, probsG, validG, sink_arr, s, W, w0, w_cnt, H, K_seq, K_pad, sm_scale, lane,
                sFp32, pOut, foldFp32, validU8, validHalf, validFp32, maskAddFp32,
                sinkVec, rowMax, rowSum, sinkExp, invDenom, brcBuf);

            // Hardware 2-AIV -> 1-AIC join: probs(step) ready for PV(step)
            AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(10);
            if (step + 2 < steps) {
                AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(12);
            }
        }

        // Drain final min(steps, 2) PV completions (+ fused InvRoPE)
        int32_t drain_beg = (steps >= 2) ? (steps - 2) : 0;
        for (int32_t k = drain_beg; k < steps; ++k) {
            AscendC::CrossCoreWaitFlag(11);
            if (has_inv_rope) {
                int32_t prev_tid = core + k * n_aic;
                int32_t ps = prev_tid / w_chunks;
                int32_t pwc = prev_tid % w_chunks;
                int32_t pw0 = pwc * w_tile;
                int32_t pw_cnt = W - pw0;
                if (pw_cnt > w_tile) {
                    pw_cnt = w_tile;
                }
                mla_stage1_inv_rope_lane(
                    outG, csG, posG, ps * W + pw0, pw_cnt, H, lane,
                    xInBf16, xOutBf16, xFp32, yFp32, xSwapFp32, cRepFp32, sRepFp32,
                    signVec, cDupOff, sDupOff, swapOff, csFp32, posBuf);
            }
        }
        return;
    }

    if ASCEND_IS_AIC {
        // Wait for AIV Stage 0 global kv_nz gather
        AscendC::SyncAll<false>();

        if (steps <= 0) {
            return;
        }

        MixMlaCubeOps cube;
        cube.Init();

        __gm__ bfloat16_t* q_bf_ptr = reinterpret_cast<__gm__ bfloat16_t*>(q_gm);
        __gm__ bfloat16_t* out_bf_ptr = reinterpret_cast<__gm__ bfloat16_t*>(out_gm);

        for (int32_t step = 0; step < steps + 1; ++step) {
            if (step < steps) {
                if (step >= 2) {
                    AscendC::CrossCoreWaitFlag(12);
                }
                int32_t tid = core + step * n_aic;
                int32_t s = tid / w_chunks;
                int32_t wc = tid % w_chunks;
                int32_t w0 = wc * w_tile;
                int32_t w_cnt = W - w0;
                if (w_cnt > w_tile) {
                    w_cnt = w_tile;
                }
                int32_t m = w_cnt * H;
                uint64_t slot_off = core_ws_base + static_cast<uint64_t>(step & 1) * slot_stride;
                __gm__ float* scores_ptr = reinterpret_cast<__gm__ float*>(ws_u8 + slot_off);
                __gm__ bfloat16_t* kv_s_ptr =
                    kv_nz_ptr + static_cast<uint64_t>(s) * K_pad * MLA_D;
                __gm__ bfloat16_t* q_tile_ptr =
                    q_bf_ptr + static_cast<uint64_t>(s * W + w0) * H * MLA_D;
                cube.RunQk(q_tile_ptr, kv_s_ptr, scores_ptr, m, K_pad);
                AscendC::CrossCoreSetFlag<2, PIPE_FIX>(9);
            }
            if (step >= 1) {
                AscendC::CrossCoreWaitFlag(10);
                int32_t prev_tid = core + (step - 1) * n_aic;
                int32_t ps = prev_tid / w_chunks;
                int32_t pwc = prev_tid % w_chunks;
                int32_t pw0 = pwc * w_tile;
                int32_t pw_cnt = W - pw0;
                if (pw_cnt > w_tile) {
                    pw_cnt = w_tile;
                }
                int32_t pm = pw_cnt * H;
                uint64_t prev_slot_off =
                    core_ws_base + static_cast<uint64_t>((step - 1) & 1) * slot_stride;
                __gm__ bfloat16_t* probs_ptr = reinterpret_cast<__gm__ bfloat16_t*>(
                    ws_u8 + prev_slot_off + scores_slot_bytes);
                __gm__ bfloat16_t* kv_ps_ptr =
                    kv_nz_ptr + static_cast<uint64_t>(ps) * K_pad * MLA_D;
                __gm__ bfloat16_t* out_tile_ptr =
                    out_bf_ptr + static_cast<uint64_t>(ps * W + pw0) * H * MLA_D;
                cube.RunPv(probs_ptr, kv_ps_ptr, out_tile_ptr, pm, K_pad, l2_write_disable);
                AscendC::CrossCoreSetFlag<2, PIPE_FIX>(11);
            }
        }
    }
}


extern "C" __global__ __aicore__ void dsv41_mix_sparse_prefill_mla(
    GM_ADDR q_gm,
    GM_ADDR kv_arena_gm,
    GM_ADDR topk_gm,
    GM_ADDR sink_gm,
    GM_ADDR cos_sin_gm,
    GM_ADDR positions_gm,
    GM_ADDR out_gm,
    GM_ADDR ws_gm,
    GM_ADDR swa_base_gm,
    int32_t S,
    int32_t H,
    int32_t K_topk,
    int32_t swa_len,
    int32_t mla_stride,
    int64_t layer_swa_base,
    float sm_scale,
    int32_t apply_q_rope)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    AscendC::InitSocState();

    if (S <= 0 || H <= 0 || H > MLA_M_MAX || K_topk <= 0 || K_topk > MLA_K_MAX) {
        return;
    }
    int32_t K_pad = ((K_topk + 63) / 64) * 64;
    int32_t n_aic = static_cast<int32_t>(AscendC::GetBlockNum());
    int32_t core = static_cast<int32_t>(AscendC::GetBlockIdx());
    if ASCEND_IS_AIV {
        core /= 2;
    }
    int32_t lane = static_cast<int32_t>(AscendC::GetSubBlockIdx());
    int32_t steps = (core < S) ? ((S - core + n_aic - 1) / n_aic) : 0;
    if (steps <= 0) {
        return;
    }

    // Per-AIC 512B-aligned workspace: 3-slot KV+mask ring + 2-slot scores/probs ring
    uint64_t kv_slot_bytes =
        MlaAlign512(static_cast<uint64_t>(K_pad) * MLA_D * sizeof(bfloat16_t));
    uint64_t mask_slot_bytes =
        MlaAlign512(static_cast<uint64_t>(K_pad * 2 + 16) * sizeof(float));
    uint64_t kv_ring_stride = kv_slot_bytes + mask_slot_bytes;
    uint64_t scores_slot_bytes =
        MlaAlign512(static_cast<uint64_t>(H) * static_cast<uint64_t>(K_pad) * sizeof(float));
    uint64_t probs_slot_bytes =
        MlaAlign512(static_cast<uint64_t>(H) * static_cast<uint64_t>(K_pad) * sizeof(bfloat16_t));
    uint64_t mat_stride = scores_slot_bytes + probs_slot_bytes;
    uint64_t core_stride = 3ULL * kv_ring_stride + 2ULL * mat_stride;
    __gm__ uint8_t* core_ws =
        reinterpret_cast<__gm__ uint8_t*>(ws_gm) + static_cast<uint64_t>(core) * core_stride;
    __gm__ uint8_t* mat_ws = core_ws + 3ULL * kv_ring_stride;

    bool has_cs_pos = (cos_sin_gm != nullptr && positions_gm != nullptr);
    bool has_inv_rope = has_cs_pos && (apply_q_rope != 2);
    bool has_q_rope = has_cs_pos && (apply_q_rope != 0);
    bool l2_write_disable =
        (static_cast<uint64_t>(S) * static_cast<uint64_t>(H) * MLA_D * 2ULL)
        > (16ULL * 1024ULL * 1024ULL);

    if ASCEND_IS_AIC {
        MixMlaCubeOps cube;
        cube.Init();

        __gm__ bfloat16_t* q_bf_ptr = reinterpret_cast<__gm__ bfloat16_t*>(q_gm);
        __gm__ bfloat16_t* out_bf_ptr = reinterpret_cast<__gm__ bfloat16_t*>(out_gm);

        for (int32_t step = 0; step < steps + 1; ++step) {
            if (step < steps) {
                int32_t q_idx = core + step * n_aic;
                __gm__ bfloat16_t* kv_nz_slot = reinterpret_cast<__gm__ bfloat16_t*>(
                    core_ws + static_cast<uint64_t>(step % 3) * kv_ring_stride);
                __gm__ float* scores_slot = reinterpret_cast<__gm__ float*>(
                    mat_ws + static_cast<uint64_t>(step & 1) * mat_stride);
                __gm__ bfloat16_t* q_ptr =
                    q_bf_ptr + static_cast<uint64_t>(q_idx) * static_cast<uint64_t>(H) * MLA_D;

                AscendC::CrossCoreWaitFlag(8);
                cube.RunQk(q_ptr, kv_nz_slot, scores_slot, H, K_pad);
                AscendC::CrossCoreSetFlag<2, PIPE_FIX>(9);
            }
            if (step >= 1) {
                int32_t prev_step = step - 1;
                int32_t prev_q = core + prev_step * n_aic;
                __gm__ bfloat16_t* kv_nz_slot = reinterpret_cast<__gm__ bfloat16_t*>(
                    core_ws + static_cast<uint64_t>(prev_step % 3) * kv_ring_stride);
                __gm__ bfloat16_t* probs_slot = reinterpret_cast<__gm__ bfloat16_t*>(
                    mat_ws + static_cast<uint64_t>(prev_step & 1) * mat_stride + scores_slot_bytes);
                __gm__ bfloat16_t* out_ptr =
                    out_bf_ptr + static_cast<uint64_t>(prev_q) * static_cast<uint64_t>(H) * MLA_D;

                AscendC::CrossCoreWaitFlag(10);
                cube.RunPv(probs_slot, kv_nz_slot, out_ptr, H, K_pad, l2_write_disable);
                AscendC::CrossCoreSetFlag<2, PIPE_FIX>(11);
            }
        }
        return;
    }

    // AIV Path (2 lanes per AIC core)
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 152 * 1024);
    uint32_t off = 0;
    auto sinkAll = MlaUbAlloc<float>(ub, MLA_M_MAX, off);
    auto signVec = MlaUbAlloc<float>(ub, 64, off);
    auto fwdSignVec = MlaUbAlloc<float>(ub, 64, off);
    auto cDupOff = MlaUbAlloc<uint32_t>(ub, 64, off);
    auto sDupOff = MlaUbAlloc<uint32_t>(ub, 64, off);
    auto swapOff = MlaUbAlloc<uint32_t>(ub, 64, off);
    auto posBuf = MlaUbAlloc<int32_t>(ub, 8, off);
    uint32_t scratch_base = off;

    const bool has_swa_base = (swa_base_gm != nullptr && swa_len > 0);
    AscendC::GlobalTensor<bfloat16_t> kvG, qG, outG;
    AscendC::GlobalTensor<int32_t> topkG, swaBaseG, posG;
    AscendC::GlobalTensor<float> sinkG, csG;
    kvG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(kv_arena_gm));
    qG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(q_gm));
    if (topk_gm != nullptr) {
        topkG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(topk_gm));
    }
    if (has_swa_base) {
        swaBaseG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(swa_base_gm));
    }
    sinkG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(sink_gm));
    outG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out_gm));
    if (has_cs_pos) {
        csG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(cos_sin_gm));
        posG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(positions_gm));
        for (int32_t k = 0; k < 32; ++k) {
            int32_t i0 = 2 * k;
            int32_t i1 = i0 + 1;
            cDupOff.SetValue(i0, static_cast<uint32_t>(i0 * 4));
            cDupOff.SetValue(i1, static_cast<uint32_t>(i0 * 4));
            sDupOff.SetValue(i0, static_cast<uint32_t>(i1 * 4));
            sDupOff.SetValue(i1, static_cast<uint32_t>(i1 * 4));
            swapOff.SetValue(i0, static_cast<uint32_t>(i1 * 4));
            swapOff.SetValue(i1, static_cast<uint32_t>(i0 * 4));
            signVec.SetValue(i0, 1.0f);
            signVec.SetValue(i1, -1.0f);
            fwdSignVec.SetValue(i0, -1.0f);
            fwdSignVec.SetValue(i1, 1.0f);
        }
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID3);
    }

    AscendC::DataCopyExtParams sinkCp{1, static_cast<uint32_t>(H * 4), 0, 0, 0};
    AscendC::DataCopyPadExtParams<float> sinkPad{false, 0, 0, 0};
    AscendC::DataCopyPad(sinkAll, sinkG[0], sinkCp, sinkPad);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
    float sink_arr[MLA_M_MAX];
    for (int32_t h = 0; h < H; ++h) {
        sink_arr[h] = sinkAll.GetValue(h);
    }

    for (int32_t step = 0; step < steps + 1; ++step) {
        if (step < steps) {
            int32_t q_idx = core + step * n_aic;
            __gm__ uint8_t* kv_base = core_ws + static_cast<uint64_t>(step % 3) * kv_ring_stride;
            __gm__ bfloat16_t* kv_nz_slot = reinterpret_cast<__gm__ bfloat16_t*>(kv_base);
            __gm__ float* mask_slot = reinterpret_cast<__gm__ float*>(kv_base + kv_slot_bytes);

            mla_sparse_gather_kv_nz_lane(
                kvG, topkG, swaBaseG, has_swa_base, swa_len, mla_stride, layer_swa_base,
                kv_nz_slot, mask_slot, q_idx, K_topk, K_pad, lane, ub, scratch_base);
            if (has_q_rope) {
                mla_sparse_inv_rope_lane(
                    qG, csG, posG, q_idx, H, lane, fwdSignVec, cDupOff, sDupOff, swapOff, posBuf,
                    ub, scratch_base);
            }
            AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(8);
        }
        if (step >= 1 && step - 1 < steps) {
            int32_t prev_step = step - 1;
            __gm__ uint8_t* kv_base =
                core_ws + static_cast<uint64_t>(prev_step % 3) * kv_ring_stride;
            __gm__ float* mask_slot = reinterpret_cast<__gm__ float*>(kv_base + kv_slot_bytes);
            __gm__ uint8_t* m_base = mat_ws + static_cast<uint64_t>(prev_step & 1) * mat_stride;
            __gm__ float* scores_slot = reinterpret_cast<__gm__ float*>(m_base);
            __gm__ bfloat16_t* probs_slot =
                reinterpret_cast<__gm__ bfloat16_t*>(m_base + scores_slot_bytes);

            AscendC::CrossCoreWaitFlag(9);
            mla_sparse_softmax_lane(
                scores_slot, mask_slot, probs_slot, sink_arr, H, K_pad, sm_scale, lane, ub,
                scratch_base);
            AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(10);
        }
        if (step >= 2) {
            AscendC::CrossCoreWaitFlag(11);
            if (has_inv_rope) {
                int32_t done_q = core + (step - 2) * n_aic;
                mla_sparse_inv_rope_lane(
                    outG, csG, posG, done_q, H, lane, signVec, cDupOff, sDupOff, swapOff, posBuf,
                    ub, scratch_base);
            }
        }
    }
    if (steps >= 1) {
        AscendC::CrossCoreWaitFlag(11);
        if (has_inv_rope) {
            int32_t last_q = core + (steps - 1) * n_aic;
            mla_sparse_inv_rope_lane(
                outG, csG, posG, last_q, H, lane, signVec, cDupOff, sDupOff, swapOff, posBuf, ub,
                scratch_base);
        }
    }
}
