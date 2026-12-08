// Copyright (c) 2026 zstep Contributors
// SPDX-License-Identifier: MIT
//
// Custom Pure-AIV Ascend C (__aicore__) Indexer Kernels for DeepSeek-V4.1-Flash on Ascend 910C:
// 1. dsv41_indexer_relu_wsum_bf16 : Single-pass fused ReLU + weighted head sum
//                                   `sum_h relu(raw_sc[r, h, c]) * (w_idx[r, h] * scale)`
//                                   Eliminates 9.6x redundant FP32 HBM traffic at long context.
// 2. dsv41_indexer_topk_slots_f32 : DeepSelect-inspired pure-AIV FP32 TopK-512 + fused
//                                   ascending index emission + mla_bt slot translation.
//                                   - Dense-row fast path (valid_len <= 12288, 1 DMA load in UB)
//                                   - Streaming warmup-threshold path (unbounded valid_len > 12288)
//                                   - Short-row fast path (valid_len <= K or scores_gm == nullptr)
//                                   Eliminates CANN TopKV2, Sort32, and int64 AiCPU fallbacks.

#include "kernel_operator.h"

namespace {

constexpr int32_t IDX_RELU_TILE = 4096;
constexpr int32_t IDX_DENSE_MAX = 12288;
constexpr int32_t IDX_STREAM_WARMUP = 8192;
constexpr int32_t IDX_STREAM_TILE = 4096;
constexpr int32_t IDX_BT_CACHE_MAX = 2048;
constexpr int32_t IDX_MAX_K = 512;

template <typename T>
__aicore__ inline AscendC::LocalTensor<T> IdxUbAlloc(
    AscendC::TBuf<AscendC::TPosition::VECCALC>& buf, uint32_t n, uint32_t& off)
{
    auto t = buf.GetWithOffset<T>(n, off);
    off += ((n * static_cast<uint32_t>(sizeof(T)) + 31u) / 32u) * 32u;
    return t;
}

__aicore__ inline int32_t IdxAlign64(int32_t n)
{
    return (n + 63) & ~63;
}

__aicore__ inline float IdxPickQuantilePivot5(
    AscendC::LocalTensor<float>& src, int32_t n, int32_t rem)
{
    float s[5];
    s[0] = src.GetValue(0);
    s[1] = src.GetValue(n >> 2);
    s[2] = src.GetValue(n >> 1);
    s[3] = src.GetValue((3 * n) >> 2);
    s[4] = src.GetValue(n - 1);

    // Replace any pathological NaN sample with -1e30f
    for (int32_t i = 0; i < 5; ++i) {
        if (!(s[i] == s[i])) {
            s[i] = -1.0e30f;
        }
    }
    // Sort 5 floats descending (insertion sort, 10 compares max)
    for (int32_t i = 1; i < 5; ++i) {
        float key = s[i];
        int32_t j = i - 1;
        while (j >= 0 && s[j] < key) {
            s[j + 1] = s[j];
            --j;
        }
        s[j + 1] = key;
    }
    int32_t qi = (rem * 5) / n;
    if (qi < 0) qi = 0;
    if (qi > 4) qi = 4;
    return s[qi];
}

// Find exact K-th largest float threshold `tau` in `srcInit[0..M_init-1]` without modifying
// `srcInit`. Satisfies: count(val > tau) < K_target <= count(val >= tau).
// Uses hardware CompareScalar + GatherMask (vreducev2 counter mode) shrinking working set.
__aicore__ inline float IdxFindKthThreshold(
    AscendC::LocalTensor<float>& srcInit,
    int32_t M_init,
    int32_t K_target,
    AscendC::LocalTensor<float>& bufA,
    AscendC::LocalTensor<float>& bufB,
    AscendC::LocalTensor<uint8_t>& bitMask)
{
    int32_t M = M_init;
    int32_t rem = K_target;
    if (M <= 1) {
        return srcInit.GetValue(0);
    }

    auto maskU32 = bitMask.ReinterpretCast<uint32_t>();
    AscendC::GatherMaskParams gm_p;
    gm_p.src0BlockStride = 1;
    gm_p.repeatTimes = 1;
    gm_p.src0RepeatStride = 8;
    gm_p.src1RepeatStride = 0;

    // 0 = srcInit, 1 = bufA, 2 = bufB
    int32_t src_id = 0;
    float last_pivot = -1.0e30f;

    for (int32_t it = 0; it < 48; ++it) {
        auto& curSrc = (src_id == 0) ? srcInit : ((src_id == 1) ? bufA : bufB);
        int32_t dst_id = (src_id == 1) ? 2 : 1;
        auto& curDst = (dst_id == 1) ? bufA : bufB;

        if (M <= 1) {
            return curSrc.GetValue(0);
        }

        float pivot = IdxPickQuantilePivot5(curSrc, M, rem);
        last_pivot = pivot;
        int32_t m_pad = IdxAlign64(M);

        AscendC::CompareScalar(bitMask, curSrc, pivot, AscendC::CMPMODE::GT, m_pad);
        AscendC::PipeBarrier<PIPE_V>();
        uint64_t rsvd_gt = 0;
        AscendC::GatherMask(
            curDst, curSrc, maskU32, true, static_cast<uint32_t>(M), gm_p, rsvd_gt);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);

        int32_t cnt_gt = static_cast<int32_t>(rsvd_gt);
        if (cnt_gt >= rem && cnt_gt < M) {
            M = cnt_gt;
            src_id = dst_id;
            continue;
        }

        AscendC::CompareScalar(bitMask, curSrc, pivot, AscendC::CMPMODE::LT, m_pad);
        AscendC::PipeBarrier<PIPE_V>();
        uint64_t rsvd_lt = 0;
        AscendC::GatherMask(
            curDst, curSrc, maskU32, true, static_cast<uint32_t>(M), gm_p, rsvd_lt);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);

        int32_t cnt_lt = static_cast<int32_t>(rsvd_lt);
        int32_t cnt_ge = M - cnt_lt;
        if (cnt_ge >= rem) {
            return pivot;
        }
        if (cnt_lt <= 0 || cnt_lt >= M) {
            return pivot;
        }
        rem -= cnt_ge;
        M = cnt_lt;
        src_id = dst_id;
    }
    return last_pivot;
}

// Load `chunk_n` (<= IDX_DENSE_MAX) scores into `dstF32`, pad `[chunk_n..chunk_pad)` with -1e30f,
// and apply optional `candMaskG` (mask == 0 -> -1e20f) using `maskU8` and `tmpScratch` (48 KB).
__aicore__ inline void IdxLoadScoresChunk(
    AscendC::LocalTensor<float>& dstF32,
    AscendC::GlobalTensor<float>& scoresG,
    AscendC::GlobalTensor<uint8_t>& candMaskG,
    AscendC::LocalTensor<uint8_t>& maskU8,
    AscendC::LocalTensor<float>& tmpScratch,
    int64_t row_base,
    int64_t cand_base,
    int32_t col_off,
    int32_t chunk_n,
    bool has_cand_mask)
{
    int32_t chunk_pad = IdxAlign64(chunk_n);
    AscendC::DataCopyExtParams sc_cp{
        1, static_cast<uint32_t>(chunk_n) * static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
    AscendC::DataCopyPadExtParams<float> sc_pad{false, 0, 0, 0.0f};
    AscendC::DataCopyPad(dstF32, scoresG[row_base + col_off], sc_cp, sc_pad);
    if (has_cand_mask) {
        AscendC::DataCopyExtParams mk_cp{1, static_cast<uint32_t>(chunk_n), 0, 0, 0};
        AscendC::DataCopyPadExtParams<uint8_t> mk_pad{false, 0, 0, 0};
        AscendC::DataCopyPad(maskU8, candMaskG[cand_base + col_off], mk_cp, mk_pad);
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

    if (chunk_pad > chunk_n) {
        for (int32_t j = chunk_n; j < chunk_pad; ++j) {
            dstF32.SetValue(j, -1.0e30f);
        }
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
    }

    if (has_cand_mask) {
        // tmpScratch has 48 KB: [0..4096B) = half[2048], [4096B..12288B) = float[2048]
        auto mHalf = tmpScratch.ReinterpretCast<half>();
        auto mF32 = tmpScratch[1024];  // 4096B offset
        constexpr int32_t MK_SUB = 2048;
        for (int32_t off = 0; off < chunk_n; off += MK_SUB) {
            int32_t sub_n = chunk_n - off;
            if (sub_n > MK_SUB) sub_n = MK_SUB;
            int32_t sub_pad = IdxAlign64(sub_n);
            AscendC::Cast(mHalf, maskU8[off], AscendC::RoundMode::CAST_NONE, sub_pad);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(mF32, mHalf, AscendC::RoundMode::CAST_NONE, sub_pad);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mins(mF32, mF32, 1.0f, sub_pad);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(dstF32[off], dstF32[off], mF32, sub_pad);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Adds(mF32, mF32, -1.0f, sub_pad);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls(mF32, mF32, 1.0e20f, sub_pad);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(dstF32[off], dstF32[off], mF32, sub_pad);
            AscendC::PipeBarrier<PIPE_V>();
        }
        if (chunk_pad > chunk_n) {
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            for (int32_t j = chunk_n; j < chunk_pad; ++j) {
                dstF32.SetValue(j, -1.0e30f);
            }
            AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        }
    }
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
}

__aicore__ inline int32_t IdxLookupPhysPage(
    int32_t page_col,
    int32_t seq_id,
    int32_t bt_width,
    bool bt_cached,
    AscendC::LocalTensor<int32_t>& btRow,
    AscendC::LocalTensor<int32_t>& metaI32,
    AscendC::GlobalTensor<int32_t>& btG)
{
    if (page_col < 0 || page_col >= bt_width) {
        return 0;
    }
    if (bt_cached) {
        return btRow.GetValue(page_col);
    }
    AscendC::DataCopyExtParams cp1{1, 4u, 0, 0, 0};
    AscendC::DataCopyPadExtParams<int32_t> pad1{false, 0, 0, 0};
    AscendC::DataCopyPad(
        metaI32, btG[static_cast<int64_t>(seq_id) * bt_width + page_col], cp1, pad1);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID3);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID3);
    int32_t p = metaI32.GetValue(0);
    AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID3);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID3);
    return p;
}

// Emit ascending slots from `vals[0..chunk_n-1]` (at logical offset `col_base`) against `tau`.
// If `gt_mask_ready` is true, `gtMask` already contains `vals > tau` (avoids redundant CompareScalar).
__aicore__ inline void IdxEmitChunkSlots(
    AscendC::LocalTensor<float>& vals,
    int32_t col_base,
    int32_t chunk_n,
    float tau,
    int32_t& rem_eq,
    int32_t& out_pos,
    int32_t K,
    int32_t seq_id,
    int32_t bt_width,
    int32_t lat_pp,
    int32_t lat_shift,
    int32_t lat_mask,
    int32_t mla_arena_base,
    bool bt_cached,
    bool gt_mask_ready,
    AscendC::LocalTensor<uint8_t>& gtMask,
    AscendC::LocalTensor<uint8_t>& eqMask,
    AscendC::LocalTensor<int32_t>& btRow,
    AscendC::LocalTensor<int32_t>& metaI32,
    AscendC::GlobalTensor<int32_t>& btG,
    AscendC::LocalTensor<int32_t>& outSlot)
{
    if (chunk_n <= 0 || out_pos >= K) {
        return;
    }
    int32_t chunk_pad = IdxAlign64(chunk_n);
    const bool filter_min = (tau <= -1.0e19f);
    const float cmp_val = filter_min ? -1.0e19f : tau;
    const bool need_eq = (!filter_min && rem_eq > 0);

    bool issued_vec = false;
    if (!gt_mask_ready || filter_min) {
        AscendC::CompareScalar(gtMask, vals, cmp_val, AscendC::CMPMODE::GT, chunk_pad);
        issued_vec = true;
    }
    if (need_eq) {
        AscendC::CompareScalar(eqMask, vals, tau, AscendC::CMPMODE::EQ, chunk_pad);
        issued_vec = true;
    }
    if (issued_vec) {
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
    }

    auto gtU64 = gtMask.ReinterpretCast<uint64_t>();
    auto eqU64 = eqMask.ReinterpretCast<uint64_t>();
    int32_t n_words = (chunk_n + 63) >> 6;
    // Any power-of-2 lat_pp >= 64 (e.g., 64 for cr=2, 128 for cr=1) maps all 64 bits
    // of each aligned 64-bit mask word to one constant page_col, hoisting bt lookup out of the bit loop.
    const bool word_is_page = (lat_shift >= 6 && (col_base & 63) == 0);
    const int32_t word_shift = word_is_page ? (lat_shift - 6) : 0;
    const int32_t word_sub_mask = word_is_page ? ((1 << word_shift) - 1) : 0;
    for (int32_t w = 0; w < n_words && out_pos < K; ++w) {
        int32_t rem_bits = chunk_n - (w << 6);
        uint64_t valid_mask =
            (rem_bits >= 64) ? ~uint64_t{0} : ((uint64_t{1} << rem_bits) - 1ULL);
        uint64_t g = gtU64.GetValue(w) & valid_mask;
        uint64_t e = (need_eq && rem_eq > 0) ? (eqU64.GetValue(w) & valid_mask) : 0ULL;
        if (e != 0ULL) {
            int32_t ec = static_cast<int32_t>(__builtin_popcountll(e));
            if (ec > rem_eq) {
                uint64_t trimmed = 0ULL;
                int32_t keep = rem_eq;
                while (keep > 0) {
                    uint64_t lsb = e & (~e + 1ULL);
                    trimmed |= lsb;
                    e ^= lsb;
                    --keep;
                }
                e = trimmed;
                rem_eq = 0;
            } else {
                rem_eq -= ec;
            }
        }
        uint64_t take = g | e;
        if (take == 0ULL) {
            continue;
        }
        if (word_is_page) {
            int32_t word_idx = (col_base >> 6) + w;
            int32_t page_col = word_idx >> word_shift;
            int32_t word_page_off = (word_idx & word_sub_mask) << 6;
            int32_t phys_p =
                IdxLookupPhysPage(page_col, seq_id, bt_width, bt_cached, btRow, metaI32, btG);
            if (phys_p > 0) {
                int32_t word_base = mla_arena_base + (phys_p << lat_shift) + word_page_off;
                while (take != 0ULL && out_pos < K) {
                    int32_t bit = __builtin_ctzll(take);
                    take &= (take - 1ULL);
                    outSlot.SetValue(out_pos++, word_base + bit);
                }
            } else {
                while (take != 0ULL && out_pos < K) {
                    take &= (take - 1ULL);
                    outSlot.SetValue(out_pos++, -1);
                }
            }
        } else {
            while (take != 0ULL && out_pos < K) {
                int32_t bit = __builtin_ctzll(take);
                take &= (take - 1ULL);
                int32_t c = col_base + (w << 6) + bit;
                int32_t page_col = (lat_shift >= 0) ? (c >> lat_shift) : (c / lat_pp);
                int32_t page_off = (lat_shift >= 0) ? (c & lat_mask) : (c - page_col * lat_pp);
                int32_t phys_p =
                    IdxLookupPhysPage(page_col, seq_id, bt_width, bt_cached, btRow, metaI32, btG);
                int32_t slot = (phys_p > 0) ? (mla_arena_base + phys_p * lat_pp + page_off) : -1;
                outSlot.SetValue(out_pos++, slot);
            }
        }
    }
}

} // namespace

// ============================================================================
// 1. Single-Pass Fused Indexer ReLU + Weighted Head Sum
//    out_scores[r, c] = sum_{h=0..H_loc-1} relu(raw_sc[r, h, c]) * (w_idx[r, h] * weight_scale)
//    raw_sc_gm: [rows, H_loc, N_c] BF16 (contiguous)
//    w_idx_gm:  [rows, H_loc] BF16 (contiguous)
//    out_scores_gm: [rows, N_c] FP32 (contiguous)
// ============================================================================
extern "C" __global__ __aicore__ void dsv41_indexer_relu_wsum_bf16(
    GM_ADDR raw_sc_gm,
    GM_ADDR w_idx_gm,
    GM_ADDR out_scores_gm,
    int32_t rows,
    int32_t H_loc,
    int32_t N_c,
    float weight_scale)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);

    int32_t bid = AscendC::GetBlockIdx();
    int32_t nblocks = AscendC::GetBlockNum();
    if (rows <= 0 || H_loc <= 0 || H_loc > 32 || N_c <= 0) {
        return;
    }

    int32_t n_tiles = (N_c + IDX_RELU_TILE - 1) / IDX_RELU_TILE;
    int32_t total = rows * n_tiles;
    if (bid >= total) {
        return;
    }

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 64 * 1024);

    uint32_t off = 0;
    auto inBf16_0 = IdxUbAlloc<bfloat16_t>(ub, IDX_RELU_TILE, off); // 8 KB (ping)
    auto inBf16_1 = IdxUbAlloc<bfloat16_t>(ub, IDX_RELU_TILE, off); // 8 KB (pong)
    auto tmpF32 = IdxUbAlloc<float>(ub, IDX_RELU_TILE, off);        // 16 KB
    auto accF32 = IdxUbAlloc<float>(ub, IDX_RELU_TILE, off);        // 16 KB
    auto wBf16 = IdxUbAlloc<bfloat16_t>(ub, 32, off);               // 64 B
    auto wF32 = IdxUbAlloc<float>(ub, 32, off);                     // 128 B

    AscendC::GlobalTensor<bfloat16_t> rawG, wG;
    AscendC::GlobalTensor<float> outG;
    rawG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(raw_sc_gm));
    wG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(w_idx_gm));
    outG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(out_scores_gm));

    AscendC::DataCopyExtParams w_cp{
        1, static_cast<uint32_t>(H_loc) * static_cast<uint32_t>(sizeof(bfloat16_t)), 0, 0, 0};
    AscendC::DataCopyPadExtParams<bfloat16_t> padBf16{false, 0, 0, 0};

    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);

    int32_t loaded_r = -1;
    float w_arr[32];

    for (int32_t task = bid; task < total; task += nblocks) {
        int32_t r = task / n_tiles;
        int32_t ti = task % n_tiles;
        int32_t c0 = ti * IDX_RELU_TILE;
        int32_t len = N_c - c0;
        if (len > IDX_RELU_TILE) len = IDX_RELU_TILE;
        int32_t len_v = IdxAlign64(len);

        if (r != loaded_r) {
            AscendC::DataCopyPad(wBf16, wG[static_cast<int64_t>(r) * H_loc], w_cp, padBf16);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::Cast(wF32, wBf16, AscendC::RoundMode::CAST_NONE, 32);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls(wF32, wF32, weight_scale, 32);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            for (int32_t h = 0; h < H_loc; ++h) {
                w_arr[h] = wF32.GetValue(h);
            }
            loaded_r = r;
        }

        AscendC::DataCopyExtParams in_cp{
            1, static_cast<uint32_t>(len) * static_cast<uint32_t>(sizeof(bfloat16_t)), 0, 0, 0};
        // Double-buffered head pipeline: prefetch head h+1 while PIPE_V computes head h
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
        AscendC::DataCopyPad(
            inBf16_0, rawG[static_cast<int64_t>(r) * H_loc * N_c + c0], in_cp, padBf16);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);

        for (int32_t h = 0; h < H_loc; ++h) {
            int32_t cur = h & 1;
            event_t cur_ev = (cur == 0) ? EVENT_ID1 : EVENT_ID2;
            event_t nxt_ev = (cur == 0) ? EVENT_ID2 : EVENT_ID1;
            auto& curIn = (cur == 0) ? inBf16_0 : inBf16_1;
            auto& nxtIn = (cur == 0) ? inBf16_1 : inBf16_0;

            if (h + 1 < H_loc) {
                int64_t nxt_off = (static_cast<int64_t>(r) * H_loc + h + 1) * N_c + c0;
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(nxt_ev);
                AscendC::DataCopyPad(nxtIn, rawG[nxt_off], in_cp, padBf16);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(nxt_ev);
            }

            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(cur_ev);
            AscendC::Cast(tmpF32, curIn, AscendC::RoundMode::CAST_NONE, len_v);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(cur_ev);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Maxs(tmpF32, tmpF32, 0.0f, len_v);
            AscendC::PipeBarrier<PIPE_V>();
            if (h == 0) {
                AscendC::Muls(accF32, tmpF32, w_arr[0], len_v);
            } else {
                AscendC::Axpy(accF32, tmpF32, w_arr[h], len_v);
            }
            AscendC::PipeBarrier<PIPE_V>();
        }

        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::DataCopyExtParams out_cp{
            1, static_cast<uint32_t>(len) * static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
        AscendC::DataCopyPad(outG[static_cast<int64_t>(r) * N_c + c0], accF32, out_cp);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
    }

    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
}

// ============================================================================
// 2. DeepSelect-Inspired Pure-AIV FP32 Indexer TopK-512 + Ascending Slot Gather
//    Fuses: reachable mask + optional candidates_mask + exact FP32 TopK(K<=512)
//           + ascending index order + mla_bt 2D gather + arena slot math + -1 pad
//           + direct write to out_topk_gm[r, out_col_off .. out_col_off + K - 1].
// ============================================================================
extern "C" __global__ __aicore__ void dsv41_indexer_topk_slots_f32(
    GM_ADDR scores_gm,
    GM_ADDR cand_mask_gm,
    GM_ADDR comp_lens_gm,
    GM_ADDR row_seq_ids_gm,
    GM_ADDR mla_bt_gm,
    GM_ADDR out_topk_gm,
    int32_t rows,
    int32_t N_c,
    int32_t cand_stride,
    int32_t bt_width,
    int32_t lat_pp,
    int32_t mla_arena_base,
    int32_t out_stride,
    int32_t out_col_off,
    int32_t K)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);

    int32_t bid = AscendC::GetBlockIdx();
    int32_t nblocks = AscendC::GetBlockNum();
    if (rows <= 0 || K <= 0 || K > IDX_MAX_K || lat_pp <= 0 || bid >= rows) {
        return;
    }

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 176 * 1024);

    uint32_t off = 0;
    auto valsOrig = IdxUbAlloc<float>(ub, IDX_DENSE_MAX, off);       // 48 KB
    auto candA = IdxUbAlloc<float>(ub, IDX_DENSE_MAX, off);          // 48 KB
    auto candB = IdxUbAlloc<float>(ub, IDX_DENSE_MAX, off);          // 48 KB
    auto maskU8 = IdxUbAlloc<uint8_t>(ub, IDX_DENSE_MAX, off);       // 12 KB
    auto gtMask = IdxUbAlloc<uint8_t>(ub, 2048, off);                // 2 KB (16384 bits)
    auto eqMask = IdxUbAlloc<uint8_t>(ub, 2048, off);                // 2 KB (16384 bits)
    auto btRow = IdxUbAlloc<int32_t>(ub, IDX_BT_CACHE_MAX, off);     // 8 KB
    auto outSlot = IdxUbAlloc<int32_t>(ub, IDX_MAX_K, off);          // 2 KB
    auto metaI32 = IdxUbAlloc<int32_t>(ub, 16, off);                 // 64 B

    AscendC::GlobalTensor<float> scoresG;
    AscendC::GlobalTensor<uint8_t> candMaskG;
    AscendC::GlobalTensor<int32_t> compLensG, seqIdsG, btG, outG;
    const bool has_scores = (scores_gm != nullptr);
    const bool has_cand_mask = (has_scores && cand_mask_gm != nullptr && cand_stride > 0);
    if (has_scores) {
        scoresG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scores_gm));
    }
    if (has_cand_mask) {
        candMaskG.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(cand_mask_gm));
    }
    compLensG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(comp_lens_gm));
    seqIdsG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(row_seq_ids_gm));
    btG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(mla_bt_gm));
    outG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(out_topk_gm));

    AscendC::DataCopyExtParams cp1i32{1, 4u, 0, 0, 0};
    AscendC::DataCopyPadExtParams<int32_t> pad32{false, 0, 0, 0};
    AscendC::DataCopyExtParams out_cp{
        1, static_cast<uint32_t>(K) * static_cast<uint32_t>(sizeof(int32_t)), 0, 0, 0};

    AscendC::GatherMaskParams gm_p;
    gm_p.src0BlockStride = 1;
    gm_p.repeatTimes = 1;
    gm_p.src0RepeatStride = 8;
    gm_p.src1RepeatStride = 0;

    int32_t loaded_seq = -1;
    const bool can_cache_bt = (bt_width > 0 && bt_width <= IDX_BT_CACHE_MAX);
    int32_t lat_shift = -1;
    int32_t lat_mask = 0;
    if ((lat_pp & (lat_pp - 1)) == 0) {
        lat_shift = __builtin_ctz(static_cast<uint32_t>(lat_pp));
        lat_mask = lat_pp - 1;
    }

    for (int32_t r = bid; r < rows; r += nblocks) {
        AscendC::DataCopyPad(metaI32[0], compLensG[r], cp1i32, pad32);
        AscendC::DataCopyPad(metaI32[8], seqIdsG[r], cp1i32, pad32);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        int32_t valid_len = metaI32.GetValue(0);
        int32_t seq_id = metaI32.GetValue(8);
        AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);

        if (valid_len > N_c) valid_len = N_c;
        if (valid_len < 0) valid_len = 0;

        if (valid_len > 0 && can_cache_bt && seq_id != loaded_seq) {
            AscendC::DataCopyExtParams bt_cp{
                1, static_cast<uint32_t>(bt_width) * static_cast<uint32_t>(sizeof(int32_t)), 0, 0, 0};
            AscendC::DataCopyPad(
                btRow, btG[static_cast<int64_t>(seq_id) * bt_width], bt_cp, pad32);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            loaded_seq = seq_id;
        }

        int32_t out_pos = 0;

        if (valid_len == 0) {
            // All slots invalid (-1)
        } else if (!has_scores || valid_len <= K) {
            // Short-row fast path: emit [0..valid_len) directly without running TopK
            if (!has_scores) {
                for (int32_t c = 0; c < valid_len; ++c) {
                    int32_t page_col = (lat_shift >= 0) ? (c >> lat_shift) : (c / lat_pp);
                    int32_t page_off = (lat_shift >= 0) ? (c & lat_mask) : (c - page_col * lat_pp);
                    int32_t phys_p = IdxLookupPhysPage(
                        page_col, seq_id, bt_width, can_cache_bt, btRow, metaI32, btG);
                    outSlot.SetValue(
                        out_pos++, (phys_p > 0) ? (mla_arena_base + phys_p * lat_pp + page_off) : -1);
                }
            } else {
                int64_t row_base = static_cast<int64_t>(r) * N_c;
                int64_t cand_base = static_cast<int64_t>(r) * cand_stride;
                IdxLoadScoresChunk(
                    valsOrig, scoresG, candMaskG, maskU8, candB,
                    row_base, cand_base, 0, valid_len, has_cand_mask);
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                for (int32_t c = 0; c < valid_len; ++c) {
                    float sc = valsOrig.GetValue(c);
                    if (sc > -1.0e19f) {
                        int32_t page_col = (lat_shift >= 0) ? (c >> lat_shift) : (c / lat_pp);
                        int32_t page_off =
                            (lat_shift >= 0) ? (c & lat_mask) : (c - page_col * lat_pp);
                        int32_t phys_p = IdxLookupPhysPage(
                            page_col, seq_id, bt_width, can_cache_bt, btRow, metaI32, btG);
                        outSlot.SetValue(
                            out_pos++,
                            (phys_p > 0) ? (mla_arena_base + phys_p * lat_pp + page_off) : -1);
                    } else {
                        outSlot.SetValue(out_pos++, -1);
                    }
                }
            }
        } else if (valid_len <= IDX_DENSE_MAX) {
            // DeepSelect #39 dense-row fast path: 1 DMA load -> exact shrinking GatherMask threshold
            // -> 1-pass UB bit-scan emitting ascending slots directly!
            int64_t row_base = static_cast<int64_t>(r) * N_c;
            int64_t cand_base = static_cast<int64_t>(r) * cand_stride;
            IdxLoadScoresChunk(
                valsOrig, scoresG, candMaskG, maskU8, candB,
                row_base, cand_base, 0, valid_len, has_cand_mask);

            float tau = IdxFindKthThreshold(valsOrig, valid_len, K, candA, candB, gtMask);

            int32_t rem_eq = 0;
            bool gt_ready = false;
            if (tau > -1.0e19f) {
                int32_t v_pad = IdxAlign64(valid_len);
                AscendC::CompareScalar(gtMask, valsOrig, tau, AscendC::CMPMODE::GT, v_pad);
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
                auto gtU64 = gtMask.ReinterpretCast<uint64_t>();
                int32_t gt_cnt = 0;
                int32_t n_words = (valid_len + 63) >> 6;
                for (int32_t w = 0; w < n_words; ++w) {
                    int32_t rem_bits = valid_len - (w << 6);
                    uint64_t valid_mask =
                        (rem_bits >= 64) ? ~uint64_t{0} : ((uint64_t{1} << rem_bits) - 1ULL);
                    gt_cnt += static_cast<int32_t>(__builtin_popcountll(gtU64.GetValue(w) & valid_mask));
                }
                rem_eq = K - gt_cnt;
                if (rem_eq < 0) rem_eq = 0;
                gt_ready = true;
            }

            IdxEmitChunkSlots(
                valsOrig, 0, valid_len, tau, rem_eq, out_pos, K,
                seq_id, bt_width, lat_pp, lat_shift, lat_mask, mla_arena_base,
                can_cache_bt, gt_ready, gtMask, eqMask, btRow, metaI32, btG, outSlot);
        } else {
            // Streaming warmup-lower-bound path for arbitrarily long context (valid_len > 12288)
            int64_t row_base = static_cast<int64_t>(r) * N_c;
            int64_t cand_base = static_cast<int64_t>(r) * cand_stride;
            auto gtU32 = gtMask.ReinterpretCast<uint32_t>();

            // Warmup on first IDX_STREAM_WARMUP elements -> exact lower bound tau_lb
            IdxLoadScoresChunk(
                valsOrig, scoresG, candMaskG, maskU8, candB,
                row_base, cand_base, 0, IDX_STREAM_WARMUP, has_cand_mask);
            float tau_lb = IdxFindKthThreshold(
                valsOrig, IDX_STREAM_WARMUP, K, candA, candB, gtMask);

            AscendC::CompareScalar(
                gtMask, valsOrig, tau_lb, AscendC::CMPMODE::GT, IDX_STREAM_WARMUP);
            AscendC::PipeBarrier<PIPE_V>();
            uint64_t rsvd_init = 0;
            AscendC::GatherMask(
                candA, valsOrig, gtU32, true, static_cast<uint32_t>(IDX_STREAM_WARMUP), gm_p, rsvd_init);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
            int32_t n_cand = static_cast<int32_t>(rsvd_init);
            if (n_cand > K) n_cand = K;
            while (n_cand < K) {
                candA.SetValue(n_cand++, tau_lb);
            }
            AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID2);

            // Stream remaining chunks [IDX_STREAM_WARMUP .. valid_len), keeping only values > tau_lb
            for (int32_t c0 = IDX_STREAM_WARMUP; c0 < valid_len; c0 += IDX_STREAM_TILE) {
                int32_t cn = valid_len - c0;
                if (cn > IDX_STREAM_TILE) cn = IDX_STREAM_TILE;
                IdxLoadScoresChunk(
                    valsOrig, scoresG, candMaskG, maskU8, candB,
                    row_base, cand_base, c0, cn, has_cand_mask);

                int32_t cn_pad = IdxAlign64(cn);
                AscendC::CompareScalar(gtMask, valsOrig, tau_lb, AscendC::CMPMODE::GT, cn_pad);
                AscendC::PipeBarrier<PIPE_V>();
                uint64_t rsvd_ch = 0;
                AscendC::GatherMask(
                    candB, valsOrig, gtU32, true, static_cast<uint32_t>(cn), gm_p, rsvd_ch);
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);

                int32_t add_n = static_cast<int32_t>(rsvd_ch);
                if (add_n > 0) {
                    // Invariant: n_cand <= 4096 and add_n <= IDX_STREAM_TILE (4096),
                    // so n_cand + add_n <= 8192 <= IDX_DENSE_MAX (12288).
                    for (int32_t i = 0; i < add_n; ++i) {
                        candA.SetValue(n_cand++, candB.GetValue(i));
                    }
                    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID2);
                    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID2);

                    // Tighten tau_lb whenever candidate buffer exceeds 4096 so GatherMask stays tiny
                    if (n_cand > 4096) {
                        tau_lb = IdxFindKthThreshold(candA, n_cand, K, valsOrig, candB, gtMask);
                        int32_t nc_pad = IdxAlign64(n_cand);
                        AscendC::CompareScalar(gtMask, candA, tau_lb, AscendC::CMPMODE::GT, nc_pad);
                        AscendC::PipeBarrier<PIPE_V>();
                        uint64_t rsvd_c = 0;
                        AscendC::GatherMask(
                            valsOrig, candA, gtU32, true, static_cast<uint32_t>(n_cand), gm_p, rsvd_c);
                        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
                        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
                        int32_t keep_n = static_cast<int32_t>(rsvd_c);
                        if (keep_n > K) keep_n = K;
                        for (int32_t i = 0; i < keep_n; ++i) {
                            candA.SetValue(i, valsOrig.GetValue(i));
                        }
                        n_cand = keep_n;
                        while (n_cand < K) {
                            candA.SetValue(n_cand++, tau_lb);
                        }
                        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID2);
                        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID2);
                    }
                }
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
            }

            float tau = (n_cand > K)
                ? IdxFindKthThreshold(candA, n_cand, K, valsOrig, candB, gtMask)
                : tau_lb;

            // Every element > tau in the entire row is guaranteed present in candA[0..n_cand-1]
            int32_t rem_eq = 0;
            if (tau > -1.0e19f) {
                int32_t nc_pad = IdxAlign64(n_cand);
                AscendC::CompareScalar(gtMask, candA, tau, AscendC::CMPMODE::GT, nc_pad);
                AscendC::PipeBarrier<PIPE_V>();
                uint64_t rsvd_gt_all = 0;
                AscendC::GatherMask(
                    candB, candA, gtU32, true, static_cast<uint32_t>(n_cand), gm_p, rsvd_gt_all);
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
                rem_eq = K - static_cast<int32_t>(rsvd_gt_all);
                if (rem_eq < 0) rem_eq = 0;
            }

            // Streaming ascending emit across [0..valid_len), stopping early once out_pos == K
            for (int32_t c0 = 0; c0 < valid_len && out_pos < K; c0 += IDX_STREAM_WARMUP) {
                int32_t cn = valid_len - c0;
                if (cn > IDX_STREAM_WARMUP) cn = IDX_STREAM_WARMUP;
                IdxLoadScoresChunk(
                    valsOrig, scoresG, candMaskG, maskU8, candB,
                    row_base, cand_base, c0, cn, has_cand_mask);
                IdxEmitChunkSlots(
                    valsOrig, c0, cn, tau, rem_eq, out_pos, K,
                    seq_id, bt_width, lat_pp, lat_shift, lat_mask, mla_arena_base,
                    can_cache_bt, false, gtMask, eqMask, btRow, metaI32, btG, outSlot);
            }
        }

        while (out_pos < K) {
            outSlot.SetValue(out_pos++, -1);
        }
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::DataCopyPad(
            outG[static_cast<int64_t>(r) * out_stride + out_col_off], outSlot, out_cp);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
    }
}
