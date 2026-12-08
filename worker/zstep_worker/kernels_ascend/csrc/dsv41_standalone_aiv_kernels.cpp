// Copyright (c) 2026 zstep Contributors
// SPDX-License-Identifier: MIT
//
// Self-contained pure-AIV (KERNEL_TYPE_AIV_ONLY) Ascend C compute kernels
// eliminating `aclnn` / `torch_npu` operator dependencies on older CANN stacks:
//   1. dsv41_rmsnorm_bf16        : replaces `torch_npu.npu_rms_norm`
//   2. dsv41_swiglu_limited_bf16 : replaces `torch_npu.npu_clipped_swiglu`
//   3. dsv41_dynamic_quant_i8    : replaces `torch_npu.npu_dynamic_quant`

#include "kernel_operator.h"

namespace {

template <typename T>
__aicore__ inline AscendC::LocalTensor<T> AivUbAlloc(
    AscendC::TBuf<AscendC::TPosition::VECCALC>& ub,
    uint32_t count,
    uint32_t& byteOff)
{
    uint32_t bytes = ((count * static_cast<uint32_t>(sizeof(T)) + 31U) & ~31U);
    auto t = ub.Get<T>()[byteOff / static_cast<uint32_t>(sizeof(T))];
    byteOff += bytes;
    return t;
}

__aicore__ inline void copy_bf16_gm_to_ub(
    AscendC::LocalTensor<bfloat16_t>& dst,
    const AscendC::GlobalTensor<bfloat16_t>& src,
    int32_t count)
{
    if ((count & 15) == 0) {
        AscendC::DataCopy(dst, src, static_cast<uint32_t>(count));
    } else {
        int32_t pad16 = ((count + 15) / 16) * 16;
        AscendC::DataCopyExtParams cp{1, static_cast<uint32_t>(count * 2), 0, 0, 0};
        AscendC::DataCopyPadExtParams<bfloat16_t> pad{
            true, 0, static_cast<uint8_t>(pad16 - count), static_cast<bfloat16_t>(0.0f)};
        AscendC::DataCopyPad(dst, src, cp, pad);
    }
}

__aicore__ inline void copy_bf16_ub_to_gm(
    const AscendC::GlobalTensor<bfloat16_t>& dst,
    AscendC::LocalTensor<bfloat16_t>& src,
    int32_t count)
{
    if ((count & 15) == 0) {
        AscendC::DataCopy(dst, src, static_cast<uint32_t>(count));
    } else {
        AscendC::DataCopyExtParams cp{1, static_cast<uint32_t>(count * 2), 0, 0, 0};
        AscendC::DataCopyPad(dst, src, cp);
    }
}

__aicore__ inline void copy_i8_ub_to_gm(
    const AscendC::GlobalTensor<int8_t>& dst,
    AscendC::LocalTensor<int8_t>& src,
    int32_t count)
{
    if ((count & 31) == 0) {
        AscendC::DataCopy(dst, src, static_cast<uint32_t>(count));
    } else {
        AscendC::DataCopyExtParams cp{1, static_cast<uint32_t>(count), 0, 0, 0};
        AscendC::DataCopyPad(dst, src, cp);
    }
}

} // namespace

// ============================================================================
// 1. Standalone BF16 RMSNorm (FP32 accumulation, exact BF16 parity)
//    x: [M, H] bf16, weight: [H] bf16, out: [M, H] bf16
// ============================================================================
extern "C" __global__ __aicore__ void dsv41_rmsnorm_bf16(
    GM_ADDR x_gm,
    GM_ADDR weight_gm,
    GM_ADDR out_gm,
    int32_t M,
    int32_t H,
    float eps)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (M <= 0 || H <= 0) {
        return;
    }

    int32_t bid = static_cast<int32_t>(AscendC::GetBlockIdx());
    int32_t nblocks = static_cast<int32_t>(AscendC::GetBlockNum());
    if (bid >= M) {
        return;
    }

    AscendC::GlobalTensor<bfloat16_t> xG, wG, outG;
    xG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(x_gm));
    wG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(weight_gm));
    outG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out_gm));

    constexpr int32_t CHUNK = 4096;
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 128 * 1024);

    uint32_t off = 0;
    auto xBf = AivUbAlloc<bfloat16_t>(ub, CHUNK, off);
    auto wBf = AivUbAlloc<bfloat16_t>(ub, CHUNK, off);
    auto outBf = AivUbAlloc<bfloat16_t>(ub, CHUNK, off);
    auto xF32 = AivUbAlloc<float>(ub, CHUNK, off);
    auto wF32 = AivUbAlloc<float>(ub, CHUNK, off);
    auto tmpF32 = AivUbAlloc<float>(ub, CHUNK, off);
    auto workF32 = AivUbAlloc<float>(ub, 1024, off);
    auto redF32 = AivUbAlloc<float>(ub, 8, off);

    float inv_h = 1.0f / static_cast<float>(H);

    if (H <= CHUNK) {
        int32_t h_pad = ((H + 15) / 16) * 16;
        copy_bf16_gm_to_ub(wBf, wG[0], H);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::Cast(wF32, wBf, AscendC::RoundMode::CAST_NONE, h_pad);
        AscendC::PipeBarrier<PIPE_V>();

        for (int32_t r = bid; r < M; r += nblocks) {
            int64_t row_off = static_cast<int64_t>(r) * H;
            copy_bf16_gm_to_ub(xBf, xG[row_off], H);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);

            AscendC::Cast(xF32, xBf, AscendC::RoundMode::CAST_NONE, h_pad);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(tmpF32, xF32, xF32, H);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::ReduceSum<float>(redF32, tmpF32, workF32, H);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
            float mean_sq = redF32.GetValue(0) * inv_h;
            float rrms = 1.0f / sqrt(mean_sq + eps);

            AscendC::Muls(xF32, xF32, rrms, H);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(xF32, xF32, wF32, H);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(outBf, xF32, AscendC::RoundMode::CAST_RINT, h_pad);

            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
            copy_bf16_ub_to_gm(outG[row_off], outBf, H);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
        }
    } else {
        for (int32_t r = bid; r < M; r += nblocks) {
            int64_t row_off = static_cast<int64_t>(r) * H;
            float sum_sq = 0.0f;
            for (int32_t c = 0; c < H; c += CHUNK) {
                int32_t n = H - c;
                if (n > CHUNK) {
                    n = CHUNK;
                }
                int32_t n_pad = ((n + 15) / 16) * 16;
                copy_bf16_gm_to_ub(xBf, xG[row_off + c], n);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
                AscendC::Cast(xF32, xBf, AscendC::RoundMode::CAST_NONE, n_pad);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(tmpF32, xF32, xF32, n);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::ReduceSum<float>(redF32, tmpF32, workF32, n);
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
                sum_sq += redF32.GetValue(0);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
            }
            float rrms = 1.0f / sqrt(sum_sq * inv_h + eps);
            for (int32_t c = 0; c < H; c += CHUNK) {
                int32_t n = H - c;
                if (n > CHUNK) {
                    n = CHUNK;
                }
                int32_t n_pad = ((n + 15) / 16) * 16;
                copy_bf16_gm_to_ub(xBf, xG[row_off + c], n);
                copy_bf16_gm_to_ub(wBf, wG[c], n);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
                AscendC::Cast(xF32, xBf, AscendC::RoundMode::CAST_NONE, n_pad);
                AscendC::Cast(wF32, wBf, AscendC::RoundMode::CAST_NONE, n_pad);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Muls(xF32, xF32, rrms, n);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(xF32, xF32, wF32, n);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(outBf, xF32, AscendC::RoundMode::CAST_RINT, n_pad);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
                copy_bf16_ub_to_gm(outG[row_off + c], outBf, n);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
            }
        }
    }
}

// ============================================================================
// 2. Standalone Clamped SwiGLU BF16
//    gate_up: [M, 2 * I] bf16 -> out: [M, I] bf16
//    gate = min(x[:, :I], limit), up = clamp(x[:, I:], -limit, limit) if limit > 0
//    out = silu(gate) * up
// ============================================================================
extern "C" __global__ __aicore__ void dsv41_swiglu_limited_bf16(
    GM_ADDR gate_up_gm,
    GM_ADDR out_gm,
    int32_t M,
    int32_t I,
    float limit)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (M <= 0 || I <= 0) {
        return;
    }

    constexpr int32_t CHUNK = 2048;
    int32_t chunks_per_row = (I + CHUNK - 1) / CHUNK;
    int64_t total_tasks = static_cast<int64_t>(M) * chunks_per_row;
    int32_t bid = static_cast<int32_t>(AscendC::GetBlockIdx());
    int32_t nblocks = static_cast<int32_t>(AscendC::GetBlockNum());
    if (bid >= total_tasks) {
        return;
    }

    AscendC::GlobalTensor<bfloat16_t> inG, outG;
    inG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(gate_up_gm));
    outG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out_gm));

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 64 * 1024);

    uint32_t off = 0;
    auto gBf = AivUbAlloc<bfloat16_t>(ub, CHUNK, off);
    auto uBf = AivUbAlloc<bfloat16_t>(ub, CHUNK, off);
    auto outBf = AivUbAlloc<bfloat16_t>(ub, CHUNK, off);
    auto gF32 = AivUbAlloc<float>(ub, CHUNK, off);
    auto uF32 = AivUbAlloc<float>(ub, CHUNK, off);
    auto tmpF32 = AivUbAlloc<float>(ub, CHUNK, off);

    for (int64_t tid = bid; tid < total_tasks; tid += nblocks) {
        int32_t r = static_cast<int32_t>(tid / chunks_per_row);
        int32_t ci = static_cast<int32_t>(tid % chunks_per_row);
        int32_t col = ci * CHUNK;
        int32_t n = I - col;
        if (n > CHUNK) {
            n = CHUNK;
        }
        int32_t n_pad = ((n + 15) / 16) * 16;

        int64_t in_base = static_cast<int64_t>(r) * (2 * I);
        int64_t out_base = static_cast<int64_t>(r) * I;
        copy_bf16_gm_to_ub(gBf, inG[in_base + col], n);
        copy_bf16_gm_to_ub(uBf, inG[in_base + I + col], n);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

        AscendC::Cast(gF32, gBf, AscendC::RoundMode::CAST_NONE, n_pad);
        AscendC::Cast(uF32, uBf, AscendC::RoundMode::CAST_NONE, n_pad);
        AscendC::PipeBarrier<PIPE_V>();

        if (limit > 0.0f) {
            AscendC::Mins(gF32, gF32, limit, n);
            AscendC::Mins(uF32, uF32, limit, n);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Maxs(uF32, uF32, -limit, n);
            AscendC::PipeBarrier<PIPE_V>();
        }

        // silu(g) * u = g / (1 + exp(-g)) * u
        AscendC::Muls(tmpF32, gF32, -1.0f, n);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Exp(tmpF32, tmpF32, n);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Adds(tmpF32, tmpF32, 1.0f, n);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Div(gF32, gF32, tmpF32, n);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(gF32, gF32, uF32, n);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(outBf, gF32, AscendC::RoundMode::CAST_RINT, n_pad);

        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        copy_bf16_ub_to_gm(outG[out_base + col], outBf, n);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    }
}

// ============================================================================
// 3. Standalone Per-Row Symmetric Dynamic INT8 Quantization
//    x: [M, K] bf16 -> qx: [M, K] int8, scale: [M] fp32
// ============================================================================
extern "C" __global__ __aicore__ void dsv41_dynamic_quant_i8(
    GM_ADDR x_gm,
    GM_ADDR qx_gm,
    GM_ADDR scale_gm,
    int32_t M,
    int32_t K)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (M <= 0 || K <= 0) {
        return;
    }

    int32_t bid = static_cast<int32_t>(AscendC::GetBlockIdx());
    int32_t nblocks = static_cast<int32_t>(AscendC::GetBlockNum());
    if (bid >= M) {
        return;
    }

    AscendC::GlobalTensor<bfloat16_t> xG;
    AscendC::GlobalTensor<int8_t> qxG;
    AscendC::GlobalTensor<float> scG;
    xG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(x_gm));
    qxG.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(qx_gm));
    scG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scale_gm));

    constexpr int32_t CHUNK = 4096;
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 128 * 1024);

    uint32_t off = 0;
    auto xBf = AivUbAlloc<bfloat16_t>(ub, CHUNK, off);
    auto xF32 = AivUbAlloc<float>(ub, CHUNK, off);
    auto absF32 = AivUbAlloc<float>(ub, CHUNK, off);
    auto qHalf = AivUbAlloc<half>(ub, CHUNK, off);
    auto qI8 = AivUbAlloc<int8_t>(ub, CHUNK, off);
    auto workF32 = AivUbAlloc<float>(ub, 1024, off);
    auto maxBuf = AivUbAlloc<float>(ub, 8, off);
    auto scBuf = AivUbAlloc<float>(ub, 8, off);

    AscendC::DataCopyExtParams f4_params{1, 4, 0, 0, 0};

    if (K <= CHUNK) {
        int32_t k_pad16 = ((K + 15) / 16) * 16;
        int32_t k_pad32 = ((K + 31) / 32) * 32;
        for (int32_t r = bid; r < M; r += nblocks) {
            int64_t row_off = static_cast<int64_t>(r) * K;
            copy_bf16_gm_to_ub(xBf, xG[row_off], K);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

            AscendC::Cast(xF32, xBf, AscendC::RoundMode::CAST_NONE, k_pad16);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Abs(absF32, xF32, K);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::ReduceMax<float>(maxBuf, absF32, workF32, K, false);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            float amax = maxBuf.GetValue(0);
            if (amax < 1.0e-8f) {
                amax = 1.0e-8f;
            }
            float sc = amax / 127.0f;
            float inv_sc = 127.0f / amax;
            scBuf.SetValue(0, sc);
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID1);
            AscendC::DataCopyPad(scG[r], scBuf, f4_params);

            AscendC::Muls(xF32, xF32, inv_sc, K);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mins(xF32, xF32, 127.0f, K);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Maxs(xF32, xF32, -127.0f, K);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(qHalf, xF32, AscendC::RoundMode::CAST_RINT, k_pad32);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(qI8, qHalf, AscendC::RoundMode::CAST_RINT, k_pad32);

            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            copy_i8_ub_to_gm(qxG[row_off], qI8, K);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID1);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        }
    } else {
        for (int32_t r = bid; r < M; r += nblocks) {
            int64_t row_off = static_cast<int64_t>(r) * K;
            float amax = 1.0e-8f;
            for (int32_t c = 0; c < K; c += CHUNK) {
                int32_t n = K - c;
                if (n > CHUNK) {
                    n = CHUNK;
                }
                int32_t n_pad16 = ((n + 15) / 16) * 16;
                copy_bf16_gm_to_ub(xBf, xG[row_off + c], n);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                AscendC::Cast(xF32, xBf, AscendC::RoundMode::CAST_NONE, n_pad16);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Abs(absF32, xF32, n);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::ReduceMax<float>(maxBuf, absF32, workF32, n, false);
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                float chunk_max = maxBuf.GetValue(0);
                if (chunk_max > amax) {
                    amax = chunk_max;
                }
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            }
            float sc = amax / 127.0f;
            float inv_sc = 127.0f / amax;
            scBuf.SetValue(0, sc);
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID1);
            AscendC::DataCopyPad(scG[r], scBuf, f4_params);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID1);

            for (int32_t c = 0; c < K; c += CHUNK) {
                int32_t n = K - c;
                if (n > CHUNK) {
                    n = CHUNK;
                }
                int32_t n_pad16 = ((n + 15) / 16) * 16;
                int32_t n_pad32 = ((n + 31) / 32) * 32;
                copy_bf16_gm_to_ub(xBf, xG[row_off + c], n);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                AscendC::Cast(xF32, xBf, AscendC::RoundMode::CAST_NONE, n_pad16);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Muls(xF32, xF32, inv_sc, n);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mins(xF32, xF32, 127.0f, n);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Maxs(xF32, xF32, -127.0f, n);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(qHalf, xF32, AscendC::RoundMode::CAST_RINT, n_pad32);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(qI8, qHalf, AscendC::RoundMode::CAST_RINT, n_pad32);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                copy_i8_ub_to_gm(qxG[row_off + c], qI8, n);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            }
        }
    }
}
