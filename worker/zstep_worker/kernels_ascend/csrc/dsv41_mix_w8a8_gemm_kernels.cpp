// Copyright (c) 2026 zstep Contributors
// SPDX-License-Identifier: MIT
//
// Self-contained single-kernel MIX_AIC_1_2 W8A8 dense GEMM + fused per-token/per-channel
// FP32 dequant -> BF16 for Huawei Ascend 910C (dav-2201).
// Kept in a dedicated MIX_AIC_1_2 translation unit because ascendc_preprocess binds
// one task type per translation unit.
// Replaces `torch_npu.npu_quant_matmul` (`aclnnQuantMatmulV5`) with a compact L2-resident
// 2-slot INT32 ring workspace (`<= 1.5 MiB` at 24 AIC).

#define ASCENDC_CUBE_ONLY
#include "kernel_operator.h"
#include "lib/matmul_intf.h"

namespace {

constexpr int32_t GEMM_W8_TM = 64;
constexpr int32_t GEMM_W8_TN = 128;
constexpr int32_t GEMM_W8_SLOT_ELEMS = GEMM_W8_TM * GEMM_W8_TN;

template <typename T>
__aicore__ inline AscendC::LocalTensor<T> W8GemmUbAlloc(
    AscendC::TBuf<AscendC::TPosition::VECCALC>& ub,
    uint32_t count,
    uint32_t& byteOff)
{
    uint32_t bytes = ((count * static_cast<uint32_t>(sizeof(T)) + 31U) & ~31U);
    auto t = ub.Get<T>()[byteOff / static_cast<uint32_t>(sizeof(T))];
    byteOff += bytes;
    return t;
}

template <bool TransB>
__aicore__ inline void run_w8a8_aic_loop(
    GM_ADDR x_gm,
    GM_ADDR w_gm,
    __gm__ int32_t* ws_core_base,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t core,
    int32_t n_aic,
    int32_t n_tiles,
    int32_t steps)
{
    using MatA = AscendC::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, int8_t>;
    using MatB = AscendC::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, int8_t, TransB>;
    using MatC = AscendC::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, int32_t>;

    static constexpr MatmulShapeParams mmShape{
        GEMM_W8_TM, GEMM_W8_TN, 32768, 64, 128, 256};
    static constexpr auto mmCfg = GetMMConfig<MatmulConfigMode::CONFIG_MDL>(mmShape);
    static constexpr auto mmTiling = AscendC::GetMatmulApiTiling<MatA, MatB, MatC, MatC>(mmCfg);

    AscendC::TPipe pipe;
    AscendC::Matmul<MatA, MatB, MatC, MatC, mmTiling> mm;
    REGIST_MATMUL_OBJ(
        &pipe,
        static_cast<GM_ADDR>(nullptr),
        mm,
        static_cast<TCubeTiling*>(nullptr));

    AscendC::GlobalTensor<int8_t> xG, wG;
    xG.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x_gm));
    wG.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(w_gm));

    for (int32_t step = 0; step < steps; ++step) {
        if (step >= 2) {
            AscendC::CrossCoreWaitFlag(10);
        }
        int32_t tid = core + step * n_aic;
        int32_t mt = tid / n_tiles;
        int32_t nt = tid % n_tiles;
        int32_t m0 = mt * GEMM_W8_TM;
        int32_t n0 = nt * GEMM_W8_TN;
        int32_t cur_m = M - m0;
        if (cur_m > GEMM_W8_TM) {
            cur_m = GEMM_W8_TM;
        }
        int32_t cur_n = N - n0;
        if (cur_n > GEMM_W8_TN) {
            cur_n = GEMM_W8_TN;
        }

        int32_t slot = step & 1;
        AscendC::GlobalTensor<int32_t> wsG;
        wsG.SetGlobalBuffer(ws_core_base + static_cast<int64_t>(slot) * GEMM_W8_SLOT_ELEMS);

        int64_t x_off = static_cast<int64_t>(m0) * K;
        int64_t w_off = TransB ? static_cast<int64_t>(n0) * K : static_cast<int64_t>(n0);

        if constexpr (TransB) {
            mm.SetOrgShape(cur_m, cur_n, K);
            mm.SetTail(cur_m, cur_n, K);
            mm.SetTensorA(xG[x_off], false);
            mm.SetTensorB(wG[w_off], true);
            mm.IterateAll(wsG);
            mm.End();
        } else {
            mm.SetOrgShape(M, N, K, K, cur_n);
            mm.SetTail(cur_m, cur_n, K);
            mm.SetTensorA(xG[x_off], false);
            mm.SetTensorB(wG[w_off], false);
            mm.IterateAll(wsG);
            mm.End();
        }

        AscendC::CrossCoreSetFlag<2, PIPE_FIX>(9);
    }
    int32_t drain = (steps < 2) ? steps : 2;
    for (int32_t d = 0; d < drain; ++d) {
        AscendC::CrossCoreWaitFlag(10);
    }
}

} // namespace

// ============================================================================
// Standalone Single-Kernel MIX_AIC_1_2 W8A8 Dense GEMM + Fused Dequant
//   x_i8: [M, K] int8 ND
//   w_i8: [N, K] (trans_b=1) or [K, N] (trans_b=0) int8 ND
//   x_sc: [M] fp32
//   w_sc: [N] bf16 (w_sc_is_bf16=1) or fp32 (w_sc_is_bf16=0)
//   ws_i32: [n_aic, 2, 64, 128] int32 ring workspace (1.5 MiB at 24 AIC)
//   out: [M, N] bf16 ND
// ============================================================================
extern "C" __global__ __aicore__ void dsv41_mix_w8a8_gemm(
    GM_ADDR x_gm,
    GM_ADDR w_gm,
    GM_ADDR x_sc_gm,
    GM_ADDR w_sc_gm,
    GM_ADDR ws_gm,
    GM_ADDR out_gm,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t trans_b,
    int32_t w_sc_is_bf16)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    AscendC::InitSocState();

    if (M <= 0 || N <= 0 || K <= 0) {
        return;
    }

    int32_t n_aic = static_cast<int32_t>(AscendC::GetBlockNum());
    int32_t core = static_cast<int32_t>(AscendC::GetBlockIdx());
    if ASCEND_IS_AIV {
        core /= 2;
    }
    int32_t lane = static_cast<int32_t>(AscendC::GetSubBlockIdx());

    int32_t m_tiles = (M + GEMM_W8_TM - 1) / GEMM_W8_TM;
    int32_t n_tiles = (N + GEMM_W8_TN - 1) / GEMM_W8_TN;
    int32_t total_tasks = m_tiles * n_tiles;
    int32_t steps = (core < total_tasks)
        ? ((total_tasks - core + n_aic - 1) / n_aic)
        : 0;
    if (steps <= 0) {
        return;
    }

    __gm__ int32_t* ws_core_base =
        reinterpret_cast<__gm__ int32_t*>(ws_gm)
        + static_cast<int64_t>(core) * 2 * GEMM_W8_SLOT_ELEMS;

    if ASCEND_IS_AIC {
        if (trans_b != 0) {
            run_w8a8_aic_loop<true>(
                x_gm, w_gm, ws_core_base, M, N, K, core, n_aic, n_tiles, steps);
        } else {
            run_w8a8_aic_loop<false>(
                x_gm, w_gm, ws_core_base, M, N, K, core, n_aic, n_tiles, steps);
        }
        return;
    }

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 96 * 1024);

    constexpr int32_t HALF_M = GEMM_W8_TM / 2;
    uint32_t off = 0;
    auto cI32 = W8GemmUbAlloc<int32_t>(ub, HALF_M * GEMM_W8_TN, off);
    auto cF32 = W8GemmUbAlloc<float>(ub, HALF_M * GEMM_W8_TN, off);
    auto outBf = W8GemmUbAlloc<bfloat16_t>(ub, HALF_M * GEMM_W8_TN, off);
    auto wScBf = W8GemmUbAlloc<bfloat16_t>(ub, GEMM_W8_TN, off);
    auto wScF32 = W8GemmUbAlloc<float>(ub, GEMM_W8_TN, off);
    auto xScF32 = W8GemmUbAlloc<float>(ub, HALF_M, off);

    AscendC::GlobalTensor<float> xScG, wScF32G;
    AscendC::GlobalTensor<bfloat16_t> wScBfG, outG;
    xScG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(x_sc_gm));
    wScF32G.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(w_sc_gm));
    wScBfG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(w_sc_gm));
    outG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out_gm));

    for (int32_t step = 0; step < steps; ++step) {
        int32_t tid = core + step * n_aic;
        int32_t mt = tid / n_tiles;
        int32_t nt = tid % n_tiles;
        int32_t m0 = mt * GEMM_W8_TM;
        int32_t n0 = nt * GEMM_W8_TN;
        int32_t cur_m = M - m0;
        if (cur_m > GEMM_W8_TM) {
            cur_m = GEMM_W8_TM;
        }
        int32_t cur_n = N - n0;
        if (cur_n > GEMM_W8_TN) {
            cur_n = GEMM_W8_TN;
        }
        int32_t n_pad16 = ((cur_n + 15) / 16) * 16;

        int32_t r_split = (cur_m + 1) / 2;
        int32_t r_beg = (lane == 0) ? 0 : r_split;
        int32_t r_end = (lane == 0) ? r_split : cur_m;
        int32_t r_cnt = r_end - r_beg;

        int32_t slot = step & 1;
        AscendC::GlobalTensor<int32_t> wsG;
        wsG.SetGlobalBuffer(ws_core_base + static_cast<int64_t>(slot) * GEMM_W8_SLOT_ELEMS);

        AscendC::CrossCoreWaitFlag(9);

        if (r_cnt > 0) {
            if (w_sc_is_bf16 != 0) {
                if ((cur_n & 15) == 0) {
                    AscendC::DataCopy(wScBf, wScBfG[n0], static_cast<uint32_t>(cur_n));
                } else {
                    AscendC::DataCopyExtParams cp{1, static_cast<uint32_t>(cur_n * 2), 0, 0, 0};
                    AscendC::DataCopyPadExtParams<bfloat16_t> pad{
                        true, 0, static_cast<uint8_t>(n_pad16 - cur_n), static_cast<bfloat16_t>(0.0f)};
                    AscendC::DataCopyPad(wScBf, wScBfG[n0], cp, pad);
                }
            } else {
                if ((cur_n & 7) == 0) {
                    AscendC::DataCopy(wScF32, wScF32G[n0], static_cast<uint32_t>(cur_n));
                } else {
                    int32_t n_pad8 = ((cur_n + 7) / 8) * 8;
                    AscendC::DataCopyExtParams cp{1, static_cast<uint32_t>(cur_n * 4), 0, 0, 0};
                    AscendC::DataCopyPadExtParams<float> pad{
                        true, 0, static_cast<uint8_t>(n_pad8 - cur_n), 0.0f};
                    AscendC::DataCopyPad(wScF32, wScF32G[n0], cp, pad);
                }
            }

            {
                int32_t r_pad8 = ((r_cnt + 7) / 8) * 8;
                AscendC::DataCopyExtParams cp{1, static_cast<uint32_t>(r_cnt * 4), 0, 0, 0};
                AscendC::DataCopyPadExtParams<float> pad{
                    true, 0, static_cast<uint8_t>(r_pad8 - r_cnt), 0.0f};
                AscendC::DataCopyPad(xScF32, xScG[m0 + r_beg], cp, pad);
            }

            if ((cur_n & 15) == 0) {
                AscendC::DataCopy(
                    cI32,
                    wsG[static_cast<int64_t>(r_beg) * cur_n],
                    static_cast<uint32_t>(r_cnt * cur_n));
            } else {
                for (int32_t ri = 0; ri < r_cnt; ++ri) {
                    AscendC::DataCopyExtParams cp{1, static_cast<uint32_t>(cur_n * 4), 0, 0, 0};
                    AscendC::DataCopyPadExtParams<int32_t> pad{
                        true, 0, static_cast<uint8_t>(n_pad16 - cur_n), 0};
                    AscendC::DataCopyPad(
                        cI32[ri * n_pad16],
                        wsG[static_cast<int64_t>(r_beg + ri) * cur_n],
                        cp,
                        pad);
                }
            }

            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

            if (w_sc_is_bf16 != 0) {
                AscendC::Cast(wScF32, wScBf, AscendC::RoundMode::CAST_NONE, n_pad16);
                AscendC::PipeBarrier<PIPE_V>();
            }

            int32_t row_stride = n_pad16;
            int32_t total_cast = r_cnt * row_stride;
            AscendC::Cast(cF32, cI32, AscendC::RoundMode::CAST_NONE, total_cast);
            AscendC::PipeBarrier<PIPE_V>();

            for (int32_t ri = 0; ri < r_cnt; ++ri) {
                float xs = xScF32.GetValue(ri);
                int32_t r_off = ri * row_stride;
                AscendC::Muls(cF32[r_off], cF32[r_off], xs, cur_n);
            }
            AscendC::PipeBarrier<PIPE_V>();
            for (int32_t ri = 0; ri < r_cnt; ++ri) {
                int32_t r_off = ri * row_stride;
                AscendC::Mul(cF32[r_off], cF32[r_off], wScF32, cur_n);
            }
            AscendC::PipeBarrier<PIPE_V>();

            AscendC::Cast(outBf, cF32, AscendC::RoundMode::CAST_RINT, total_cast);

            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            if (cur_n == N && (cur_n & 15) == 0) {
                AscendC::DataCopy(
                    outG[static_cast<int64_t>(m0 + r_beg) * N + n0],
                    outBf,
                    static_cast<uint32_t>(r_cnt * cur_n));
            } else if ((cur_n & 15) == 0 && (N & 15) == 0 && ((N - cur_n) / 16) < 65535) {
                AscendC::DataCopy(
                    outG[static_cast<int64_t>(m0 + r_beg) * N + n0],
                    outBf,
                    AscendC::DataCopyParams{
                        static_cast<uint16_t>(r_cnt),
                        static_cast<uint16_t>(cur_n / 16),
                        0,
                        static_cast<uint16_t>((N - cur_n) / 16)});
            } else {
                for (int32_t ri = 0; ri < r_cnt; ++ri) {
                    AscendC::DataCopyExtParams cp{1, static_cast<uint32_t>(cur_n * 2), 0, 0, 0};
                    AscendC::DataCopyPad(
                        outG[static_cast<int64_t>(m0 + r_beg + ri) * N + n0],
                        outBf[ri * row_stride],
                        cp);
                }
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        }

        AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(10);
    }
}
