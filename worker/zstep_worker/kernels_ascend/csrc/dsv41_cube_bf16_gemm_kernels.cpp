// Copyright (c) 2026 zstep Contributors
// SPDX-License-Identifier: MIT
//
// Self-contained pure-AIC (KERNEL_TYPE_AIC_ONLY) BF16 dense GEMM / Batched MatMul
// for Huawei Ascend 910C (dav-2201). Replaces `torch.mm` / `torch.matmul` / `torch.bmm`
// (`aclnnMm` / `aclnnBmm`) with zero `aclnn` / `torch_npu` dependency.

#define ASCENDC_CUBE_ONLY
#include "kernel_operator.h"
#include "lib/matmul_intf.h"

namespace {

constexpr int32_t GEMM_BF16_TM = 128;
constexpr int32_t GEMM_BF16_TN = 128;

template <bool TransB, typename OutT>
__aicore__ inline void run_bf16_gemm_impl(
    GM_ADDR a_gm,
    GM_ADDR b_gm,
    GM_ADDR c_gm,
    int32_t batch,
    int32_t M,
    int32_t N,
    int32_t K)
{
    using MatA = AscendC::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, bfloat16_t>;
    using MatB = AscendC::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, bfloat16_t, TransB>;
    using MatC = AscendC::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, OutT>;

    static constexpr MatmulShapeParams mmShape{
        GEMM_BF16_TM, GEMM_BF16_TN, 32768, 128, 128, 64};
    static constexpr auto mmCfg = GetMMConfig<MatmulConfigMode::CONFIG_MDL>(mmShape);
    static constexpr auto mmTiling = AscendC::GetMatmulApiTiling<MatA, MatB, MatC, MatC>(mmCfg);

    AscendC::TPipe pipe;
    AscendC::Matmul<MatA, MatB, MatC, MatC, mmTiling> mm;
    REGIST_MATMUL_OBJ(
        &pipe,
        static_cast<GM_ADDR>(nullptr),
        mm,
        static_cast<TCubeTiling*>(nullptr));

    int32_t bid = static_cast<int32_t>(AscendC::GetBlockIdx());
    int32_t nblocks = static_cast<int32_t>(AscendC::GetBlockNum());

    int32_t m_tiles = (M + GEMM_BF16_TM - 1) / GEMM_BF16_TM;
    int32_t n_tiles = (N + GEMM_BF16_TN - 1) / GEMM_BF16_TN;
    int32_t mn_tiles = m_tiles * n_tiles;
    int32_t total_tasks = batch * mn_tiles;
    if (bid >= total_tasks) {
        return;
    }

    AscendC::GlobalTensor<bfloat16_t> aG, bG;
    AscendC::GlobalTensor<OutT> cG;
    aG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(a_gm));
    bG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(b_gm));
    cG.SetGlobalBuffer(reinterpret_cast<__gm__ OutT*>(c_gm));

    int64_t a_stride = static_cast<int64_t>(M) * K;
    int64_t b_stride = static_cast<int64_t>(K) * N;
    int64_t c_stride = static_cast<int64_t>(M) * N;

    for (int32_t tid = bid; tid < total_tasks; tid += nblocks) {
        int32_t b_idx = tid / mn_tiles;
        int32_t rem = tid % mn_tiles;
        int32_t mt = rem / n_tiles;
        int32_t nt = rem % n_tiles;

        int32_t m0 = mt * GEMM_BF16_TM;
        int32_t n0 = nt * GEMM_BF16_TN;
        int32_t cur_m = M - m0;
        if (cur_m > GEMM_BF16_TM) {
            cur_m = GEMM_BF16_TM;
        }
        int32_t cur_n = N - n0;
        if (cur_n > GEMM_BF16_TN) {
            cur_n = GEMM_BF16_TN;
        }

        int64_t a_off = static_cast<int64_t>(b_idx) * a_stride + static_cast<int64_t>(m0) * K;
        int64_t b_off = static_cast<int64_t>(b_idx) * b_stride
            + (TransB ? static_cast<int64_t>(n0) * K : static_cast<int64_t>(n0));
        int64_t c_off = static_cast<int64_t>(b_idx) * c_stride
            + static_cast<int64_t>(m0) * N + n0;

        mm.SetOrgShape(M, N, K);
        mm.SetTail(cur_m, cur_n, K);
        mm.SetTensorA(aG[a_off], false);
        mm.SetTensorB(bG[b_off], TransB);
        mm.IterateAll(cG[c_off]);
        mm.End();
    }
}

} // namespace

// ============================================================================
// Standalone Pure-AIC BF16 Dense GEMM / Batched MatMul
//   A: [batch, M, K] bf16 ND
//   B: [batch, K, N] (trans_b=0) or [batch, N, K] (trans_b=1) bf16 ND
//   C: [batch, M, N] bf16 (out_f32=0) or fp32 (out_f32=1) ND
// ============================================================================
extern "C" __global__ __aicore__ void dsv41_cube_bf16_gemm(
    GM_ADDR a_gm,
    GM_ADDR b_gm,
    GM_ADDR c_gm,
    int32_t batch,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t trans_b,
    int32_t out_f32)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if (batch <= 0 || M <= 0 || N <= 0 || K <= 0) {
        return;
    }
    if (out_f32 != 0) {
        if (trans_b != 0) {
            run_bf16_gemm_impl<true, float>(a_gm, b_gm, c_gm, batch, M, N, K);
        } else {
            run_bf16_gemm_impl<false, float>(a_gm, b_gm, c_gm, batch, M, N, K);
        }
    } else {
        if (trans_b != 0) {
            run_bf16_gemm_impl<true, bfloat16_t>(a_gm, b_gm, c_gm, batch, M, N, K);
        } else {
            run_bf16_gemm_impl<false, bfloat16_t>(a_gm, b_gm, c_gm, batch, M, N, K);
        }
    }
}
