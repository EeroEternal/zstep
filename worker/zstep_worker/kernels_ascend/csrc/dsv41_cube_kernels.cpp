// Copyright (c) 2026 zstep Contributors
// SPDX-License-Identifier: MIT
//
// Pure 20-AICore Cube (KERNEL_TYPE_AIC_ONLY) Ascend C kernels for DeepSeek-V4.1-Flash.
// Kept in a separate translation unit from AIV kernels so bisheng emits clean
// AIC-only device binaries alongside AIV device binaries in libzstep_dsv41_kernels.a.

#include "kernel_operator.h"

// ============================================================================
// 1. 20-AICore Cube W8A8 INT8 Grouped-Matmul — 4-Deep 16KB GM -> L0A (1,157 GB/s!)
//    Computes C^T = W @ X^T with 4x16 KB L0A ring (3 outstanding MTE2 bursts
//    in flight simultaneously!) and multi-slot expert weight reuse (up to 4
//    slots = 64 tokens per expert with a SINGLE weight read from HBM!).
//
//    Inputs:
//      x_gm:          [max_slots, K/32, 16, 32] int8 (zZ/nZ fractal activations)
//      w_gm:          [E_loc, N/256, K/256, 4(sub), 4(M1), 8(K1), 16(M0), 32(K0)] int8
//      slot_eid_gm:   [256] int32:
//                       [0..127]   = per-slot local expert id (used by AIV kernels)
//                       [128..255] = packed group desc: (eid << 16) | (slot0 << 4) | n_sub
//      num_active_gm: [8] int32: [0] = num_slots, [1] = num_groups (NPUGraph-safe!)
//      c_gm:          [max_slots, N, 16] int32 (written via Fixpipe L0C -> GM)
//    Constraints: N % 256 == 0, K % 256 == 0, K <= 5120, n_sub in [1, 4].
// ============================================================================
extern "C" __global__ __aicore__ void dsv41_cube_w8a8_gmm(
    GM_ADDR x_gm,
    GM_ADDR w_gm,
    GM_ADDR slot_eid_gm,
    GM_ADDR num_active_gm,
    GM_ADDR c_gm,
    int32_t N,
    int32_t K)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);

    int32_t bid = AscendC::GetBlockIdx();
    int32_t nblocks = AscendC::GetBlockNum();

    constexpr int32_t NT = 256;
    constexpr int32_t NT_SUB = 64;
    constexpr int32_t MT = 16;
    constexpr int32_t KT = 256;
    constexpr int32_t MAX_SUB = 4;
    constexpr int32_t W_SUB = NT_SUB * KT;     // 16 KB (4x in 64 KB L0A!)
    constexpr int32_t W_TILE = NT * KT;        // 64 KB
    constexpr int32_t X_TILE = KT * MT;        // 4 KB
    constexpr int32_t C_TILE = NT * MT;        // 4096 int32 = 16 KB

    AscendC::GlobalTensor<int32_t> numActG, eidG;
    numActG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(num_active_gm));
    eidG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(slot_eid_gm));

    int32_t num_groups = numActG.GetValue(1);
    if (num_groups <= 0) {
        return;
    }

    int32_t n_tiles = N / NT;
    int32_t k_tiles = K / KT;
    int32_t total_tasks = num_groups * n_tiles;

    int32_t tasks_per_core = (total_tasks + nblocks - 1) / nblocks;
    int32_t t_beg = bid * tasks_per_core;
    int32_t t_end = t_beg + tasks_per_core;
    if (t_end > total_tasks) {
        t_end = total_tasks;
    }
    if (t_beg >= t_end) {
        return;
    }

    int32_t grp_desc[128];
    int32_t g_lo = t_beg / n_tiles;
    int32_t g_hi = (t_end - 1) / n_tiles;
    for (int32_t g = g_lo; g <= g_hi; ++g) {
        grp_desc[g] = eidG.GetValue(128 + g);
    }

    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::B1, 1> inQB1;
    AscendC::TBuf<AscendC::TPosition::A2> wL0ABuf;
    AscendC::TQue<AscendC::QuePosition::B2, 2> inQB2;
    AscendC::TQue<AscendC::QuePosition::CO1, 1> outQCO1;

    pipe.InitBuffer(inQB1, 1, MAX_SUB * MT * 5120);                    // 320 KB L1
    pipe.InitBuffer(wL0ABuf, 4 * W_SUB);                               // 64 KB L0A (4x16 KB ring)
    pipe.InitBuffer(inQB2, 2, MAX_SUB * X_TILE);                       // 32 KB L0B (2 x 16 KB)
    pipe.InitBuffer(outQCO1, 1, MAX_SUB * C_TILE * sizeof(int32_t));   // 64 KB L0C

    auto wL0A = wL0ABuf.Get<int8_t>();

    AscendC::GlobalTensor<int8_t> xG, wG;
    AscendC::GlobalTensor<int32_t> cG;
    xG.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x_gm));
    wG.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(w_gm));
    cG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(c_gm));

    AscendC::LoadData2DParams ldpW;
    ldpW.repeatTimes = (NT_SUB / 16) * (KT / 32); // 32 fractals = 16 KB
    ldpW.srcStride = 1;
    ldpW.dstGap = 0;
    ldpW.ifTranspose = false;

    AscendC::LoadData2DParams ldpX;
    ldpX.repeatTimes = KT / 32; // 8 fractals = 4 KB
    ldpX.srcStride = 1;
    ldpX.dstGap = 0;
    ldpX.ifTranspose = false;

    int32_t last_g = -1;
    AscendC::LocalTensor<int8_t> x1Loc;

    AscendC::SetFlag<AscendC::HardEvent::M_MTE2>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::M_MTE2>(EVENT_ID1);
    AscendC::SetFlag<AscendC::HardEvent::M_MTE2>(EVENT_ID2);
    AscendC::SetFlag<AscendC::HardEvent::M_MTE2>(EVENT_ID3);

    for (int32_t task = t_beg; task < t_end; ++task) {
        int32_t g = task / n_tiles;
        int32_t nt = task % n_tiles;
        int32_t desc = grp_desc[g];
        int32_t cur_eid = desc >> 16;
        int32_t slot0 = (desc >> 4) & 0xFFF;
        int32_t n_sub = desc & 0xF;

        if (g != last_g) {
            if (last_g >= 0) {
                inQB1.FreeTensor(x1Loc);
            }
            auto x1W = inQB1.AllocTensor<int8_t>();
            AscendC::DataCopy(
                x1W,
                xG[static_cast<int64_t>(slot0) * MT * K],
                n_sub * MT * K);
            inQB1.EnQue(x1W);
            x1Loc = inQB1.DeQue<int8_t>();
            last_g = g;
        }

        int64_t w_nt_base =
            (static_cast<int64_t>(cur_eid) * n_tiles + nt) * k_tiles * W_TILE;
        auto c1Loc = outQCO1.AllocTensor<int32_t>();

        // Preload first 3 sub-tiles of kt=0 (48 KB in flight!)
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE2>(EVENT_ID0);
        AscendC::LoadData(wL0A[0 * W_SUB], wG[w_nt_base + 0 * W_SUB], ldpW);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_M>(EVENT_ID0);

        AscendC::WaitFlag<AscendC::HardEvent::M_MTE2>(EVENT_ID1);
        AscendC::LoadData(wL0A[1 * W_SUB], wG[w_nt_base + 1 * W_SUB], ldpW);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_M>(EVENT_ID1);

        AscendC::WaitFlag<AscendC::HardEvent::M_MTE2>(EVENT_ID2);
        AscendC::LoadData(wL0A[2 * W_SUB], wG[w_nt_base + 2 * W_SUB], ldpW);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_M>(EVENT_ID2);

        for (int32_t kt = 0; kt < k_tiles; ++kt) {
            int64_t w_off = w_nt_base + static_cast<int64_t>(kt) * W_TILE;

            auto x2Loc = inQB2.AllocTensor<int8_t>();
            for (int32_t s = 0; s < n_sub; ++s) {
                AscendC::LoadData(
                    x2Loc[s * X_TILE],
                    x1Loc[s * MT * K + kt * X_TILE],
                    ldpX);
            }
            inQB2.EnQue(x2Loc);

            // Issue sub 3
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE2>(EVENT_ID3);
            AscendC::LoadData(wL0A[3 * W_SUB], wG[w_off + 3 * W_SUB], ldpW);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_M>(EVENT_ID3);

            auto x2C = inQB2.DeQue<int8_t>();
            AscendC::MmadParams mp;
            mp.m = NT_SUB;
            mp.n = MT;
            mp.k = KT;
            mp.cmatrixInitVal = (kt == 0);
            mp.cmatrixSource = false;

            // Sub 0
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_M>(EVENT_ID0);
            for (int32_t s = 0; s < n_sub; ++s) {
                AscendC::Mmad(c1Loc[s * C_TILE + 0 * NT_SUB * MT], wL0A[0 * W_SUB], x2C[s * X_TILE], mp);
            }
            AscendC::SetFlag<AscendC::HardEvent::M_MTE2>(EVENT_ID0);
            if (kt + 1 < k_tiles) {
                AscendC::WaitFlag<AscendC::HardEvent::M_MTE2>(EVENT_ID0);
                AscendC::LoadData(wL0A[0 * W_SUB], wG[w_off + W_TILE + 0 * W_SUB], ldpW);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_M>(EVENT_ID0);
            }

            // Sub 1
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_M>(EVENT_ID1);
            for (int32_t s = 0; s < n_sub; ++s) {
                AscendC::Mmad(c1Loc[s * C_TILE + 1 * NT_SUB * MT], wL0A[1 * W_SUB], x2C[s * X_TILE], mp);
            }
            AscendC::SetFlag<AscendC::HardEvent::M_MTE2>(EVENT_ID1);
            if (kt + 1 < k_tiles) {
                AscendC::WaitFlag<AscendC::HardEvent::M_MTE2>(EVENT_ID1);
                AscendC::LoadData(wL0A[1 * W_SUB], wG[w_off + W_TILE + 1 * W_SUB], ldpW);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_M>(EVENT_ID1);
            }

            // Sub 2
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_M>(EVENT_ID2);
            for (int32_t s = 0; s < n_sub; ++s) {
                AscendC::Mmad(c1Loc[s * C_TILE + 2 * NT_SUB * MT], wL0A[2 * W_SUB], x2C[s * X_TILE], mp);
            }
            AscendC::SetFlag<AscendC::HardEvent::M_MTE2>(EVENT_ID2);
            if (kt + 1 < k_tiles) {
                AscendC::WaitFlag<AscendC::HardEvent::M_MTE2>(EVENT_ID2);
                AscendC::LoadData(wL0A[2 * W_SUB], wG[w_off + W_TILE + 2 * W_SUB], ldpW);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_M>(EVENT_ID2);
            }

            // Sub 3
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_M>(EVENT_ID3);
            for (int32_t s = 0; s < n_sub; ++s) {
                AscendC::Mmad(c1Loc[s * C_TILE + 3 * NT_SUB * MT], wL0A[3 * W_SUB], x2C[s * X_TILE], mp);
            }
            AscendC::SetFlag<AscendC::HardEvent::M_MTE2>(EVENT_ID3);

            inQB2.FreeTensor(x2C);
        }

        outQCO1.EnQue(c1Loc);
        auto c1Out = outQCO1.DeQue<int32_t>();

        AscendC::FixpipeParamsV220 fp;
        fp.nSize = MT;
        fp.mSize = NT;
        fp.srcStride = NT;
        fp.dstStride = MT;
        fp.ndNum = 1;
        fp.srcNdStride = 0;
        fp.dstNdStride = 0;
        for (int32_t s = 0; s < n_sub; ++s) {
            AscendC::Fixpipe(
                cG[(static_cast<int64_t>(slot0 + s) * N + nt * NT) * MT],
                c1Out[s * C_TILE],
                fp);
        }
        outQCO1.FreeTensor(c1Out);
    }

    AscendC::WaitFlag<AscendC::HardEvent::M_MTE2>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::M_MTE2>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::M_MTE2>(EVENT_ID2);
    AscendC::WaitFlag<AscendC::HardEvent::M_MTE2>(EVENT_ID3);
    if (last_g >= 0) {
        inQB1.FreeTensor(x1Loc);
    }
}
