// Copyright (c) 2026 zstep Contributors
// SPDX-License-Identifier: MIT
//
// Single-Kernel Mix (20 AIC + 40 AIV, KERNEL_TYPE_MIX_AIC_1_2) Fused W8A8 MoE
// for Qwen4-35B-A3B on Huawei Ascend 910C (Atlas A3).
//
// Fuses the entire Qwen4 routed + shared MoE + optional HCCS P2P AllReduce
// into ONE kernel launch per layer (supports TP/EP in {2, 4, 8, 16}, E_loc <= 128,
// H=2048, I=512, top_k=8, unclamped exact SwiGLU):
//   AIV Stage 1: dynamic INT8 quant mx -> route_scan (E_loc<=128) -> route_assign
//                -> route_scatter -> gather_a_zz
//   AIC Stage 2: 4-deep direct GM->L0A Cube W8A8 GMM13 (N=2*I=1024, K=H=2048)
//   AIV Stage 3: fused dequant + unclamped SwiGLU + dynamic INT8 quant + a2_zz pack
//   AIC Stage 4: 4-deep direct GM->L0A Cube W8A8 GMM2  (N=H=2048, K=I=512)
//   AIV Stage 5: dequant_reduce + fused (+ shared_partial * shared_gate)
//                + optional in-kernel 40-core HCCS P2P AllReduce BF16

#include "kernel_operator.h"

namespace {

constexpr int64_t Q4_MIX_P2P_FLAG_SLOT_BYTES = 2048;
constexpr int64_t Q4_MIX_P2P_DATA_BASE_OFF   = 8192;
constexpr int64_t Q4_MIX_P2P_DATA_SLOT_BYTES = 8 * 1024 * 1024;
constexpr int32_t Q4_MIX_MAX_E_LOC           = 128;
constexpr int32_t Q4_MIX_MAX_SLOTS           = 768;
constexpr int32_t Q4_MIX_MAX_PER_EXP         = 1024;

template <typename T>
__aicore__ inline AscendC::LocalTensor<T> Q4MixUbAlloc(
    AscendC::TBuf<AscendC::TPosition::VECCALC>& ub,
    uint32_t count,
    uint32_t& byteOff)
{
    uint32_t bytes = ((count * static_cast<uint32_t>(sizeof(T)) + 31U) & ~31U);
    auto t = ub.Get<T>()[byteOff / static_cast<uint32_t>(sizeof(T))];
    byteOff += bytes;
    return t;
}

__aicore__ inline int64_t q4_mix_p2p_load_i64_mte2(
    GM_ADDR addr,
    AscendC::LocalTensor<int64_t>& tmpUb)
{
    AscendC::GlobalTensor<int64_t> g;
    g.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(addr));
    AscendC::DataCopy(tmpUb, g, 4);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID7);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID7);
    int64_t val = tmpUb.GetValue(0);
    AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID7);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID7);
    return val;
}

template <int32_t KT>
__aicore__ inline void q4_mix_cube_w8a8_gmm_pass(
    int32_t bid,
    int32_t nblocks,
    int32_t g_beg,
    int32_t g_end,
    const int32_t* grp_desc,
    GM_ADDR x_gm,
    GM_ADDR w_gm,
    GM_ADDR c_gm,
    int32_t N,
    int32_t K,
    AscendC::TQue<AscendC::QuePosition::B1, 1>& inQB1,
    AscendC::LocalTensor<int8_t>& wL0A,
    AscendC::TQue<AscendC::QuePosition::B2, 2>& inQB2,
    AscendC::TQue<AscendC::QuePosition::CO1, 1>& outQCO1)
{
    int32_t n_grp = g_end - g_beg;
    if (n_grp <= 0) {
        return;
    }
    constexpr int32_t NT = 256;
    constexpr int32_t NT_SUB = 64;
    constexpr int32_t MT = 16;
    constexpr int32_t W_SUB = NT_SUB * KT;   // 16 KB (KT=256) or 8 KB (KT=128)
    constexpr int32_t W_TILE = NT * KT;      // 64 KB (KT=256) or 32 KB (KT=128)
    constexpr int32_t X_TILE = KT * MT;      // 4 KB (KT=256) or 2 KB (KT=128)
    constexpr int32_t C_TILE = NT * MT;      // 4096 int32 = 16 KB

    int32_t n_tiles = N / NT;
    int32_t k_tiles = K / KT;
    int32_t total_tasks = n_grp * n_tiles;

    int32_t tasks_per_core = (total_tasks + nblocks - 1) / nblocks;
    int32_t t_beg = bid * tasks_per_core;
    int32_t t_end = t_beg + tasks_per_core;
    if (t_end > total_tasks) {
        t_end = total_tasks;
    }
    if (t_beg >= t_end) {
        return;
    }

    AscendC::GlobalTensor<int8_t> xG, wG;
    AscendC::GlobalTensor<int32_t> cG;
    xG.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x_gm));
    wG.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(w_gm));
    cG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(c_gm));

    AscendC::LoadData2DParams ldpW;
    ldpW.repeatTimes = (NT_SUB / 16) * (KT / 32);
    ldpW.srcStride = 1;
    ldpW.dstGap = 0;
    ldpW.ifTranspose = false;

    AscendC::LoadData2DParams ldpX;
    ldpX.repeatTimes = KT / 32;
    ldpX.srcStride = 1;
    ldpX.dstGap = 0;
    ldpX.ifTranspose = false;

    int32_t last_g = -1;
    AscendC::LocalTensor<int8_t> x1Loc;

    for (int32_t task = t_beg; task < t_end; ++task) {
        int32_t g = g_beg + (task / n_tiles);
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

            AscendC::WaitFlag<AscendC::HardEvent::MTE2_M>(EVENT_ID0);
            for (int32_t s = 0; s < n_sub; ++s) {
                AscendC::Mmad(
                    c1Loc[s * C_TILE + 0 * NT_SUB * MT],
                    wL0A[0 * W_SUB],
                    x2C[s * X_TILE],
                    mp);
            }
            AscendC::SetFlag<AscendC::HardEvent::M_MTE2>(EVENT_ID0);
            if (kt + 1 < k_tiles) {
                AscendC::WaitFlag<AscendC::HardEvent::M_MTE2>(EVENT_ID0);
                AscendC::LoadData(wL0A[0 * W_SUB], wG[w_off + W_TILE + 0 * W_SUB], ldpW);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_M>(EVENT_ID0);
            }

            AscendC::WaitFlag<AscendC::HardEvent::MTE2_M>(EVENT_ID1);
            for (int32_t s = 0; s < n_sub; ++s) {
                AscendC::Mmad(
                    c1Loc[s * C_TILE + 1 * NT_SUB * MT],
                    wL0A[1 * W_SUB],
                    x2C[s * X_TILE],
                    mp);
            }
            AscendC::SetFlag<AscendC::HardEvent::M_MTE2>(EVENT_ID1);
            if (kt + 1 < k_tiles) {
                AscendC::WaitFlag<AscendC::HardEvent::M_MTE2>(EVENT_ID1);
                AscendC::LoadData(wL0A[1 * W_SUB], wG[w_off + W_TILE + 1 * W_SUB], ldpW);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_M>(EVENT_ID1);
            }

            AscendC::WaitFlag<AscendC::HardEvent::MTE2_M>(EVENT_ID2);
            for (int32_t s = 0; s < n_sub; ++s) {
                AscendC::Mmad(
                    c1Loc[s * C_TILE + 2 * NT_SUB * MT],
                    wL0A[2 * W_SUB],
                    x2C[s * X_TILE],
                    mp);
            }
            AscendC::SetFlag<AscendC::HardEvent::M_MTE2>(EVENT_ID2);
            if (kt + 1 < k_tiles) {
                AscendC::WaitFlag<AscendC::HardEvent::M_MTE2>(EVENT_ID2);
                AscendC::LoadData(wL0A[2 * W_SUB], wG[w_off + W_TILE + 2 * W_SUB], ldpW);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_M>(EVENT_ID2);
            }

            AscendC::WaitFlag<AscendC::HardEvent::MTE2_M>(EVENT_ID3);
            for (int32_t s = 0; s < n_sub; ++s) {
                AscendC::Mmad(
                    c1Loc[s * C_TILE + 3 * NT_SUB * MT],
                    wL0A[3 * W_SUB],
                    x2C[s * X_TILE],
                    mp);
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

    if (last_g >= 0) {
        inQB1.FreeTensor(x1Loc);
    }
}

}  // namespace

extern "C" __global__ __aicore__ void qwen4_mix_w8a8_moe(
    GM_ADDR x_gm,
    GM_ADDR topk_ids_gm,
    GM_ADDR topk_w_gm,
    GM_ADDR shared_partial_gm,
    GM_ADDR shared_gate_gm,
    GM_ADDR w13_nz_gm,
    GM_ADDR w13_sc_gm,
    GM_ADDR w2_nz_gm,
    GM_ADDR w2_sc_gm,
    GM_ADDR peer_ptrs_gm,
    GM_ADDR epoch_gm,
    GM_ADDR x_i8_gm,
    GM_ADDR x_sc_gm,
    GM_ADDR slot_eid_gm,
    GM_ADDR slot_cnt_gm,
    GM_ADDR slot_tok_gm,
    GM_ADDR slot_xsc_gm,
    GM_ADDR tok_map_gm,
    GM_ADDR num_act_gm,
    GM_ADDR route_ws_gm,
    GM_ADDR a13_zz_gm,
    GM_ADDR c13_i32_gm,
    GM_ADDR a2_zz_gm,
    GM_ADDR a2_sc_gm,
    GM_ADDR c2_i32_gm,
    GM_ADDR y_local_gm,
    GM_ADDR moe_out_gm,
    int32_t T,
    int32_t H,
    int32_t I,
    int32_t rank,
    int32_t world_size,
    int32_t e_lo,
    int32_t E_loc,
    int32_t top_k,
    int32_t max_slots,
    int32_t has_shared,
    int32_t do_p2p_ar)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);

    // ========================================================================
    // AIC PATH (20 Cube Cores): Overlapped 2-Half GMM13 + GMM2
    // ========================================================================
    if ASCEND_IS_AIC {
        int32_t bid = AscendC::GetBlockIdx();
        int32_t nblocks = AscendC::GetBlockNum();

        constexpr int32_t NT = 256;
        constexpr int32_t NT_SUB = 64;
        constexpr int32_t MT = 16;
        constexpr int32_t KT = 256;
        constexpr int32_t MAX_SUB = 4;
        constexpr int32_t W_SUB = NT_SUB * KT;
        constexpr int32_t X_TILE = KT * MT;
        constexpr int32_t C_TILE = NT * MT;

        AscendC::TPipe pipe;
        AscendC::TQue<AscendC::QuePosition::B1, 1> inQB1;
        AscendC::TBuf<AscendC::TPosition::A2> wL0ABuf;
        AscendC::TQue<AscendC::QuePosition::B2, 2> inQB2;
        AscendC::TQue<AscendC::QuePosition::CO1, 1> outQCO1;

        pipe.InitBuffer(inQB1, 1, MAX_SUB * MT * 2560);
        pipe.InitBuffer(wL0ABuf, 4 * W_SUB);
        pipe.InitBuffer(inQB2, 2, MAX_SUB * X_TILE);
        pipe.InitBuffer(outQCO1, 1, MAX_SUB * C_TILE * sizeof(int32_t));
        auto wL0A = wL0ABuf.Get<int8_t>();

        AscendC::SetFlag<AscendC::HardEvent::M_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE2>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE2>(EVENT_ID2);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE2>(EVENT_ID3);

        // Barrier 1: Wait for AIV Stage 1 (quant + route + gather_a_zz)
        AscendC::SyncAll<false>();

        AscendC::GlobalTensor<int32_t> numActG, eidG;
        numActG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(num_act_gm));
        eidG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(slot_eid_gm));
        AscendC::DataCacheCleanAndInvalid<
            int32_t,
            AscendC::CacheLine::SINGLE_CACHE_LINE,
            AscendC::DcciDst::CACHELINE_OUT>(numActG);
        int32_t num_groups = numActG.GetValue(1);
        if (num_groups > Q4_MIX_MAX_SLOTS) num_groups = Q4_MIX_MAX_SLOTS;
        int32_t grp_desc[Q4_MIX_MAX_SLOTS];
        for (int32_t g = 0; g < num_groups; g += 16) {
            AscendC::DataCacheCleanAndInvalid<
                int32_t,
                AscendC::CacheLine::SINGLE_CACHE_LINE,
                AscendC::DcciDst::CACHELINE_OUT>(eidG[Q4_MIX_MAX_SLOTS + g]);
        }
        for (int32_t g = 0; g < num_groups; ++g) {
            grp_desc[g] = eidG.GetValue(Q4_MIX_MAX_SLOTS + g);
        }

        int32_t g_mid = (num_groups >= 10) ? (num_groups / 2) : 0;

        // Barrier 2: AIC GMM13[0..g_mid)
        q4_mix_cube_w8a8_gmm_pass<256>(
            bid, nblocks, 0, g_mid, grp_desc,
            a13_zz_gm, w13_nz_gm, c13_i32_gm,
            2 * I, H,
            inQB1, wL0A, inQB2, outQCO1);
        AscendC::SyncAll<false>();

        // Barrier 3: AIC GMM13[g_mid..num_groups) || AIV SwiGLU[0..s_mid)
        q4_mix_cube_w8a8_gmm_pass<256>(
            bid, nblocks, g_mid, num_groups, grp_desc,
            a13_zz_gm, w13_nz_gm, c13_i32_gm,
            2 * I, H,
            inQB1, wL0A, inQB2, outQCO1);
        AscendC::SyncAll<false>();

        // Barrier 4: AIC GMM2[0..g_mid) || AIV SwiGLU[s_mid..num_active)
        if ((I & 255) == 0) {
            q4_mix_cube_w8a8_gmm_pass<256>(
                bid, nblocks, 0, g_mid, grp_desc,
                a2_zz_gm, w2_nz_gm, c2_i32_gm,
                H, I,
                inQB1, wL0A, inQB2, outQCO1);
        } else {
            q4_mix_cube_w8a8_gmm_pass<128>(
                bid, nblocks, 0, g_mid, grp_desc,
                a2_zz_gm, w2_nz_gm, c2_i32_gm,
                H, I,
                inQB1, wL0A, inQB2, outQCO1);
        }
        AscendC::SyncAll<false>();

        // Barrier 5: AIC GMM2[g_mid..num_groups) || AIV Dequant5a1[0..s_mid)
        if ((I & 255) == 0) {
            q4_mix_cube_w8a8_gmm_pass<256>(
                bid, nblocks, g_mid, num_groups, grp_desc,
                a2_zz_gm, w2_nz_gm, c2_i32_gm,
                H, I,
                inQB1, wL0A, inQB2, outQCO1);
        } else {
            q4_mix_cube_w8a8_gmm_pass<128>(
                bid, nblocks, g_mid, num_groups, grp_desc,
                a2_zz_gm, w2_nz_gm, c2_i32_gm,
                H, I,
                inQB1, wL0A, inQB2, outQCO1);
        }
        AscendC::SyncAll<false>();

        AscendC::WaitFlag<AscendC::HardEvent::M_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE2>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE2>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE2>(EVENT_ID3);
        return;
    }

    // ========================================================================
    // AIV PATH (40 Vector Cores): Stages 1 -> 3 -> 5
    // ========================================================================
    if ASCEND_IS_AIV {
        int32_t v_id = AscendC::GetBlockIdx();
        int32_t v_num = AscendC::GetBlockNum() * AscendC::GetTaskRatio();

        AscendC::TPipe pipe;
        AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
        pipe.InitBuffer(ub, 176 * 1024);

        // --------------------------------------------------------------------
        // Stage 1a: Dynamic per-token INT8 quant mx [T, H] -> x_i8 [T, H], x_sc [T]
        // --------------------------------------------------------------------
        {
            uint32_t off = 0;
            auto xBf16 = Q4MixUbAlloc<bfloat16_t>(ub, H, off);
            auto xFp32 = Q4MixUbAlloc<float>(ub, H, off);
            auto absFp32 = Q4MixUbAlloc<float>(ub, H, off);
            auto workFp32 = Q4MixUbAlloc<float>(ub, H, off);
            auto qHalf = Q4MixUbAlloc<half>(ub, H, off);
            auto qI8 = Q4MixUbAlloc<int8_t>(ub, H, off);
            auto maxBuf = Q4MixUbAlloc<float>(ub, 8, off);
            auto scOne = Q4MixUbAlloc<float>(ub, 8, off);

            AscendC::GlobalTensor<bfloat16_t> xG;
            AscendC::GlobalTensor<int8_t> xi8G;
            AscendC::GlobalTensor<float> xscG;
            xG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(x_gm));
            xi8G.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x_i8_gm));
            xscG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(x_sc_gm));

            AscendC::DataCopyExtParams cp1f32{1, 4u, 0, 0, 0};

            for (int32_t t = v_id; t < T; t += v_num) {
                AscendC::DataCopy(xBf16, xG[static_cast<int64_t>(t) * H], H);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

                AscendC::Cast(xFp32, xBf16, AscendC::RoundMode::CAST_NONE, H);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Abs(absFp32, xFp32, H);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::ReduceMax<float>(maxBuf, absFp32, workFp32, H, false);
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

                float amax = maxBuf.GetValue(0);
                if (amax < 1.0e-8f) amax = 1.0e-8f;
                float sc = amax / 127.0f;
                float inv_sc = 127.0f / amax;

                AscendC::Muls(xFp32, xFp32, inv_sc, H);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mins(xFp32, xFp32, 127.0f, H);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Maxs(xFp32, xFp32, -127.0f, H);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(qHalf, xFp32, AscendC::RoundMode::CAST_RINT, H);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(qI8, qHalf, AscendC::RoundMode::CAST_RINT, H);

                scOne.SetValue(0, sc);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID1);

                AscendC::DataCopy(xi8G[static_cast<int64_t>(t) * H], qI8, H);
                AscendC::DataCopyPad(xscG[t], scOne, cp1f32);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID1);
            }
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::SyncAll<true>();

        // --------------------------------------------------------------------
        // Stage 1b: route_scan (init tok_map=-1 + scan local experts le in 0..E_loc)
        // --------------------------------------------------------------------
        {
            constexpr int32_t CHUNK_T = 256;
            constexpr int32_t MAP_STRIDE = 16;
            uint32_t off = 0;
            auto idsChunk = Q4MixUbAlloc<int32_t>(ub, CHUNK_T * MAP_STRIDE, off);
            auto negRow = Q4MixUbAlloc<int32_t>(ub, CHUNK_T * MAP_STRIDE, off);
            auto tokOut = Q4MixUbAlloc<int32_t>(ub, Q4_MIX_MAX_PER_EXP, off);
            auto cntBuf = Q4MixUbAlloc<int32_t>(ub, 8, off);

            AscendC::GlobalTensor<int32_t> idsG, tokMapG, wsG;
            idsG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(topk_ids_gm));
            tokMapG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(tok_map_gm));
            wsG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(route_ws_gm));

            AscendC::Duplicate(negRow, static_cast<int32_t>(-1), CHUNK_T * MAP_STRIDE);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);

            int32_t t_per = (T + v_num - 1) / v_num;
            int32_t tb = v_id * t_per;
            int32_t te = tb + t_per;
            if (te > T) te = T;
            for (int32_t t0 = tb; t0 < te; t0 += CHUNK_T) {
                int32_t nt = te - t0;
                if (nt > CHUNK_T) nt = CHUNK_T;
                AscendC::DataCopy(
                    tokMapG[static_cast<int64_t>(t0) * MAP_STRIDE], negRow, nt * MAP_STRIDE);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);

            // Load all topk_ids once if T <= CHUNK_T (common fast path!)
            AscendC::DataCopyExtParams cp1i32{1, 4u, 0, 0, 0};
            AscendC::DataCopyPadExtParams<int32_t> padI32{false, 0, 0, 0};
            if (T <= CHUNK_T) {
                AscendC::DataCopyExtParams cpIds{
                    1, static_cast<uint32_t>(T * top_k * 4), 0, 0, 0};
                AscendC::DataCopyPad(idsChunk, idsG[0], cpIds, padI32);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
                for (int32_t le = v_id; le < E_loc; le += v_num) {
                    int32_t target_ge = e_lo + le;
                    int32_t cnt = 0;
                    for (int32_t t = 0; t < T; ++t) {
                        int32_t base = t * top_k;
                        for (int32_t k = 0; k < top_k; ++k) {
                            if (idsChunk.GetValue(base + k) == target_ge) {
                                if (cnt < Q4_MIX_MAX_PER_EXP) {
                                    tokOut.SetValue(cnt, (t << 4) | k);
                                    cnt += 1;
                                }
                            }
                        }
                    }
                    cntBuf.SetValue(0, cnt);
                    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID1);
                    AscendC::DataCopyPad(wsG[le], cntBuf, cp1i32);
                    if (cnt > 0) {
                        int32_t n_al = (cnt + 7) & ~7;
                        AscendC::DataCopy(
                            wsG[256 + static_cast<int64_t>(le) * Q4_MIX_MAX_PER_EXP],
                            tokOut,
                            n_al);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID1);
                }
            } else {
                for (int32_t le = v_id; le < E_loc; le += v_num) {
                    int32_t target_ge = e_lo + le;
                    int32_t cnt = 0;
                    for (int32_t t0 = 0; t0 < T; t0 += CHUNK_T) {
                        int32_t nt = T - t0;
                        if (nt > CHUNK_T) nt = CHUNK_T;
                        AscendC::DataCopyExtParams cpIds{
                            1, static_cast<uint32_t>(nt * top_k * 4), 0, 0, 0};
                        AscendC::DataCopyPad(
                            idsChunk, idsG[static_cast<int64_t>(t0) * top_k], cpIds, padI32);
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
                        for (int32_t i = 0; i < nt; ++i) {
                            int32_t base = i * top_k;
                            for (int32_t k = 0; k < top_k; ++k) {
                                if (idsChunk.GetValue(base + k) == target_ge) {
                                    if (cnt < Q4_MIX_MAX_PER_EXP) {
                                        tokOut.SetValue(cnt, ((t0 + i) << 4) | k);
                                        cnt += 1;
                                    }
                                }
                            }
                        }
                        AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
                        AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
                    }
                    cntBuf.SetValue(0, cnt);
                    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID1);
                    AscendC::DataCopyPad(wsG[le], cntBuf, cp1i32);
                    if (cnt > 0) {
                        int32_t n_al = (cnt + 7) & ~7;
                        AscendC::DataCopy(
                            wsG[256 + static_cast<int64_t>(le) * Q4_MIX_MAX_PER_EXP],
                            tokOut,
                            n_al);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID1);
                }
            }
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::SyncAll<true>();

        // --------------------------------------------------------------------
        // Stage 1c: route_assign (v_id == 0, supports E_loc <= 128, max_slots <= 256)
        // --------------------------------------------------------------------
        if (v_id == 0) {
            uint32_t off = 0;
            auto expCntBuf = Q4MixUbAlloc<int32_t>(ub, Q4_MIX_MAX_E_LOC, off);
            auto expBaseBuf = Q4MixUbAlloc<int32_t>(ub, Q4_MIX_MAX_E_LOC, off);
            auto slotEidBuf = Q4MixUbAlloc<int32_t>(ub, 2 * Q4_MIX_MAX_SLOTS, off);
            auto slotCntBuf = Q4MixUbAlloc<int32_t>(ub, Q4_MIX_MAX_SLOTS, off);
            auto numActBuf = Q4MixUbAlloc<int32_t>(ub, 8, off);

            AscendC::GlobalTensor<int32_t> wsG, slotEidG, slotCntG, numActG;
            wsG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(route_ws_gm));
            slotEidG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(slot_eid_gm));
            slotCntG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(slot_cnt_gm));
            numActG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(num_act_gm));

            AscendC::DataCopy(expCntBuf, wsG[0], Q4_MIX_MAX_E_LOC);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);

            int32_t cap_slots = (max_slots < Q4_MIX_MAX_SLOTS) ? max_slots : Q4_MIX_MAX_SLOTS;
            int32_t num_slots = 0;
            int32_t num_groups = 0;

            for (int32_t le = 0; le < E_loc; ++le) {
                int32_t cnt = expCntBuf.GetValue(le);
                if (cnt <= 0) {
                    expBaseBuf.SetValue(le, -1);
                    continue;
                }
                int32_t n_sl = (cnt + 15) >> 4;
                if (num_slots + n_sl > cap_slots) {
                    n_sl = cap_slots - num_slots;
                }
                if (n_sl <= 0) {
                    expBaseBuf.SetValue(le, -1);
                    continue;
                }
                expBaseBuf.SetValue(le, (num_slots << 8) | n_sl);
                for (int32_t s = 0; s < n_sl; ++s) {
                    int32_t rem_tok = cnt - s * 16;
                    if (rem_tok > 16) rem_tok = 16;
                    slotEidBuf.SetValue(num_slots + s, le);
                    slotCntBuf.SetValue(num_slots + s, rem_tok);
                }
                int32_t rem_sl = n_sl;
                int32_t sb = num_slots;
                while (rem_sl > 0 && num_groups < Q4_MIX_MAX_SLOTS) {
                    int32_t take = (rem_sl > 4) ? 4 : rem_sl;
                    slotEidBuf.SetValue(
                        Q4_MIX_MAX_SLOTS + num_groups,
                        (le << 16) | (sb << 4) | take);
                    num_groups += 1;
                    sb += take;
                    rem_sl -= take;
                }
                num_slots += n_sl;
            }

            numActBuf.SetValue(0, num_slots);
            numActBuf.SetValue(1, num_groups);
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
            AscendC::DataCopy(wsG[Q4_MIX_MAX_E_LOC], expBaseBuf, Q4_MIX_MAX_E_LOC);
            AscendC::DataCopy(numActG, numActBuf, 8);
            if (num_slots > 0) {
                int32_t n_al = (num_slots + 7) & ~7;
                int32_t g_al = (num_groups + 7) & ~7;
                AscendC::DataCopy(slotEidG, slotEidBuf, n_al);
                AscendC::DataCopy(slotEidG[Q4_MIX_MAX_SLOTS], slotEidBuf[Q4_MIX_MAX_SLOTS], g_al);
                AscendC::DataCopy(slotCntG, slotCntBuf, n_al);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::SyncAll<true>();

        // --------------------------------------------------------------------
        // Stage 1d: route_scatter (for le = v_id; le < E_loc; le += v_num)
        // --------------------------------------------------------------------
        {
            constexpr int32_t XSC_CACHE_CAP = 4096;
            uint32_t off = 0;
            auto metaBuf = Q4MixUbAlloc<int32_t>(ub, 2 * Q4_MIX_MAX_E_LOC, off);
            auto xScAll = Q4MixUbAlloc<float>(ub, XSC_CACHE_CAP, off);
            auto tokKIn = Q4MixUbAlloc<int32_t>(ub, Q4_MIX_MAX_PER_EXP, off);
            auto tokOut = Q4MixUbAlloc<int32_t>(ub, Q4_MIX_MAX_PER_EXP, off);
            auto scOut = Q4MixUbAlloc<float>(ub, Q4_MIX_MAX_PER_EXP, off);
            auto mapOne = Q4MixUbAlloc<int32_t>(ub, 8, off);
            auto scOne = Q4MixUbAlloc<float>(ub, 8, off);

            AscendC::GlobalTensor<int32_t> wsG, slotTokG, tokMapG;
            AscendC::GlobalTensor<float> xscG, slotScG;
            wsG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(route_ws_gm));
            slotTokG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(slot_tok_gm));
            slotScG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(slot_xsc_gm));
            tokMapG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(tok_map_gm));
            xscG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(x_sc_gm));

            AscendC::DataCopy(metaBuf, wsG[0], 2 * Q4_MIX_MAX_E_LOC);
            int32_t t_al = (T + 7) & ~7;
            if (t_al <= XSC_CACHE_CAP) {
                AscendC::DataCopy(xScAll, xscG[0], t_al);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);

            AscendC::DataCopyExtParams cp1i32{1, 4u, 0, 0, 0};
            AscendC::DataCopyPadExtParams<float> padF32{false, 0, 0, 0};

            for (int32_t le = v_id; le < E_loc; le += v_num) {
                int32_t cnt = metaBuf.GetValue(le);
                int32_t packed_base = metaBuf.GetValue(Q4_MIX_MAX_E_LOC + le);
                if (cnt <= 0 || packed_base < 0) continue;

                int32_t sb = packed_base >> 8;
                int32_t n_sl = packed_base & 0xFF;
                int32_t cap = n_sl * 16;
                if (cnt > cap) cnt = cap;

                int32_t n_al = (cnt + 7) & ~7;
                AscendC::DataCopy(
                    tokKIn,
                    wsG[256 + static_cast<int64_t>(le) * Q4_MIX_MAX_PER_EXP],
                    n_al);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);

                for (int32_t i = 0; i < cnt; ++i) {
                    int32_t tk = tokKIn.GetValue(i);
                    int32_t t = tk >> 4;
                    int32_t k = tk & 15;
                    int32_t sl = sb + (i >> 4);
                    int32_t m = i & 15;
                    tokOut.SetValue(i, t);
                    if (t < XSC_CACHE_CAP && t_al <= XSC_CACHE_CAP) {
                        scOut.SetValue(i, xScAll.GetValue(t));
                    } else {
                        AscendC::DataCopyPad(scOne, xscG[t], cp1i32, padF32);
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID2);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID2);
                        scOut.SetValue(i, scOne.GetValue(0));
                        AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID2);
                        AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID2);
                    }
                    mapOne.SetValue(0, (sl << 4) | m);
                    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
                    AscendC::DataCopyPad(tokMapG[static_cast<int64_t>(t) * 16 + k], mapOne, cp1i32);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
                }

                AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID1);
                AscendC::DataCopy(slotTokG[static_cast<int64_t>(sb) * 16], tokOut, n_sl * 16);
                AscendC::DataCopy(slotScG[static_cast<int64_t>(sb) * 16], scOut, n_sl * 16);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID1);
                AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID1);
            }
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::SyncAll<true>();

        // --------------------------------------------------------------------
        // Stage 1e: gather_a_zz (x_i8 -> a13_zz)
        // --------------------------------------------------------------------
        int32_t num_active = 0;
        int32_t num_groups_v = 0;
        int32_t s_mid = 0;
        {
            uint32_t off = 0;
            auto numActBuf = Q4MixUbAlloc<int32_t>(ub, 8, off);
            auto slotCntBuf = Q4MixUbAlloc<int32_t>(ub, Q4_MIX_MAX_SLOTS, off);
            auto slotEidAll = Q4MixUbAlloc<int32_t>(ub, 2 * Q4_MIX_MAX_SLOTS, off);
            auto tokIdxBuf = Q4MixUbAlloc<int32_t>(ub, 16, off);
            auto rowBuf = Q4MixUbAlloc<int8_t>(ub, H, off);

            AscendC::GlobalTensor<int8_t> xi8G, aZzG;
            AscendC::GlobalTensor<int32_t> cntG, tokG, numActG, eidG;
            xi8G.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x_i8_gm));
            cntG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(slot_cnt_gm));
            tokG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(slot_tok_gm));
            numActG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(num_act_gm));
            eidG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(slot_eid_gm));
            aZzG.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(a13_zz_gm));

            AscendC::DataCopy(numActBuf, numActG, 8);
            AscendC::DataCopy(slotCntBuf, cntG, Q4_MIX_MAX_SLOTS);
            AscendC::DataCopy(slotEidAll, eidG, 2 * Q4_MIX_MAX_SLOTS);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            num_active = numActBuf.GetValue(0);
            num_groups_v = numActBuf.GetValue(1);
            if (num_groups_v > Q4_MIX_MAX_SLOTS) num_groups_v = Q4_MIX_MAX_SLOTS;
            int32_t g_mid_v = (num_groups_v >= 10) ? (num_groups_v / 2) : 0;
            if (g_mid_v > 0) {
                s_mid = (slotEidAll.GetValue(Q4_MIX_MAX_SLOTS + g_mid_v) >> 4) & 0xFFF;
            }

            int32_t k_blocks = H / 32;
            AscendC::DataCopyParams sc_p;
            sc_p.blockCount = static_cast<uint16_t>(k_blocks);
            sc_p.blockLen = 1;
            sc_p.srcStride = 0;
            sc_p.dstStride = 15;

            for (int32_t slot = v_id; slot < num_active; slot += v_num) {
                int32_t cnt = slotCntBuf.GetValue(slot);
                AscendC::DataCopy(tokIdxBuf, tokG[static_cast<int64_t>(slot) * 16], 16);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);

                int64_t dst_slot_base = static_cast<int64_t>(slot) * 16 * H;
                for (int32_t m = 0; m < cnt; ++m) {
                    int32_t t = tokIdxBuf.GetValue(m);
                    AscendC::DataCopy(rowBuf, xi8G[static_cast<int64_t>(t) * H], H);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID2);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID2);
                    AscendC::DataCopy(
                        aZzG[dst_slot_base + static_cast<int64_t>(m) * 32],
                        rowBuf,
                        sc_p);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID2);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID2);
                }
                AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID1);
            }
        }
        // Barrier 1: Signal AIC GMM13[0..g_mid); Barrier 2: Wait for AIC GMM13[0..g_mid)
        AscendC::SyncAll<false>();
        AscendC::SyncAll<false>();

        // --------------------------------------------------------------------
        // Stage 3: Dequant + Exact Unclamped SwiGLU + Dynamic INT8 Quant -> a2_zz
        // --------------------------------------------------------------------
        if (num_active > 0) {
            constexpr int32_t TILE_N = 128;
            uint32_t off = 0;
            auto slotEidBuf = Q4MixUbAlloc<int32_t>(ub, Q4_MIX_MAX_SLOTS, off);
            auto slotCntBuf = Q4MixUbAlloc<int32_t>(ub, Q4_MIX_MAX_SLOTS, off);
            auto xScBuf = Q4MixUbAlloc<float>(ub, 16, off);
            auto gatherOff = Q4MixUbAlloc<uint32_t>(ub, TILE_N, off);
            auto cTileG = Q4MixUbAlloc<int32_t>(ub, TILE_N * 16, off);
            auto cTileU = Q4MixUbAlloc<int32_t>(ub, TILE_N * 16, off);
            auto w13Sc = Q4MixUbAlloc<float>(ub, 2 * I, off);
            auto actI32 = Q4MixUbAlloc<int32_t>(ub, 8 * I, off);  // 4 tokens x (gate, up)
            auto gF = Q4MixUbAlloc<float>(ub, I, off);
            auto uF = Q4MixUbAlloc<float>(ub, I, off);
            auto tF = Q4MixUbAlloc<float>(ub, I, off);
            auto qHalf = Q4MixUbAlloc<half>(ub, I, off);
            auto qI8 = Q4MixUbAlloc<int8_t>(ub, I, off);
            auto maxBuf = Q4MixUbAlloc<float>(ub, 8, off);
            auto scOutBuf = Q4MixUbAlloc<float>(ub, 16, off);

            for (int32_t j = 0; j < TILE_N; ++j) {
                gatherOff.SetValue(j, static_cast<uint32_t>(j * 16 * 4));
            }
            AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID3);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID3);

            AscendC::GlobalTensor<int32_t> c13G, eidG, cntG;
            AscendC::GlobalTensor<float> w13ScG, xScG, a2ScG;
            AscendC::GlobalTensor<int8_t> a2ZzG;
            c13G.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(c13_i32_gm));
            w13ScG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(w13_sc_gm));
            eidG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(slot_eid_gm));
            cntG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(slot_cnt_gm));
            xScG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(slot_xsc_gm));
            a2ZzG.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(a2_zz_gm));
            a2ScG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(a2_sc_gm));

            AscendC::DataCopy(slotEidBuf, eidG, Q4_MIX_MAX_SLOTS);
            AscendC::DataCopy(slotCntBuf, cntG, Q4_MIX_MAX_SLOTS);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);

            int32_t k_blocks = I / 32;
            AscendC::DataCopyParams sc_p;
            sc_p.blockCount = static_cast<uint16_t>(k_blocks);
            sc_p.blockLen = 1;
            sc_p.srcStride = 0;
            sc_p.dstStride = 15;

            for (int32_t half_idx = 0; half_idx < 2; ++half_idx) {
                int32_t s_beg = (half_idx == 0) ? 0 : s_mid;
                int32_t s_end = (half_idx == 0) ? s_mid : num_active;
                for (int32_t slot = s_beg + v_id; slot < s_end; slot += v_num) {
                    int32_t eid = slotEidBuf.GetValue(slot);
                    int32_t cnt = slotCntBuf.GetValue(slot);
                    AscendC::DataCopy(xScBuf, xScG[static_cast<int64_t>(slot) * 16], 16);
                    AscendC::DataCopy(w13Sc, w13ScG[static_cast<int64_t>(eid) * 2 * I], 2 * I);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);

                    int64_t c_slot_base = static_cast<int64_t>(slot) * (2 * I) * 16;
                    int64_t a2_slot_base = static_cast<int64_t>(slot) * 16 * I;

                    for (int32_t m0 = 0; m0 < cnt; m0 += 4) {
                        int32_t mb = cnt - m0;
                        if (mb > 4) mb = 4;
                        for (int32_t i0 = 0; i0 < I; i0 += TILE_N) {
                            AscendC::DataCopy(
                                cTileG,
                                c13G[c_slot_base + static_cast<int64_t>(i0) * 16],
                                TILE_N * 16);
                            AscendC::DataCopy(
                                cTileU,
                                c13G[c_slot_base + static_cast<int64_t>(I + i0) * 16],
                                TILE_N * 16);
                            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
                            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
                            for (int32_t dm = 0; dm < mb; ++dm) {
                                int32_t m = m0 + dm;
                                auto gRow = actI32[(2 * dm) * I];
                                auto uRow = actI32[(2 * dm + 1) * I];
                                AscendC::Gather(
                                    gRow[i0], cTileG, gatherOff, static_cast<uint32_t>(m * 4), TILE_N);
                                AscendC::Gather(
                                    uRow[i0], cTileU, gatherOff, static_cast<uint32_t>(m * 4), TILE_N);
                            }
                            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
                            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
                        }
                        AscendC::PipeBarrier<PIPE_V>();

                        for (int32_t dm = 0; dm < mb; ++dm) {
                            int32_t m = m0 + dm;
                            float x_sc = xScBuf.GetValue(m);
                            auto gRow = actI32[(2 * dm) * I];
                            auto uRow = actI32[(2 * dm + 1) * I];
                            AscendC::Cast(gF, gRow, AscendC::RoundMode::CAST_NONE, I);
                            AscendC::Cast(uF, uRow, AscendC::RoundMode::CAST_NONE, I);
                            AscendC::PipeBarrier<PIPE_V>();
                            AscendC::Mul(gF, gF, w13Sc[0], I);
                            AscendC::Mul(uF, uF, w13Sc[I], I);
                            AscendC::PipeBarrier<PIPE_V>();
                            AscendC::Muls(gF, gF, x_sc, I);
                            AscendC::Muls(uF, uF, x_sc, I);
                            AscendC::PipeBarrier<PIPE_V>();

                            // Exact unclamped SwiGLU: silu(gate) * up
                            AscendC::Muls(tF, gF, -1.0f, I);
                            AscendC::PipeBarrier<PIPE_V>();
                            AscendC::Mins(tF, tF, 80.0f, I);
                            AscendC::PipeBarrier<PIPE_V>();
                            AscendC::Exp(tF, tF, I);
                            AscendC::PipeBarrier<PIPE_V>();
                            AscendC::Adds(tF, tF, 1.0f, I);
                            AscendC::PipeBarrier<PIPE_V>();
                            AscendC::Reciprocal(tF, tF, I);
                            AscendC::PipeBarrier<PIPE_V>();
                            AscendC::Mul(gF, gF, tF, I);
                            AscendC::PipeBarrier<PIPE_V>();
                            AscendC::Mul(gF, gF, uF, I);
                            AscendC::PipeBarrier<PIPE_V>();

                            AscendC::Abs(tF, gF, I);
                            AscendC::PipeBarrier<PIPE_V>();
                            AscendC::ReduceMax<float>(maxBuf, tF, uF, I, false);
                            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

                            float amax = maxBuf.GetValue(0);
                            if (amax < 1.0e-8f) amax = 1.0e-8f;
                            float sc = amax / 127.0f;
                            float inv_sc = 127.0f / amax;
                            scOutBuf.SetValue(m, sc);

                            AscendC::Muls(gF, gF, inv_sc, I);
                            AscendC::PipeBarrier<PIPE_V>();
                            AscendC::Mins(gF, gF, 127.0f, I);
                            AscendC::PipeBarrier<PIPE_V>();
                            AscendC::Maxs(gF, gF, -127.0f, I);
                            AscendC::PipeBarrier<PIPE_V>();
                            AscendC::Cast(qHalf, gF, AscendC::RoundMode::CAST_RINT, I);
                            AscendC::PipeBarrier<PIPE_V>();
                            AscendC::Cast(qI8, qHalf, AscendC::RoundMode::CAST_RINT, I);
                            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                            AscendC::DataCopy(
                                a2ZzG[a2_slot_base + static_cast<int64_t>(m) * 32], qI8, sc_p);
                            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                        }
                    }
                    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID1);
                    AscendC::DataCopy(a2ScG[static_cast<int64_t>(slot) * 16], scOutBuf, 16);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID1);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
                    AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID1);
                }
                // Barrier 3 (half==0) / Barrier 4 (half==1)
                AscendC::SyncAll<false>();
            }
        } else {
            AscendC::SyncAll<false>();
            AscendC::SyncAll<false>();
        }

        // --------------------------------------------------------------------
        // Stage 5a-1: (Slot x H-Tile)-parallel dequant c2_i32[slot, H, 16] -> BF16 [slot, 16, H]
        //             4x higher AIV parallelism at small T=1..16 (all 40 cores busy!)
        //             Reuses c13_i32_gm (64 KB/slot == 16 * 2048 * 2B = 64 KB/slot!)
        // --------------------------------------------------------------------
        if (num_active > 0) {
            constexpr int32_t TILE_H = 512;
            uint32_t off = 0;
            auto slotEidBuf = Q4MixUbAlloc<int32_t>(ub, Q4_MIX_MAX_SLOTS, off);
            auto slotCntBuf = Q4MixUbAlloc<int32_t>(ub, Q4_MIX_MAX_SLOTS, off);
            auto a2ScBuf = Q4MixUbAlloc<float>(ub, 16, off);
            auto gatherOff = Q4MixUbAlloc<uint32_t>(ub, TILE_H, off);
            auto c2Tile0 = Q4MixUbAlloc<int32_t>(ub, TILE_H * 16, off);
            auto w2ScTile = Q4MixUbAlloc<float>(ub, TILE_H, off);
            auto rowI32 = Q4MixUbAlloc<int32_t>(ub, TILE_H, off);
            auto rowFp32 = Q4MixUbAlloc<float>(ub, TILE_H, off);
            auto slotOutBf16 = Q4MixUbAlloc<bfloat16_t>(ub, 16 * TILE_H, off);

            for (int32_t j = 0; j < TILE_H; ++j) {
                gatherOff.SetValue(j, static_cast<uint32_t>(j * 16 * 4));
            }
            AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID3);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID3);

            AscendC::GlobalTensor<int32_t> c2G, eidG, cntG;
            AscendC::GlobalTensor<float> w2ScG, a2ScG;
            AscendC::GlobalTensor<bfloat16_t> c2Bf16G;
            c2G.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(c2_i32_gm));
            w2ScG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(w2_sc_gm));
            a2ScG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(a2_sc_gm));
            eidG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(slot_eid_gm));
            cntG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(slot_cnt_gm));
            c2Bf16G.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(c13_i32_gm));

            AscendC::DataCopy(slotEidBuf, eidG, Q4_MIX_MAX_SLOTS);
            AscendC::DataCopy(slotCntBuf, cntG, Q4_MIX_MAX_SLOTS);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID3);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID3);

            int32_t n_tiles = H / TILE_H;
            for (int32_t half_idx = 0; half_idx < 2; ++half_idx) {
                int32_t s_beg = (half_idx == 0) ? 0 : s_mid;
                int32_t s_end = (half_idx == 0) ? s_mid : num_active;
                int32_t total_htasks = (s_end - s_beg) * n_tiles;
                for (int32_t htask = v_id; htask < total_htasks; htask += v_num) {
                    int32_t slot = s_beg + (htask / n_tiles);
                    int32_t ti = htask % n_tiles;
                    int32_t h0 = ti * TILE_H;
                    int32_t eid = slotEidBuf.GetValue(slot);
                    int32_t cnt = slotCntBuf.GetValue(slot);
                    int64_t c2_slot_base = static_cast<int64_t>(slot) * H * 16;
                    int64_t dst_slot_base = static_cast<int64_t>(slot) * 16 * H;

                    AscendC::DataCopy(a2ScBuf, a2ScG[static_cast<int64_t>(slot) * 16], 16);
                    AscendC::DataCopy(
                        w2ScTile, w2ScG[static_cast<int64_t>(eid) * H + h0], TILE_H);
                    AscendC::DataCopy(
                        c2Tile0,
                        c2G[c2_slot_base + static_cast<int64_t>(h0) * 16],
                        TILE_H * 16);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);

                    for (int32_t m = 0; m < cnt; ++m) {
                        float a2sc = a2ScBuf.GetValue(m);
                        AscendC::Gather(
                            rowI32, c2Tile0, gatherOff, static_cast<uint32_t>(m * 4), TILE_H);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Cast(rowFp32, rowI32, AscendC::RoundMode::CAST_NONE, TILE_H);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Mul(rowFp32, rowFp32, w2ScTile, TILE_H);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Muls(rowFp32, rowFp32, a2sc, TILE_H);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Cast(
                            slotOutBf16[m * TILE_H],
                            rowFp32,
                            AscendC::RoundMode::CAST_RINT,
                            TILE_H);
                        AscendC::PipeBarrier<PIPE_V>();
                    }
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                    for (int32_t m = 0; m < cnt; ++m) {
                        AscendC::DataCopy(
                            c2Bf16G[dst_slot_base + static_cast<int64_t>(m) * H + h0],
                            slotOutBf16[m * TILE_H],
                            TILE_H);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
                    AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID1);
                }
                if (half_idx == 0) {
                    // Barrier 5: overlaps AIV Dequant5a1[0..s_mid) with AIC GMM2[g_mid..num_groups)
                    AscendC::SyncAll<false>();
                }
            }
        } else {
            AscendC::SyncAll<false>();
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::SyncAll<true>();

        // --------------------------------------------------------------------
        // Stage 5a-2: Token-parallel weighted sum + fused shared_partial * shared_gate
        // --------------------------------------------------------------------
        GM_ADDR stage5_out_gm = (do_p2p_ar && world_size > 1 && peer_ptrs_gm != nullptr)
            ? y_local_gm
            : moe_out_gm;
        {
            uint32_t off = 0;
            auto tokMapBuf = Q4MixUbAlloc<int32_t>(ub, 16, off);
            auto wBuf = Q4MixUbAlloc<float>(ub, 16, off);
            auto sgBf16 = Q4MixUbAlloc<bfloat16_t>(ub, 16, off);
            auto sgFp32 = Q4MixUbAlloc<float>(ub, 16, off);
            auto inBf16 = Q4MixUbAlloc<bfloat16_t>(ub, H, off);
            auto inFp32 = Q4MixUbAlloc<float>(ub, H, off);
            auto accFp32 = Q4MixUbAlloc<float>(ub, H, off);
            auto outBf16 = Q4MixUbAlloc<bfloat16_t>(ub, H, off);

            AscendC::GlobalTensor<int32_t> tokMapG;
            AscendC::GlobalTensor<float> topkWG;
            AscendC::GlobalTensor<bfloat16_t> c2Bf16G, outG, shG, sgG;
            tokMapG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(tok_map_gm));
            topkWG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(topk_w_gm));
            c2Bf16G.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(c13_i32_gm));
            outG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(stage5_out_gm));
            if (has_shared && shared_partial_gm != nullptr && shared_gate_gm != nullptr) {
                shG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(shared_partial_gm));
                sgG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(shared_gate_gm));
            }

            AscendC::DataCopyExtParams cp1bf16{1, 2u, 0, 0, 0};
            AscendC::DataCopyPadExtParams<bfloat16_t> padBf16{false, 0, 0, 0};
            AscendC::DataCopyExtParams cpTopkF32{1, static_cast<uint32_t>(top_k * 4), 0, 0, 0};
            AscendC::DataCopyPadExtParams<float> padF32{false, 0, 0, 0};

            for (int32_t t = v_id; t < T; t += v_num) {
                AscendC::DataCopy(tokMapBuf, tokMapG[static_cast<int64_t>(t) * 16], 16);
                AscendC::DataCopyPad(wBuf, topkWG[static_cast<int64_t>(t) * top_k], cpTopkF32, padF32);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);

                AscendC::Duplicate(accFp32, 0.0f, H);
                AscendC::PipeBarrier<PIPE_V>();
                for (int32_t k = 0; k < top_k; ++k) {
                    int32_t packed = tokMapBuf.GetValue(k);
                    if (packed < 0) continue;
                    int32_t slot = packed >> 4;
                    int32_t m = packed & 15;
                    float tok_w = wBuf.GetValue(k);
                    AscendC::DataCopy(
                        inBf16,
                        c2Bf16G[(static_cast<int64_t>(slot) * 16 + m) * H],
                        H);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
                    AscendC::Cast(inFp32, inBf16, AscendC::RoundMode::CAST_NONE, H);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Axpy(accFp32, inFp32, tok_w, H);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
                }

                if (has_shared && shared_partial_gm != nullptr && shared_gate_gm != nullptr) {
                    AscendC::DataCopy(inBf16, shG[static_cast<int64_t>(t) * H], H);
                    AscendC::DataCopyPad(sgBf16, sgG[t], cp1bf16, padBf16);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
                    AscendC::Cast(sgFp32, sgBf16, AscendC::RoundMode::CAST_NONE, 8);
                    AscendC::Cast(inFp32, inBf16, AscendC::RoundMode::CAST_NONE, H);
                    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
                    float gate_val = sgFp32.GetValue(0);
                    AscendC::Axpy(accFp32, inFp32, gate_val, H);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
                }

                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(outBf16, accFp32, AscendC::RoundMode::CAST_RINT, H);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::DataCopy(outG[static_cast<int64_t>(t) * H], outBf16, H);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
            }
        }

        // --------------------------------------------------------------------
        // Stage 5b: Optional In-Kernel 40-Core HCCS P2P AllReduce BF16!
        //           Matches dsv41_hccs_p2p_allreduce_bf16 4-slot epoch protocol.
        // --------------------------------------------------------------------
        if (do_p2p_ar && world_size > 1 && peer_ptrs_gm != nullptr && epoch_gm != nullptr) {
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::SyncAll<true>();

            int32_t num_elems = T * H;
            int64_t elem_bytes = static_cast<int64_t>(num_elems) * 2;
            if (v_id < world_size) {
                int32_t bid = v_id;
                auto flagUb = ub.Get<int64_t>()[12288];  // 96 KB offset
                __gm__ int64_t* my_ep_ptr =
                    reinterpret_cast<__gm__ int64_t*>(epoch_gm) + static_cast<int64_t>(bid) * 16;
                int64_t next_ep = q4_mix_p2p_load_i64_mte2(
                    reinterpret_cast<GM_ADDR>(my_ep_ptr), flagUb) + 1;
                int32_t slot = static_cast<int32_t>(next_ep & 3);
                int64_t data_base =
                    Q4_MIX_P2P_DATA_BASE_OFF
                    + static_cast<int64_t>(slot) * Q4_MIX_P2P_DATA_SLOT_BYTES;
                int64_t flag_base = static_cast<int64_t>(slot) * Q4_MIX_P2P_FLAG_SLOT_BYTES;

                uint64_t peer_base = reinterpret_cast<__gm__ uint64_t*>(peer_ptrs_gm)[bid];
                uint64_t self_base = reinterpret_cast<__gm__ uint64_t*>(peer_ptrs_gm)[rank];

                if (bid != rank) {
                    auto copyBuf = ub.Get<bfloat16_t>();
                    AscendC::GlobalTensor<bfloat16_t> inG, dstG;
                    inG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(y_local_gm));
                    dstG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(
                        peer_base + data_base + static_cast<int64_t>(rank) * elem_bytes));

                    constexpr int32_t ELEM_CHUNK = 32768;
                    for (int32_t e_off = 0; e_off < num_elems; e_off += ELEM_CHUNK) {
                        int32_t n = num_elems - e_off;
                        if (n > ELEM_CHUNK) n = ELEM_CHUNK;
                        AscendC::DataCopy(copyBuf, inG[e_off], n);
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
                        AscendC::DataCopy(dstG[e_off], copyBuf, n);
                        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
                    }

                    AscendC::PipeBarrier<PIPE_MTE3>();
                    flagUb.SetValue(0, next_ep);
                    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID1);
                    AscendC::GlobalTensor<int64_t> peerFlagG;
                    peerFlagG.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(
                        peer_base + flag_base + static_cast<int64_t>(rank) * 128));
                    AscendC::DataCopy(peerFlagG, flagUb, 4);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID1);

                    GM_ADDR fq = reinterpret_cast<GM_ADDR>(
                        self_base + flag_base + static_cast<int64_t>(bid) * 128);
                    while (true) {
                        int64_t v = q4_mix_p2p_load_i64_mte2(fq, flagUb);
                        if (v >= next_ep) break;
                    }
                }

                AscendC::PipeBarrier<PIPE_MTE3>();
                flagUb.SetValue(0, next_ep);
                AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID3);
                AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID3);
                AscendC::GlobalTensor<int64_t> epG;
                epG.SetGlobalBuffer(my_ep_ptr);
                AscendC::DataCopy(epG, flagUb, 4);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID3);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID3);
            }
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::SyncAll<true>();

            // All 40 AIV cores reduce local + remote peer slices in FP32 -> BF16
            {
                auto flagUb = ub.Get<int64_t>()[12288];
                int64_t cur_ep = q4_mix_p2p_load_i64_mte2(epoch_gm, flagUb);
                int32_t slot = static_cast<int32_t>(cur_ep & 3);
                int64_t data_base =
                    Q4_MIX_P2P_DATA_BASE_OFF
                    + static_cast<int64_t>(slot) * Q4_MIX_P2P_DATA_SLOT_BYTES;
                uint64_t self_base = reinterpret_cast<__gm__ uint64_t*>(peer_ptrs_gm)[rank];

                int32_t total_blks = num_elems / 64;
                int32_t blks_per = (total_blks + v_num - 1) / v_num;
                int32_t e_beg = v_id * blks_per * 64;
                int32_t e_end = e_beg + blks_per * 64;
                if (e_end > num_elems) e_end = num_elems;

                if (e_beg < e_end) {
                    constexpr int32_t TILE = 4096;
                    auto inBf16 = ub.Get<bfloat16_t>()[0];
                    auto tmpF = ub.Get<float>()[TILE];
                    auto accF = ub.Get<float>()[2 * TILE];
                    auto outBf16 = ub.Get<bfloat16_t>()[6 * TILE];

                    AscendC::GlobalTensor<bfloat16_t> selfDataG, selfInG, outG;
                    selfDataG.SetGlobalBuffer(
                        reinterpret_cast<__gm__ bfloat16_t*>(self_base + data_base));
                    selfInG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(y_local_gm));
                    outG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(moe_out_gm));

                    for (int32_t e_off = e_beg; e_off < e_end; e_off += TILE) {
                        int32_t n = e_end - e_off;
                        if (n > TILE) n = TILE;

                        AscendC::DataCopy(inBf16, selfInG[e_off], n);
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
                        AscendC::Cast(accF, inBf16, AscendC::RoundMode::CAST_NONE, n);
                        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
                        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);

                        for (int32_t q = 0; q < world_size; ++q) {
                            if (q == rank) continue;
                            AscendC::DataCopy(
                                inBf16,
                                selfDataG[static_cast<int64_t>(q) * num_elems + e_off],
                                n);
                            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
                            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
                            AscendC::Cast(tmpF, inBf16, AscendC::RoundMode::CAST_NONE, n);
                            AscendC::PipeBarrier<PIPE_V>();
                            AscendC::Add(accF, accF, tmpF, n);
                            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
                            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
                        }
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Cast(outBf16, accF, AscendC::RoundMode::CAST_RINT, n);
                        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
                        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
                        AscendC::DataCopy(outG[e_off], outBf16, n);
                        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
                    }
                }
            }
        }
    }
}
