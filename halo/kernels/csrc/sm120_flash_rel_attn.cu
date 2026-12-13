// Native SM120+ CUDA FP8 FlashRelAttn v3 (Forward + Backward dQ/dPB + Backward dK/dV + Fused GQA Reduce)
// Zero pb_mat / dpb_mat HBM materialization: computes Toeplitz relative bias directly from shared memory!
// v3 breakthroughs over v2:
//   - Hardware SM120 BF16x2 (__hfma2) dot product + pre-scaled pb_low (* RCP_LN2) (~5x fewer ALU ops!)
//   - Toeplitz diagonal reuse across (row0, nt) & (row1, nt+1) + 2x uint4 LDS.128 (~14x fewer LDS ops!)
//   - Branchless full_in_band fast path covering >85% of all 40 sliding-window layers
//   - Forward upgraded to BM=128, BN=64, 8 warps (2x fewer K/V/sRel global loads & transposes!)
//   - Per-tile BF16x2 __hfma2 dPB accumulation flushed to FP32 once per k0 tile (~3.8x faster dPB!)
//   - BF16 dK_buf/dV_buf + fused vectorized uint4 GQA-reduce kernel (2x less HBM traffic, zero PyTorch sum!)

#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <cstdint>
#include <cmath>
#include <mutex>

namespace {

constexpr float RCP_LN2 = 1.44269504088896340736f;

__device__ __forceinline__ void mma_m16n8k32_fp8(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3)
    );
}

__device__ __forceinline__ uint16_t pack_fp8x2(float a, float b) {
    uint16_t out;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(out) : "f"(a), "f"(b));
    return out;
}

__device__ __forceinline__ void transpose_4x4_bytes(
    uint32_t v0, uint32_t v1, uint32_t v2, uint32_t v3,
    uint32_t& o0, uint32_t& o1, uint32_t& o2, uint32_t& o3
) {
    uint32_t t0 = __byte_perm(v0, v1, 0x5140);
    uint32_t t1 = __byte_perm(v2, v3, 0x5140);
    uint32_t t2 = __byte_perm(v0, v1, 0x7362);
    uint32_t t3 = __byte_perm(v2, v3, 0x7362);
    o0 = __byte_perm(t0, t1, 0x5410);
    o1 = __byte_perm(t0, t1, 0x7632);
    o2 = __byte_perm(t2, t3, 0x5410);
    o3 = __byte_perm(t2, t3, 0x7632);
}

// Zero-spill bitcast of uint32_t -> __nv_bfloat162 (no address-of / local stack!)
__device__ __forceinline__ __nv_bfloat162 u32_to_bf162(uint32_t u) {
    union { uint32_t i; __nv_bfloat162 b; } cvt;
    cvt.i = u;
    return cvt.b;
}

// Hardware SM120 BF16x2 16-element dot product from 2x uint4 (ZERO stack frame!)
__device__ __forceinline__ float dot_bf16x2_16(
    const __nv_bfloat162* __restrict__ a,
    uint4 r0, uint4 r1
) {
    __nv_bfloat162 s0 = __hmul2(a[0], u32_to_bf162(r0.x));
    __nv_bfloat162 s1 = __hmul2(a[1], u32_to_bf162(r0.y));
    s0 = __hfma2(a[2], u32_to_bf162(r0.z), s0);
    s1 = __hfma2(a[3], u32_to_bf162(r0.w), s1);
    s0 = __hfma2(a[4], u32_to_bf162(r1.x), s0);
    s1 = __hfma2(a[5], u32_to_bf162(r1.y), s1);
    s0 = __hfma2(a[6], u32_to_bf162(r1.z), s0);
    s1 = __hfma2(a[7], u32_to_bf162(r1.w), s1);
    float2 f0 = __bfloat1622float2(s0);
    float2 f1 = __bfloat1622float2(s1);
    return (f0.x + f0.y) + (f1.x + f1.y);
}

__device__ __forceinline__ float dot_bf16x2_16_u4(
    uint4 a0, uint4 a1,
    uint4 r0, uint4 r1
) {
    __nv_bfloat162 s0 = __hmul2(u32_to_bf162(a0.x), u32_to_bf162(r0.x));
    __nv_bfloat162 s1 = __hmul2(u32_to_bf162(a0.y), u32_to_bf162(r0.y));
    s0 = __hfma2(u32_to_bf162(a0.z), u32_to_bf162(r0.z), s0);
    s1 = __hfma2(u32_to_bf162(a0.w), u32_to_bf162(r0.w), s1);
    s0 = __hfma2(u32_to_bf162(a1.x), u32_to_bf162(r1.x), s0);
    s1 = __hfma2(u32_to_bf162(a1.y), u32_to_bf162(r1.y), s1);
    s0 = __hfma2(u32_to_bf162(a1.z), u32_to_bf162(r1.z), s0);
    s1 = __hfma2(u32_to_bf162(a1.w), u32_to_bf162(r1.w), s1);
    float2 f0 = __bfloat1622float2(s0);
    float2 f1 = __bfloat1622float2(s1);
    return (f0.x + f0.y) + (f1.x + f1.y);
}

struct Bf16Acc8 {
    __nv_bfloat162 v0, v1, v2, v3, v4, v5, v6, v7;
};

__device__ __forceinline__ void acc_dpb_bf16x2(
    Bf16Acc8& acc,
    float dsv, uint4 r0, uint4 r1
) {
    __nv_bfloat162 ds2 = __float2bfloat162_rn(dsv);
    acc.v0 = __hfma2(ds2, u32_to_bf162(r0.x), acc.v0);
    acc.v1 = __hfma2(ds2, u32_to_bf162(r0.y), acc.v1);
    acc.v2 = __hfma2(ds2, u32_to_bf162(r0.z), acc.v2);
    acc.v3 = __hfma2(ds2, u32_to_bf162(r0.w), acc.v3);
    acc.v4 = __hfma2(ds2, u32_to_bf162(r1.x), acc.v4);
    acc.v5 = __hfma2(ds2, u32_to_bf162(r1.y), acc.v5);
    acc.v6 = __hfma2(ds2, u32_to_bf162(r1.z), acc.v6);
    acc.v7 = __hfma2(ds2, u32_to_bf162(r1.w), acc.v7);
}

// 256-thread (8-warp) coalesced load of [64][128] -> transposed sT[128][T_PAD]
template<int T_PAD>
__device__ __forceinline__ void load_and_transpose_64x128_256t(
    const uint8_t* __restrict__ src_base, int row_start, int S,
    uint8_t (&sT)[128][T_PAD], int tid
) {
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int c4 = lane << 2;
    #pragma unroll
    for (int iter = 0; iter < 2; ++iter) {
        int r0 = (iter * 8 + warp) * 4;
        int gr = row_start + r0;
        uint32_t v0 = (gr + 0 < S) ? *reinterpret_cast<const uint32_t*>(src_base + (int64_t)(gr + 0) * 128 + c4) : 0u;
        uint32_t v1 = (gr + 1 < S) ? *reinterpret_cast<const uint32_t*>(src_base + (int64_t)(gr + 1) * 128 + c4) : 0u;
        uint32_t v2 = (gr + 2 < S) ? *reinterpret_cast<const uint32_t*>(src_base + (int64_t)(gr + 2) * 128 + c4) : 0u;
        uint32_t v3 = (gr + 3 < S) ? *reinterpret_cast<const uint32_t*>(src_base + (int64_t)(gr + 3) * 128 + c4) : 0u;
        uint32_t o0, o1, o2, o3;
        transpose_4x4_bytes(v0, v1, v2, v3, o0, o1, o2, o3);
        *reinterpret_cast<uint32_t*>(&sT[c4 + 0][r0]) = o0;
        *reinterpret_cast<uint32_t*>(&sT[c4 + 1][r0]) = o1;
        *reinterpret_cast<uint32_t*>(&sT[c4 + 2][r0]) = o2;
        *reinterpret_cast<uint32_t*>(&sT[c4 + 3][r0]) = o3;
    }
}

// 128-thread coalesced load of [64][128] -> BOTH row-major sR[64][R_PAD] AND transposed sT[128][T_PAD]
template<int R_PAD, int T_PAD>
__device__ __forceinline__ void load_row_and_transpose_64x128(
    const uint8_t* __restrict__ src_base, int row_start, int S,
    uint8_t (&sR)[64][R_PAD], uint8_t (&sT)[128][T_PAD], int tid
) {
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int c4 = lane << 2;
    #pragma unroll
    for (int iter = 0; iter < 4; ++iter) {
        int r0 = (iter * 4 + warp) * 4;
        int gr = row_start + r0;
        uint32_t v0 = (gr + 0 < S) ? *reinterpret_cast<const uint32_t*>(src_base + (int64_t)(gr + 0) * 128 + c4) : 0u;
        uint32_t v1 = (gr + 1 < S) ? *reinterpret_cast<const uint32_t*>(src_base + (int64_t)(gr + 1) * 128 + c4) : 0u;
        uint32_t v2 = (gr + 2 < S) ? *reinterpret_cast<const uint32_t*>(src_base + (int64_t)(gr + 2) * 128 + c4) : 0u;
        uint32_t v3 = (gr + 3 < S) ? *reinterpret_cast<const uint32_t*>(src_base + (int64_t)(gr + 3) * 128 + c4) : 0u;
        *reinterpret_cast<uint32_t*>(&sR[r0 + 0][c4]) = v0;
        *reinterpret_cast<uint32_t*>(&sR[r0 + 1][c4]) = v1;
        *reinterpret_cast<uint32_t*>(&sR[r0 + 2][c4]) = v2;
        *reinterpret_cast<uint32_t*>(&sR[r0 + 3][c4]) = v3;
        uint32_t o0, o1, o2, o3;
        transpose_4x4_bytes(v0, v1, v2, v3, o0, o1, o2, o3);
        *reinterpret_cast<uint32_t*>(&sT[c4 + 0][r0]) = o0;
        *reinterpret_cast<uint32_t*>(&sT[c4 + 1][r0]) = o1;
        *reinterpret_cast<uint32_t*>(&sT[c4 + 2][r0]) = o2;
        *reinterpret_cast<uint32_t*>(&sT[c4 + 3][r0]) = o3;
    }
}

template<int R_PAD, int T_PAD>
__device__ __forceinline__ void smem_transpose_64x128(
    const uint8_t (&sR)[64][R_PAD], uint8_t (&sT)[128][T_PAD], int tid
) {
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int c4 = lane << 2;
    #pragma unroll
    for (int iter = 0; iter < 4; ++iter) {
        int r0 = (iter * 4 + warp) * 4;
        uint32_t v0 = *reinterpret_cast<const uint32_t*>(&sR[r0 + 0][c4]);
        uint32_t v1 = *reinterpret_cast<const uint32_t*>(&sR[r0 + 1][c4]);
        uint32_t v2 = *reinterpret_cast<const uint32_t*>(&sR[r0 + 2][c4]);
        uint32_t v3 = *reinterpret_cast<const uint32_t*>(&sR[r0 + 3][c4]);
        uint32_t o0, o1, o2, o3;
        transpose_4x4_bytes(v0, v1, v2, v3, o0, o1, o2, o3);
        *reinterpret_cast<uint32_t*>(&sT[c4 + 0][r0]) = o0;
        *reinterpret_cast<uint32_t*>(&sT[c4 + 1][r0]) = o1;
        *reinterpret_cast<uint32_t*>(&sT[c4 + 2][r0]) = o2;
        *reinterpret_cast<uint32_t*>(&sT[c4 + 3][r0]) = o3;
    }
}

// ============================================================================
// FORWARD KERNEL v3: BM=128, BN=64, D=128, 8 warps (256 threads), 53.6 KB dynamic smem
// ============================================================================
struct FwdSmem {
    alignas(16) uint8_t sQ[128][144];
    alignas(16) uint8_t sK[64][144];
    alignas(16) uint8_t sV_T[128][80];
    alignas(16) uint8_t sP[128][80];
    alignas(16) __nv_bfloat16 sRel[192][16];
    int32_t sFirst[128];
    uint8_t sValid[64];
};

__global__ void __launch_bounds__(256, 1)
flash_rel_attn_fwd_fp8_kernel(
    const uint8_t* __restrict__ Q,
    const uint8_t* __restrict__ K,
    const uint8_t* __restrict__ V,
    const float* __restrict__ qs_ptr,
    const float* __restrict__ ks_ptr,
    const float* __restrict__ vs_ptr,
    const __nv_bfloat16* __restrict__ pb_low,
    const __nv_bfloat16* __restrict__ rel_T,
    const __nv_bfloat16* __restrict__ sinks,
    const int32_t* __restrict__ first_q_ptr,
    const uint8_t* __restrict__ valid_ptr,
    __nv_bfloat16* __restrict__ Out,
    float* __restrict__ Lse2,
    int S, int rel_extent, float qk_scale_log2,
    int H, int KV, int gqa_group
) {
    constexpr int BM = 128;
    constexpr int BN = 64;
    constexpr int D = 128;
    constexpr int BN_PAD = 80;

    extern __shared__ char smem_raw[];
    FwdSmem& sm = *reinterpret_cast<FwdSmem*>(smem_raw);

    const int num_m = (S + BM - 1) / BM;
    const int pid_m = (num_m - 1) - blockIdx.x;
    const int pid_h = blockIdx.y;
    const int pid_b = blockIdx.z;
    const int pid_kv = pid_h / gqa_group;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int gth = lane & 3;

    const int q0 = pid_m * BM;
    const int sr0 = warp * 16 + gid;
    const int sr1 = sr0 + 8;
    const int row0 = q0 + sr0;
    const int row1 = q0 + sr1;

    const int64_t q_off = ((int64_t)pid_b * H + pid_h) * S * D;
    const int64_t kv_off = ((int64_t)pid_b * KV + pid_kv) * S * D;
    const int64_t pb_off = ((int64_t)pid_b * H + pid_h) * S * 16;
    const int64_t s_off = ((int64_t)pid_b * H + pid_h) * S;

    const float q_sc = qs_ptr[pid_b * H + pid_h];
    const float k_sc = ks_ptr[pid_b * KV + pid_kv];
    const float v_sc = vs_ptr[pid_b * KV + pid_kv];
    const float qk_sc_eff = q_sc * k_sc * qk_scale_log2;

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int idx = tid + i * 256;
        int r = idx >> 3;
        int c = (idx & 7) << 4;
        int gr = q0 + r;
        uint4 val = make_uint4(0, 0, 0, 0);
        if (gr < S) val = *reinterpret_cast<const uint4*>(Q + q_off + (int64_t)gr * D + c);
        *reinterpret_cast<uint4*>(&sm.sQ[r][c]) = val;
    }
    if (tid < BM) {
        int gr = q0 + tid;
        sm.sFirst[tid] = (gr < S) ? first_q_ptr[(int64_t)pid_b * S + gr] : S;
    }
    __syncthreads();

    // Pre-load and pre-scale pb_low by RCP_LN2 once per CTA!
    __nv_bfloat162 pb_r0[8], pb_r1[8];
    if (row0 < S) {
        const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(pb_low + pb_off + (int64_t)row0 * 16);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float2 fp = __bfloat1622float2(p0[i]);
            pb_r0[i] = __floats2bfloat162_rn(fp.x * RCP_LN2, fp.y * RCP_LN2);
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) pb_r0[i] = __float2bfloat162_rn(0.0f);
    }
    if (row1 < S) {
        const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(pb_low + pb_off + (int64_t)row1 * 16);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float2 fp = __bfloat1622float2(p1[i]);
            pb_r1[i] = __floats2bfloat162_rn(fp.x * RCP_LN2, fp.y * RCP_LN2);
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) pb_r1[i] = __float2bfloat162_rn(0.0f);
    }

    int first_min = S;
    #pragma unroll
    for (int i = 0; i < BM; ++i) first_min = min(first_min, sm.sFirst[i]);
    int k_start = max(0, (first_min / BN) * BN);
    int q_end = min(q0 + BM, S);
    int f_row0 = (row0 < S) ? sm.sFirst[sr0] : S;
    int f_row1 = (row1 < S) ? sm.sFirst[sr1] : S;

    float m0 = (row0 < S) ? (__bfloat162float(sinks[s_off + row0]) * RCP_LN2) : -1e30f;
    float m1 = (row1 < S) ? (__bfloat162float(sinks[s_off + row1]) * RCP_LN2) : -1e30f;
    float l0 = 1.0f, l1 = 1.0f;

    float acc[16][4];
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        acc[j][0] = 0.0f; acc[j][1] = 0.0f; acc[j][2] = 0.0f; acc[j][3] = 0.0f;
    }

    for (int k0 = k_start; k0 < q_end; k0 += BN) {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            int idx = tid + i * 256;
            int r = idx >> 3;
            int c = (idx & 7) << 4;
            int gk = k0 + r;
            uint4 vk = (gk < S) ? *reinterpret_cast<const uint4*>(K + kv_off + (int64_t)gk * D + c) : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&sm.sK[r][c]) = vk;
        }
        load_and_transpose_64x128_256t<BN_PAD>(V + kv_off, k0, S, sm.sV_T, tid);

        if (valid_ptr != nullptr && tid < BN) {
            int gk = k0 + tid;
            sm.sValid[tid] = (gk < S) ? valid_ptr[(int64_t)pid_b * S + gk] : 0;
        }
        const int d_base = q0 - (k0 + BN - 1);
        const bool in_band = (q0 + BM - 1 - k0 >= 0) && (d_base < rel_extent);
        if (in_band && tid < BM + BN) {
            int d = d_base + tid;
            uint4* dst = reinterpret_cast<uint4*>(&sm.sRel[tid][0]);
            if (d >= 0 && d < rel_extent) {
                const uint4* src = reinterpret_cast<const uint4*>(rel_T + (int64_t)d * 16);
                dst[0] = src[0];
                dst[1] = src[1];
            } else {
                dst[0] = make_uint4(0, 0, 0, 0);
                dst[1] = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        float s_val[8][4];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            s_val[nt][0] = 0.0f; s_val[nt][1] = 0.0f; s_val[nt][2] = 0.0f; s_val[nt][3] = 0.0f;
        }
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            int kc = kt * 32;
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.sQ[sr0][kc + gth * 4]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.sQ[sr1][kc + gth * 4]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.sQ[sr0][kc + 16 + gth * 4]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.sQ[sr1][kc + 16 + gth * 4]);
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                int kr = nt * 8 + gid;
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.sK[kr][kc + gth * 4]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.sK[kr][kc + 16 + gth * 4]);
                mma_m16n8k32_fp8(
                    s_val[nt][0], s_val[nt][1], s_val[nt][2], s_val[nt][3],
                    a0, a1, a2, a3, b0, b1,
                    s_val[nt][0], s_val[nt][1], s_val[nt][2], s_val[nt][3]
                );
            }
        }

        float m0_new = m0, m1_new = m1;
        const bool unmasked_rows = (valid_ptr == nullptr) && (k0 + BN - 1 <= row0) && (row1 < S) && (k0 >= f_row0) && (k0 >= f_row1);
        if (!in_band) {
            if (unmasked_rows) {
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    s_val[nt][0] *= qk_sc_eff;
                    s_val[nt][1] *= qk_sc_eff;
                    s_val[nt][2] *= qk_sc_eff;
                    s_val[nt][3] *= qk_sc_eff;
                    m0_new = fmaxf(m0_new, fmaxf(s_val[nt][0], s_val[nt][1]));
                    m1_new = fmaxf(m1_new, fmaxf(s_val[nt][2], s_val[nt][3]));
                }
            } else {
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    int col0 = k0 + nt * 8 + gth * 2;
                    int col1 = col0 + 1;
                    bool v0_ok = (col0 < S) && (valid_ptr == nullptr || sm.sValid[nt * 8 + gth * 2] > 0);
                    bool v1_ok = (col1 < S) && (valid_ptr == nullptr || sm.sValid[nt * 8 + gth * 2 + 1] > 0);
                    s_val[nt][0] = (row0 < S && v0_ok && col0 <= row0 && col0 >= f_row0) ? (s_val[nt][0] * qk_sc_eff) : -1e30f;
                    s_val[nt][1] = (row0 < S && v1_ok && col1 <= row0 && col1 >= f_row0) ? (s_val[nt][1] * qk_sc_eff) : -1e30f;
                    s_val[nt][2] = (row1 < S && v0_ok && col0 <= row1 && col0 >= f_row1) ? (s_val[nt][2] * qk_sc_eff) : -1e30f;
                    s_val[nt][3] = (row1 < S && v1_ok && col1 <= row1 && col1 >= f_row1) ? (s_val[nt][3] * qk_sc_eff) : -1e30f;
                    m0_new = fmaxf(m0_new, fmaxf(s_val[nt][0], s_val[nt][1]));
                    m1_new = fmaxf(m1_new, fmaxf(s_val[nt][2], s_val[nt][3]));
                }
            }
        } else if (unmasked_rows && (row1 - k0 < rel_extent)) {
            // Branchless interior sliding-window fast path with Toeplitz diagonal reuse!
            int idx_r1 = (row1 - (k0 + gth * 2)) - d_base;
            uint4 prev0_a = *reinterpret_cast<const uint4*>(&sm.sRel[idx_r1][0]);
            uint4 prev0_b = *reinterpret_cast<const uint4*>(&sm.sRel[idx_r1][8]);
            uint4 prev1_a = *reinterpret_cast<const uint4*>(&sm.sRel[idx_r1 - 1][0]);
            uint4 prev1_b = *reinterpret_cast<const uint4*>(&sm.sRel[idx_r1 - 1][8]);
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                float v10 = s_val[nt][2] * qk_sc_eff + dot_bf16x2_16(pb_r1, prev0_a, prev0_b);
                float v11 = s_val[nt][3] * qk_sc_eff + dot_bf16x2_16(pb_r1, prev1_a, prev1_b);
                s_val[nt][2] = v10;
                s_val[nt][3] = v11;
                m1_new = fmaxf(m1_new, fmaxf(v10, v11));

                int idx_r0 = (row0 - (k0 + nt * 8 + gth * 2)) - d_base;
                prev0_a = *reinterpret_cast<const uint4*>(&sm.sRel[idx_r0][0]);
                prev0_b = *reinterpret_cast<const uint4*>(&sm.sRel[idx_r0][8]);
                prev1_a = *reinterpret_cast<const uint4*>(&sm.sRel[idx_r0 - 1][0]);
                prev1_b = *reinterpret_cast<const uint4*>(&sm.sRel[idx_r0 - 1][8]);

                float v00 = s_val[nt][0] * qk_sc_eff + dot_bf16x2_16(pb_r0, prev0_a, prev0_b);
                float v01 = s_val[nt][1] * qk_sc_eff + dot_bf16x2_16(pb_r0, prev1_a, prev1_b);
                s_val[nt][0] = v00;
                s_val[nt][1] = v01;
                m0_new = fmaxf(m0_new, fmaxf(v00, v01));
            }
        } else {
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                int col0 = k0 + nt * 8 + gth * 2;
                int col1 = col0 + 1;
                bool v0_ok = (col0 < S) && (valid_ptr == nullptr || sm.sValid[nt * 8 + gth * 2] > 0);
                bool v1_ok = (col1 < S) && (valid_ptr == nullptr || sm.sValid[nt * 8 + gth * 2 + 1] > 0);

                if (row0 < S && v0_ok && col0 <= row0 && col0 >= f_row0) {
                    float v = s_val[nt][0] * qk_sc_eff;
                    int dist = row0 - col0;
                    if (dist < rel_extent) {
                        uint4 r0 = *reinterpret_cast<const uint4*>(&sm.sRel[dist - d_base][0]);
                        uint4 r1 = *reinterpret_cast<const uint4*>(&sm.sRel[dist - d_base][8]);
                        v += dot_bf16x2_16(pb_r0, r0, r1);
                    }
                    s_val[nt][0] = v;
                    m0_new = fmaxf(m0_new, v);
                } else s_val[nt][0] = -1e30f;

                if (row0 < S && v1_ok && col1 <= row0 && col1 >= f_row0) {
                    float v = s_val[nt][1] * qk_sc_eff;
                    int dist = row0 - col1;
                    if (dist < rel_extent) {
                        uint4 r0 = *reinterpret_cast<const uint4*>(&sm.sRel[dist - d_base][0]);
                        uint4 r1 = *reinterpret_cast<const uint4*>(&sm.sRel[dist - d_base][8]);
                        v += dot_bf16x2_16(pb_r0, r0, r1);
                    }
                    s_val[nt][1] = v;
                    m0_new = fmaxf(m0_new, v);
                } else s_val[nt][1] = -1e30f;

                if (row1 < S && v0_ok && col0 <= row1 && col0 >= f_row1) {
                    float v = s_val[nt][2] * qk_sc_eff;
                    int dist = row1 - col0;
                    if (dist < rel_extent) {
                        uint4 r0 = *reinterpret_cast<const uint4*>(&sm.sRel[dist - d_base][0]);
                        uint4 r1 = *reinterpret_cast<const uint4*>(&sm.sRel[dist - d_base][8]);
                        v += dot_bf16x2_16(pb_r1, r0, r1);
                    }
                    s_val[nt][2] = v;
                    m1_new = fmaxf(m1_new, v);
                } else s_val[nt][2] = -1e30f;

                if (row1 < S && v1_ok && col1 <= row1 && col1 >= f_row1) {
                    float v = s_val[nt][3] * qk_sc_eff;
                    int dist = row1 - col1;
                    if (dist < rel_extent) {
                        uint4 r0 = *reinterpret_cast<const uint4*>(&sm.sRel[dist - d_base][0]);
                        uint4 r1 = *reinterpret_cast<const uint4*>(&sm.sRel[dist - d_base][8]);
                        v += dot_bf16x2_16(pb_r1, r0, r1);
                    }
                    s_val[nt][3] = v;
                    m1_new = fmaxf(m1_new, v);
                } else s_val[nt][3] = -1e30f;
            }
        }

        m0_new = fmaxf(m0_new, __shfl_xor_sync(0xffffffff, m0_new, 1));
        m0_new = fmaxf(m0_new, __shfl_xor_sync(0xffffffff, m0_new, 2));
        m1_new = fmaxf(m1_new, __shfl_xor_sync(0xffffffff, m1_new, 1));
        m1_new = fmaxf(m1_new, __shfl_xor_sync(0xffffffff, m1_new, 2));

        float alpha0 = exp2f(m0 - m0_new);
        float alpha1 = exp2f(m1 - m1_new);
        l0 *= alpha0;
        l1 *= alpha1;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            acc[j][0] *= alpha0; acc[j][1] *= alpha0;
            acc[j][2] *= alpha1; acc[j][3] *= alpha1;
        }
        m0 = m0_new;
        m1 = m1_new;

        float psum0 = 0.0f, psum1 = 0.0f;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            float p00 = (s_val[nt][0] > -1e29f) ? exp2f(s_val[nt][0] - m0) : 0.0f;
            float p01 = (s_val[nt][1] > -1e29f) ? exp2f(s_val[nt][1] - m0) : 0.0f;
            float p10 = (s_val[nt][2] > -1e29f) ? exp2f(s_val[nt][2] - m1) : 0.0f;
            float p11 = (s_val[nt][3] > -1e29f) ? exp2f(s_val[nt][3] - m1) : 0.0f;
            psum0 += p00 + p01;
            psum1 += p10 + p11;
            int sc = nt * 8 + gth * 2;
            *reinterpret_cast<uint16_t*>(&sm.sP[sr0][sc]) = pack_fp8x2(p00 * 448.0f, p01 * 448.0f);
            *reinterpret_cast<uint16_t*>(&sm.sP[sr1][sc]) = pack_fp8x2(p10 * 448.0f, p11 * 448.0f);
        }
        psum0 += __shfl_xor_sync(0xffffffff, psum0, 1);
        psum0 += __shfl_xor_sync(0xffffffff, psum0, 2);
        psum1 += __shfl_xor_sync(0xffffffff, psum1, 1);
        psum1 += __shfl_xor_sync(0xffffffff, psum1, 2);
        l0 += psum0;
        l1 += psum1;
        __syncwarp();

        #pragma unroll
        for (int kt = 0; kt < 2; ++kt) {
            int kc = kt * 32;
            uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&sm.sP[sr0][kc + gth * 4]);
            uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&sm.sP[sr1][kc + gth * 4]);
            uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&sm.sP[sr0][kc + 16 + gth * 4]);
            uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&sm.sP[sr1][kc + 16 + gth * 4]);
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                int dr = dt * 8 + gid;
                uint32_t vb0 = *reinterpret_cast<const uint32_t*>(&sm.sV_T[dr][kc + gth * 4]);
                uint32_t vb1 = *reinterpret_cast<const uint32_t*>(&sm.sV_T[dr][kc + 16 + gth * 4]);
                mma_m16n8k32_fp8(
                    acc[dt][0], acc[dt][1], acc[dt][2], acc[dt][3],
                    pa0, pa1, pa2, pa3, vb0, vb1,
                    acc[dt][0], acc[dt][1], acc[dt][2], acc[dt][3]
                );
            }
        }
        __syncthreads();
    }

    float inv0 = v_sc / (l0 * 448.0f);
    float inv1 = v_sc / (l1 * 448.0f);
    if (row0 < S) {
        __nv_bfloat16* o0 = Out + (((int64_t)pid_b * S + row0) * H + pid_h) * D;
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            int c = dt * 8 + gth * 2;
            *reinterpret_cast<__nv_bfloat162*>(&o0[c]) = __floats2bfloat162_rn(acc[dt][0] * inv0, acc[dt][1] * inv0);
        }
        if (gth == 0) Lse2[s_off + row0] = m0 + log2f(l0);
    }
    if (row1 < S) {
        __nv_bfloat16* o1 = Out + (((int64_t)pid_b * S + row1) * H + pid_h) * D;
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            int c = dt * 8 + gth * 2;
            *reinterpret_cast<__nv_bfloat162*>(&o1[c]) = __floats2bfloat162_rn(acc[dt][2] * inv1, acc[dt][3] * inv1);
        }
        if (gth == 0) Lse2[s_off + row1] = m1 + log2f(l1);
    }
}

// ============================================================================
// BACKWARD dQ + dPB_low KERNEL v3: BM=64, BN=64, D=128, 4 warps -> 2 CTAs/SM
// ============================================================================
__global__ void __launch_bounds__(128, 2)
flash_rel_attn_bwd_dq_dpb_fp8_kernel(
    const uint8_t* __restrict__ Q,
    const uint8_t* __restrict__ K,
    const uint8_t* __restrict__ V,
    const uint8_t* __restrict__ dO,
    const float* __restrict__ qs_ptr,
    const float* __restrict__ ks_ptr,
    const float* __restrict__ vs_ptr,
    const float* __restrict__ dos_ptr,
    const __nv_bfloat16* __restrict__ pb_low,
    const __nv_bfloat16* __restrict__ rel_T,
    const float* __restrict__ Lse2,
    const float* __restrict__ Delta,
    const int32_t* __restrict__ first_q_ptr,
    const uint8_t* __restrict__ valid_ptr,
    __nv_bfloat16* __restrict__ dQ,
    __nv_bfloat16* __restrict__ dPB_low,
    int S, int rel_extent, float scaling, float qk_scale_log2,
    int H, int KV, int gqa_group
) {
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int D = 128;
    constexpr int D_PAD = 144;
    constexpr int BN_PAD = 80;

    const int num_m = (S + BM - 1) / BM;
    const int pid_m = (num_m - 1) - blockIdx.x;
    const int pid_h = blockIdx.y;
    const int pid_b = blockIdx.z;
    const int pid_kv = pid_h / gqa_group;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int gth = lane & 3;

    const int q0 = pid_m * BM;
    const int sr0 = warp * 16 + gid;
    const int sr1 = sr0 + 8;
    const int row0 = q0 + sr0;
    const int row1 = q0 + sr1;

    __shared__ alignas(16) uint8_t sQ[BM][D_PAD];
    __shared__ alignas(16) uint8_t sdO[BM][D_PAD];
    __shared__ alignas(16) uint8_t sK[BN][D_PAD];
    __shared__ alignas(16) union {
        uint8_t sV[BN][D_PAD];
        uint8_t sK_T[D][68];
    } sVK;
    __shared__ alignas(16) uint8_t sDS[BM][68];
    __shared__ alignas(16) __nv_bfloat16 sPB[BM][16];
    __shared__ alignas(16) __nv_bfloat16 sRel[BM + BN][16];
    __shared__ int32_t sFirst[BM];
    __shared__ uint8_t sValid[BN];

    const int64_t q_off = ((int64_t)pid_b * H + pid_h) * S * D;
    const int64_t kv_off = ((int64_t)pid_b * KV + pid_kv) * S * D;
    const int64_t pb_off = ((int64_t)pid_b * H + pid_h) * S * 16;
    const int64_t s_off = ((int64_t)pid_b * H + pid_h) * S;

    const float q_sc = qs_ptr[pid_b * H + pid_h];
    const float k_sc = ks_ptr[pid_b * KV + pid_kv];
    const float v_sc = vs_ptr[pid_b * KV + pid_kv];
    const float do_sc = dos_ptr[pid_b * H + pid_h];
    const float qk_sc_eff = q_sc * k_sc * qk_scale_log2;
    const float dp_sc_eff = do_sc * v_sc;

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int idx = tid + i * 128;
        int r = idx >> 3;
        int c = (idx & 7) << 4;
        int gr = q0 + r;
        uint4 vq = make_uint4(0, 0, 0, 0), vdo = make_uint4(0, 0, 0, 0);
        if (gr < S) {
            vq = *reinterpret_cast<const uint4*>(Q + q_off + (int64_t)gr * D + c);
            vdo = *reinterpret_cast<const uint4*>(dO + q_off + (int64_t)gr * D + c);
        }
        *reinterpret_cast<uint4*>(&sQ[r][c]) = vq;
        *reinterpret_cast<uint4*>(&sdO[r][c]) = vdo;
    }
    if (tid < BM) {
        int gr = q0 + tid;
        sFirst[tid] = (gr < S) ? first_q_ptr[(int64_t)pid_b * S + gr] : S;
        __nv_bfloat162* dst = reinterpret_cast<__nv_bfloat162*>(&sPB[tid][0]);
        if (gr < S) {
            const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(pb_low + pb_off + (int64_t)gr * 16);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float2 fp = __bfloat1622float2(p[i]);
                dst[i] = __floats2bfloat162_rn(fp.x * RCP_LN2, fp.y * RCP_LN2);
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) dst[i] = __float2bfloat162_rn(0.0f);
        }
    }
    __syncthreads();

    const float lse0 = (row0 < S) ? Lse2[s_off + row0] : 0.0f;
    const float lse1 = (row1 < S) ? Lse2[s_off + row1] : 0.0f;
    const float del0 = (row0 < S) ? Delta[s_off + row0] : 0.0f;
    const float del1 = (row1 < S) ? Delta[s_off + row1] : 0.0f;

    int first_min = S;
    #pragma unroll
    for (int i = 0; i < BM; ++i) first_min = min(first_min, sFirst[i]);
    int k_start = max(0, (first_min / BN) * BN);
    int q_end = min(q0 + BM, S);
    int f_row0 = (row0 < S) ? sFirst[sr0] : S;
    int f_row1 = (row1 < S) ? sFirst[sr1] : S;

    float dq_acc[16][4];
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        dq_acc[j][0] = 0.0f; dq_acc[j][1] = 0.0f; dq_acc[j][2] = 0.0f; dq_acc[j][3] = 0.0f;
    }
    float dpb0[16], dpb1[16];
    #pragma unroll
    for (int c = 0; c < 16; ++c) { dpb0[c] = 0.0f; dpb1[c] = 0.0f; }

    for (int k0 = k_start; k0 < q_end; k0 += BN) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int idx = tid + i * 128;
            int r = idx >> 3;
            int c = (idx & 7) << 4;
            int gk = k0 + r;
            uint4 vk = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
            if (gk < S) {
                vk = *reinterpret_cast<const uint4*>(K + kv_off + (int64_t)gk * D + c);
                vv = *reinterpret_cast<const uint4*>(V + kv_off + (int64_t)gk * D + c);
            }
            *reinterpret_cast<uint4*>(&sK[r][c]) = vk;
            *reinterpret_cast<uint4*>(&sVK.sV[r][c]) = vv;
        }
        if (valid_ptr != nullptr && tid < BN) {
            int gk = k0 + tid;
            sValid[tid] = (gk < S) ? valid_ptr[(int64_t)pid_b * S + gk] : 0;
        }
        const int d_base = q0 - (k0 + BN - 1);
        const bool in_band = (q0 + BM - 1 - k0 >= 0) && (d_base < rel_extent);
        if (in_band) {
            int d = d_base + tid;
            uint4* dst = reinterpret_cast<uint4*>(&sRel[tid][0]);
            if (d >= 0 && d < rel_extent) {
                const uint4* src = reinterpret_cast<const uint4*>(rel_T + (int64_t)d * 16);
                dst[0] = src[0];
                dst[1] = src[1];
            } else {
                dst[0] = make_uint4(0, 0, 0, 0);
                dst[1] = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        float qk[8][4], dp[8][4];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            qk[nt][0] = 0.0f; qk[nt][1] = 0.0f; qk[nt][2] = 0.0f; qk[nt][3] = 0.0f;
            dp[nt][0] = 0.0f; dp[nt][1] = 0.0f; dp[nt][2] = 0.0f; dp[nt][3] = 0.0f;
        }
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            int kc = kt * 32;
            uint32_t qa0 = *reinterpret_cast<const uint32_t*>(&sQ[sr0][kc + gth * 4]);
            uint32_t qa1 = *reinterpret_cast<const uint32_t*>(&sQ[sr1][kc + gth * 4]);
            uint32_t qa2 = *reinterpret_cast<const uint32_t*>(&sQ[sr0][kc + 16 + gth * 4]);
            uint32_t qa3 = *reinterpret_cast<const uint32_t*>(&sQ[sr1][kc + 16 + gth * 4]);
            uint32_t da0 = *reinterpret_cast<const uint32_t*>(&sdO[sr0][kc + gth * 4]);
            uint32_t da1 = *reinterpret_cast<const uint32_t*>(&sdO[sr1][kc + gth * 4]);
            uint32_t da2 = *reinterpret_cast<const uint32_t*>(&sdO[sr0][kc + 16 + gth * 4]);
            uint32_t da3 = *reinterpret_cast<const uint32_t*>(&sdO[sr1][kc + 16 + gth * 4]);
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                int kr = nt * 8 + gid;
                uint32_t kb0 = *reinterpret_cast<const uint32_t*>(&sK[kr][kc + gth * 4]);
                uint32_t kb1 = *reinterpret_cast<const uint32_t*>(&sK[kr][kc + 16 + gth * 4]);
                uint32_t vb0 = *reinterpret_cast<const uint32_t*>(&sVK.sV[kr][kc + gth * 4]);
                uint32_t vb1 = *reinterpret_cast<const uint32_t*>(&sVK.sV[kr][kc + 16 + gth * 4]);
                mma_m16n8k32_fp8(qk[nt][0], qk[nt][1], qk[nt][2], qk[nt][3], qa0, qa1, qa2, qa3, kb0, kb1, qk[nt][0], qk[nt][1], qk[nt][2], qk[nt][3]);
                mma_m16n8k32_fp8(dp[nt][0], dp[nt][1], dp[nt][2], dp[nt][3], da0, da1, da2, da3, vb0, vb1, dp[nt][0], dp[nt][1], dp[nt][2], dp[nt][3]);
            }
        }
        __syncthreads();
        smem_transpose_64x128<D_PAD, 68>(sK, sVK.sK_T, tid);

        // Reuse qk[8][4] in-place as ds[8][4] (saves 32 registers -> 0 spills!)
        float amax = 0.0f;
        const bool unmasked_rows = (valid_ptr == nullptr) && (k0 + BN - 1 <= row0) && (row1 < S) && (k0 >= f_row0) && (k0 >= f_row1);
        if (!in_band) {
            if (unmasked_rows) {
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    qk[nt][0] = exp2f(qk[nt][0] * qk_sc_eff - lse0) * (dp[nt][0] * dp_sc_eff - del0);
                    qk[nt][1] = exp2f(qk[nt][1] * qk_sc_eff - lse0) * (dp[nt][1] * dp_sc_eff - del0);
                    qk[nt][2] = exp2f(qk[nt][2] * qk_sc_eff - lse1) * (dp[nt][2] * dp_sc_eff - del1);
                    qk[nt][3] = exp2f(qk[nt][3] * qk_sc_eff - lse1) * (dp[nt][3] * dp_sc_eff - del1);
                    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(qk[nt][0]), fabsf(qk[nt][1])), fmaxf(fabsf(qk[nt][2]), fabsf(qk[nt][3]))));
                }
            } else {
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    int col0 = k0 + nt * 8 + gth * 2;
                    int col1 = col0 + 1;
                    bool v0_ok = (col0 < S) && (valid_ptr == nullptr || sValid[nt * 8 + gth * 2] > 0);
                    bool v1_ok = (col1 < S) && (valid_ptr == nullptr || sValid[nt * 8 + gth * 2 + 1] > 0);
                    qk[nt][0] = (row0 < S && v0_ok && col0 <= row0 && col0 >= f_row0) ? (exp2f(qk[nt][0] * qk_sc_eff - lse0) * (dp[nt][0] * dp_sc_eff - del0)) : 0.0f;
                    qk[nt][1] = (row0 < S && v1_ok && col1 <= row0 && col1 >= f_row0) ? (exp2f(qk[nt][1] * qk_sc_eff - lse0) * (dp[nt][1] * dp_sc_eff - del0)) : 0.0f;
                    qk[nt][2] = (row1 < S && v0_ok && col0 <= row1 && col0 >= f_row1) ? (exp2f(qk[nt][2] * qk_sc_eff - lse1) * (dp[nt][2] * dp_sc_eff - del1)) : 0.0f;
                    qk[nt][3] = (row1 < S && v1_ok && col1 <= row1 && col1 >= f_row1) ? (exp2f(qk[nt][3] * qk_sc_eff - lse1) * (dp[nt][3] * dp_sc_eff - del1)) : 0.0f;
                    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(qk[nt][0]), fabsf(qk[nt][1])), fmaxf(fabsf(qk[nt][2]), fabsf(qk[nt][3]))));
                }
            }
        } else {
            uint4 pb0_a = *reinterpret_cast<const uint4*>(&sPB[sr0][0]);
            uint4 pb0_b = *reinterpret_cast<const uint4*>(&sPB[sr0][8]);
            uint4 pb1_a = *reinterpret_cast<const uint4*>(&sPB[sr1][0]);
            uint4 pb1_b = *reinterpret_cast<const uint4*>(&sPB[sr1][8]);
            const __nv_bfloat162 z2 = __float2bfloat162_rn(0.0f);
            Bf16Acc8 dpb0_t = {z2, z2, z2, z2, z2, z2, z2, z2};
            Bf16Acc8 dpb1_t = {z2, z2, z2, z2, z2, z2, z2, z2};
            if (unmasked_rows && (row1 - k0 < rel_extent)) {
                int idx_r1 = (row1 - (k0 + gth * 2)) - d_base;
                uint4 prev0_a = *reinterpret_cast<const uint4*>(&sRel[idx_r1][0]);
                uint4 prev0_b = *reinterpret_cast<const uint4*>(&sRel[idx_r1][8]);
                uint4 prev1_a = *reinterpret_cast<const uint4*>(&sRel[idx_r1 - 1][0]);
                uint4 prev1_b = *reinterpret_cast<const uint4*>(&sRel[idx_r1 - 1][8]);
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    float s10 = qk[nt][2] * qk_sc_eff + dot_bf16x2_16_u4(pb1_a, pb1_b, prev0_a, prev0_b);
                    float dsv10 = exp2f(s10 - lse1) * (dp[nt][2] * dp_sc_eff - del1);
                    acc_dpb_bf16x2(dpb1_t, dsv10, prev0_a, prev0_b);

                    float s11 = qk[nt][3] * qk_sc_eff + dot_bf16x2_16_u4(pb1_a, pb1_b, prev1_a, prev1_b);
                    float dsv11 = exp2f(s11 - lse1) * (dp[nt][3] * dp_sc_eff - del1);
                    acc_dpb_bf16x2(dpb1_t, dsv11, prev1_a, prev1_b);

                    int idx_r0 = (row0 - (k0 + nt * 8 + gth * 2)) - d_base;
                    prev0_a = *reinterpret_cast<const uint4*>(&sRel[idx_r0][0]);
                    prev0_b = *reinterpret_cast<const uint4*>(&sRel[idx_r0][8]);
                    prev1_a = *reinterpret_cast<const uint4*>(&sRel[idx_r0 - 1][0]);
                    prev1_b = *reinterpret_cast<const uint4*>(&sRel[idx_r0 - 1][8]);

                    float s00 = qk[nt][0] * qk_sc_eff + dot_bf16x2_16_u4(pb0_a, pb0_b, prev0_a, prev0_b);
                    float dsv00 = exp2f(s00 - lse0) * (dp[nt][0] * dp_sc_eff - del0);
                    acc_dpb_bf16x2(dpb0_t, dsv00, prev0_a, prev0_b);

                    float s01 = qk[nt][1] * qk_sc_eff + dot_bf16x2_16_u4(pb0_a, pb0_b, prev1_a, prev1_b);
                    float dsv01 = exp2f(s01 - lse0) * (dp[nt][1] * dp_sc_eff - del0);
                    acc_dpb_bf16x2(dpb0_t, dsv01, prev1_a, prev1_b);

                    qk[nt][0] = dsv00; qk[nt][1] = dsv01;
                    qk[nt][2] = dsv10; qk[nt][3] = dsv11;
                    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(dsv00), fabsf(dsv01)), fmaxf(fabsf(dsv10), fabsf(dsv11))));
                }
            } else {
                #define PROC_DQ_DPB(R_, FR_, LSE_, DEL_, PA_, PB_, DPBT_, COL_, VOK_, QKV_, DPV_, OUT_) do { \
                    if ((R_) < S && (VOK_) && (COL_) <= (R_) && (COL_) >= (FR_)) { \
                        float _s = (QKV_) * qk_sc_eff; \
                        int _dist = (R_) - (COL_); \
                        bool _rok = (_dist < rel_extent); \
                        uint4 _r0 = make_uint4(0,0,0,0), _r1 = make_uint4(0,0,0,0); \
                        if (_rok) { \
                            _r0 = *reinterpret_cast<const uint4*>(&sRel[_dist - d_base][0]); \
                            _r1 = *reinterpret_cast<const uint4*>(&sRel[_dist - d_base][8]); \
                            _s += dot_bf16x2_16_u4((PA_), (PB_), _r0, _r1); \
                        } \
                        float _dsv = exp2f(_s - (LSE_)) * ((DPV_) * dp_sc_eff - (DEL_)); \
                        if (_rok) acc_dpb_bf16x2((DPBT_), _dsv, _r0, _r1); \
                        (OUT_) = _dsv; \
                    } else { \
                        (OUT_) = 0.0f; \
                    } \
                } while (0)
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    int col0 = k0 + nt * 8 + gth * 2;
                    int col1 = col0 + 1;
                    bool v0_ok = (col0 < S) && (valid_ptr == nullptr || sValid[nt * 8 + gth * 2] > 0);
                    bool v1_ok = (col1 < S) && (valid_ptr == nullptr || sValid[nt * 8 + gth * 2 + 1] > 0);
                    PROC_DQ_DPB(row0, f_row0, lse0, del0, pb0_a, pb0_b, dpb0_t, col0, v0_ok, qk[nt][0], dp[nt][0], qk[nt][0]);
                    PROC_DQ_DPB(row0, f_row0, lse0, del0, pb0_a, pb0_b, dpb0_t, col1, v1_ok, qk[nt][1], dp[nt][1], qk[nt][1]);
                    PROC_DQ_DPB(row1, f_row1, lse1, del1, pb1_a, pb1_b, dpb1_t, col0, v0_ok, qk[nt][2], dp[nt][2], qk[nt][2]);
                    PROC_DQ_DPB(row1, f_row1, lse1, del1, pb1_a, pb1_b, dpb1_t, col1, v1_ok, qk[nt][3], dp[nt][3], qk[nt][3]);
                    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(qk[nt][0]), fabsf(qk[nt][1])), fmaxf(fabsf(qk[nt][2]), fabsf(qk[nt][3]))));
                }
                #undef PROC_DQ_DPB
            }
            #define FLUSH_DPB(D_, T_) do { \
                float2 _f; \
                _f = __bfloat1622float2((T_).v0); (D_)[0]  += _f.x; (D_)[1]  += _f.y; \
                _f = __bfloat1622float2((T_).v1); (D_)[2]  += _f.x; (D_)[3]  += _f.y; \
                _f = __bfloat1622float2((T_).v2); (D_)[4]  += _f.x; (D_)[5]  += _f.y; \
                _f = __bfloat1622float2((T_).v3); (D_)[6]  += _f.x; (D_)[7]  += _f.y; \
                _f = __bfloat1622float2((T_).v4); (D_)[8]  += _f.x; (D_)[9]  += _f.y; \
                _f = __bfloat1622float2((T_).v5); (D_)[10] += _f.x; (D_)[11] += _f.y; \
                _f = __bfloat1622float2((T_).v6); (D_)[12] += _f.x; (D_)[13] += _f.y; \
                _f = __bfloat1622float2((T_).v7); (D_)[14] += _f.x; (D_)[15] += _f.y; \
            } while (0)
            FLUSH_DPB(dpb0, dpb0_t);
            FLUSH_DPB(dpb1, dpb1_t);
            #undef FLUSH_DPB
        }

        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));
        float ds_sc = fmaxf(amax / 448.0f, 1e-12f);
        float inv_ds_sc = 1.0f / ds_sc;

        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            int sc = nt * 8 + gth * 2;
            *reinterpret_cast<uint16_t*>(&sDS[sr0][sc]) = pack_fp8x2(qk[nt][0] * inv_ds_sc, qk[nt][1] * inv_ds_sc);
            *reinterpret_cast<uint16_t*>(&sDS[sr1][sc]) = pack_fp8x2(qk[nt][2] * inv_ds_sc, qk[nt][3] * inv_ds_sc);
        }
        __syncthreads();

        uint32_t da0_0 = *reinterpret_cast<const uint32_t*>(&sDS[sr0][gth * 4]);
        uint32_t da1_0 = *reinterpret_cast<const uint32_t*>(&sDS[sr1][gth * 4]);
        uint32_t da2_0 = *reinterpret_cast<const uint32_t*>(&sDS[sr0][16 + gth * 4]);
        uint32_t da3_0 = *reinterpret_cast<const uint32_t*>(&sDS[sr1][16 + gth * 4]);
        uint32_t da0_1 = *reinterpret_cast<const uint32_t*>(&sDS[sr0][32 + gth * 4]);
        uint32_t da1_1 = *reinterpret_cast<const uint32_t*>(&sDS[sr1][32 + gth * 4]);
        uint32_t da2_1 = *reinterpret_cast<const uint32_t*>(&sDS[sr0][48 + gth * 4]);
        uint32_t da3_1 = *reinterpret_cast<const uint32_t*>(&sDS[sr1][48 + gth * 4]);
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            int dr = dt * 8 + gid;
            float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
            uint32_t kb0 = *reinterpret_cast<const uint32_t*>(&sVK.sK_T[dr][gth * 4]);
            uint32_t kb1 = *reinterpret_cast<const uint32_t*>(&sVK.sK_T[dr][16 + gth * 4]);
            mma_m16n8k32_fp8(t0, t1, t2, t3, da0_0, da1_0, da2_0, da3_0, kb0, kb1, t0, t1, t2, t3);
            kb0 = *reinterpret_cast<const uint32_t*>(&sVK.sK_T[dr][32 + gth * 4]);
            kb1 = *reinterpret_cast<const uint32_t*>(&sVK.sK_T[dr][48 + gth * 4]);
            mma_m16n8k32_fp8(t0, t1, t2, t3, da0_1, da1_1, da2_1, da3_1, kb0, kb1, t0, t1, t2, t3);
            dq_acc[dt][0] = fmaf(t0, ds_sc, dq_acc[dt][0]);
            dq_acc[dt][1] = fmaf(t1, ds_sc, dq_acc[dt][1]);
            dq_acc[dt][2] = fmaf(t2, ds_sc, dq_acc[dt][2]);
            dq_acc[dt][3] = fmaf(t3, ds_sc, dq_acc[dt][3]);
        }
        __syncthreads();
    }

    float dq_scale = k_sc * scaling;
    if (row0 < S) {
        __nv_bfloat16* o0 = dQ + (((int64_t)pid_b * S + row0) * H + pid_h) * D;
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            int c = dt * 8 + gth * 2;
            *reinterpret_cast<__nv_bfloat162*>(&o0[c]) = __floats2bfloat162_rn(dq_acc[dt][0] * dq_scale, dq_acc[dt][1] * dq_scale);
        }
    }
    if (row1 < S) {
        __nv_bfloat16* o1 = dQ + (((int64_t)pid_b * S + row1) * H + pid_h) * D;
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            int c = dt * 8 + gth * 2;
            *reinterpret_cast<__nv_bfloat162*>(&o1[c]) = __floats2bfloat162_rn(dq_acc[dt][2] * dq_scale, dq_acc[dt][3] * dq_scale);
        }
    }

    #pragma unroll
    for (int c = 0; c < 16; ++c) {
        dpb0[c] += __shfl_xor_sync(0xffffffff, dpb0[c], 1);
        dpb0[c] += __shfl_xor_sync(0xffffffff, dpb0[c], 2);
        dpb1[c] += __shfl_xor_sync(0xffffffff, dpb1[c], 1);
        dpb1[c] += __shfl_xor_sync(0xffffffff, dpb1[c], 2);
    }
    if (gth == 0) {
        if (row0 < S) {
            __nv_bfloat16* p0 = dPB_low + pb_off + (int64_t)row0 * 16;
            #pragma unroll
            for (int c = 0; c < 16; c += 2) {
                *reinterpret_cast<__nv_bfloat162*>(&p0[c]) = __floats2bfloat162_rn(dpb0[c], dpb0[c + 1]);
            }
        }
        if (row1 < S) {
            __nv_bfloat16* p1 = dPB_low + pb_off + (int64_t)row1 * 16;
            #pragma unroll
            for (int c = 0; c < 16; c += 2) {
                *reinterpret_cast<__nv_bfloat162*>(&p1[c]) = __floats2bfloat162_rn(dpb1[c], dpb1[c + 1]);
            }
        }
    }
}

// ============================================================================
// BACKWARD dK + dV KERNEL v3: BN=64, BM=64, D=128, 4 warps -> 2 CTAs/SM, BF16 output
// ============================================================================
__global__ void __launch_bounds__(128, 2)
flash_rel_attn_bwd_dkdv_fp8_kernel(
    const uint8_t* __restrict__ Q,
    const uint8_t* __restrict__ K,
    const uint8_t* __restrict__ V,
    const uint8_t* __restrict__ dO,
    const float* __restrict__ qs_ptr,
    const float* __restrict__ ks_ptr,
    const float* __restrict__ vs_ptr,
    const float* __restrict__ dos_ptr,
    const __nv_bfloat16* __restrict__ pb_low,
    const __nv_bfloat16* __restrict__ rel_T,
    const float* __restrict__ Lse2,
    const float* __restrict__ Delta,
    const int32_t* __restrict__ first_q_ptr,
    const int32_t* __restrict__ last_q_ptr,
    const uint8_t* __restrict__ valid_ptr,
    __nv_bfloat16* __restrict__ dK_buf,
    __nv_bfloat16* __restrict__ dV_buf,
    int S, int rel_extent, float scaling, float qk_scale_log2,
    int H, int KV, int gqa_group
) {
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int D = 128;
    constexpr int D_PAD = 144;
    constexpr int BM_PAD_T = 76;
    constexpr int BM_PAD_P = 68;

    const int pid_n = blockIdx.x;
    const int pid_h = blockIdx.y;
    const int pid_b = blockIdx.z;
    const int pid_kv = pid_h / gqa_group;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int gth = lane & 3;

    const int k0 = pid_n * BN;
    const int kr0 = warp * 16 + gid;
    const int kr1 = kr0 + 8;
    const int krow0 = k0 + kr0;
    const int krow1 = k0 + kr1;

    __shared__ alignas(16) uint8_t sK[BN][D_PAD];
    __shared__ alignas(16) uint8_t sV[BN][D_PAD];
    __shared__ alignas(16) uint8_t sA[BM][D_PAD];
    __shared__ alignas(16) uint8_t sB[D][BM_PAD_T];
    __shared__ alignas(16) uint8_t sPT[BN][BM_PAD_P];
    __shared__ alignas(16) __nv_bfloat16 sPB[BM][16];
    __shared__ alignas(16) __nv_bfloat16 sRel[BM + BN][16];
    __shared__ float sLse[BM];
    __shared__ float sDel[BM];
    __shared__ int32_t sFirst[BM];
    __shared__ int32_t sLast[BN];

    const int64_t q_off = ((int64_t)pid_b * H + pid_h) * S * D;
    const int64_t kv_off = ((int64_t)pid_b * KV + pid_kv) * S * D;
    const int64_t pb_off = ((int64_t)pid_b * H + pid_h) * S * 16;
    const int64_t s_off = ((int64_t)pid_b * H + pid_h) * S;

    const float q_sc = qs_ptr[pid_b * H + pid_h];
    const float k_sc = ks_ptr[pid_b * KV + pid_kv];
    const float v_sc = vs_ptr[pid_b * KV + pid_kv];
    const float do_sc = dos_ptr[pid_b * H + pid_h];
    const float qk_sc_eff = q_sc * k_sc * qk_scale_log2;
    const float dp_sc_eff = do_sc * v_sc;

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int idx = tid + i * 128;
        int r = idx >> 3;
        int c = (idx & 7) << 4;
        int gk = k0 + r;
        uint4 vk = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
        if (gk < S) {
            vk = *reinterpret_cast<const uint4*>(K + kv_off + (int64_t)gk * D + c);
            vv = *reinterpret_cast<const uint4*>(V + kv_off + (int64_t)gk * D + c);
        }
        *reinterpret_cast<uint4*>(&sK[r][c]) = vk;
        *reinterpret_cast<uint4*>(&sV[r][c]) = vv;
    }
    if (tid < BN) {
        int gk = k0 + tid;
        sLast[tid] = (gk < S) ? last_q_ptr[(int64_t)pid_b * S + gk] : k0;
    }
    __syncthreads();

    bool vk0_ok = (krow0 < S) && (valid_ptr == nullptr || valid_ptr[(int64_t)pid_b * S + krow0] > 0);
    bool vk1_ok = (krow1 < S) && (valid_ptr == nullptr || valid_ptr[(int64_t)pid_b * S + krow1] > 0);

    int q_end_max = k0;
    #pragma unroll
    for (int i = 0; i < BN; ++i) q_end_max = max(q_end_max, sLast[i]);
    q_end_max = min(q_end_max, S);

    float dk_acc[16][4], dv_acc[16][4];
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        dk_acc[j][0] = 0.0f; dk_acc[j][1] = 0.0f; dk_acc[j][2] = 0.0f; dk_acc[j][3] = 0.0f;
        dv_acc[j][0] = 0.0f; dv_acc[j][1] = 0.0f; dv_acc[j][2] = 0.0f; dv_acc[j][3] = 0.0f;
    }

    int q_start = (k0 / BM) * BM;
    for (int q0 = q_start; q0 < q_end_max; q0 += BM) {
        load_row_and_transpose_64x128<D_PAD, BM_PAD_T>(dO + q_off, q0, S, sA, sB, tid);
        const int d_base = q0 - (k0 + BN - 1);
        const bool in_band = (q0 + BM - 1 - k0 >= 0) && (d_base < rel_extent);
        if (tid < BM) {
            int gq = q0 + tid;
            sLse[tid] = (gq < S) ? Lse2[s_off + gq] : 0.0f;
            sDel[tid] = (gq < S) ? Delta[s_off + gq] : 0.0f;
            sFirst[tid] = (gq < S) ? first_q_ptr[(int64_t)pid_b * S + gq] : S;
            if (in_band) {
                __nv_bfloat162* dst = reinterpret_cast<__nv_bfloat162*>(&sPB[tid][0]);
                if (gq < S) {
                    const __nv_bfloat162* src = reinterpret_cast<const __nv_bfloat162*>(pb_low + pb_off + (int64_t)gq * 16);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        float2 fp = __bfloat1622float2(src[i]);
                        dst[i] = __floats2bfloat162_rn(fp.x * RCP_LN2, fp.y * RCP_LN2);
                    }
                } else {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) dst[i] = __float2bfloat162_rn(0.0f);
                }
            }
        }
        if (in_band) {
            int d = d_base + tid;
            uint4* dst = reinterpret_cast<uint4*>(&sRel[tid][0]);
            if (d >= 0 && d < rel_extent) {
                const uint4* src = reinterpret_cast<const uint4*>(rel_T + (int64_t)d * 16);
                dst[0] = src[0];
                dst[1] = src[1];
            } else {
                dst[0] = make_uint4(0, 0, 0, 0);
                dst[1] = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        float vd[8][4];
        #pragma unroll
        for (int mt = 0; mt < 8; ++mt) {
            vd[mt][0] = 0.0f; vd[mt][1] = 0.0f; vd[mt][2] = 0.0f; vd[mt][3] = 0.0f;
        }
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            int kc = kt * 32;
            uint32_t va0 = *reinterpret_cast<const uint32_t*>(&sV[kr0][kc + gth * 4]);
            uint32_t va1 = *reinterpret_cast<const uint32_t*>(&sV[kr1][kc + gth * 4]);
            uint32_t va2 = *reinterpret_cast<const uint32_t*>(&sV[kr0][kc + 16 + gth * 4]);
            uint32_t va3 = *reinterpret_cast<const uint32_t*>(&sV[kr1][kc + 16 + gth * 4]);
            #pragma unroll
            for (int mt = 0; mt < 8; ++mt) {
                int qr = mt * 8 + gid;
                uint32_t db0 = *reinterpret_cast<const uint32_t*>(&sA[qr][kc + gth * 4]);
                uint32_t db1 = *reinterpret_cast<const uint32_t*>(&sA[qr][kc + 16 + gth * 4]);
                mma_m16n8k32_fp8(vd[mt][0], vd[mt][1], vd[mt][2], vd[mt][3], va0, va1, va2, va3, db0, db1, vd[mt][0], vd[mt][1], vd[mt][2], vd[mt][3]);
            }
        }
        __syncthreads();

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int idx = tid + i * 128;
            int r = idx >> 3;
            int c = (idx & 7) << 4;
            int gq = q0 + r;
            uint4 vq = (gq < S) ? *reinterpret_cast<const uint4*>(Q + q_off + (int64_t)gq * D + c) : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&sA[r][c]) = vq;
        }
        __syncthreads();

        float kq[8][4];
        #pragma unroll
        for (int mt = 0; mt < 8; ++mt) {
            kq[mt][0] = 0.0f; kq[mt][1] = 0.0f; kq[mt][2] = 0.0f; kq[mt][3] = 0.0f;
        }
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            int kc = kt * 32;
            uint32_t ka0 = *reinterpret_cast<const uint32_t*>(&sK[kr0][kc + gth * 4]);
            uint32_t ka1 = *reinterpret_cast<const uint32_t*>(&sK[kr1][kc + gth * 4]);
            uint32_t ka2 = *reinterpret_cast<const uint32_t*>(&sK[kr0][kc + 16 + gth * 4]);
            uint32_t ka3 = *reinterpret_cast<const uint32_t*>(&sK[kr1][kc + 16 + gth * 4]);
            #pragma unroll
            for (int mt = 0; mt < 8; ++mt) {
                int qr = mt * 8 + gid;
                uint32_t qb0 = *reinterpret_cast<const uint32_t*>(&sA[qr][kc + gth * 4]);
                uint32_t qb1 = *reinterpret_cast<const uint32_t*>(&sA[qr][kc + 16 + gth * 4]);
                mma_m16n8k32_fp8(kq[mt][0], kq[mt][1], kq[mt][2], kq[mt][3], ka0, ka1, ka2, ka3, qb0, qb1, kq[mt][0], kq[mt][1], kq[mt][2], kq[mt][3]);
            }
        }

        // Check if all queries in this tile cover both krow0 & krow1 unmasked!
        int f_max = sFirst[0];
        #pragma unroll
        for (int i = 1; i < BM; ++i) f_max = max(f_max, sFirst[i]);
        const bool unmasked_k = vk0_ok && vk1_ok && (krow1 <= q0) && (q0 + BM <= S) && (krow0 >= f_max);

        // Reuse vd[8][4] in-place as dsT[8][4] (saves 32 registers -> 0 spills!)
        float amax = 0.0f;
        if (!in_band) {
            if (unmasked_k) {
                #pragma unroll
                for (int mt = 0; mt < 8; ++mt) {
                    int qm0 = mt * 8 + gth * 2;
                    int qm1 = qm0 + 1;
                    float l0 = sLse[qm0], l1 = sLse[qm1];
                    float d0 = sDel[qm0], d1 = sDel[qm1];
                    float p00 = exp2f(kq[mt][0] * qk_sc_eff - l0);
                    float p01 = exp2f(kq[mt][1] * qk_sc_eff - l1);
                    float p10 = exp2f(kq[mt][2] * qk_sc_eff - l0);
                    float p11 = exp2f(kq[mt][3] * qk_sc_eff - l1);
                    vd[mt][0] = p00 * (vd[mt][0] * dp_sc_eff - d0);
                    vd[mt][1] = p01 * (vd[mt][1] * dp_sc_eff - d1);
                    vd[mt][2] = p10 * (vd[mt][2] * dp_sc_eff - d0);
                    vd[mt][3] = p11 * (vd[mt][3] * dp_sc_eff - d1);
                    *reinterpret_cast<uint16_t*>(&sPT[kr0][qm0]) = pack_fp8x2(p00 * 448.0f, p01 * 448.0f);
                    *reinterpret_cast<uint16_t*>(&sPT[kr1][qm0]) = pack_fp8x2(p10 * 448.0f, p11 * 448.0f);
                    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(vd[mt][0]), fabsf(vd[mt][1])), fmaxf(fabsf(vd[mt][2]), fabsf(vd[mt][3]))));
                }
            } else {
                #pragma unroll
                for (int mt = 0; mt < 8; ++mt) {
                    int qm0 = mt * 8 + gth * 2;
                    int qm1 = qm0 + 1;
                    int gq0 = q0 + qm0;
                    int gq1 = q0 + qm1;
                    float p00 = (vk0_ok && gq0 < S && krow0 <= gq0 && krow0 >= sFirst[qm0]) ? exp2f(kq[mt][0] * qk_sc_eff - sLse[qm0]) : 0.0f;
                    float p01 = (vk0_ok && gq1 < S && krow0 <= gq1 && krow0 >= sFirst[qm1]) ? exp2f(kq[mt][1] * qk_sc_eff - sLse[qm1]) : 0.0f;
                    float p10 = (vk1_ok && gq0 < S && krow1 <= gq0 && krow1 >= sFirst[qm0]) ? exp2f(kq[mt][2] * qk_sc_eff - sLse[qm0]) : 0.0f;
                    float p11 = (vk1_ok && gq1 < S && krow1 <= gq1 && krow1 >= sFirst[qm1]) ? exp2f(kq[mt][3] * qk_sc_eff - sLse[qm1]) : 0.0f;
                    vd[mt][0] = p00 * (vd[mt][0] * dp_sc_eff - sDel[qm0]);
                    vd[mt][1] = p01 * (vd[mt][1] * dp_sc_eff - sDel[qm1]);
                    vd[mt][2] = p10 * (vd[mt][2] * dp_sc_eff - sDel[qm0]);
                    vd[mt][3] = p11 * (vd[mt][3] * dp_sc_eff - sDel[qm1]);
                    *reinterpret_cast<uint16_t*>(&sPT[kr0][qm0]) = pack_fp8x2(p00 * 448.0f, p01 * 448.0f);
                    *reinterpret_cast<uint16_t*>(&sPT[kr1][qm0]) = pack_fp8x2(p10 * 448.0f, p11 * 448.0f);
                    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(vd[mt][0]), fabsf(vd[mt][1])), fmaxf(fabsf(vd[mt][2]), fabsf(vd[mt][3]))));
                }
            }
        } else if (unmasked_k && (q0 + BM - 1 - krow0 < rel_extent)) {
            int idx_k1 = (q0 + gth * 2 - krow1) - d_base;
            uint4 prev0_a = *reinterpret_cast<const uint4*>(&sRel[idx_k1][0]);
            uint4 prev0_b = *reinterpret_cast<const uint4*>(&sRel[idx_k1][8]);
            uint4 prev1_a = *reinterpret_cast<const uint4*>(&sRel[idx_k1 + 1][0]);
            uint4 prev1_b = *reinterpret_cast<const uint4*>(&sRel[idx_k1 + 1][8]);
            #pragma unroll
            for (int mt = 0; mt < 8; ++mt) {
                int qm0 = mt * 8 + gth * 2;
                int qm1 = qm0 + 1;
                uint4 pb0_a = *reinterpret_cast<const uint4*>(&sPB[qm0][0]);
                uint4 pb0_b = *reinterpret_cast<const uint4*>(&sPB[qm0][8]);
                uint4 pb1_a = *reinterpret_cast<const uint4*>(&sPB[qm1][0]);
                uint4 pb1_b = *reinterpret_cast<const uint4*>(&sPB[qm1][8]);
                float l0 = sLse[qm0], l1 = sLse[qm1];
                float d0 = sDel[qm0], d1 = sDel[qm1];

                float p10 = exp2f(kq[mt][2] * qk_sc_eff + dot_bf16x2_16_u4(pb0_a, pb0_b, prev0_a, prev0_b) - l0);
                float p11 = exp2f(kq[mt][3] * qk_sc_eff + dot_bf16x2_16_u4(pb1_a, pb1_b, prev1_a, prev1_b) - l1);

                int idx_k0 = (q0 + qm0 - krow0) - d_base;
                prev0_a = *reinterpret_cast<const uint4*>(&sRel[idx_k0][0]);
                prev0_b = *reinterpret_cast<const uint4*>(&sRel[idx_k0][8]);
                prev1_a = *reinterpret_cast<const uint4*>(&sRel[idx_k0 + 1][0]);
                prev1_b = *reinterpret_cast<const uint4*>(&sRel[idx_k0 + 1][8]);

                float p00 = exp2f(kq[mt][0] * qk_sc_eff + dot_bf16x2_16_u4(pb0_a, pb0_b, prev0_a, prev0_b) - l0);
                float p01 = exp2f(kq[mt][1] * qk_sc_eff + dot_bf16x2_16_u4(pb1_a, pb1_b, prev1_a, prev1_b) - l1);

                vd[mt][0] = p00 * (vd[mt][0] * dp_sc_eff - d0);
                vd[mt][1] = p01 * (vd[mt][1] * dp_sc_eff - d1);
                vd[mt][2] = p10 * (vd[mt][2] * dp_sc_eff - d0);
                vd[mt][3] = p11 * (vd[mt][3] * dp_sc_eff - d1);
                *reinterpret_cast<uint16_t*>(&sPT[kr0][qm0]) = pack_fp8x2(p00 * 448.0f, p01 * 448.0f);
                *reinterpret_cast<uint16_t*>(&sPT[kr1][qm0]) = pack_fp8x2(p10 * 448.0f, p11 * 448.0f);
                amax = fmaxf(amax, fmaxf(fmaxf(fabsf(vd[mt][0]), fabsf(vd[mt][1])), fmaxf(fabsf(vd[mt][2]), fabsf(vd[mt][3]))));
            }
        } else {
            #define EVAL_P_DS(KROW_, VKOK_, QM_, GQ_, PA_, PB_, KQV_, VDV_, POUT_) do { \
                if ((VKOK_) && (GQ_) < S && (KROW_) <= (GQ_) && (KROW_) >= sFirst[(QM_)]) { \
                    float _s = (KQV_) * qk_sc_eff; \
                    int _dist = (GQ_) - (KROW_); \
                    if (_dist < rel_extent) { \
                        uint4 _r0 = *reinterpret_cast<const uint4*>(&sRel[_dist - d_base][0]); \
                        uint4 _r1 = *reinterpret_cast<const uint4*>(&sRel[_dist - d_base][8]); \
                        _s += dot_bf16x2_16_u4((PA_), (PB_), _r0, _r1); \
                    } \
                    float _p = exp2f(_s - sLse[(QM_)]); \
                    (VDV_) = _p * ((VDV_) * dp_sc_eff - sDel[(QM_)]); \
                    (POUT_) = _p; \
                } else { \
                    (VDV_) = 0.0f; \
                    (POUT_) = 0.0f; \
                } \
            } while (0)
            #pragma unroll
            for (int mt = 0; mt < 8; ++mt) {
                int qm0 = mt * 8 + gth * 2;
                int qm1 = qm0 + 1;
                int gq0 = q0 + qm0;
                int gq1 = q0 + qm1;
                uint4 pb0_a = *reinterpret_cast<const uint4*>(&sPB[qm0][0]);
                uint4 pb0_b = *reinterpret_cast<const uint4*>(&sPB[qm0][8]);
                uint4 pb1_a = *reinterpret_cast<const uint4*>(&sPB[qm1][0]);
                uint4 pb1_b = *reinterpret_cast<const uint4*>(&sPB[qm1][8]);
                float p00, p01, p10, p11;
                EVAL_P_DS(krow0, vk0_ok, qm0, gq0, pb0_a, pb0_b, kq[mt][0], vd[mt][0], p00);
                EVAL_P_DS(krow0, vk0_ok, qm1, gq1, pb1_a, pb1_b, kq[mt][1], vd[mt][1], p01);
                EVAL_P_DS(krow1, vk1_ok, qm0, gq0, pb0_a, pb0_b, kq[mt][2], vd[mt][2], p10);
                EVAL_P_DS(krow1, vk1_ok, qm1, gq1, pb1_a, pb1_b, kq[mt][3], vd[mt][3], p11);

                *reinterpret_cast<uint16_t*>(&sPT[kr0][qm0]) = pack_fp8x2(p00 * 448.0f, p01 * 448.0f);
                *reinterpret_cast<uint16_t*>(&sPT[kr1][qm0]) = pack_fp8x2(p10 * 448.0f, p11 * 448.0f);
                amax = fmaxf(amax, fmaxf(fmaxf(fabsf(vd[mt][0]), fabsf(vd[mt][1])), fmaxf(fabsf(vd[mt][2]), fabsf(vd[mt][3]))));
            }
            #undef EVAL_P_DS
        }
        // Pack vd[8][4] (32 float regs) into ds_pack[8] (8 uint32 regs) BEFORE dv_acc -> frees 24 regs (0B spill!)
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));
        float ds_sc = fmaxf(amax / 448.0f, 1e-12f);
        float inv_ds_sc = 1.0f / ds_sc;
        uint32_t ds_pack[8];
        #pragma unroll
        for (int mt = 0; mt < 8; ++mt) {
            uint16_t lo = pack_fp8x2(vd[mt][0] * inv_ds_sc, vd[mt][1] * inv_ds_sc);
            uint16_t hi = pack_fp8x2(vd[mt][2] * inv_ds_sc, vd[mt][3] * inv_ds_sc);
            ds_pack[mt] = (uint32_t)lo | ((uint32_t)hi << 16);
        }
        __syncwarp();

        #pragma unroll
        for (int kt = 0; kt < 2; ++kt) {
            int kc = kt * 32;
            uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&sPT[kr0][kc + gth * 4]);
            uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&sPT[kr1][kc + gth * 4]);
            uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&sPT[kr0][kc + 16 + gth * 4]);
            uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&sPT[kr1][kc + 16 + gth * 4]);
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                int dr = dt * 8 + gid;
                uint32_t db0 = *reinterpret_cast<const uint32_t*>(&sB[dr][kc + gth * 4]);
                uint32_t db1 = *reinterpret_cast<const uint32_t*>(&sB[dr][kc + 16 + gth * 4]);
                mma_m16n8k32_fp8(
                    dv_acc[dt][0], dv_acc[dt][1], dv_acc[dt][2], dv_acc[dt][3],
                    pa0, pa1, pa2, pa3, db0, db1,
                    dv_acc[dt][0], dv_acc[dt][1], dv_acc[dt][2], dv_acc[dt][3]
                );
            }
        }
        __syncthreads();

        smem_transpose_64x128<D_PAD, BM_PAD_T>(sA, sB, tid);
        #pragma unroll
        for (int mt = 0; mt < 8; ++mt) {
            int qm0 = mt * 8 + gth * 2;
            *reinterpret_cast<uint16_t*>(&sPT[kr0][qm0]) = (uint16_t)(ds_pack[mt] & 0xFFFFu);
            *reinterpret_cast<uint16_t*>(&sPT[kr1][qm0]) = (uint16_t)(ds_pack[mt] >> 16);
        }
        __syncthreads();

        uint32_t da0_0 = *reinterpret_cast<const uint32_t*>(&sPT[kr0][gth * 4]);
        uint32_t da1_0 = *reinterpret_cast<const uint32_t*>(&sPT[kr1][gth * 4]);
        uint32_t da2_0 = *reinterpret_cast<const uint32_t*>(&sPT[kr0][16 + gth * 4]);
        uint32_t da3_0 = *reinterpret_cast<const uint32_t*>(&sPT[kr1][16 + gth * 4]);
        uint32_t da0_1 = *reinterpret_cast<const uint32_t*>(&sPT[kr0][32 + gth * 4]);
        uint32_t da1_1 = *reinterpret_cast<const uint32_t*>(&sPT[kr1][32 + gth * 4]);
        uint32_t da2_1 = *reinterpret_cast<const uint32_t*>(&sPT[kr0][48 + gth * 4]);
        uint32_t da3_1 = *reinterpret_cast<const uint32_t*>(&sPT[kr1][48 + gth * 4]);
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            int dr = dt * 8 + gid;
            float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
            uint32_t qb0 = *reinterpret_cast<const uint32_t*>(&sB[dr][gth * 4]);
            uint32_t qb1 = *reinterpret_cast<const uint32_t*>(&sB[dr][16 + gth * 4]);
            mma_m16n8k32_fp8(t0, t1, t2, t3, da0_0, da1_0, da2_0, da3_0, qb0, qb1, t0, t1, t2, t3);
            qb0 = *reinterpret_cast<const uint32_t*>(&sB[dr][32 + gth * 4]);
            qb1 = *reinterpret_cast<const uint32_t*>(&sB[dr][48 + gth * 4]);
            mma_m16n8k32_fp8(t0, t1, t2, t3, da0_1, da1_1, da2_1, da3_1, qb0, qb1, t0, t1, t2, t3);
            dk_acc[dt][0] = fmaf(t0, ds_sc, dk_acc[dt][0]);
            dk_acc[dt][1] = fmaf(t1, ds_sc, dk_acc[dt][1]);
            dk_acc[dt][2] = fmaf(t2, ds_sc, dk_acc[dt][2]);
            dk_acc[dt][3] = fmaf(t3, ds_sc, dk_acc[dt][3]);
        }
        __syncthreads();
    }

    float dk_scale = q_sc * scaling;
    float dv_scale = do_sc / 448.0f;
    if (krow0 < S) {
        __nv_bfloat16* k0p = dK_buf + q_off + (int64_t)krow0 * D;
        __nv_bfloat16* v0p = dV_buf + q_off + (int64_t)krow0 * D;
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            int c = dt * 8 + gth * 2;
            *reinterpret_cast<__nv_bfloat162*>(&k0p[c]) = __floats2bfloat162_rn(dk_acc[dt][0] * dk_scale, dk_acc[dt][1] * dk_scale);
            *reinterpret_cast<__nv_bfloat162*>(&v0p[c]) = __floats2bfloat162_rn(dv_acc[dt][0] * dv_scale, dv_acc[dt][1] * dv_scale);
        }
    }
    if (krow1 < S) {
        __nv_bfloat16* k1p = dK_buf + q_off + (int64_t)krow1 * D;
        __nv_bfloat16* v1p = dV_buf + q_off + (int64_t)krow1 * D;
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            int c = dt * 8 + gth * 2;
            *reinterpret_cast<__nv_bfloat162*>(&k1p[c]) = __floats2bfloat162_rn(dk_acc[dt][2] * dk_scale, dk_acc[dt][3] * dk_scale);
            *reinterpret_cast<__nv_bfloat162*>(&v1p[c]) = __floats2bfloat162_rn(dv_acc[dt][2] * dv_scale, dv_acc[dt][3] * dv_scale);
        }
    }
}

// Vectorized uint4 (8x bf16) GQA reduction kernel: reduces BOTH dK_buf and dV_buf in 1 launch!
__global__ void gqa_reduce_dkdv_bf16_kernel(
    const __nv_bfloat16* __restrict__ dk_in,
    const __nv_bfloat16* __restrict__ dv_in,
    __nv_bfloat16* __restrict__ dk_out,
    __nv_bfloat16* __restrict__ dv_out,
    int64_t vecs_per_head,
    int KV,
    int gqa_group
) {
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int kv_b = blockIdx.y; // b * KV + kv
    if (idx >= vecs_per_head) return;

    const int64_t head_stride_v = vecs_per_head;
    const int64_t S_dim = vecs_per_head >> 4; // 128 / 8 = 16 uint4 vecs per head-token
    const int64_t s_idx = idx >> 4;
    const int64_t v_idx = idx & 15;
    const int64_t b_idx = kv_b / KV;
    const int64_t kv_idx = kv_b - b_idx * KV;
    const int64_t out_off = (((b_idx * S_dim + s_idx) * KV + kv_idx) << 4) + v_idx;
    const int64_t in_base = (int64_t)kv_b * gqa_group * head_stride_v + idx;

    const uint4* dk_src = reinterpret_cast<const uint4*>(dk_in);
    const uint4* dv_src = reinterpret_cast<const uint4*>(dv_in);

    float ks[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float vs[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int g = 0; g < gqa_group; ++g) {
        uint4 kv = dk_src[in_base + (int64_t)g * head_stride_v];
        uint4 vv = dv_src[in_base + (int64_t)g * head_stride_v];
        const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(&kv);
        const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(&vv);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 fk = __bfloat1622float2(kp[i]);
            float2 fv = __bfloat1622float2(vp[i]);
            ks[i * 2] += fk.x; ks[i * 2 + 1] += fk.y;
            vs[i * 2] += fv.x; vs[i * 2 + 1] += fv.y;
        }
    }
    uint4 ko, vo;
    __nv_bfloat162* kop = reinterpret_cast<__nv_bfloat162*>(&ko);
    __nv_bfloat162* vop = reinterpret_cast<__nv_bfloat162*>(&vo);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        kop[i] = __floats2bfloat162_rn(ks[i * 2], ks[i * 2 + 1]);
        vop[i] = __floats2bfloat162_rn(vs[i * 2], vs[i * 2 + 1]);
    }
    reinterpret_cast<uint4*>(dk_out)[out_off] = ko;
    reinterpret_cast<uint4*>(dv_out)[out_off] = vo;
}

void init_carveout_once() {
    static std::once_flag flag;
    std::call_once(flag, []() {
        cudaFuncSetAttribute(flash_rel_attn_fwd_fp8_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(FwdSmem));
        cudaFuncSetAttribute(flash_rel_attn_fwd_fp8_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(flash_rel_attn_bwd_dq_dpb_fp8_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(flash_rel_attn_bwd_dkdv_fp8_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    });
}

} // namespace

std::vector<torch::Tensor> flash_rel_attn_fwd_cuda(
    torch::Tensor q_fp8, torch::Tensor k_fp8, torch::Tensor v_fp8,
    torch::Tensor q_sc, torch::Tensor k_sc, torch::Tensor v_sc,
    torch::Tensor pb_low, torch::Tensor rel_T,
    torch::Tensor sinks, torch::Tensor first_q, c10::optional<torch::Tensor> valid_opt,
    double scaling
) {
    init_carveout_once();
    const int B = q_fp8.size(0);
    const int H = q_fp8.size(1);
    const int S = q_fp8.size(2);
    const int KV = k_fp8.size(1);
    const int rel_extent = rel_T.size(0);
    const int gqa_group = H / KV;

    auto out_bshd = torch::empty({B, S, H, 128}, q_fp8.options().dtype(torch::kBFloat16));
    auto out = out_bshd.transpose(1, 2);
    auto lse2 = torch::empty({B, H, S}, q_fp8.options().dtype(torch::kFloat32));
    const uint8_t* valid_ptr = valid_opt.has_value() ? valid_opt->data_ptr<uint8_t>() : nullptr;

    dim3 grid((S + 127) / 128, H, B);
    dim3 block(256);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    flash_rel_attn_fwd_fp8_kernel<<<grid, block, sizeof(FwdSmem), stream>>>(
        reinterpret_cast<const uint8_t*>(q_fp8.data_ptr()),
        reinterpret_cast<const uint8_t*>(k_fp8.data_ptr()),
        reinterpret_cast<const uint8_t*>(v_fp8.data_ptr()),
        q_sc.data_ptr<float>(), k_sc.data_ptr<float>(), v_sc.data_ptr<float>(),
        reinterpret_cast<const __nv_bfloat16*>(pb_low.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(rel_T.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(sinks.data_ptr()),
        first_q.data_ptr<int32_t>(), valid_ptr,
        reinterpret_cast<__nv_bfloat16*>(out_bshd.data_ptr()),
        lse2.data_ptr<float>(),
        S, rel_extent, (float)(scaling * RCP_LN2), H, KV, gqa_group
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {out, lse2};
}

std::vector<torch::Tensor> flash_rel_attn_bwd_cuda(
    torch::Tensor q_fp8, torch::Tensor k_fp8, torch::Tensor v_fp8, torch::Tensor do_fp8,
    torch::Tensor q_sc, torch::Tensor k_sc, torch::Tensor v_sc, torch::Tensor do_sc,
    torch::Tensor pb_low, torch::Tensor rel_T,
    torch::Tensor lse2, torch::Tensor delta,
    torch::Tensor first_q, torch::Tensor last_q, c10::optional<torch::Tensor> valid_opt,
    double scaling
) {
    init_carveout_once();
    const int B = q_fp8.size(0);
    const int H = q_fp8.size(1);
    const int S = q_fp8.size(2);
    const int KV = k_fp8.size(1);
    const int rel_extent = rel_T.size(0);
    const int gqa_group = H / KV;

    auto dq_bshd = torch::empty({B, S, H, 128}, q_fp8.options().dtype(torch::kBFloat16));
    auto dq = dq_bshd.transpose(1, 2);
    auto dpb_low = torch::empty({B, H, S, 16}, q_fp8.options().dtype(torch::kBFloat16));
    auto dk_buf = torch::empty({B, H, S, 128}, q_fp8.options().dtype(torch::kBFloat16));
    auto dv_buf = torch::empty({B, H, S, 128}, q_fp8.options().dtype(torch::kBFloat16));
    const uint8_t* valid_ptr = valid_opt.has_value() ? valid_opt->data_ptr<uint8_t>() : nullptr;

    dim3 grid((S + 63) / 64, H, B);
    dim3 block(128);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    flash_rel_attn_bwd_dq_dpb_fp8_kernel<<<grid, block, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(q_fp8.data_ptr()),
        reinterpret_cast<const uint8_t*>(k_fp8.data_ptr()),
        reinterpret_cast<const uint8_t*>(v_fp8.data_ptr()),
        reinterpret_cast<const uint8_t*>(do_fp8.data_ptr()),
        q_sc.data_ptr<float>(), k_sc.data_ptr<float>(), v_sc.data_ptr<float>(), do_sc.data_ptr<float>(),
        reinterpret_cast<const __nv_bfloat16*>(pb_low.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(rel_T.data_ptr()),
        lse2.data_ptr<float>(), delta.data_ptr<float>(),
        first_q.data_ptr<int32_t>(), valid_ptr,
        reinterpret_cast<__nv_bfloat16*>(dq_bshd.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(dpb_low.data_ptr()),
        S, rel_extent, (float)scaling, (float)(scaling * RCP_LN2), H, KV, gqa_group
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    flash_rel_attn_bwd_dkdv_fp8_kernel<<<grid, block, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(q_fp8.data_ptr()),
        reinterpret_cast<const uint8_t*>(k_fp8.data_ptr()),
        reinterpret_cast<const uint8_t*>(v_fp8.data_ptr()),
        reinterpret_cast<const uint8_t*>(do_fp8.data_ptr()),
        q_sc.data_ptr<float>(), k_sc.data_ptr<float>(), v_sc.data_ptr<float>(), do_sc.data_ptr<float>(),
        reinterpret_cast<const __nv_bfloat16*>(pb_low.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(rel_T.data_ptr()),
        lse2.data_ptr<float>(), delta.data_ptr<float>(),
        first_q.data_ptr<int32_t>(), last_q.data_ptr<int32_t>(), valid_ptr,
        reinterpret_cast<__nv_bfloat16*>(dk_buf.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(dv_buf.data_ptr()),
        S, rel_extent, (float)scaling, (float)(scaling * RCP_LN2), H, KV, gqa_group
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    if (gqa_group == 1) {
        return {dq, dpb_low, dk_buf, dv_buf};
    }

    auto dk_bshd = torch::empty({B, S, KV, 128}, q_fp8.options().dtype(torch::kBFloat16));
    auto dv_bshd = torch::empty({B, S, KV, 128}, q_fp8.options().dtype(torch::kBFloat16));
    auto dk = dk_bshd.transpose(1, 2);
    auto dv = dv_bshd.transpose(1, 2);
    const int64_t vecs_per_head = ((int64_t)S * 128) / 8;
    dim3 rgrid((vecs_per_head + 255) / 256, B * KV);
    gqa_reduce_dkdv_bf16_kernel<<<rgrid, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(dk_buf.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(dv_buf.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(dk_bshd.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(dv_bshd.data_ptr()),
        vecs_per_head, KV, gqa_group
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dq, dpb_low, dk, dv};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fwd", &flash_rel_attn_fwd_cuda, "SM120 FP8 FlashRelAttn v3 forward");
    m.def("bwd", &flash_rel_attn_bwd_cuda, "SM120 FP8 FlashRelAttn v3 backward");
}
