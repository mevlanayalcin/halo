// Native SM120+ Vectorized CUDA Kernels for Inkling-2-Mini Hot Elementwise/Norm Gates
// Replaces Triton kernels that wasted 44% masked lanes (H=2304 -> BLOCK_H=4096) or 4 warps/128 elems:
//   1. l2_clip_fwd / l2_clip_bwd_dx (1 warp per 128-dim head, uint2 LDG.64, zero smem, pure warp shfl!)
//   2. dual_rmsnorm_cat_3way_fwd / bwd (288 threads = 9 warps for H=2304, 1x LDG.128/STG.128, 1 barrier!)
//   3. tanh_blend_rmsnorm_packed_3way_fwd / bwd (288 threads, SM120 PTX tanh.approx.f32, mixed bf16/fp32!)
//   4. quant_rowwise_fp8 (vectorized uint4 LDG.128 + PTX cvt.rn.satfinite.e4m3x2.f32 + STG.64!)

#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <cstdint>
#include <cmath>

namespace {

__device__ __forceinline__ float fast_tanhf(float x) {
    float out;
    asm("tanh.approx.f32 %0, %1;" : "=f"(out) : "f"(x));
    return out;
}

__device__ __forceinline__ uint16_t pack_fp8x2(float a, float b) {
    uint16_t out;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(out) : "f"(a), "f"(b));
    return out;
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) v += __shfl_xor_sync(0xffffffff, v, off);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, off));
    return v;
}

template <typename T>
__device__ __forceinline__ void load8(const T* __restrict__ p, float v[8]);

template <>
__device__ __forceinline__ void load8<__nv_bfloat16>(const __nv_bfloat16* __restrict__ p, float v[8]) {
    uint4 raw = *reinterpret_cast<const uint4*>(p);
    const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&raw);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __bfloat1622float2(b[i]);
        v[i * 2] = f.x;
        v[i * 2 + 1] = f.y;
    }
}

template <>
__device__ __forceinline__ void load8<float>(const float* __restrict__ p, float v[8]) {
    float4 a = *reinterpret_cast<const float4*>(p);
    float4 b = *reinterpret_cast<const float4*>(p + 4);
    v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
    v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
}

template <typename T>
__device__ __forceinline__ void store8(T* __restrict__ p, const float v[8]);

template <>
__device__ __forceinline__ void store8<__nv_bfloat16>(__nv_bfloat16* __restrict__ p, const float v[8]) {
    uint4 out;
    __nv_bfloat162* b = reinterpret_cast<__nv_bfloat162*>(&out);
    #pragma unroll
    for (int i = 0; i < 4; ++i) b[i] = __floats2bfloat162_rn(v[i * 2], v[i * 2 + 1]);
    *reinterpret_cast<uint4*>(p) = out;
}

template <>
__device__ __forceinline__ void store8<float>(float* __restrict__ p, const float v[8]) {
    *reinterpret_cast<float4*>(p) = make_float4(v[0], v[1], v[2], v[3]);
    *reinterpret_cast<float4*>(p + 4) = make_float4(v[4], v[5], v[6], v[7]);
}

// ============================================================================
// 1. L2 CLIP FWD & BWD_DX (D=128 specialized: 1 warp = 1 row, 4 elems/lane, 4 warps/CTA)
// ============================================================================
template <typename T_X, typename T_SC, bool HAS_SCALE, bool HAS_LOG>
__global__ void l2_clip_d128_fwd_kernel(
    const T_X* __restrict__ x_ptr,
    const T_SC* __restrict__ sc_ptr,
    const int64_t* __restrict__ pos_ptr,
    T_X* __restrict__ out_ptr,
    int64_t total_rows, int S, int H, int64_t pos_b_stride,
    float threshold, float log_alpha, float log_n_floor
) {
    const int warp_in_cta = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t row = (int64_t)blockIdx.x * 4 + warp_in_cta;
    if (row >= total_rows) return;

    const int h = (int)(row % H);
    const int64_t base = row * 128 + lane * 4;
    float x[4];
    if constexpr (std::is_same_v<T_X, __nv_bfloat16>) {
        uint2 raw = *reinterpret_cast<const uint2*>(x_ptr + base);
        const __nv_bfloat162* bx = reinterpret_cast<const __nv_bfloat162*>(&raw);
        float2 f0 = __bfloat1622float2(bx[0]);
        float2 f1 = __bfloat1622float2(bx[1]);
        x[0] = f0.x; x[1] = f0.y; x[2] = f1.x; x[3] = f1.y;
    } else {
        float4 f = *reinterpret_cast<const float4*>(x_ptr + base);
        x[0] = f.x; x[1] = f.y; x[2] = f.z; x[3] = f.w;
    }

    float u[4];
    if constexpr (HAS_SCALE) {
        const int64_t sbase = (int64_t)h * 128 + lane * 4;
        float sc[4];
        if constexpr (std::is_same_v<T_SC, __nv_bfloat16>) {
            uint2 raw = *reinterpret_cast<const uint2*>(sc_ptr + sbase);
            const __nv_bfloat162* bs = reinterpret_cast<const __nv_bfloat162*>(&raw);
            float2 f0 = __bfloat1622float2(bs[0]);
            float2 f1 = __bfloat1622float2(bs[1]);
            sc[0] = f0.x; sc[1] = f0.y; sc[2] = f1.x; sc[3] = f1.y;
        } else {
            float4 f = *reinterpret_cast<const float4*>(sc_ptr + sbase);
            sc[0] = f.x; sc[1] = f.y; sc[2] = f.z; sc[3] = f.w;
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) u[i] = x[i] * sc[i];
    } else {
        #pragma unroll
        for (int i = 0; i < 4; ++i) u[i] = x[i];
    }

    float sq = u[0] * u[0] + u[1] * u[1] + u[2] * u[2] + u[3] * u[3];
    float norm = sqrtf(warp_sum(sq));
    float factor = fminf(threshold / (norm + 1e-6f), 1.0f);

    float y[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) y[i] = u[i] * factor;

    if constexpr (HAS_LOG) {
        if constexpr (std::is_same_v<T_X, __nv_bfloat16>) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) y[i] = __bfloat162float(__float2bfloat16_rn(y[i]));
        }
        int64_t bs = row / H;
        int64_t b = bs / S;
        int64_t s = bs - b * S;
        float pos = (float)pos_ptr[b * pos_b_stride + s];
        float tau = 1.0f + log_alpha * logf(fmaxf((pos + 1.0f) / log_n_floor, 1.0f));
        #pragma unroll
        for (int i = 0; i < 4; ++i) y[i] *= tau;
    }

    if constexpr (std::is_same_v<T_X, __nv_bfloat16>) {
        uint2 out;
        __nv_bfloat162* bo = reinterpret_cast<__nv_bfloat162*>(&out);
        bo[0] = __floats2bfloat162_rn(y[0], y[1]);
        bo[1] = __floats2bfloat162_rn(y[2], y[3]);
        *reinterpret_cast<uint2*>(out_ptr + base) = out;
    } else {
        *reinterpret_cast<float4*>(out_ptr + base) = make_float4(y[0], y[1], y[2], y[3]);
    }
}

template <typename T_X, typename T_SC, bool HAS_SCALE, bool HAS_LOG>
__global__ void l2_clip_d128_bwd_dx_kernel(
    const T_X* __restrict__ dy_ptr,
    const T_X* __restrict__ x_ptr,
    const T_SC* __restrict__ sc_ptr,
    const int64_t* __restrict__ pos_ptr,
    T_X* __restrict__ dx_ptr,
    int64_t total_rows, int S, int H, int64_t pos_b_stride,
    float threshold, float log_alpha, float log_n_floor
) {
    const int warp_in_cta = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t row = (int64_t)blockIdx.x * 4 + warp_in_cta;
    if (row >= total_rows) return;

    const int h = (int)(row % H);
    const int64_t base = row * 128 + lane * 4;
    float dy[4], x[4];
    if constexpr (std::is_same_v<T_X, __nv_bfloat16>) {
        uint2 rdy = *reinterpret_cast<const uint2*>(dy_ptr + base);
        uint2 rx = *reinterpret_cast<const uint2*>(x_ptr + base);
        const __nv_bfloat162* bdy = reinterpret_cast<const __nv_bfloat162*>(&rdy);
        const __nv_bfloat162* bx = reinterpret_cast<const __nv_bfloat162*>(&rx);
        float2 f0 = __bfloat1622float2(bdy[0]), f1 = __bfloat1622float2(bdy[1]);
        dy[0] = f0.x; dy[1] = f0.y; dy[2] = f1.x; dy[3] = f1.y;
        f0 = __bfloat1622float2(bx[0]); f1 = __bfloat1622float2(bx[1]);
        x[0] = f0.x; x[1] = f0.y; x[2] = f1.x; x[3] = f1.y;
    } else {
        float4 fdy = *reinterpret_cast<const float4*>(dy_ptr + base);
        float4 fx = *reinterpret_cast<const float4*>(x_ptr + base);
        dy[0] = fdy.x; dy[1] = fdy.y; dy[2] = fdy.z; dy[3] = fdy.w;
        x[0] = fx.x; x[1] = fx.y; x[2] = fx.z; x[3] = fx.w;
    }

    if constexpr (HAS_LOG) {
        int64_t bs = row / H;
        int64_t b = bs / S;
        int64_t s = bs - b * S;
        float pos = (float)pos_ptr[b * pos_b_stride + s];
        float tau = 1.0f + log_alpha * logf(fmaxf((pos + 1.0f) / log_n_floor, 1.0f));
        #pragma unroll
        for (int i = 0; i < 4; ++i) dy[i] *= tau;
    }

    float sc[4], u[4];
    if constexpr (HAS_SCALE) {
        const int64_t sbase = (int64_t)h * 128 + lane * 4;
        if constexpr (std::is_same_v<T_SC, __nv_bfloat16>) {
            uint2 raw = *reinterpret_cast<const uint2*>(sc_ptr + sbase);
            const __nv_bfloat162* bs = reinterpret_cast<const __nv_bfloat162*>(&raw);
            float2 f0 = __bfloat1622float2(bs[0]), f1 = __bfloat1622float2(bs[1]);
            sc[0] = f0.x; sc[1] = f0.y; sc[2] = f1.x; sc[3] = f1.y;
        } else {
            float4 f = *reinterpret_cast<const float4*>(sc_ptr + sbase);
            sc[0] = f.x; sc[1] = f.y; sc[2] = f.z; sc[3] = f.w;
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) u[i] = x[i] * sc[i];
    } else {
        #pragma unroll
        for (int i = 0; i < 4; ++i) u[i] = x[i];
    }

    float sq = u[0] * u[0] + u[1] * u[1] + u[2] * u[2] + u[3] * u[3];
    float dt = dy[0] * u[0] + dy[1] * u[1] + dy[2] * u[2] + dy[3] * u[3];
    float norm = sqrtf(warp_sum(sq));
    float dot = warp_sum(dt);
    float denom = norm + 1e-6f;
    bool clipped = (threshold < denom);
    float factor = clipped ? (threshold / denom) : 1.0f;
    float coeff = clipped ? (dot / (fmaxf(norm, 1e-12f) * denom)) : 0.0f;

    float dx[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float du = factor * (dy[i] - coeff * u[i]);
        dx[i] = HAS_SCALE ? (du * sc[i]) : du;
    }

    if constexpr (std::is_same_v<T_X, __nv_bfloat16>) {
        uint2 out;
        __nv_bfloat162* bo = reinterpret_cast<__nv_bfloat162*>(&out);
        bo[0] = __floats2bfloat162_rn(dx[0], dx[1]);
        bo[1] = __floats2bfloat162_rn(dx[2], dx[3]);
        *reinterpret_cast<uint2*>(dx_ptr + base) = out;
    } else {
        *reinterpret_cast<float4*>(dx_ptr + base) = make_float4(dx[0], dx[1], dx[2], dx[3]);
    }
}

// ============================================================================
// 2. DUAL RMSNORM CAT 3WAY FWD & BWD (H % 8 == 0, 288 threads for H=2304, 1 barrier!)
// ============================================================================
template <typename T_H, typename T_M, typename T_OUT>
__global__ void dual_rmsnorm_cat_3way_fwd_kernel(
    const T_H* __restrict__ h0, const T_H* __restrict__ h1, const T_H* __restrict__ h2,
    const T_M* __restrict__ m0, const T_M* __restrict__ m1, const T_M* __restrict__ m2,
    T_OUT* __restrict__ out3, float* __restrict__ rh_ptr, float* __restrict__ rm_ptr,
    int N, int H, float eps0, float eps1, float eps2
) {
    const int row = blockIdx.x;
    const int br = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = blockDim.x >> 5;
    const int n_vecs = H >> 3;

    const T_H* hp = (br == 0) ? h0 : ((br == 1) ? h1 : h2);
    const T_M* mp = (br == 0) ? m0 : ((br == 1) ? m1 : m2);
    const float eps = (br == 0) ? eps0 : ((br == 1) ? eps1 : eps2);

    const T_H* hrow = hp + (int64_t)row * H;
    const T_M* mrow = mp + (int64_t)row * H;

    float sh = 0.0f, sm = 0.0f;
    float hv[8], mv[8];
    const bool single_pass = (n_vecs <= blockDim.x);
    if (single_pass) {
        if (tid < n_vecs) {
            load8(hrow + tid * 8, hv);
            load8(mrow + tid * 8, mv);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                sh = fmaf(hv[i], hv[i], sh);
                sm = fmaf(mv[i], mv[i], sm);
            }
        }
    } else {
        for (int v = tid; v < n_vecs; v += blockDim.x) {
            float th[8], tm[8];
            load8(hrow + v * 8, th);
            load8(mrow + v * 8, tm);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                sh = fmaf(th[i], th[i], sh);
                sm = fmaf(tm[i], tm[i], sm);
            }
        }
    }

    sh = warp_sum(sh);
    sm = warp_sum(sm);
    __shared__ float s_buf[64]; // [0..31] sh, [32..63] sm
    if (lane == 0) {
        s_buf[warp] = sh;
        s_buf[32 + warp] = sm;
    }
    __syncthreads();
    if (tid == 0) {
        float th = 0.0f, tm = 0.0f;
        for (int w = 0; w < n_warps; ++w) { th += s_buf[w]; tm += s_buf[32 + w]; }
        float rh = rsqrtf(th / (float)H + eps);
        float rm = rsqrtf(tm / (float)H + eps);
        s_buf[0] = rh;
        s_buf[1] = rm;
        rh_ptr[(int64_t)br * N + row] = rh;
        rm_ptr[(int64_t)br * N + row] = rm;
    }
    __syncthreads();
    const float rh = s_buf[0];
    const float rm = s_buf[1];

    T_OUT* orow = out3 + ((int64_t)br * N + row) * (2 * H);
    if (single_pass) {
        if (tid < n_vecs) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) { hv[i] *= rh; mv[i] *= rm; }
            store8(orow + tid * 8, hv);
            store8(orow + H + tid * 8, mv);
        }
    } else {
        for (int v = tid; v < n_vecs; v += blockDim.x) {
            float th[8], tm[8];
            load8(hrow + v * 8, th);
            load8(mrow + v * 8, tm);
            #pragma unroll
            for (int i = 0; i < 8; ++i) { th[i] *= rh; tm[i] *= rm; }
            store8(orow + v * 8, th);
            store8(orow + H + v * 8, tm);
        }
    }
}

template <typename T_H, typename T_M, typename T_OUT>
__global__ void dual_rmsnorm_cat_3way_bwd_kernel(
    const T_OUT* __restrict__ dout3,
    const T_H* __restrict__ h0, const T_H* __restrict__ h1, const T_H* __restrict__ h2,
    const T_M* __restrict__ m0, const T_M* __restrict__ m1, const T_M* __restrict__ m2,
    const float* __restrict__ rh_ptr, const float* __restrict__ rm_ptr,
    T_H* __restrict__ dh0, T_H* __restrict__ dh1, T_H* __restrict__ dh2,
    T_M* __restrict__ dm0, T_M* __restrict__ dm1, T_M* __restrict__ dm2,
    int N, int H
) {
    const int row = blockIdx.x;
    const int br = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = blockDim.x >> 5;
    const int n_vecs = H >> 3;

    const T_H* hp = (br == 0) ? h0 : ((br == 1) ? h1 : h2);
    const T_M* mp = (br == 0) ? m0 : ((br == 1) ? m1 : m2);
    T_H* dhp = (br == 0) ? dh0 : ((br == 1) ? dh1 : dh2);
    T_M* dmp = (br == 0) ? dm0 : ((br == 1) ? dm1 : dm2);

    const T_H* hrow = hp + (int64_t)row * H;
    const T_M* mrow = mp + (int64_t)row * H;
    const T_OUT* dorow = dout3 + ((int64_t)br * N + row) * (2 * H);
    const float rh = rh_ptr[(int64_t)br * N + row];
    const float rm = rm_ptr[(int64_t)br * N + row];

    float dh_dot = 0.0f, dm_dot = 0.0f;
    float hv[8], mv[8], dohv[8], domv[8];
    const bool single_pass = (n_vecs <= blockDim.x);
    if (single_pass) {
        if (tid < n_vecs) {
            load8(hrow + tid * 8, hv);
            load8(mrow + tid * 8, mv);
            load8(dorow + tid * 8, dohv);
            load8(dorow + H + tid * 8, domv);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                dh_dot = fmaf(dohv[i], hv[i], dh_dot);
                dm_dot = fmaf(domv[i], mv[i], dm_dot);
            }
        }
    } else {
        for (int v = tid; v < n_vecs; v += blockDim.x) {
            float th[8], tm[8], tdoh[8], tdom[8];
            load8(hrow + v * 8, th);
            load8(mrow + v * 8, tm);
            load8(dorow + v * 8, tdoh);
            load8(dorow + H + v * 8, tdom);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                dh_dot = fmaf(tdoh[i], th[i], dh_dot);
                dm_dot = fmaf(tdom[i], tm[i], dm_dot);
            }
        }
    }
    dh_dot = warp_sum(dh_dot);
    dm_dot = warp_sum(dm_dot);
    __shared__ float s_buf[64];
    if (lane == 0) {
        s_buf[warp] = dh_dot;
        s_buf[32 + warp] = dm_dot;
    }
    __syncthreads();
    if (tid == 0) {
        float th = 0.0f, tm = 0.0f;
        for (int w = 0; w < n_warps; ++w) { th += s_buf[w]; tm += s_buf[32 + w]; }
        s_buf[0] = (th / (float)H) * (rh * rh);
        s_buf[1] = (tm / (float)H) * (rm * rm);
    }
    __syncthreads();
    const float ch = s_buf[0];
    const float cm = s_buf[1];

    T_H* dhrow = dhp + (int64_t)row * H;
    T_M* dmrow = dmp + (int64_t)row * H;
    if (single_pass) {
        if (tid < n_vecs) {
            float outh[8], outm[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                outh[i] = rh * (dohv[i] - hv[i] * ch);
                outm[i] = rm * (domv[i] - mv[i] * cm);
            }
            store8(dhrow + tid * 8, outh);
            store8(dmrow + tid * 8, outm);
        }
    } else {
        for (int v = tid; v < n_vecs; v += blockDim.x) {
            float th[8], tm[8], tdoh[8], tdom[8], outh[8], outm[8];
            load8(hrow + v * 8, th);
            load8(mrow + v * 8, tm);
            load8(dorow + v * 8, tdoh);
            load8(dorow + H + v * 8, tdom);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                outh[i] = rh * (tdoh[i] - th[i] * ch);
                outm[i] = rm * (tdom[i] - tm[i] * cm);
            }
            store8(dhrow + v * 8, outh);
            store8(dmrow + v * 8, outm);
        }
    }
}

// ============================================================================
// 3. TANH BLEND RMSNORM PACKED 3WAY FWD & BWD (SM120 hardware tanh.approx.f32!)
// ============================================================================
template <typename T_H, typename T_M, typename T_FM, typename T_W, typename T_OUT>
__global__ void tanh_blend_rmsnorm_3way_fwd_kernel(
    const T_H* __restrict__ h0, const T_H* __restrict__ h1, const T_H* __restrict__ h2,
    const T_M* __restrict__ m0, const T_M* __restrict__ m1, const T_M* __restrict__ m2,
    const T_FM* __restrict__ fm3,
    const T_W* __restrict__ w0, const T_W* __restrict__ w1, const T_W* __restrict__ w2,
    T_OUT* __restrict__ o0, T_OUT* __restrict__ o1, T_OUT* __restrict__ o2,
    float* __restrict__ r_ptr,
    int N, int H, float eps0, float eps1, float eps2
) {
    const int row = blockIdx.x;
    const int br = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = blockDim.x >> 5;
    const int n_vecs = H >> 3;

    const T_H* hrow = ((br == 0) ? h0 : ((br == 1) ? h1 : h2)) + (int64_t)row * H;
    const T_M* mrow = ((br == 0) ? m0 : ((br == 1) ? m1 : m2)) + (int64_t)row * H;
    const T_W* wp   = (br == 0) ? w0 : ((br == 1) ? w1 : w2);
    T_OUT* orow     = ((br == 0) ? o0 : ((br == 1) ? o1 : o2)) + (int64_t)row * H;
    const T_FM* fmrow = fm3 + ((int64_t)br * N + row) * (2 * H);
    const float eps = (br == 0) ? eps0 : ((br == 1) ? eps1 : eps2);

    float sq = 0.0f;
    float uv[8];
    const bool single_pass = (n_vecs <= blockDim.x);
    if (single_pass) {
        if (tid < n_vecs) {
            float hv[8], mv[8], fv[8], gv[8];
            load8(hrow + tid * 8, hv);
            load8(mrow + tid * 8, mv);
            load8(fmrow + tid * 8, fv);
            load8(fmrow + H + tid * 8, gv);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float tf = fast_tanhf(fv[i]);
                float tg = fast_tanhf(gv[i]);
                float u = (1.0f - tf) * hv[i] + tg * mv[i];
                uv[i] = u;
                sq = fmaf(u, u, sq);
            }
        }
    } else {
        for (int v = tid; v < n_vecs; v += blockDim.x) {
            float hv[8], mv[8], fv[8], gv[8];
            load8(hrow + v * 8, hv);
            load8(mrow + v * 8, mv);
            load8(fmrow + v * 8, fv);
            load8(fmrow + H + v * 8, gv);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float u = (1.0f - fast_tanhf(fv[i])) * hv[i] + fast_tanhf(gv[i]) * mv[i];
                sq = fmaf(u, u, sq);
            }
        }
    }
    sq = warp_sum(sq);
    __shared__ float s_buf[32];
    if (lane == 0) s_buf[warp] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < n_warps; ++w) tot += s_buf[w];
        float r = rsqrtf(tot / (float)H + eps);
        s_buf[0] = r;
        r_ptr[(int64_t)br * N + row] = r;
    }
    __syncthreads();
    const float r = s_buf[0];

    if (single_pass) {
        if (tid < n_vecs) {
            float wv[8], ov[8];
            load8(wp + tid * 8, wv);
            #pragma unroll
            for (int i = 0; i < 8; ++i) ov[i] = uv[i] * r * wv[i];
            store8(orow + tid * 8, ov);
        }
    } else {
        for (int v = tid; v < n_vecs; v += blockDim.x) {
            float hv[8], mv[8], fv[8], gv[8], wv[8], ov[8];
            load8(hrow + v * 8, hv);
            load8(mrow + v * 8, mv);
            load8(fmrow + v * 8, fv);
            load8(fmrow + H + v * 8, gv);
            load8(wp + v * 8, wv);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float u = (1.0f - fast_tanhf(fv[i])) * hv[i] + fast_tanhf(gv[i]) * mv[i];
                ov[i] = u * r * wv[i];
            }
            store8(orow + v * 8, ov);
        }
    }
}

// Fast bwd when compute_dw == false (LoRA training: 100% of layers have frozen RMSNorm weights!)
template <typename T_H, typename T_M, typename T_FM, typename T_W, typename T_OUT>
__global__ void tanh_blend_rmsnorm_3way_bwd_nodw_kernel(
    const T_OUT* __restrict__ dy0, const T_OUT* __restrict__ dy1, const T_OUT* __restrict__ dy2,
    const T_H* __restrict__ h0, const T_H* __restrict__ h1, const T_H* __restrict__ h2,
    const T_M* __restrict__ m0, const T_M* __restrict__ m1, const T_M* __restrict__ m2,
    const T_FM* __restrict__ fm3,
    const T_W* __restrict__ w0, const T_W* __restrict__ w1, const T_W* __restrict__ w2,
    const float* __restrict__ r_ptr,
    T_H* __restrict__ dh0, T_H* __restrict__ dh1, T_H* __restrict__ dh2,
    T_M* __restrict__ dm0, T_M* __restrict__ dm1, T_M* __restrict__ dm2,
    T_FM* __restrict__ dfm3,
    int N, int H
) {
    const int row = blockIdx.x;
    const int br = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = blockDim.x >> 5;
    const int n_vecs = H >> 3;

    const T_OUT* dyrow = ((br == 0) ? dy0 : ((br == 1) ? dy1 : dy2)) + (int64_t)row * H;
    const T_H* hrow    = ((br == 0) ? h0  : ((br == 1) ? h1  : h2 )) + (int64_t)row * H;
    const T_M* mrow    = ((br == 0) ? m0  : ((br == 1) ? m1  : m2 )) + (int64_t)row * H;
    const T_W* wp      = (br == 0) ? w0 : ((br == 1) ? w1 : w2);
    const T_FM* fmrow  = fm3 + ((int64_t)br * N + row) * (2 * H);
    T_H* dhrow         = ((br == 0) ? dh0 : ((br == 1) ? dh1 : dh2)) + (int64_t)row * H;
    T_M* dmrow         = ((br == 0) ? dm0 : ((br == 1) ? dm1 : dm2)) + (int64_t)row * H;
    T_FM* dfmrow       = dfm3 + ((int64_t)br * N + row) * (2 * H);
    const float r      = r_ptr[(int64_t)br * N + row];

    float dot = 0.0f;
    float hv[8], mv[8], tfv[8], tgv[8], uv[8], mwv[8];
    const bool single_pass = (n_vecs <= blockDim.x);
    if (single_pass) {
        if (tid < n_vecs) {
            float dyv[8], fv[8], gv[8], wv[8];
            load8(dyrow + tid * 8, dyv);
            load8(hrow + tid * 8, hv);
            load8(mrow + tid * 8, mv);
            load8(fmrow + tid * 8, fv);
            load8(fmrow + H + tid * 8, gv);
            load8(wp + tid * 8, wv);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float tf = fast_tanhf(fv[i]);
                float tg = fast_tanhf(gv[i]);
                float u = (1.0f - tf) * hv[i] + tg * mv[i];
                float mw = dyv[i] * wv[i];
                tfv[i] = tf; tgv[i] = tg; uv[i] = u; mwv[i] = mw;
                dot = fmaf(mw, u, dot);
            }
        }
    } else {
        for (int v = tid; v < n_vecs; v += blockDim.x) {
            float dyv[8], th[8], tm[8], fv[8], gv[8], wv[8];
            load8(dyrow + v * 8, dyv);
            load8(hrow + v * 8, th);
            load8(mrow + v * 8, tm);
            load8(fmrow + v * 8, fv);
            load8(fmrow + H + v * 8, gv);
            load8(wp + v * 8, wv);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float u = (1.0f - fast_tanhf(fv[i])) * th[i] + fast_tanhf(gv[i]) * tm[i];
                dot = fmaf(dyv[i] * wv[i], u, dot);
            }
        }
    }
    dot = warp_sum(dot);
    __shared__ float s_buf[32];
    if (lane == 0) s_buf[warp] = dot;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < n_warps; ++w) tot += s_buf[w];
        s_buf[0] = (tot / (float)H) * (r * r);
    }
    __syncthreads();
    const float c = s_buf[0];

    if (single_pass) {
        if (tid < n_vecs) {
            float dhv[8], dmv[8], dfv[8], dgv[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float du = r * (mwv[i] - uv[i] * c);
                float tf = tfv[i], tg = tgv[i];
                dhv[i] = du * (1.0f - tf);
                dmv[i] = du * tg;
                dfv[i] = -du * hv[i] * (1.0f - tf * tf);
                dgv[i] = du * mv[i] * (1.0f - tg * tg);
            }
            store8(dhrow + tid * 8, dhv);
            store8(dmrow + tid * 8, dmv);
            store8(dfmrow + tid * 8, dfv);
            store8(dfmrow + H + tid * 8, dgv);
        }
    } else {
        for (int v = tid; v < n_vecs; v += blockDim.x) {
            float dyv[8], th[8], tm[8], fv[8], gv[8], wv[8], dhv[8], dmv[8], dfv[8], dgv[8];
            load8(dyrow + v * 8, dyv);
            load8(hrow + v * 8, th);
            load8(mrow + v * 8, tm);
            load8(fmrow + v * 8, fv);
            load8(fmrow + H + v * 8, gv);
            load8(wp + v * 8, wv);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float tf = fast_tanhf(fv[i]), tg = fast_tanhf(gv[i]);
                float u = (1.0f - tf) * th[i] + tg * tm[i];
                float du = r * (dyv[i] * wv[i] - u * c);
                dhv[i] = du * (1.0f - tf);
                dmv[i] = du * tg;
                dfv[i] = -du * th[i] * (1.0f - tf * tf);
                dgv[i] = du * tm[i] * (1.0f - tg * tg);
            }
            store8(dhrow + v * 8, dhv);
            store8(dmrow + v * 8, dmv);
            store8(dfmrow + v * 8, dfv);
            store8(dfmrow + H + v * 8, dgv);
        }
    }
}

// ============================================================================
// 4. FAST VECTORIZED ROWWISE FP8 E4M3 QUANTIZER (LDG.128 + PTX e4m3x2 + STG.64)
// ============================================================================
template <typename T_IN>
__global__ void quant_rowwise_fp8_kernel(
    const T_IN* __restrict__ x_ptr,
    uint8_t* __restrict__ q_ptr,
    float* __restrict__ sc_ptr,
    int M, int K
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = blockDim.x >> 5;
    const int n_vecs = K >> 3;

    const T_IN* xrow = x_ptr + (int64_t)row * K;
    uint8_t* qrow = q_ptr + (int64_t)row * K;

    float amax = 0.0f;
    float xv[8];
    const bool single_pass = (n_vecs <= blockDim.x);
    if (single_pass) {
        if (tid < n_vecs) {
            load8(xrow + tid * 8, xv);
            #pragma unroll
            for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(xv[i]));
        }
    } else {
        for (int v = tid; v < n_vecs; v += blockDim.x) {
            float tv[8];
            load8(xrow + v * 8, tv);
            #pragma unroll
            for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(tv[i]));
        }
    }
    amax = warp_max(amax);
    __shared__ float s_max[32];
    if (lane == 0) s_max[warp] = amax;
    __syncthreads();
    float m = 0.0f;
    #pragma unroll
    for (int w = 0; w < n_warps; ++w) m = fmaxf(m, s_max[w]);
    const float sc = fmaxf(m / 448.0f, 1e-12f);
    if (tid == 0) sc_ptr[row] = sc;
    const float inv_sc = 1.0f / sc;

    if (single_pass) {
        if (tid < n_vecs) {
            uint16_t p[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) p[i] = pack_fp8x2(xv[i * 2] * inv_sc, xv[i * 2 + 1] * inv_sc);
            *reinterpret_cast<uint2*>(qrow + tid * 8) = *reinterpret_cast<const uint2*>(p);
        }
    } else {
        for (int v = tid; v < n_vecs; v += blockDim.x) {
            float tv[8];
            load8(xrow + v * 8, tv);
            uint16_t p[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) p[i] = pack_fp8x2(tv[i * 2] * inv_sc, tv[i * 2 + 1] * inv_sc);
            *reinterpret_cast<uint2*>(qrow + v * 8) = *reinterpret_cast<const uint2*>(p);
        }
    }
}

// ============================================================================
// 6. FAST VECTORIZED GATHER-REDUCE (MoE unpermute fwd & permute bwd: 288 threads uint4!)
// out[r, c] = sum_{k=0..K-1, idx=inv_map[r,k]>=0} (w[idx] if HAS_W else 1.0) * src[idx, c]
// ============================================================================
template <typename T_SRC, typename T_IDX, typename T_W, bool HAS_W>
__global__ void gather_reduce_cuda_kernel(
    const T_SRC* __restrict__ src,
    const T_IDX* __restrict__ inv_map,
    const T_W* __restrict__ weights,
    T_SRC* __restrict__ out,
    int R, int K_TOP, int H
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int n_vecs = H >> 3;

    int64_t idx[16];
    float w[16];
    for (int k = 0; k < K_TOP; ++k) {
        int64_t j = (int64_t)inv_map[(int64_t)row * K_TOP + k];
        idx[k] = j;
        if constexpr (HAS_W) {
            if (j >= 0) {
                if constexpr (std::is_same_v<T_W, __nv_bfloat16>) w[k] = __bfloat162float(weights[j]);
                else w[k] = weights[j];
            } else {
                w[k] = 0.0f;
            }
        } else {
            w[k] = 1.0f;
        }
    }

    for (int v = tid; v < n_vecs; v += blockDim.x) {
        float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int k = 0; k < K_TOP; ++k) {
            int64_t j = idx[k];
            if (j >= 0) {
                float sv[8];
                load8(src + j * H + v * 8, sv);
                float wk = w[k];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    acc[i] = HAS_W ? fmaf(wk, sv[i], acc[i]) : (acc[i] + sv[i]);
                }
            }
        }
        store8(out + (int64_t)row * H + v * 8, acc);
    }
}

int pick_threads(int H) {
    int n_vecs = H >> 3;
    if (n_vecs <= 640) return ((n_vecs + 31) / 32) * 32;
    return 256;
}

// ============================================================================
// 5. SHARED-H FUSED 3-WAY GATES (when h0 == h1 == h2: read h ONCE, write dh ONCE!)
// Eliminates 2/3 of FP32 h reads, 2/3 of FP32 dh writes, and 144 CUDAFunctor_add<float>!
// ============================================================================
template <typename T_H, typename T_M, typename T_OUT>
__global__ void dual_rmsnorm_cat_3way_shared_h_fwd_kernel(
    const T_H* __restrict__ h,
    const T_M* __restrict__ m0, const T_M* __restrict__ m1, const T_M* __restrict__ m2,
    T_OUT* __restrict__ out3, float* __restrict__ rh_ptr, float* __restrict__ rm_ptr,
    int N, int H, float eps0, float eps1, float eps2
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = blockDim.x >> 5;
    const int n_vecs = H >> 3;

    const T_H* hrow = h + (int64_t)row * H;
    const T_M* m0row = m0 + (int64_t)row * H;
    const T_M* m1row = m1 + (int64_t)row * H;
    const T_M* m2row = m2 + (int64_t)row * H;

    float sh = 0.0f, sm0 = 0.0f, sm1 = 0.0f, sm2 = 0.0f;
    float hv[8], m0v[8], m1v[8], m2v[8];
    const bool sp = (n_vecs <= blockDim.x);
    if (sp) {
        if (tid < n_vecs) {
            load8(hrow + tid * 8, hv);
            load8(m0row + tid * 8, m0v);
            load8(m1row + tid * 8, m1v);
            load8(m2row + tid * 8, m2v);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                sh = fmaf(hv[i], hv[i], sh);
                sm0 = fmaf(m0v[i], m0v[i], sm0);
                sm1 = fmaf(m1v[i], m1v[i], sm1);
                sm2 = fmaf(m2v[i], m2v[i], sm2);
            }
        }
    } else {
        for (int v = tid; v < n_vecs; v += blockDim.x) {
            float th[8], t0[8], t1[8], t2[8];
            load8(hrow + v * 8, th);
            load8(m0row + v * 8, t0);
            load8(m1row + v * 8, t1);
            load8(m2row + v * 8, t2);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                sh = fmaf(th[i], th[i], sh);
                sm0 = fmaf(t0[i], t0[i], sm0);
                sm1 = fmaf(t1[i], t1[i], sm1);
                sm2 = fmaf(t2[i], t2[i], sm2);
            }
        }
    }
    sh = warp_sum(sh); sm0 = warp_sum(sm0); sm1 = warp_sum(sm1); sm2 = warp_sum(sm2);
    __shared__ float sb[4][32];
    if (lane == 0) { sb[0][warp] = sh; sb[1][warp] = sm0; sb[2][warp] = sm1; sb[3][warp] = sm2; }
    __syncthreads();
    __shared__ float sr[6];
    if (tid == 0) {
        float th = 0, t0 = 0, t1 = 0, t2 = 0;
        for (int w = 0; w < n_warps; ++w) { th += sb[0][w]; t0 += sb[1][w]; t1 += sb[2][w]; t2 += sb[3][w]; }
        float mh = th / (float)H;
        sr[0] = rsqrtf(mh + eps0);
        sr[1] = rsqrtf(mh + eps1);
        sr[2] = rsqrtf(mh + eps2);
        sr[3] = rsqrtf(t0 / (float)H + eps0);
        sr[4] = rsqrtf(t1 / (float)H + eps1);
        sr[5] = rsqrtf(t2 / (float)H + eps2);
        rh_ptr[0 * (int64_t)N + row] = sr[0];
        rh_ptr[1 * (int64_t)N + row] = sr[1];
        rh_ptr[2 * (int64_t)N + row] = sr[2];
        rm_ptr[0 * (int64_t)N + row] = sr[3];
        rm_ptr[1 * (int64_t)N + row] = sr[4];
        rm_ptr[2 * (int64_t)N + row] = sr[5];
    }
    __syncthreads();
    const float rh0 = sr[0], rh1 = sr[1], rh2 = sr[2];
    const float rm0 = sr[3], rm1 = sr[4], rm2 = sr[5];
    T_OUT* o0 = out3 + ((int64_t)0 * N + row) * (2 * H);
    T_OUT* o1 = out3 + ((int64_t)1 * N + row) * (2 * H);
    T_OUT* o2 = out3 + ((int64_t)2 * N + row) * (2 * H);
    if (sp) {
        if (tid < n_vecs) {
            float oh0[8], oh1[8], oh2[8], om0[8], om1[8], om2[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                oh0[i] = hv[i] * rh0; oh1[i] = hv[i] * rh1; oh2[i] = hv[i] * rh2;
                om0[i] = m0v[i] * rm0; om1[i] = m1v[i] * rm1; om2[i] = m2v[i] * rm2;
            }
            store8(o0 + tid * 8, oh0); store8(o0 + H + tid * 8, om0);
            store8(o1 + tid * 8, oh1); store8(o1 + H + tid * 8, om1);
            store8(o2 + tid * 8, oh2); store8(o2 + H + tid * 8, om2);
        }
    } else {
        for (int v = tid; v < n_vecs; v += blockDim.x) {
            float th[8], t0[8], t1[8], t2[8], oh0[8], oh1[8], oh2[8];
            load8(hrow + v * 8, th);
            load8(m0row + v * 8, t0); load8(m1row + v * 8, t1); load8(m2row + v * 8, t2);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                oh0[i] = th[i] * rh0; oh1[i] = th[i] * rh1; oh2[i] = th[i] * rh2;
                t0[i] *= rm0; t1[i] *= rm1; t2[i] *= rm2;
            }
            store8(o0 + v * 8, oh0); store8(o0 + H + v * 8, t0);
            store8(o1 + v * 8, oh1); store8(o1 + H + v * 8, t1);
            store8(o2 + v * 8, oh2); store8(o2 + H + v * 8, t2);
        }
    }
}

template <typename T_H, typename T_M, typename T_OUT>
__global__ void dual_rmsnorm_cat_3way_shared_h_bwd_kernel(
    const T_OUT* __restrict__ dout3,
    const T_H* __restrict__ h,
    const T_M* __restrict__ m0, const T_M* __restrict__ m1, const T_M* __restrict__ m2,
    const float* __restrict__ rh_ptr, const float* __restrict__ rm_ptr,
    T_H* __restrict__ dh,
    T_M* __restrict__ dm0, T_M* __restrict__ dm1, T_M* __restrict__ dm2,
    int N, int H
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = blockDim.x >> 5;
    const int n_vecs = H >> 3;

    const T_H* hrow = h + (int64_t)row * H;
    const T_M* m_ptrs[3] = { m0 + (int64_t)row * H, m1 + (int64_t)row * H, m2 + (int64_t)row * H };
    T_M* dm_ptrs[3] = { dm0 + (int64_t)row * H, dm1 + (int64_t)row * H, dm2 + (int64_t)row * H };
    const T_OUT* do_ptrs[3] = {
        dout3 + ((int64_t)0 * N + row) * (2 * H),
        dout3 + ((int64_t)1 * N + row) * (2 * H),
        dout3 + ((int64_t)2 * N + row) * (2 * H),
    };
    const float rh[3] = { rh_ptr[0 * (int64_t)N + row], rh_ptr[1 * (int64_t)N + row], rh_ptr[2 * (int64_t)N + row] };
    const float rm[3] = { rm_ptr[0 * (int64_t)N + row], rm_ptr[1 * (int64_t)N + row], rm_ptr[2 * (int64_t)N + row] };

    float dhd[3] = {0, 0, 0}, dmd[3] = {0, 0, 0};
    float hv[8];
    const bool sp = (n_vecs <= blockDim.x);
    if (sp) {
        if (tid < n_vecs) {
            load8(hrow + tid * 8, hv);
            #pragma unroll
            for (int br = 0; br < 3; ++br) {
                float mv[8], dohv[8], domv[8];
                load8(m_ptrs[br] + tid * 8, mv);
                load8(do_ptrs[br] + tid * 8, dohv);
                load8(do_ptrs[br] + H + tid * 8, domv);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    dhd[br] = fmaf(dohv[i], hv[i], dhd[br]);
                    dmd[br] = fmaf(domv[i], mv[i], dmd[br]);
                }
            }
        }
    } else {
        for (int v = tid; v < n_vecs; v += blockDim.x) {
            float th[8];
            load8(hrow + v * 8, th);
            #pragma unroll
            for (int br = 0; br < 3; ++br) {
                float mv[8], dohv[8], domv[8];
                load8(m_ptrs[br] + v * 8, mv);
                load8(do_ptrs[br] + v * 8, dohv);
                load8(do_ptrs[br] + H + v * 8, domv);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    dhd[br] = fmaf(dohv[i], th[i], dhd[br]);
                    dmd[br] = fmaf(domv[i], mv[i], dmd[br]);
                }
            }
        }
    }
    __shared__ float sb[6][32];
    #pragma unroll
    for (int br = 0; br < 3; ++br) {
        dhd[br] = warp_sum(dhd[br]);
        dmd[br] = warp_sum(dmd[br]);
        if (lane == 0) { sb[br][warp] = dhd[br]; sb[3 + br][warp] = dmd[br]; }
    }
    __syncthreads();
    __shared__ float sc[6];
    if (tid == 0) {
        for (int br = 0; br < 3; ++br) {
            float th = 0, tm = 0;
            for (int w = 0; w < n_warps; ++w) { th += sb[br][w]; tm += sb[3 + br][w]; }
            sc[br] = (th / (float)H) * (rh[br] * rh[br]);
            sc[3 + br] = (tm / (float)H) * (rm[br] * rm[br]);
        }
    }
    __syncthreads();

    T_H* dhrow = dh + (int64_t)row * H;
    if (sp) {
        if (tid < n_vecs) {
            float dh_acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            #pragma unroll
            for (int br = 0; br < 3; ++br) {
                float mv[8], dohv[8], domv[8], outm[8];
                load8(m_ptrs[br] + tid * 8, mv);
                load8(do_ptrs[br] + tid * 8, dohv);
                load8(do_ptrs[br] + H + tid * 8, domv);
                float ch = sc[br], cm = sc[3 + br], rhb = rh[br], rmb = rm[br];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    dh_acc[i] += rhb * (dohv[i] - hv[i] * ch);
                    outm[i] = rmb * (domv[i] - mv[i] * cm);
                }
                store8(dm_ptrs[br] + tid * 8, outm);
            }
            store8(dhrow + tid * 8, dh_acc);
        }
    } else {
        for (int v = tid; v < n_vecs; v += blockDim.x) {
            float th[8], dh_acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            load8(hrow + v * 8, th);
            #pragma unroll
            for (int br = 0; br < 3; ++br) {
                float mv[8], dohv[8], domv[8], outm[8];
                load8(m_ptrs[br] + v * 8, mv);
                load8(do_ptrs[br] + v * 8, dohv);
                load8(do_ptrs[br] + H + v * 8, domv);
                float ch = sc[br], cm = sc[3 + br], rhb = rh[br], rmb = rm[br];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    dh_acc[i] += rhb * (dohv[i] - th[i] * ch);
                    outm[i] = rmb * (domv[i] - mv[i] * cm);
                }
                store8(dm_ptrs[br] + v * 8, outm);
            }
            store8(dhrow + v * 8, dh_acc);
        }
    }
}

template <typename T_H, typename T_M, typename T_FM, typename T_W, typename T_OUT>
__global__ void tanh_blend_rmsnorm_3way_shared_h_fwd_kernel(
    const T_H* __restrict__ h,
    const T_M* __restrict__ m0, const T_M* __restrict__ m1, const T_M* __restrict__ m2,
    const T_FM* __restrict__ fm3,
    const T_W* __restrict__ w0, const T_W* __restrict__ w1, const T_W* __restrict__ w2,
    T_OUT* __restrict__ o0, T_OUT* __restrict__ o1, T_OUT* __restrict__ o2,
    float* __restrict__ r_ptr,
    int N, int H, float eps0, float eps1, float eps2
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = blockDim.x >> 5;
    const int n_vecs = H >> 3;

    const T_H* hrow = h + (int64_t)row * H;
    const T_M* m_ptrs[3] = { m0 + (int64_t)row * H, m1 + (int64_t)row * H, m2 + (int64_t)row * H };
    const T_W* w_ptrs[3] = { w0, w1, w2 };
    T_OUT* o_ptrs[3] = { o0 + (int64_t)row * H, o1 + (int64_t)row * H, o2 + (int64_t)row * H };
    const T_FM* fm_ptrs[3] = {
        fm3 + ((int64_t)0 * N + row) * (2 * H),
        fm3 + ((int64_t)1 * N + row) * (2 * H),
        fm3 + ((int64_t)2 * N + row) * (2 * H),
    };
    const float eps[3] = { eps0, eps1, eps2 };

    float sq[3] = {0, 0, 0};
    float uv[3][8];
    const bool sp = (n_vecs <= blockDim.x);
    if (sp) {
        if (tid < n_vecs) {
            float hv[8];
            load8(hrow + tid * 8, hv);
            #pragma unroll
            for (int br = 0; br < 3; ++br) {
                float mv[8], fv[8], gv[8];
                load8(m_ptrs[br] + tid * 8, mv);
                load8(fm_ptrs[br] + tid * 8, fv);
                load8(fm_ptrs[br] + H + tid * 8, gv);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float u = (1.0f - fast_tanhf(fv[i])) * hv[i] + fast_tanhf(gv[i]) * mv[i];
                    uv[br][i] = u;
                    sq[br] = fmaf(u, u, sq[br]);
                }
            }
        }
    } else {
        for (int v = tid; v < n_vecs; v += blockDim.x) {
            float hv[8];
            load8(hrow + v * 8, hv);
            #pragma unroll
            for (int br = 0; br < 3; ++br) {
                float mv[8], fv[8], gv[8];
                load8(m_ptrs[br] + v * 8, mv);
                load8(fm_ptrs[br] + v * 8, fv);
                load8(fm_ptrs[br] + H + v * 8, gv);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float u = (1.0f - fast_tanhf(fv[i])) * hv[i] + fast_tanhf(gv[i]) * mv[i];
                    sq[br] = fmaf(u, u, sq[br]);
                }
            }
        }
    }
    __shared__ float sb[3][32];
    #pragma unroll
    for (int br = 0; br < 3; ++br) {
        sq[br] = warp_sum(sq[br]);
        if (lane == 0) sb[br][warp] = sq[br];
    }
    __syncthreads();
    __shared__ float sr[3];
    if (tid == 0) {
        for (int br = 0; br < 3; ++br) {
            float tot = 0;
            for (int w = 0; w < n_warps; ++w) tot += sb[br][w];
            float r = rsqrtf(tot / (float)H + eps[br]);
            sr[br] = r;
            r_ptr[(int64_t)br * N + row] = r;
        }
    }
    __syncthreads();

    if (sp) {
        if (tid < n_vecs) {
            #pragma unroll
            for (int br = 0; br < 3; ++br) {
                float wv[8], ov[8];
                load8(w_ptrs[br] + tid * 8, wv);
                float r = sr[br];
                #pragma unroll
                for (int i = 0; i < 8; ++i) ov[i] = uv[br][i] * r * wv[i];
                store8(o_ptrs[br] + tid * 8, ov);
            }
        }
    } else {
        for (int v = tid; v < n_vecs; v += blockDim.x) {
            float hv[8];
            load8(hrow + v * 8, hv);
            #pragma unroll
            for (int br = 0; br < 3; ++br) {
                float mv[8], fv[8], gv[8], wv[8], ov[8];
                load8(m_ptrs[br] + v * 8, mv);
                load8(fm_ptrs[br] + v * 8, fv);
                load8(fm_ptrs[br] + H + v * 8, gv);
                load8(w_ptrs[br] + v * 8, wv);
                float r = sr[br];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float u = (1.0f - fast_tanhf(fv[i])) * hv[i] + fast_tanhf(gv[i]) * mv[i];
                    ov[i] = u * r * wv[i];
                }
                store8(o_ptrs[br] + v * 8, ov);
            }
        }
    }
}

template <typename T_H, typename T_M, typename T_FM, typename T_W, typename T_OUT>
__global__ void tanh_blend_rmsnorm_3way_shared_h_bwd_nodw_kernel(
    const T_OUT* __restrict__ dy0, const T_OUT* __restrict__ dy1, const T_OUT* __restrict__ dy2,
    const T_H* __restrict__ h,
    const T_M* __restrict__ m0, const T_M* __restrict__ m1, const T_M* __restrict__ m2,
    const T_FM* __restrict__ fm3,
    const T_W* __restrict__ w0, const T_W* __restrict__ w1, const T_W* __restrict__ w2,
    const float* __restrict__ r_ptr,
    T_H* __restrict__ dh,
    T_M* __restrict__ dm0, T_M* __restrict__ dm1, T_M* __restrict__ dm2,
    T_FM* __restrict__ dfm3,
    int N, int H
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = blockDim.x >> 5;
    const int n_vecs = H >> 3;

    const T_H* hrow = h + (int64_t)row * H;
    const T_OUT* dy_ptrs[3] = { dy0 + (int64_t)row * H, dy1 + (int64_t)row * H, dy2 + (int64_t)row * H };
    const T_M* m_ptrs[3] = { m0 + (int64_t)row * H, m1 + (int64_t)row * H, m2 + (int64_t)row * H };
    const T_W* w_ptrs[3] = { w0, w1, w2 };
    T_M* dm_ptrs[3] = { dm0 + (int64_t)row * H, dm1 + (int64_t)row * H, dm2 + (int64_t)row * H };
    const T_FM* fm_ptrs[3] = {
        fm3 + ((int64_t)0 * N + row) * (2 * H),
        fm3 + ((int64_t)1 * N + row) * (2 * H),
        fm3 + ((int64_t)2 * N + row) * (2 * H),
    };
    T_FM* dfm_ptrs[3] = {
        dfm3 + ((int64_t)0 * N + row) * (2 * H),
        dfm3 + ((int64_t)1 * N + row) * (2 * H),
        dfm3 + ((int64_t)2 * N + row) * (2 * H),
    };
    const float rv[3] = { r_ptr[0 * (int64_t)N + row], r_ptr[1 * (int64_t)N + row], r_ptr[2 * (int64_t)N + row] };

    float dot[3] = {0, 0, 0};
    float hv[8];
    const bool sp = (n_vecs <= blockDim.x);
    if (sp) {
        if (tid < n_vecs) {
            load8(hrow + tid * 8, hv);
            #pragma unroll
            for (int br = 0; br < 3; ++br) {
                float dyv[8], mv[8], fv[8], gv[8], wv[8];
                load8(dy_ptrs[br] + tid * 8, dyv);
                load8(m_ptrs[br] + tid * 8, mv);
                load8(fm_ptrs[br] + tid * 8, fv);
                load8(fm_ptrs[br] + H + tid * 8, gv);
                load8(w_ptrs[br] + tid * 8, wv);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float u = (1.0f - fast_tanhf(fv[i])) * hv[i] + fast_tanhf(gv[i]) * mv[i];
                    dot[br] = fmaf(dyv[i] * wv[i], u, dot[br]);
                }
            }
        }
    } else {
        for (int v = tid; v < n_vecs; v += blockDim.x) {
            float th[8];
            load8(hrow + v * 8, th);
            #pragma unroll
            for (int br = 0; br < 3; ++br) {
                float dyv[8], mv[8], fv[8], gv[8], wv[8];
                load8(dy_ptrs[br] + v * 8, dyv);
                load8(m_ptrs[br] + v * 8, mv);
                load8(fm_ptrs[br] + v * 8, fv);
                load8(fm_ptrs[br] + H + v * 8, gv);
                load8(w_ptrs[br] + v * 8, wv);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float u = (1.0f - fast_tanhf(fv[i])) * th[i] + fast_tanhf(gv[i]) * mv[i];
                    dot[br] = fmaf(dyv[i] * wv[i], u, dot[br]);
                }
            }
        }
    }
    __shared__ float sb[3][32];
    #pragma unroll
    for (int br = 0; br < 3; ++br) {
        dot[br] = warp_sum(dot[br]);
        if (lane == 0) sb[br][warp] = dot[br];
    }
    __syncthreads();
    __shared__ float sc[3];
    if (tid == 0) {
        for (int br = 0; br < 3; ++br) {
            float tot = 0;
            for (int w = 0; w < n_warps; ++w) tot += sb[br][w];
            sc[br] = (tot / (float)H) * (rv[br] * rv[br]);
        }
    }
    __syncthreads();

    T_H* dhrow = dh + (int64_t)row * H;
    if (sp) {
        if (tid < n_vecs) {
            float dh_acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            #pragma unroll
            for (int br = 0; br < 3; ++br) {
                float dyv[8], mv[8], fv[8], gv[8], wv[8], dmv[8], dfv[8], dgv[8];
                load8(dy_ptrs[br] + tid * 8, dyv);
                load8(m_ptrs[br] + tid * 8, mv);
                load8(fm_ptrs[br] + tid * 8, fv);
                load8(fm_ptrs[br] + H + tid * 8, gv);
                load8(w_ptrs[br] + tid * 8, wv);
                float r = rv[br], c = sc[br];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float tf = fast_tanhf(fv[i]), tg = fast_tanhf(gv[i]);
                    float u = (1.0f - tf) * hv[i] + tg * mv[i];
                    float du = r * (dyv[i] * wv[i] - u * c);
                    dh_acc[i] += du * (1.0f - tf);
                    dmv[i] = du * tg;
                    dfv[i] = -du * hv[i] * (1.0f - tf * tf);
                    dgv[i] = du * mv[i] * (1.0f - tg * tg);
                }
                store8(dm_ptrs[br] + tid * 8, dmv);
                store8(dfm_ptrs[br] + tid * 8, dfv);
                store8(dfm_ptrs[br] + H + tid * 8, dgv);
            }
            store8(dhrow + tid * 8, dh_acc);
        }
    } else {
        for (int v = tid; v < n_vecs; v += blockDim.x) {
            float th[8], dh_acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            load8(hrow + v * 8, th);
            #pragma unroll
            for (int br = 0; br < 3; ++br) {
                float dyv[8], mv[8], fv[8], gv[8], wv[8], dmv[8], dfv[8], dgv[8];
                load8(dy_ptrs[br] + v * 8, dyv);
                load8(m_ptrs[br] + v * 8, mv);
                load8(fm_ptrs[br] + v * 8, fv);
                load8(fm_ptrs[br] + H + v * 8, gv);
                load8(w_ptrs[br] + v * 8, wv);
                float r = rv[br], c = sc[br];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float tf = fast_tanhf(fv[i]), tg = fast_tanhf(gv[i]);
                    float u = (1.0f - tf) * th[i] + tg * mv[i];
                    float du = r * (dyv[i] * wv[i] - u * c);
                    dh_acc[i] += du * (1.0f - tf);
                    dmv[i] = du * tg;
                    dfv[i] = -du * th[i] * (1.0f - tf * tf);
                    dgv[i] = du * mv[i] * (1.0f - tg * tg);
                }
                store8(dm_ptrs[br] + v * 8, dmv);
                store8(dfm_ptrs[br] + v * 8, dfv);
                store8(dfm_ptrs[br] + H + v * 8, dgv);
            }
            store8(dhrow + v * 8, dh_acc);
        }
    }
}


// ============================================================================
// 7. FUSED GATHER-REDUCE + ROWWISE FP8 QUANT (1-pass y2 -> out, y2_fp8, y2_sc!)
// Eliminates second 151 MB read of y2 & 44 quant_rowwise_fp8 launches (-5.5ms 4k / -11ms 8k)!
// ============================================================================
template <typename T_IDX, typename T_W>
__global__ void gather_reduce_quant_fp8_kernel(
    const __nv_bfloat16* __restrict__ src,
    const T_IDX* __restrict__ inv_map,
    const T_W* __restrict__ weights,
    __nv_bfloat16* __restrict__ out,
    uint8_t* __restrict__ q_out,
    float* __restrict__ sc_out,
    int R, int K_TOP, int H
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = blockDim.x >> 5;
    const int n_vecs = H >> 3;

    int64_t idx[16];
    float w[16];
    for (int k = 0; k < K_TOP; ++k) {
        int64_t j = (int64_t)inv_map[(int64_t)row * K_TOP + k];
        idx[k] = j;
        if (j >= 0) {
            if constexpr (std::is_same_v<T_W, __nv_bfloat16>) w[k] = __bfloat162float(weights[j]);
            else w[k] = weights[j];
        } else {
            w[k] = 0.0f;
        }
    }

    __shared__ float s_max[2][32];
    const bool single_pass = (n_vecs <= blockDim.x);
    if (single_pass) {
        float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int k = 0; k < K_TOP; ++k) {
            int64_t j = idx[k];
            if (j < 0) continue;
            float sv[8];
            float amax = 0.0f;
            if (tid < n_vecs) {
                load8(src + j * H + tid * 8, sv);
                float wk = w[k];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    acc[i] = fmaf(wk, sv[i], acc[i]);
                    amax = fmaxf(amax, fabsf(sv[i]));
                }
            }
            amax = warp_max(amax);
            const int buf = k & 1;
            if (lane == 0) s_max[buf][warp] = amax;
            __syncthreads();
            float m = 0.0f;
            #pragma unroll
            for (int wi = 0; wi < n_warps; ++wi) m = fmaxf(m, s_max[buf][wi]);
            const float sc = fmaxf(m / 448.0f, 1e-12f);
            if (tid == 0) sc_out[j] = sc;
            const float inv_sc = 1.0f / sc;
            if (tid < n_vecs) {
                uint16_t p[4];
                #pragma unroll
                for (int i = 0; i < 4; ++i) p[i] = pack_fp8x2(sv[i * 2] * inv_sc, sv[i * 2 + 1] * inv_sc);
                *reinterpret_cast<uint2*>(q_out + j * H + tid * 8) = *reinterpret_cast<const uint2*>(p);
            }
        }
        if (tid < n_vecs) {
            store8(out + (int64_t)row * H + tid * 8, acc);
        }
    } else {
        // Fallback for H > 5120
        for (int v = tid; v < n_vecs; v += blockDim.x) {
            float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            for (int k = 0; k < K_TOP; ++k) {
                int64_t j = idx[k];
                if (j >= 0) {
                    float sv[8];
                    load8(src + j * H + v * 8, sv);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) acc[i] = fmaf(w[k], sv[i], acc[i]);
                }
            }
            store8(out + (int64_t)row * H + v * 8, acc);
        }
    }
}

// ============================================================================
// 8. ZERO-COPY STRIDED [B, H, S, D=128] -> CONTIGUOUS FP8 [B, H, S, 128] + SCALES
// Reads non-contiguous [B, S, H, 128].transpose(1,2) directly (stride_d == 1)!
// Eliminates 192 full-tensor transpose copies (-8.1 ms on 4k, -16.2 ms on 8k)!
// ============================================================================
__global__ void bhsd_amax_d128_kernel(
    const __nv_bfloat16* __restrict__ x_ptr,
    int32_t* __restrict__ amax_int_ptr,
    int B, int H, int S, int s_chunk,
    int64_t sb, int64_t sh, int64_t ss
) {
    const int c_idx = blockIdx.x;
    const int bh = blockIdx.y;
    const int b = bh / H;
    const int h = bh - b * H;
    const int tid = threadIdx.x; // 256 threads = 16 threads per token * 16 tokens/iter
    const int tok_in_blk = tid >> 4;
    const int v_in_tok = tid & 15;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int s0 = c_idx * s_chunk;
    const int s1 = min(s0 + s_chunk, S);
    const __nv_bfloat16* base = x_ptr + (int64_t)b * sb + (int64_t)h * sh;
    float amax = 0.0f;
    for (int s = s0 + tok_in_blk; s < s1; s += 16) {
        float v[8];
        load8(base + (int64_t)s * ss + v_in_tok * 8, v);
        #pragma unroll
        for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(v[i]));
    }
    amax = warp_max(amax);
    __shared__ float s_max[8];
    if (lane == 0) s_max[warp] = amax;
    __syncthreads();
    if (tid == 0) {
        float m = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) m = fmaxf(m, s_max[w]);
        // Non-negative finite IEEE754 float ordering == signed int32 ordering!
        atomicMax(&amax_int_ptr[bh], __float_as_int(m));
    }
}

__global__ void bhsd_quant_d128_strided_kernel(
    const __nv_bfloat16* __restrict__ x_ptr,
    const int32_t* __restrict__ amax_int_ptr,
    float* __restrict__ sc_ptr,
    uint8_t* __restrict__ q_ptr,
    int B, int H, int S,
    int64_t sb, int64_t sh, int64_t ss
) {
    const int s_blk = blockIdx.x;
    const int bh = blockIdx.y;
    const int b = bh / H;
    const int h = bh - b * H;
    const int tid = threadIdx.x; // 256 threads = 16 tokens * 16 vecs (each 8 elems)
    const int tok_in_blk = tid >> 4;
    const int v_in_tok = tid & 15;
    const int s = s_blk * 16 + tok_in_blk;

    const float m = __int_as_float(amax_int_ptr[bh]);
    const float sc = fmaxf(m / 448.0f, 1e-12f);
    if (s_blk == 0 && tid == 0) sc_ptr[bh] = sc;
    if (s >= S) return;

    const float inv_sc = 1.0f / sc;
    const __nv_bfloat16* src = x_ptr + (int64_t)b * sb + (int64_t)h * sh + (int64_t)s * ss + v_in_tok * 8;
    float v[8];
    load8(src, v);
    uint16_t p[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) p[i] = pack_fp8x2(v[i * 2] * inv_sc, v[i * 2 + 1] * inv_sc);
    uint8_t* dst = q_ptr + ((int64_t)bh * S + s) * 128 + v_in_tok * 8;
    *reinterpret_cast<uint2*>(dst) = *reinterpret_cast<const uint2*>(p);
}

} // namespace

// ============================================================================
// PyBind Launch Wrappers
// ============================================================================
torch::Tensor l2_clip_d128_fwd_cuda(
    torch::Tensor x, c10::optional<torch::Tensor> sc_opt, c10::optional<torch::Tensor> pos_opt,
    int64_t S, int64_t H, int64_t pos_b_stride, double threshold, double log_alpha, double log_n_floor
) {
    auto out = torch::empty_like(x);
    int64_t total_rows = x.numel() / 128;
    dim3 grid((total_rows + 3) / 4);
    dim3 block(128);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    bool has_sc = sc_opt.has_value();
    bool has_log = pos_opt.has_value() && (log_alpha != 0.0);
    const int64_t* pos_ptr = has_log ? pos_opt->data_ptr<int64_t>() : nullptr;

    auto dispatch = [&]<typename TX, typename TSC>() {
        const TX* xp = reinterpret_cast<const TX*>(x.data_ptr());
        const TSC* scp = has_sc ? reinterpret_cast<const TSC*>(sc_opt->data_ptr()) : nullptr;
        TX* op = reinterpret_cast<TX*>(out.data_ptr());
        if (has_sc && has_log)
            l2_clip_d128_fwd_kernel<TX, TSC, true, true><<<grid, block, 0, stream>>>(xp, scp, pos_ptr, op, total_rows, S, H, pos_b_stride, threshold, log_alpha, log_n_floor);
        else if (has_sc && !has_log)
            l2_clip_d128_fwd_kernel<TX, TSC, true, false><<<grid, block, 0, stream>>>(xp, scp, pos_ptr, op, total_rows, S, H, pos_b_stride, threshold, log_alpha, log_n_floor);
        else if (!has_sc && has_log)
            l2_clip_d128_fwd_kernel<TX, TSC, false, true><<<grid, block, 0, stream>>>(xp, scp, pos_ptr, op, total_rows, S, H, pos_b_stride, threshold, log_alpha, log_n_floor);
        else
            l2_clip_d128_fwd_kernel<TX, TSC, false, false><<<grid, block, 0, stream>>>(xp, scp, pos_ptr, op, total_rows, S, H, pos_b_stride, threshold, log_alpha, log_n_floor);
    };
    bool sc_bf16 = has_sc ? (sc_opt->scalar_type() == torch::kBFloat16) : true;
    if (x.scalar_type() == torch::kBFloat16) {
        if (sc_bf16) dispatch.template operator()<__nv_bfloat16, __nv_bfloat16>();
        else dispatch.template operator()<__nv_bfloat16, float>();
    } else {
        if (sc_bf16) dispatch.template operator()<float, __nv_bfloat16>();
        else dispatch.template operator()<float, float>();
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

torch::Tensor l2_clip_d128_bwd_dx_cuda(
    torch::Tensor dy, torch::Tensor x, c10::optional<torch::Tensor> sc_opt, c10::optional<torch::Tensor> pos_opt,
    int64_t S, int64_t H, int64_t pos_b_stride, double threshold, double log_alpha, double log_n_floor
) {
    auto dx = torch::empty_like(x);
    int64_t total_rows = x.numel() / 128;
    dim3 grid((total_rows + 3) / 4);
    dim3 block(128);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    bool has_sc = sc_opt.has_value();
    bool has_log = pos_opt.has_value() && (log_alpha != 0.0);
    const int64_t* pos_ptr = has_log ? pos_opt->data_ptr<int64_t>() : nullptr;

    auto dispatch = [&]<typename TX, typename TSC>() {
        const TX* dyp = reinterpret_cast<const TX*>(dy.data_ptr());
        const TX* xp = reinterpret_cast<const TX*>(x.data_ptr());
        const TSC* scp = has_sc ? reinterpret_cast<const TSC*>(sc_opt->data_ptr()) : nullptr;
        TX* dxp = reinterpret_cast<TX*>(dx.data_ptr());
        if (has_sc && has_log)
            l2_clip_d128_bwd_dx_kernel<TX, TSC, true, true><<<grid, block, 0, stream>>>(dyp, xp, scp, pos_ptr, dxp, total_rows, S, H, pos_b_stride, threshold, log_alpha, log_n_floor);
        else if (has_sc && !has_log)
            l2_clip_d128_bwd_dx_kernel<TX, TSC, true, false><<<grid, block, 0, stream>>>(dyp, xp, scp, pos_ptr, dxp, total_rows, S, H, pos_b_stride, threshold, log_alpha, log_n_floor);
        else if (!has_sc && has_log)
            l2_clip_d128_bwd_dx_kernel<TX, TSC, false, true><<<grid, block, 0, stream>>>(dyp, xp, scp, pos_ptr, dxp, total_rows, S, H, pos_b_stride, threshold, log_alpha, log_n_floor);
        else
            l2_clip_d128_bwd_dx_kernel<TX, TSC, false, false><<<grid, block, 0, stream>>>(dyp, xp, scp, pos_ptr, dxp, total_rows, S, H, pos_b_stride, threshold, log_alpha, log_n_floor);
    };
    bool sc_bf16 = has_sc ? (sc_opt->scalar_type() == torch::kBFloat16) : true;
    if (x.scalar_type() == torch::kBFloat16) {
        if (sc_bf16) dispatch.template operator()<__nv_bfloat16, __nv_bfloat16>();
        else dispatch.template operator()<__nv_bfloat16, float>();
    } else {
        if (sc_bf16) dispatch.template operator()<float, __nv_bfloat16>();
        else dispatch.template operator()<float, float>();
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return dx;
}

std::vector<torch::Tensor> dual_rmsnorm_cat_3way_fwd_cuda(
    torch::Tensor h0, torch::Tensor h1, torch::Tensor h2,
    torch::Tensor m0, torch::Tensor m1, torch::Tensor m2,
    double eps0, double eps1, double eps2, bool out_bf16
) {
    const int N = h0.size(0), H = h0.size(1);
    auto out3 = torch::empty({3, N, 2 * H}, h0.options().dtype(out_bf16 ? torch::kBFloat16 : torch::kFloat32));
    auto rh = torch::empty({3, N}, h0.options().dtype(torch::kFloat32));
    auto rm = torch::empty({3, N}, h0.options().dtype(torch::kFloat32));
    dim3 grid(N, 3);
    dim3 block(pick_threads(H));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    auto launch = [&]<typename TH, typename TM, typename TO>() {
        dual_rmsnorm_cat_3way_fwd_kernel<TH, TM, TO><<<grid, block, 0, stream>>>(
            reinterpret_cast<const TH*>(h0.data_ptr()), reinterpret_cast<const TH*>(h1.data_ptr()), reinterpret_cast<const TH*>(h2.data_ptr()),
            reinterpret_cast<const TM*>(m0.data_ptr()), reinterpret_cast<const TM*>(m1.data_ptr()), reinterpret_cast<const TM*>(m2.data_ptr()),
            reinterpret_cast<TO*>(out3.data_ptr()), rh.data_ptr<float>(), rm.data_ptr<float>(),
            N, H, (float)eps0, (float)eps1, (float)eps2
        );
    };
    bool hb = (h0.scalar_type() == torch::kBFloat16);
    bool mb = (m0.scalar_type() == torch::kBFloat16);
    if (hb && mb && out_bf16) launch.template operator()<__nv_bfloat16, __nv_bfloat16, __nv_bfloat16>();
    else if (!hb && mb && out_bf16) launch.template operator()<float, __nv_bfloat16, __nv_bfloat16>();
    else if (hb && !mb && out_bf16) launch.template operator()<__nv_bfloat16, float, __nv_bfloat16>();
    else if (!hb && !mb && out_bf16) launch.template operator()<float, float, __nv_bfloat16>();
    else if (hb && mb && !out_bf16) launch.template operator()<__nv_bfloat16, __nv_bfloat16, float>();
    else if (!hb && mb && !out_bf16) launch.template operator()<float, __nv_bfloat16, float>();
    else if (hb && !mb && !out_bf16) launch.template operator()<__nv_bfloat16, float, float>();
    else launch.template operator()<float, float, float>();
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {out3, rh, rm};
}

std::vector<torch::Tensor> dual_rmsnorm_cat_3way_bwd_cuda(
    torch::Tensor dout3,
    torch::Tensor h0, torch::Tensor h1, torch::Tensor h2,
    torch::Tensor m0, torch::Tensor m1, torch::Tensor m2,
    torch::Tensor rh, torch::Tensor rm
) {
    const int N = h0.size(0), H = h0.size(1);
    auto dh0 = torch::empty_like(h0), dh1 = torch::empty_like(h1), dh2 = torch::empty_like(h2);
    auto dm0 = torch::empty_like(m0), dm1 = torch::empty_like(m1), dm2 = torch::empty_like(m2);
    dim3 grid(N, 3);
    dim3 block(pick_threads(H));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    auto launch = [&]<typename TH, typename TM, typename TO>() {
        dual_rmsnorm_cat_3way_bwd_kernel<TH, TM, TO><<<grid, block, 0, stream>>>(
            reinterpret_cast<const TO*>(dout3.data_ptr()),
            reinterpret_cast<const TH*>(h0.data_ptr()), reinterpret_cast<const TH*>(h1.data_ptr()), reinterpret_cast<const TH*>(h2.data_ptr()),
            reinterpret_cast<const TM*>(m0.data_ptr()), reinterpret_cast<const TM*>(m1.data_ptr()), reinterpret_cast<const TM*>(m2.data_ptr()),
            rh.data_ptr<float>(), rm.data_ptr<float>(),
            reinterpret_cast<TH*>(dh0.data_ptr()), reinterpret_cast<TH*>(dh1.data_ptr()), reinterpret_cast<TH*>(dh2.data_ptr()),
            reinterpret_cast<TM*>(dm0.data_ptr()), reinterpret_cast<TM*>(dm1.data_ptr()), reinterpret_cast<TM*>(dm2.data_ptr()),
            N, H
        );
    };
    bool hb = (h0.scalar_type() == torch::kBFloat16);
    bool mb = (m0.scalar_type() == torch::kBFloat16);
    bool ob = (dout3.scalar_type() == torch::kBFloat16);
    if (hb && mb && ob) launch.template operator()<__nv_bfloat16, __nv_bfloat16, __nv_bfloat16>();
    else if (!hb && mb && ob) launch.template operator()<float, __nv_bfloat16, __nv_bfloat16>();
    else if (hb && !mb && ob) launch.template operator()<__nv_bfloat16, float, __nv_bfloat16>();
    else if (!hb && !mb && ob) launch.template operator()<float, float, __nv_bfloat16>();
    else if (hb && mb && !ob) launch.template operator()<__nv_bfloat16, __nv_bfloat16, float>();
    else if (!hb && mb && !ob) launch.template operator()<float, __nv_bfloat16, float>();
    else if (hb && !mb && !ob) launch.template operator()<__nv_bfloat16, float, float>();
    else launch.template operator()<float, float, float>();
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dh0, dh1, dh2, dm0, dm1, dm2};
}

std::vector<torch::Tensor> tanh_blend_rmsnorm_3way_fwd_cuda(
    torch::Tensor h0, torch::Tensor h1, torch::Tensor h2,
    torch::Tensor m0, torch::Tensor m1, torch::Tensor m2,
    torch::Tensor fm3,
    torch::Tensor w0, torch::Tensor w1, torch::Tensor w2,
    double eps0, double eps1, double eps2, bool out_bf16
) {
    const int N = h0.size(0), H = h0.size(1);
    auto o0 = torch::empty({N, H}, h0.options().dtype(out_bf16 ? torch::kBFloat16 : torch::kFloat32));
    auto o1 = torch::empty({N, H}, h0.options().dtype(out_bf16 ? torch::kBFloat16 : torch::kFloat32));
    auto o2 = torch::empty({N, H}, h0.options().dtype(out_bf16 ? torch::kBFloat16 : torch::kFloat32));
    auto r = torch::empty({3, N}, h0.options().dtype(torch::kFloat32));
    dim3 grid(N, 3);
    dim3 block(pick_threads(H));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    // Common case: fm3, w0..w2, out are bf16; h and m can be bf16 or fp32
    auto launch = [&]<typename TH, typename TM, typename TFM, typename TW, typename TO>() {
        tanh_blend_rmsnorm_3way_fwd_kernel<TH, TM, TFM, TW, TO><<<grid, block, 0, stream>>>(
            reinterpret_cast<const TH*>(h0.data_ptr()), reinterpret_cast<const TH*>(h1.data_ptr()), reinterpret_cast<const TH*>(h2.data_ptr()),
            reinterpret_cast<const TM*>(m0.data_ptr()), reinterpret_cast<const TM*>(m1.data_ptr()), reinterpret_cast<const TM*>(m2.data_ptr()),
            reinterpret_cast<const TFM*>(fm3.data_ptr()),
            reinterpret_cast<const TW*>(w0.data_ptr()), reinterpret_cast<const TW*>(w1.data_ptr()), reinterpret_cast<const TW*>(w2.data_ptr()),
            reinterpret_cast<TO*>(o0.data_ptr()), reinterpret_cast<TO*>(o1.data_ptr()), reinterpret_cast<TO*>(o2.data_ptr()),
            r.data_ptr<float>(), N, H, (float)eps0, (float)eps1, (float)eps2
        );
    };
    bool hb = (h0.scalar_type() == torch::kBFloat16);
    bool mb = (m0.scalar_type() == torch::kBFloat16);
    bool fmb = (fm3.scalar_type() == torch::kBFloat16);
    bool wb = (w0.scalar_type() == torch::kBFloat16);
    if (fmb && wb && out_bf16) {
        if (hb && mb) launch.template operator()<__nv_bfloat16, __nv_bfloat16, __nv_bfloat16, __nv_bfloat16, __nv_bfloat16>();
        else if (!hb && mb) launch.template operator()<float, __nv_bfloat16, __nv_bfloat16, __nv_bfloat16, __nv_bfloat16>();
        else if (hb && !mb) launch.template operator()<__nv_bfloat16, float, __nv_bfloat16, __nv_bfloat16, __nv_bfloat16>();
        else launch.template operator()<float, float, __nv_bfloat16, __nv_bfloat16, __nv_bfloat16>();
    } else if (fmb && !wb && out_bf16) {
        if (hb && mb) launch.template operator()<__nv_bfloat16, __nv_bfloat16, __nv_bfloat16, float, __nv_bfloat16>();
        else if (!hb && mb) launch.template operator()<float, __nv_bfloat16, __nv_bfloat16, float, __nv_bfloat16>();
        else if (hb && !mb) launch.template operator()<__nv_bfloat16, float, __nv_bfloat16, float, __nv_bfloat16>();
        else launch.template operator()<float, float, __nv_bfloat16, float, __nv_bfloat16>();
    } else {
        TORCH_CHECK(false, "Unsupported dtype combination in tanh_blend_rmsnorm_3way_fwd_cuda");
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {o0, o1, o2, r};
}

std::vector<torch::Tensor> tanh_blend_rmsnorm_3way_bwd_nodw_cuda(
    torch::Tensor dy0, torch::Tensor dy1, torch::Tensor dy2,
    torch::Tensor h0, torch::Tensor h1, torch::Tensor h2,
    torch::Tensor m0, torch::Tensor m1, torch::Tensor m2,
    torch::Tensor fm3,
    torch::Tensor w0, torch::Tensor w1, torch::Tensor w2,
    torch::Tensor r
) {
    const int N = h0.size(0), H = h0.size(1);
    auto dh0 = torch::empty_like(h0), dh1 = torch::empty_like(h1), dh2 = torch::empty_like(h2);
    auto dm0 = torch::empty_like(m0), dm1 = torch::empty_like(m1), dm2 = torch::empty_like(m2);
    auto dfm3 = torch::empty_like(fm3);
    dim3 grid(N, 3);
    dim3 block(pick_threads(H));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    auto launch = [&]<typename TH, typename TM, typename TFM, typename TW, typename TO>() {
        tanh_blend_rmsnorm_3way_bwd_nodw_kernel<TH, TM, TFM, TW, TO><<<grid, block, 0, stream>>>(
            reinterpret_cast<const TO*>(dy0.data_ptr()), reinterpret_cast<const TO*>(dy1.data_ptr()), reinterpret_cast<const TO*>(dy2.data_ptr()),
            reinterpret_cast<const TH*>(h0.data_ptr()), reinterpret_cast<const TH*>(h1.data_ptr()), reinterpret_cast<const TH*>(h2.data_ptr()),
            reinterpret_cast<const TM*>(m0.data_ptr()), reinterpret_cast<const TM*>(m1.data_ptr()), reinterpret_cast<const TM*>(m2.data_ptr()),
            reinterpret_cast<const TFM*>(fm3.data_ptr()),
            reinterpret_cast<const TW*>(w0.data_ptr()), reinterpret_cast<const TW*>(w1.data_ptr()), reinterpret_cast<const TW*>(w2.data_ptr()),
            r.data_ptr<float>(),
            reinterpret_cast<TH*>(dh0.data_ptr()), reinterpret_cast<TH*>(dh1.data_ptr()), reinterpret_cast<TH*>(dh2.data_ptr()),
            reinterpret_cast<TM*>(dm0.data_ptr()), reinterpret_cast<TM*>(dm1.data_ptr()), reinterpret_cast<TM*>(dm2.data_ptr()),
            reinterpret_cast<TFM*>(dfm3.data_ptr()),
            N, H
        );
    };
    bool hb = (h0.scalar_type() == torch::kBFloat16);
    bool mb = (m0.scalar_type() == torch::kBFloat16);
    bool fmb = (fm3.scalar_type() == torch::kBFloat16);
    bool wb = (w0.scalar_type() == torch::kBFloat16);
    bool dyb = (dy0.scalar_type() == torch::kBFloat16);
    if (fmb && wb && dyb) {
        if (hb && mb) launch.template operator()<__nv_bfloat16, __nv_bfloat16, __nv_bfloat16, __nv_bfloat16, __nv_bfloat16>();
        else if (!hb && mb) launch.template operator()<float, __nv_bfloat16, __nv_bfloat16, __nv_bfloat16, __nv_bfloat16>();
        else if (hb && !mb) launch.template operator()<__nv_bfloat16, float, __nv_bfloat16, __nv_bfloat16, __nv_bfloat16>();
        else launch.template operator()<float, float, __nv_bfloat16, __nv_bfloat16, __nv_bfloat16>();
    } else if (fmb && !wb && dyb) {
        if (hb && mb) launch.template operator()<__nv_bfloat16, __nv_bfloat16, __nv_bfloat16, float, __nv_bfloat16>();
        else if (!hb && mb) launch.template operator()<float, __nv_bfloat16, __nv_bfloat16, float, __nv_bfloat16>();
        else if (hb && !mb) launch.template operator()<__nv_bfloat16, float, __nv_bfloat16, float, __nv_bfloat16>();
        else launch.template operator()<float, float, __nv_bfloat16, float, __nv_bfloat16>();
    } else {
        TORCH_CHECK(false, "Unsupported dtype combination in tanh_blend_rmsnorm_3way_bwd_nodw_cuda");
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dh0, dh1, dh2, dm0, dm1, dm2, dfm3};
}

std::vector<torch::Tensor> quant_rowwise_fp8_cuda(torch::Tensor x) {
    const int M = x.size(0), K = x.size(1);
    auto q = torch::empty({M, K}, x.options().dtype(torch::kFloat8_e4m3fn));
    auto sc = torch::empty({M, 1}, x.options().dtype(torch::kFloat32));
    dim3 grid(M);
    dim3 block(K > 5120 ? 512 : pick_threads(K));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    if (x.scalar_type() == torch::kBFloat16) {
        quant_rowwise_fp8_kernel<__nv_bfloat16><<<grid, block, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
            reinterpret_cast<uint8_t*>(q.data_ptr()), sc.data_ptr<float>(), M, K
        );
    } else {
        quant_rowwise_fp8_kernel<float><<<grid, block, 0, stream>>>(
            x.data_ptr<float>(), reinterpret_cast<uint8_t*>(q.data_ptr()), sc.data_ptr<float>(), M, K
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {q, sc};
}

std::vector<torch::Tensor> dual_rmsnorm_cat_3way_shared_h_fwd_cuda(
    torch::Tensor h, torch::Tensor m0, torch::Tensor m1, torch::Tensor m2,
    double eps0, double eps1, double eps2, bool out_bf16
) {
    const int N = h.size(0), H = h.size(1);
    auto out3 = torch::empty({3, N, 2 * H}, h.options().dtype(out_bf16 ? torch::kBFloat16 : torch::kFloat32));
    auto rh = torch::empty({3, N}, h.options().dtype(torch::kFloat32));
    auto rm = torch::empty({3, N}, h.options().dtype(torch::kFloat32));
    dim3 grid(N);
    dim3 block(pick_threads(H));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    auto launch = [&]<typename TH, typename TM, typename TO>() {
        dual_rmsnorm_cat_3way_shared_h_fwd_kernel<TH, TM, TO><<<grid, block, 0, stream>>>(
            reinterpret_cast<const TH*>(h.data_ptr()),
            reinterpret_cast<const TM*>(m0.data_ptr()), reinterpret_cast<const TM*>(m1.data_ptr()), reinterpret_cast<const TM*>(m2.data_ptr()),
            reinterpret_cast<TO*>(out3.data_ptr()), rh.data_ptr<float>(), rm.data_ptr<float>(),
            N, H, (float)eps0, (float)eps1, (float)eps2
        );
    };
    bool hb = (h.scalar_type() == torch::kBFloat16), mb = (m0.scalar_type() == torch::kBFloat16);
    if (hb && mb && out_bf16) launch.template operator()<__nv_bfloat16, __nv_bfloat16, __nv_bfloat16>();
    else if (!hb && mb && out_bf16) launch.template operator()<float, __nv_bfloat16, __nv_bfloat16>();
    else if (hb && !mb && out_bf16) launch.template operator()<__nv_bfloat16, float, __nv_bfloat16>();
    else if (!hb && !mb && out_bf16) launch.template operator()<float, float, __nv_bfloat16>();
    else if (hb && mb && !out_bf16) launch.template operator()<__nv_bfloat16, __nv_bfloat16, float>();
    else if (!hb && mb && !out_bf16) launch.template operator()<float, __nv_bfloat16, float>();
    else if (hb && !mb && !out_bf16) launch.template operator()<__nv_bfloat16, float, float>();
    else launch.template operator()<float, float, float>();
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {out3, rh, rm};
}

std::vector<torch::Tensor> dual_rmsnorm_cat_3way_shared_h_bwd_cuda(
    torch::Tensor dout3, torch::Tensor h,
    torch::Tensor m0, torch::Tensor m1, torch::Tensor m2,
    torch::Tensor rh, torch::Tensor rm
) {
    const int N = h.size(0), H = h.size(1);
    auto dh = torch::empty_like(h);
    auto dm0 = torch::empty_like(m0), dm1 = torch::empty_like(m1), dm2 = torch::empty_like(m2);
    dim3 grid(N);
    dim3 block(pick_threads(H));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    auto launch = [&]<typename TH, typename TM, typename TO>() {
        dual_rmsnorm_cat_3way_shared_h_bwd_kernel<TH, TM, TO><<<grid, block, 0, stream>>>(
            reinterpret_cast<const TO*>(dout3.data_ptr()),
            reinterpret_cast<const TH*>(h.data_ptr()),
            reinterpret_cast<const TM*>(m0.data_ptr()), reinterpret_cast<const TM*>(m1.data_ptr()), reinterpret_cast<const TM*>(m2.data_ptr()),
            rh.data_ptr<float>(), rm.data_ptr<float>(),
            reinterpret_cast<TH*>(dh.data_ptr()),
            reinterpret_cast<TM*>(dm0.data_ptr()), reinterpret_cast<TM*>(dm1.data_ptr()), reinterpret_cast<TM*>(dm2.data_ptr()),
            N, H
        );
    };
    bool hb = (h.scalar_type() == torch::kBFloat16), mb = (m0.scalar_type() == torch::kBFloat16), ob = (dout3.scalar_type() == torch::kBFloat16);
    if (hb && mb && ob) launch.template operator()<__nv_bfloat16, __nv_bfloat16, __nv_bfloat16>();
    else if (!hb && mb && ob) launch.template operator()<float, __nv_bfloat16, __nv_bfloat16>();
    else if (hb && !mb && ob) launch.template operator()<__nv_bfloat16, float, __nv_bfloat16>();
    else if (!hb && !mb && ob) launch.template operator()<float, float, __nv_bfloat16>();
    else if (hb && mb && !ob) launch.template operator()<__nv_bfloat16, __nv_bfloat16, float>();
    else if (!hb && mb && !ob) launch.template operator()<float, __nv_bfloat16, float>();
    else if (hb && !mb && !ob) launch.template operator()<__nv_bfloat16, float, float>();
    else launch.template operator()<float, float, float>();
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dh, dm0, dm1, dm2};
}

std::vector<torch::Tensor> tanh_blend_rmsnorm_3way_shared_h_fwd_cuda(
    torch::Tensor h, torch::Tensor m0, torch::Tensor m1, torch::Tensor m2,
    torch::Tensor fm3, torch::Tensor w0, torch::Tensor w1, torch::Tensor w2,
    double eps0, double eps1, double eps2, bool out_bf16
) {
    const int N = h.size(0), H = h.size(1);
    auto o0 = torch::empty({N, H}, h.options().dtype(out_bf16 ? torch::kBFloat16 : torch::kFloat32));
    auto o1 = torch::empty({N, H}, h.options().dtype(out_bf16 ? torch::kBFloat16 : torch::kFloat32));
    auto o2 = torch::empty({N, H}, h.options().dtype(out_bf16 ? torch::kBFloat16 : torch::kFloat32));
    auto r = torch::empty({3, N}, h.options().dtype(torch::kFloat32));
    dim3 grid(N);
    dim3 block(pick_threads(H));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    auto launch = [&]<typename TH, typename TM, typename TFM, typename TW, typename TO>() {
        tanh_blend_rmsnorm_3way_shared_h_fwd_kernel<TH, TM, TFM, TW, TO><<<grid, block, 0, stream>>>(
            reinterpret_cast<const TH*>(h.data_ptr()),
            reinterpret_cast<const TM*>(m0.data_ptr()), reinterpret_cast<const TM*>(m1.data_ptr()), reinterpret_cast<const TM*>(m2.data_ptr()),
            reinterpret_cast<const TFM*>(fm3.data_ptr()),
            reinterpret_cast<const TW*>(w0.data_ptr()), reinterpret_cast<const TW*>(w1.data_ptr()), reinterpret_cast<const TW*>(w2.data_ptr()),
            reinterpret_cast<TO*>(o0.data_ptr()), reinterpret_cast<TO*>(o1.data_ptr()), reinterpret_cast<TO*>(o2.data_ptr()),
            r.data_ptr<float>(), N, H, (float)eps0, (float)eps1, (float)eps2
        );
    };
    bool hb = (h.scalar_type() == torch::kBFloat16), mb = (m0.scalar_type() == torch::kBFloat16);
    bool fmb = (fm3.scalar_type() == torch::kBFloat16), wb = (w0.scalar_type() == torch::kBFloat16);
    if (fmb && wb && out_bf16) {
        if (hb && mb) launch.template operator()<__nv_bfloat16, __nv_bfloat16, __nv_bfloat16, __nv_bfloat16, __nv_bfloat16>();
        else if (!hb && mb) launch.template operator()<float, __nv_bfloat16, __nv_bfloat16, __nv_bfloat16, __nv_bfloat16>();
        else if (hb && !mb) launch.template operator()<__nv_bfloat16, float, __nv_bfloat16, __nv_bfloat16, __nv_bfloat16>();
        else launch.template operator()<float, float, __nv_bfloat16, __nv_bfloat16, __nv_bfloat16>();
    } else if (fmb && !wb && out_bf16) {
        if (hb && mb) launch.template operator()<__nv_bfloat16, __nv_bfloat16, __nv_bfloat16, float, __nv_bfloat16>();
        else if (!hb && mb) launch.template operator()<float, __nv_bfloat16, __nv_bfloat16, float, __nv_bfloat16>();
        else if (hb && !mb) launch.template operator()<__nv_bfloat16, float, __nv_bfloat16, float, __nv_bfloat16>();
        else launch.template operator()<float, float, __nv_bfloat16, float, __nv_bfloat16>();
    } else {
        TORCH_CHECK(false, "Unsupported dtype combination in tanh_blend_rmsnorm_3way_shared_h_fwd_cuda");
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {o0, o1, o2, r};
}

std::vector<torch::Tensor> tanh_blend_rmsnorm_3way_shared_h_bwd_nodw_cuda(
    torch::Tensor dy0, torch::Tensor dy1, torch::Tensor dy2,
    torch::Tensor h, torch::Tensor m0, torch::Tensor m1, torch::Tensor m2,
    torch::Tensor fm3, torch::Tensor w0, torch::Tensor w1, torch::Tensor w2,
    torch::Tensor r
) {
    const int N = h.size(0), H = h.size(1);
    auto dh = torch::empty_like(h);
    auto dm0 = torch::empty_like(m0), dm1 = torch::empty_like(m1), dm2 = torch::empty_like(m2);
    auto dfm3 = torch::empty_like(fm3);
    dim3 grid(N);
    dim3 block(pick_threads(H));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    auto launch = [&]<typename TH, typename TM, typename TFM, typename TW, typename TO>() {
        tanh_blend_rmsnorm_3way_shared_h_bwd_nodw_kernel<TH, TM, TFM, TW, TO><<<grid, block, 0, stream>>>(
            reinterpret_cast<const TO*>(dy0.data_ptr()), reinterpret_cast<const TO*>(dy1.data_ptr()), reinterpret_cast<const TO*>(dy2.data_ptr()),
            reinterpret_cast<const TH*>(h.data_ptr()),
            reinterpret_cast<const TM*>(m0.data_ptr()), reinterpret_cast<const TM*>(m1.data_ptr()), reinterpret_cast<const TM*>(m2.data_ptr()),
            reinterpret_cast<const TFM*>(fm3.data_ptr()),
            reinterpret_cast<const TW*>(w0.data_ptr()), reinterpret_cast<const TW*>(w1.data_ptr()), reinterpret_cast<const TW*>(w2.data_ptr()),
            r.data_ptr<float>(),
            reinterpret_cast<TH*>(dh.data_ptr()),
            reinterpret_cast<TM*>(dm0.data_ptr()), reinterpret_cast<TM*>(dm1.data_ptr()), reinterpret_cast<TM*>(dm2.data_ptr()),
            reinterpret_cast<TFM*>(dfm3.data_ptr()),
            N, H
        );
    };
    bool hb = (h.scalar_type() == torch::kBFloat16), mb = (m0.scalar_type() == torch::kBFloat16);
    bool fmb = (fm3.scalar_type() == torch::kBFloat16), wb = (w0.scalar_type() == torch::kBFloat16), dyb = (dy0.scalar_type() == torch::kBFloat16);
    if (fmb && wb && dyb) {
        if (hb && mb) launch.template operator()<__nv_bfloat16, __nv_bfloat16, __nv_bfloat16, __nv_bfloat16, __nv_bfloat16>();
        else if (!hb && mb) launch.template operator()<float, __nv_bfloat16, __nv_bfloat16, __nv_bfloat16, __nv_bfloat16>();
        else if (hb && !mb) launch.template operator()<__nv_bfloat16, float, __nv_bfloat16, __nv_bfloat16, __nv_bfloat16>();
        else launch.template operator()<float, float, __nv_bfloat16, __nv_bfloat16, __nv_bfloat16>();
    } else if (fmb && !wb && dyb) {
        if (hb && mb) launch.template operator()<__nv_bfloat16, __nv_bfloat16, __nv_bfloat16, float, __nv_bfloat16>();
        else if (!hb && mb) launch.template operator()<float, __nv_bfloat16, __nv_bfloat16, float, __nv_bfloat16>();
        else if (hb && !mb) launch.template operator()<__nv_bfloat16, float, __nv_bfloat16, float, __nv_bfloat16>();
        else launch.template operator()<float, float, __nv_bfloat16, float, __nv_bfloat16>();
    } else {
        TORCH_CHECK(false, "Unsupported dtype combination in tanh_blend_rmsnorm_3way_shared_h_bwd_nodw_cuda");
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dh, dm0, dm1, dm2, dfm3};
}

torch::Tensor gather_reduce_cuda(
    torch::Tensor src, torch::Tensor inv_map, c10::optional<torch::Tensor> weights_opt
) {
    const int R = inv_map.size(0);
    const int K_TOP = inv_map.size(1);
    const int H = src.size(1);
    TORCH_CHECK(K_TOP <= 16 && H % 8 == 0, "gather_reduce_cuda expects K_TOP<=16 and H%8==0");
    auto out = torch::empty({R, H}, src.options());
    if (R == 0) return out;
    dim3 grid(R);
    dim3 block(pick_threads(H));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    bool has_w = weights_opt.has_value();
    bool idx32 = (inv_map.scalar_type() == torch::kInt32);
    bool wbf16 = has_w && (weights_opt->scalar_type() == torch::kBFloat16);

    auto launch = [&]<typename TS, typename TI, typename TW>() {
        const auto* sp = reinterpret_cast<const TS*>(src.data_ptr());
        const auto* ip = reinterpret_cast<const TI*>(inv_map.data_ptr());
        const auto* wp = has_w ? reinterpret_cast<const TW*>(weights_opt->data_ptr()) : nullptr;
        auto* op = reinterpret_cast<TS*>(out.data_ptr());
        if (has_w) gather_reduce_cuda_kernel<TS, TI, TW, true><<<grid, block, 0, stream>>>(sp, ip, wp, op, R, K_TOP, H);
        else gather_reduce_cuda_kernel<TS, TI, TW, false><<<grid, block, 0, stream>>>(sp, ip, wp, op, R, K_TOP, H);
    };
    if (src.scalar_type() == torch::kBFloat16) {
        if (idx32) {
            if (wbf16) launch.template operator()<__nv_bfloat16, int32_t, __nv_bfloat16>();
            else launch.template operator()<__nv_bfloat16, int32_t, float>();
        } else {
            if (wbf16) launch.template operator()<__nv_bfloat16, int64_t, __nv_bfloat16>();
            else launch.template operator()<__nv_bfloat16, int64_t, float>();
        }
    } else {
        if (idx32) {
            if (wbf16) launch.template operator()<float, int32_t, __nv_bfloat16>();
            else launch.template operator()<float, int32_t, float>();
        } else {
            if (wbf16) launch.template operator()<float, int64_t, __nv_bfloat16>();
            else launch.template operator()<float, int64_t, float>();
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}


std::vector<torch::Tensor> gather_reduce_quant_fp8_cuda(
    torch::Tensor src, torch::Tensor inv_map, torch::Tensor weights
) {
    const int R = inv_map.size(0);
    const int K_TOP = inv_map.size(1);
    const int M = src.size(0);
    const int H = src.size(1);
    TORCH_CHECK(src.scalar_type() == torch::kBFloat16 && K_TOP <= 16 && H % 8 == 0 && H <= 5120,
                "gather_reduce_quant_fp8_cuda expects bf16, K_TOP<=16, H%8==0, H<=5120");
    auto out = torch::empty({R, H}, src.options());
    auto q_out = torch::empty({M, H}, src.options().dtype(torch::kFloat8_e4m3fn));
    auto sc_out = torch::empty({M}, src.options().dtype(torch::kFloat32));
    if (R == 0) return {out, q_out, sc_out};
    dim3 grid(R);
    dim3 block(pick_threads(H));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    bool idx32 = (inv_map.scalar_type() == torch::kInt32);
    bool wbf16 = (weights.scalar_type() == torch::kBFloat16);
    const auto* sp = reinterpret_cast<const __nv_bfloat16*>(src.data_ptr());
    auto* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
    auto* qp = reinterpret_cast<uint8_t*>(q_out.data_ptr());
    auto* scp = sc_out.data_ptr<float>();
    if (idx32 && wbf16)
        gather_reduce_quant_fp8_kernel<int32_t, __nv_bfloat16><<<grid, block, 0, stream>>>(sp, inv_map.data_ptr<int32_t>(), reinterpret_cast<const __nv_bfloat16*>(weights.data_ptr()), op, qp, scp, R, K_TOP, H);
    else if (idx32 && !wbf16)
        gather_reduce_quant_fp8_kernel<int32_t, float><<<grid, block, 0, stream>>>(sp, inv_map.data_ptr<int32_t>(), weights.data_ptr<float>(), op, qp, scp, R, K_TOP, H);
    else if (!idx32 && wbf16)
        gather_reduce_quant_fp8_kernel<int64_t, __nv_bfloat16><<<grid, block, 0, stream>>>(sp, inv_map.data_ptr<int64_t>(), reinterpret_cast<const __nv_bfloat16*>(weights.data_ptr()), op, qp, scp, R, K_TOP, H);
    else
        gather_reduce_quant_fp8_kernel<int64_t, float><<<grid, block, 0, stream>>>(sp, inv_map.data_ptr<int64_t>(), weights.data_ptr<float>(), op, qp, scp, R, K_TOP, H);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {out, q_out, sc_out};
}

std::vector<torch::Tensor> quant_bhsd_fp8_strided_cuda(torch::Tensor x) {
    TORCH_CHECK(x.is_cuda() && x.dim() == 4 && x.size(3) == 128 && x.stride(3) == 1 && x.scalar_type() == torch::kBFloat16,
                "quant_bhsd_fp8_strided_cuda expects CUDA bf16 [B,H,S,128] with stride(3)==1");
    const int B = x.size(0), H = x.size(1), S = x.size(2);
    const int64_t sb = x.stride(0), sh = x.stride(1), ss = x.stride(2);
    auto q = torch::empty({B, H, S, 128}, x.options().dtype(torch::kFloat8_e4m3fn));
    auto sc = torch::empty({B, H}, x.options().dtype(torch::kFloat32));
    auto amax_int = torch::zeros({B * H}, x.options().dtype(torch::kInt32));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const auto* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
    int s_chunks = (S + 127) / 128;
    if (s_chunks > 32) s_chunks = 32;
    if (s_chunks < 1) s_chunks = 1;
    int s_chunk = (S + s_chunks - 1) / s_chunks;
    bhsd_amax_d128_kernel<<<dim3(s_chunks, B * H), dim3(256), 0, stream>>>(
        xp, amax_int.data_ptr<int32_t>(), B, H, S, s_chunk, sb, sh, ss
    );
    bhsd_quant_d128_strided_kernel<<<dim3((S + 15) / 16, B * H), dim3(256), 0, stream>>>(
        xp, amax_int.data_ptr<int32_t>(), sc.data_ptr<float>(), reinterpret_cast<uint8_t*>(q.data_ptr()), B, H, S, sb, sh, ss
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {q, sc};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("l2_clip_d128_fwd", &l2_clip_d128_fwd_cuda, "SM120 L2 clip D=128 fwd");
    m.def("l2_clip_d128_bwd_dx", &l2_clip_d128_bwd_dx_cuda, "SM120 L2 clip D=128 bwd dx");
    m.def("dual_rmsnorm_cat_3way_fwd", &dual_rmsnorm_cat_3way_fwd_cuda, "SM120 dual rmsnorm cat 3way fwd");
    m.def("dual_rmsnorm_cat_3way_bwd", &dual_rmsnorm_cat_3way_bwd_cuda, "SM120 dual rmsnorm cat 3way bwd");
    m.def("tanh_blend_rmsnorm_3way_fwd", &tanh_blend_rmsnorm_3way_fwd_cuda, "SM120 tanh blend rmsnorm 3way fwd");
    m.def("tanh_blend_rmsnorm_3way_bwd_nodw", &tanh_blend_rmsnorm_3way_bwd_nodw_cuda, "SM120 tanh blend rmsnorm 3way bwd nodw");
    m.def("dual_rmsnorm_cat_3way_shared_h_fwd", &dual_rmsnorm_cat_3way_shared_h_fwd_cuda, "SM120 shared-h dual rmsnorm cat 3way fwd");
    m.def("dual_rmsnorm_cat_3way_shared_h_bwd", &dual_rmsnorm_cat_3way_shared_h_bwd_cuda, "SM120 shared-h dual rmsnorm cat 3way bwd");
    m.def("tanh_blend_rmsnorm_3way_shared_h_fwd", &tanh_blend_rmsnorm_3way_shared_h_fwd_cuda, "SM120 shared-h tanh blend rmsnorm 3way fwd");
    m.def("tanh_blend_rmsnorm_3way_shared_h_bwd_nodw", &tanh_blend_rmsnorm_3way_shared_h_bwd_nodw_cuda, "SM120 shared-h tanh blend rmsnorm 3way bwd nodw");
    m.def("quant_rowwise_fp8", &quant_rowwise_fp8_cuda, "SM120 vectorized rowwise FP8 E4M3 quantizer");
    m.def("gather_reduce", &gather_reduce_cuda, "SM120 vectorized gather-reduce for MoE");
    m.def("gather_reduce_quant_fp8", &gather_reduce_quant_fp8_cuda, "SM120 1-pass gather-reduce + rowwise FP8 quant");
    m.def("quant_bhsd_fp8_strided", &quant_bhsd_fp8_strided_cuda, "SM120 zero-copy strided BHSD D=128 FP8 quant");
}
