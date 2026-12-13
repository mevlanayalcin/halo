// Native SM120+ Vectorized float4 1-Pass Fused Block-Attention Residual CUDA Kernels v4
// Specialized 192-thread (6-warp) float4 fast path for H % 4 == 0 (H=2304 -> 576 float4s = 3 float4s/thread!)
// v4: Supports native BF16/FP32 output & BF16/FP32 dout (all internal RMSNorm/softmax/mix math remains exact FP32!)
// Eliminates ~9 GiB (4k) / ~18 GiB (8k) of FP32 saved BAR outputs & halves gate HBM traffic!

#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <cstdint>
#include <cmath>

namespace {

constexpr int MAX_M = 16;

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) v += __shfl_xor_sync(0xffffffff, v, off);
    return v;
}

__device__ __forceinline__ float4 load_f4(const float* p, int idx4) {
    return reinterpret_cast<const float4*>(p)[idx4];
}
__device__ __forceinline__ float4 load_f4(const __nv_bfloat16* p, int idx4) {
    uint2 raw = reinterpret_cast<const uint2*>(p)[idx4];
    float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
    float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
    return make_float4(a.x, a.y, b.x, b.y);
}
__device__ __forceinline__ void store_f4(float* p, int idx4, float4 v) {
    reinterpret_cast<float4*>(p)[idx4] = v;
}
__device__ __forceinline__ void store_f4(__nv_bfloat16* p, int idx4, float4 v) {
    __nv_bfloat162 a = __floats2bfloat162_rn(v.x, v.y);
    __nv_bfloat162 b = __floats2bfloat162_rn(v.z, v.w);
    uint2 raw;
    raw.x = *reinterpret_cast<const uint32_t*>(&a);
    raw.y = *reinterpret_cast<const uint32_t*>(&b);
    reinterpret_cast<uint2*>(p)[idx4] = raw;
}

__device__ __forceinline__ float4 f4_mul(float4 a, float4 b) {
    return make_float4(a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w);
}
__device__ __forceinline__ float4 f4_scale(float4 a, float s) {
    return make_float4(a.x * s, a.y * s, a.z * s, a.w * s);
}
__device__ __forceinline__ float4 f4_fma(float s, float4 a, float4 b) {
    return make_float4(fmaf(s, a.x, b.x), fmaf(s, a.y, b.y), fmaf(s, a.z, b.z), fmaf(s, a.w, b.w));
}
__device__ __forceinline__ float f4_dot(float4 a, float4 b) {
    return fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, a.w * b.w)));
}

template<typename T_BLK, typename T_PAR, typename T_OUT, int Q_CONST, bool HAS_W, bool GEMMA_W, int THREADS = 192, int MAX_N4 = 4>
__global__ void __launch_bounds__(THREADS, 4)
bar_fwd_f4_kernel(
    const T_BLK* __restrict__ block_ptr,
    const T_PAR* __restrict__ partial_ptr,
    const float* __restrict__ norm_w_ptr,
    const float* __restrict__ query_ptr,
    float* __restrict__ weights_ptr,
    float* __restrict__ inv_rms_ptr,
    T_OUT* __restrict__ out_ptr,
    int64_t T, int H4, int K, float eps, float inv_sqrt_h
) {
    const int64_t t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    constexpr int WARPS = THREADS / 32;
    const int M = K + 1;
    const int H = H4 * 4;
    const int n4 = (H4 + THREADS - 1) / THREADS;

    __shared__ float sRed[WARPS][Q_CONST + 1];
    __shared__ float sLogits[MAX_M][Q_CONST];
    __shared__ float sWeights[MAX_M][Q_CONST];
    __shared__ float sInvRms[MAX_M];

    float4 nw[MAX_N4];
    #pragma unroll
    for (int i = 0; i < MAX_N4; ++i) {
        int c4 = tid + i * THREADS;
        if (i < n4 && c4 < H4) {
            if constexpr (HAS_W) {
                float4 w = reinterpret_cast<const float4*>(norm_w_ptr)[c4];
                nw[i] = GEMMA_W ? make_float4(1.0f + w.x, 1.0f + w.y, 1.0f + w.z, 1.0f + w.w) : w;
            } else {
                nw[i] = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
            }
        }
    }

    float4 q0_reg[MAX_N4];
    if constexpr (Q_CONST == 1) {
        #pragma unroll
        for (int i = 0; i < MAX_N4; ++i) {
            int c4 = tid + i * THREADS;
            if (i < n4 && c4 < H4) q0_reg[i] = reinterpret_cast<const float4*>(query_ptr)[c4];
        }
    }

    for (int k = 0; k < M; ++k) {
        const T_BLK* bptr = block_ptr + (t * K + k) * H;
        const T_PAR* pptr = partial_ptr + t * H;
        float sq = 0.0f;
        float dots[Q_CONST];
        #pragma unroll
        for (int q = 0; q < Q_CONST; ++q) dots[q] = 0.0f;

        #pragma unroll
        for (int i = 0; i < MAX_N4; ++i) {
            int c4 = tid + i * THREADS;
            if (i < n4 && c4 < H4) {
                float4 x = (k < K) ? load_f4(bptr, c4) : load_f4(pptr, c4);
                sq += f4_dot(x, x);
                float4 xw = HAS_W ? f4_mul(x, nw[i]) : x;
                if constexpr (Q_CONST == 1) {
                    dots[0] += f4_dot(xw, q0_reg[i]);
                } else {
                    #pragma unroll
                    for (int q = 0; q < Q_CONST; ++q) {
                        float4 qv = reinterpret_cast<const float4*>(query_ptr + (int64_t)q * H)[c4];
                        dots[q] += f4_dot(xw, qv);
                    }
                }
            }
        }
        sq = warp_sum(sq);
        if (lane == 0) sRed[warp][0] = sq;
        #pragma unroll
        for (int q = 0; q < Q_CONST; ++q) {
            float d = warp_sum(dots[q]);
            if (lane == 0) sRed[warp][1 + q] = d;
        }
        __syncthreads();
        if (tid == 0) {
            float tot_sq = 0.0f;
            #pragma unroll
            for (int w = 0; w < WARPS; ++w) tot_sq += sRed[w][0];
            float ir = rsqrtf(tot_sq / (float)H + eps);
            sInvRms[k] = ir;
            inv_rms_ptr[t * M + k] = ir;
            #pragma unroll
            for (int q = 0; q < Q_CONST; ++q) {
                float td = 0.0f;
                #pragma unroll
                for (int w = 0; w < WARPS; ++w) td += sRed[w][1 + q];
                sLogits[k][q] = td * ir * inv_sqrt_h;
            }
        }
        __syncthreads();
    }

    if (tid < Q_CONST) {
        int q = tid;
        float mval = -1e30f;
        for (int k = 0; k < M; ++k) mval = fmaxf(mval, sLogits[k][q]);
        float sum = 0.0f;
        for (int k = 0; k < M; ++k) {
            float e = expf(sLogits[k][q] - mval);
            sWeights[k][q] = e;
            sum += e;
        }
        float inv_s = 1.0f / fmaxf(sum, 1e-30f);
        for (int k = 0; k < M; ++k) {
            float w = sWeights[k][q] * inv_s;
            sWeights[k][q] = w;
            weights_ptr[(t * M + k) * Q_CONST + q] = w;
        }
    }
    __syncthreads();

    float4 acc[Q_CONST][MAX_N4];
    #pragma unroll
    for (int q = 0; q < Q_CONST; ++q) {
        #pragma unroll
        for (int i = 0; i < MAX_N4; ++i) acc[q][i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    for (int k = 0; k < M; ++k) {
        const T_BLK* bptr = block_ptr + (t * K + k) * H;
        const T_PAR* pptr = partial_ptr + t * H;
        float ir = sInvRms[k];
        float wk[Q_CONST];
        #pragma unroll
        for (int q = 0; q < Q_CONST; ++q) wk[q] = sWeights[k][q] * ir;
        #pragma unroll
        for (int i = 0; i < MAX_N4; ++i) {
            int c4 = tid + i * THREADS;
            if (i < n4 && c4 < H4) {
                float4 x = (k < K) ? load_f4(bptr, c4) : load_f4(pptr, c4);
                float4 xw = HAS_W ? f4_mul(x, nw[i]) : x;
                #pragma unroll
                for (int q = 0; q < Q_CONST; ++q) {
                    acc[q][i] = f4_fma(wk[q], xw, acc[q][i]);
                }
            }
        }
    }
    #pragma unroll
    for (int q = 0; q < Q_CONST; ++q) {
        T_OUT* op = out_ptr + (q * T + t) * H;
        #pragma unroll
        for (int i = 0; i < MAX_N4; ++i) {
            int c4 = tid + i * THREADS;
            if (i < n4 && c4 < H4) store_f4(op, c4, acc[q][i]);
        }
    }
}

template<typename T_BLK, typename T_PAR, typename T_OUT, int Q_CONST, bool HAS_W, bool GEMMA_W, int THREADS = 192, int MAX_N4 = 4>
__global__ void __launch_bounds__(THREADS, 4)
bar_bwd_f4_kernel(
    const T_BLK* __restrict__ block_ptr,
    const T_PAR* __restrict__ partial_ptr,
    const float* __restrict__ norm_w_ptr,
    const float* __restrict__ query_ptr,
    const T_OUT* __restrict__ dout_ptr,
    const float* __restrict__ weights_ptr,
    const float* __restrict__ inv_rms_ptr,
    T_BLK* __restrict__ dblock_ptr,
    T_PAR* __restrict__ dpartial_ptr,
    float* __restrict__ dlogits_out_ptr,
    int64_t T, int H4, int K, float inv_sqrt_h
) {
    const int64_t t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    constexpr int WARPS = THREADS / 32;
    const int M = K + 1;
    const int H = H4 * 4;
    const int n4 = (H4 + THREADS - 1) / THREADS;

    __shared__ float sRed[WARPS][Q_CONST];
    __shared__ float sRed1[WARPS];
    __shared__ float sW[MAX_M][Q_CONST];
    __shared__ float sDW[MAX_M][Q_CONST];
    __shared__ float sDL[MAX_M][Q_CONST];
    __shared__ float sInvRms[MAX_M];

    if (tid < M) sInvRms[tid] = inv_rms_ptr[t * M + tid];
    if (tid < M * Q_CONST) {
        int k = tid / Q_CONST;
        int q = tid % Q_CONST;
        sW[k][q] = weights_ptr[(t * M + k) * Q_CONST + q];
    }

    float4 nw[MAX_N4];
    float4 dov[Q_CONST][MAX_N4];
    #pragma unroll
    for (int i = 0; i < MAX_N4; ++i) {
        int c4 = tid + i * THREADS;
        if (i < n4 && c4 < H4) {
            if constexpr (HAS_W) {
                float4 w = reinterpret_cast<const float4*>(norm_w_ptr)[c4];
                nw[i] = GEMMA_W ? make_float4(1.0f + w.x, 1.0f + w.y, 1.0f + w.z, 1.0f + w.w) : w;
            } else {
                nw[i] = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
            }
            #pragma unroll
            for (int q = 0; q < Q_CONST; ++q) {
                dov[q][i] = load_f4(dout_ptr + (q * T + t) * H, c4);
            }
        }
    }
    __syncthreads();

    for (int k = 0; k < M; ++k) {
        const T_BLK* bptr = block_ptr + (t * K + k) * H;
        const T_PAR* pptr = partial_ptr + t * H;
        float ir = sInvRms[k];
        float dots[Q_CONST];
        #pragma unroll
        for (int q = 0; q < Q_CONST; ++q) dots[q] = 0.0f;
        #pragma unroll
        for (int i = 0; i < MAX_N4; ++i) {
            int c4 = tid + i * THREADS;
            if (i < n4 && c4 < H4) {
                float4 x = (k < K) ? load_f4(bptr, c4) : load_f4(pptr, c4);
                float4 n = HAS_W ? f4_scale(f4_mul(x, nw[i]), ir) : f4_scale(x, ir);
                #pragma unroll
                for (int q = 0; q < Q_CONST; ++q) dots[q] += f4_dot(dov[q][i], n);
            }
        }
        #pragma unroll
        for (int q = 0; q < Q_CONST; ++q) {
            float d = warp_sum(dots[q]);
            if (lane == 0) sRed[warp][q] = d;
        }
        __syncthreads();
        if (tid < Q_CONST) {
            int q = tid;
            float tot = 0.0f;
            #pragma unroll
            for (int w = 0; w < WARPS; ++w) tot += sRed[w][q];
            sDW[k][q] = tot;
        }
        __syncthreads();
    }

    if (tid < Q_CONST) {
        int q = tid;
        float wdw = 0.0f;
        for (int k = 0; k < M; ++k) wdw = fmaf(sW[k][q], sDW[k][q], wdw);
        for (int k = 0; k < M; ++k) {
            float dl = sW[k][q] * (sDW[k][q] - wdw) * inv_sqrt_h;
            sDL[k][q] = dl;
            if (dlogits_out_ptr != nullptr) dlogits_out_ptr[(t * M + k) * Q_CONST + q] = dl;
        }
    }
    __syncthreads();

    const float inv_h = 1.0f / (float)H;
    for (int k = 0; k < M; ++k) {
        const T_BLK* bptr = block_ptr + (t * K + k) * H;
        const T_PAR* pptr = partial_ptr + t * H;
        T_BLK* dbptr = dblock_ptr + (t * K + k) * H;
        T_PAR* dpptr = dpartial_ptr + t * H;
        float ir = sInvRms[k];
        float wk[Q_CONST], dlk[Q_CONST];
        #pragma unroll
        for (int q = 0; q < Q_CONST; ++q) {
            wk[q] = sW[k][q];
            dlk[q] = sDL[k][q];
        }
        float4 xbuf[MAX_N4], gbuf[MAX_N4];
        float dot_gx = 0.0f;
        #pragma unroll
        for (int i = 0; i < MAX_N4; ++i) {
            int c4 = tid + i * THREADS;
            if (i < n4 && c4 < H4) {
                float4 x = (k < K) ? load_f4(bptr, c4) : load_f4(pptr, c4);
                float4 dn = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                #pragma unroll
                for (int q = 0; q < Q_CONST; ++q) {
                    float4 qv = reinterpret_cast<const float4*>(query_ptr + (int64_t)q * H)[c4];
                    dn = f4_fma(wk[q], dov[q][i], dn);
                    dn = f4_fma(dlk[q], qv, dn);
                }
                float4 g = HAS_W ? f4_mul(dn, nw[i]) : dn;
                xbuf[i] = x;
                gbuf[i] = g;
                dot_gx += f4_dot(g, x);
            }
        }
        dot_gx = warp_sum(dot_gx);
        if (lane == 0) sRed1[warp] = dot_gx;
        __syncthreads();
        if (tid == 0) {
            float tot = 0.0f;
            #pragma unroll
            for (int w = 0; w < WARPS; ++w) tot += sRed1[w];
            sRed1[0] = tot * ir * ir * inv_h;
        }
        __syncthreads();
        float coeff = sRed1[0];
        #pragma unroll
        for (int i = 0; i < MAX_N4; ++i) {
            int c4 = tid + i * THREADS;
            if (i < n4 && c4 < H4) {
                float4 dx = f4_scale(f4_fma(-coeff, xbuf[i], gbuf[i]), ir);
                if (k < K) store_f4(dbptr, c4, dx);
                else store_f4(dpptr, c4, dx);
            }
        }
    }
}

template<typename T_BLK, typename T_PAR, typename T_OUT>
void dispatch_fwd(
    const T_BLK* bp, const T_PAR* pp, const float* nwp, const float* qp,
    float* wp, float* irp, T_OUT* op,
    int64_t T, int H4, int K, int Q, float eps, float inv_sqrt_h,
    bool has_w, bool gemma_w, cudaStream_t stream
) {
    dim3 grid(T), block(192);
    #define LF(QC, HW, GW) bar_fwd_f4_kernel<T_BLK, T_PAR, T_OUT, QC, HW, GW><<<grid, block, 0, stream>>>(bp, pp, nwp, qp, wp, irp, op, T, H4, K, eps, inv_sqrt_h)
    if (Q == 1) { if (!has_w) LF(1, false, false); else if (gemma_w) LF(1, true, true); else LF(1, true, false); }
    else if (Q == 2) { if (!has_w) LF(2, false, false); else if (gemma_w) LF(2, true, true); else LF(2, true, false); }
    else if (Q == 4) { if (!has_w) LF(4, false, false); else if (gemma_w) LF(4, true, true); else LF(4, true, false); }
    else { TORCH_CHECK(false, "Unsupported Q=", Q); }
    #undef LF
}

template<typename T_BLK, typename T_PAR, typename T_OUT>
void dispatch_bwd(
    const T_BLK* bp, const T_PAR* pp, const float* nwp, const float* qp,
    const T_OUT* dop, const float* wp, const float* irp,
    T_BLK* dbp, T_PAR* dpp, float* dlp,
    int64_t T, int H4, int K, int Q, float inv_sqrt_h,
    bool has_w, bool gemma_w, cudaStream_t stream
) {
    dim3 grid(T), block(192);
    #define LB(QC, HW, GW) bar_bwd_f4_kernel<T_BLK, T_PAR, T_OUT, QC, HW, GW><<<grid, block, 0, stream>>>(bp, pp, nwp, qp, dop, wp, irp, dbp, dpp, dlp, T, H4, K, inv_sqrt_h)
    if (Q == 1) { if (!has_w) LB(1, false, false); else if (gemma_w) LB(1, true, true); else LB(1, true, false); }
    else if (Q == 2) { if (!has_w) LB(2, false, false); else if (gemma_w) LB(2, true, true); else LB(2, true, false); }
    else if (Q == 4) { if (!has_w) LB(4, false, false); else if (gemma_w) LB(4, true, true); else LB(4, true, false); }
    else { TORCH_CHECK(false, "Unsupported Q=", Q); }
    #undef LB
}

} // namespace

std::vector<torch::Tensor> bar_fwd_cuda(
    torch::Tensor block_states, torch::Tensor partial,
    c10::optional<torch::Tensor> norm_w_opt, torch::Tensor query_f32,
    double eps, bool gemma_norm, bool out_bf16
) {
    const int64_t T = partial.size(0);
    const int K = block_states.size(1);
    const int H = partial.size(1);
    const int M = K + 1;
    const int Q = query_f32.size(0);
    TORCH_CHECK(M <= MAX_M && H % 4 == 0 && H <= 192 * 4 * 4, "BAR CUDA v4 shape unsupported");
    const int H4 = H / 4;

    auto opts_f32 = partial.options().dtype(torch::kFloat32);
    auto weights = torch::empty({T, M, Q}, opts_f32);
    auto inv_rms = torch::empty({T, M}, opts_f32);
    auto out = torch::empty({Q, T, H}, partial.options().dtype(out_bf16 ? torch::kBFloat16 : torch::kFloat32));

    const float* nwp = norm_w_opt.has_value() ? norm_w_opt->data_ptr<float>() : nullptr;
    const bool has_w = norm_w_opt.has_value();
    const float inv_sqrt_h = 1.0f / std::sqrt((float)H);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    bool b_f32 = (block_states.scalar_type() == torch::kFloat32);
    bool p_f32 = (partial.scalar_type() == torch::kFloat32);
    auto run = [&]<typename TB, typename TP, typename TO>() {
        dispatch_fwd<TB, TP, TO>(
            reinterpret_cast<const TB*>(block_states.data_ptr()),
            reinterpret_cast<const TP*>(partial.data_ptr()),
            nwp, query_f32.data_ptr<float>(),
            weights.data_ptr<float>(), inv_rms.data_ptr<float>(),
            reinterpret_cast<TO*>(out.data_ptr()),
            T, H4, K, Q, (float)eps, inv_sqrt_h, has_w, gemma_norm, stream
        );
    };
    if (out_bf16) {
        if (!b_f32 && !p_f32) run.template operator()<__nv_bfloat16, __nv_bfloat16, __nv_bfloat16>();
        else if (!b_f32 && p_f32) run.template operator()<__nv_bfloat16, float, __nv_bfloat16>();
        else if (b_f32 && !p_f32) run.template operator()<float, __nv_bfloat16, __nv_bfloat16>();
        else run.template operator()<float, float, __nv_bfloat16>();
    } else {
        if (!b_f32 && !p_f32) run.template operator()<__nv_bfloat16, __nv_bfloat16, float>();
        else if (!b_f32 && p_f32) run.template operator()<__nv_bfloat16, float, float>();
        else if (b_f32 && !p_f32) run.template operator()<float, __nv_bfloat16, float>();
        else run.template operator()<float, float, float>();
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {out, weights, inv_rms};
}

std::vector<torch::Tensor> bar_bwd_cuda(
    torch::Tensor block_states, torch::Tensor partial,
    c10::optional<torch::Tensor> norm_w_opt, torch::Tensor query_f32,
    torch::Tensor dout, torch::Tensor weights, torch::Tensor inv_rms,
    bool gemma_norm, bool return_dlogits
) {
    const int64_t T = partial.size(0);
    const int K = block_states.size(1);
    const int H = partial.size(1);
    const int M = K + 1;
    const int Q = query_f32.size(0);
    const int H4 = H / 4;

    auto dblock = torch::empty_like(block_states);
    auto dpartial = torch::empty_like(partial);
    torch::Tensor dlogits = return_dlogits ? torch::empty({T, M, Q}, partial.options().dtype(torch::kFloat32)) : torch::empty({0}, partial.options().dtype(torch::kFloat32));

    const float* nwp = norm_w_opt.has_value() ? norm_w_opt->data_ptr<float>() : nullptr;
    const bool has_w = norm_w_opt.has_value();
    const float inv_sqrt_h = 1.0f / std::sqrt((float)H);
    float* dlp = return_dlogits ? dlogits.data_ptr<float>() : nullptr;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    bool b_f32 = (block_states.scalar_type() == torch::kFloat32);
    bool p_f32 = (partial.scalar_type() == torch::kFloat32);
    bool do_bf16 = (dout.scalar_type() == torch::kBFloat16);
    auto run = [&]<typename TB, typename TP, typename TO>() {
        dispatch_bwd<TB, TP, TO>(
            reinterpret_cast<const TB*>(block_states.data_ptr()),
            reinterpret_cast<const TP*>(partial.data_ptr()),
            nwp, query_f32.data_ptr<float>(),
            reinterpret_cast<const TO*>(dout.data_ptr()),
            weights.data_ptr<float>(), inv_rms.data_ptr<float>(),
            reinterpret_cast<TB*>(dblock.data_ptr()),
            reinterpret_cast<TP*>(dpartial.data_ptr()),
            dlp, T, H4, K, Q, inv_sqrt_h, has_w, gemma_norm, stream
        );
    };
    if (do_bf16) {
        if (!b_f32 && !p_f32) run.template operator()<__nv_bfloat16, __nv_bfloat16, __nv_bfloat16>();
        else if (!b_f32 && p_f32) run.template operator()<__nv_bfloat16, float, __nv_bfloat16>();
        else if (b_f32 && !p_f32) run.template operator()<float, __nv_bfloat16, __nv_bfloat16>();
        else run.template operator()<float, float, __nv_bfloat16>();
    } else {
        if (!b_f32 && !p_f32) run.template operator()<__nv_bfloat16, __nv_bfloat16, float>();
        else if (!b_f32 && p_f32) run.template operator()<__nv_bfloat16, float, float>();
        else if (b_f32 && !p_f32) run.template operator()<float, __nv_bfloat16, float>();
        else run.template operator()<float, float, float>();
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dblock, dpartial, dlogits};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fwd", &bar_fwd_cuda, "SM120 1-pass float4 fused BAR forward (v4 BF16/FP32 out)");
    m.def("bwd", &bar_bwd_cuda, "SM120 1-pass float4 fused BAR backward (v4 BF16/FP32 dout)");
}
