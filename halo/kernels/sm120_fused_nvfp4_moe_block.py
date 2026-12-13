"""SM120+ Zero-BF16-Intermediate Fused NVFP4 MoE Block for frozen Inkling-2 MoE layers.

Eliminates ALL 4 standalone `_quant_act_nvfp4_kernel` launches AND all 4 intermediate BF16
[M_tot, H] / [M_tot, W] HBM round-trips (46.5 GB/step on 4096x1, 93 GB/step on 1024x8):
  1. `_gather_permute_nvfp4_kernel`: tokens[T, H] -> NVFP4 (x_q, x_s) directly (no BF16 permuted_x)
  2. `_glu_fwd_fp8save_nvfp4_kernel`: h13[M, 2W] -> saved (g_fp8, u_fp8, sc) + NVFP4 (a2_q, a2_s) directly
  3. `_weighted_unpermute_bwd_fp8_nvfp4_kernel`: grad_out + y2_fp8 -> d_weights + NVFP4 (dy2_q, dy2_s) directly
  4. `_glu_bwd_fp8_nvfp4_kernel`: da2 + (g_fp8, u_fp8, sc) -> NVFP4 (dh13_q, dh13_s) directly
"""

from __future__ import annotations

import os
import torch
import triton
import triton.language as tl

from halo.kernels.fused_glu import GluCombine, _kernel_args
from halo.kernels.moe_permute import _gather_reduce
from halo.kernels.sm120_fp8_linear import quantize_rowwise_fp8
from halo.kernels.sm120_nvfp4_moe import (
    _ACT_NVFP4_LIFT,
    _get_or_build_bwd_nvfp4,
    build_bwd_nvfp4_transient,
    _pick_nvfp4_gmm_tile,
    launch_nvfp4_gmm_np,
    launch_mxfp8_gmm_np,
    quantize_act_mxfp8,
    _num_sms,
    _nvfp4_dot_gmm_kernel,
    _nvfp4_ptx_f16_fwd_kernel,
    _nvfp4_ptx_f16_bwd_dx_kernel,
)

_BWD_NVFP4_LIFT = 2048.0


def _pick_bwd_nvfp4_lift(m_rows: int) -> float:
    """Scale backward NVFP4 lift proportionally to M = top_k * N_tokens so |grad * lift| stays
    invariant across batch/seq lengths (mean SFT loss scales per-token gradients as 1 / N_tokens).
    Uses 4 discrete power-of-2 buckets for minimal Triton specialization and CUDA-Graph safety."""
    if m_rows <= 8192:
        return 2048.0
    if m_rows <= 16384:
        return 4096.0
    if m_rows <= 32768:
        return 8192.0
    return 12288.0


def sm120_fused_nvfp4_moe_block_enabled() -> bool:
    return os.environ.get("HALO_SM120_FUSED_NVFP4_MOE", "1").strip().lower() not in ("", "0", "false", "off", "no")


@triton.jit
def _tanh(x):
    return tl.extra.cuda.libdevice.tanh(x)


@triton.jit
def _pack_e2m1x2(q_lo, q_hi):
    return tl.inline_asm_elementwise(
        asm="{ .reg .b8 tmp; cvt.rn.satfinite.e2m1x2.f32 tmp, $2, $1; mov.b16 $0, {tmp, 0}; }",
        constraints="=h,f,f",
        args=[q_lo, q_hi],
        dtype=tl.uint16,
        is_pure=True,
        pack=1,
    ).to(tl.uint8)


# ---------------------------------------------------------------------------
# 1. Fused Gather-Permute + NVFP4 Quantize: tokens[T, K] -> (x_q[M, K/2], x_s[M, K/16])
# ---------------------------------------------------------------------------
@triton.jit(do_not_specialize=["M"])
def _gather_permute_nvfp4_kernel(
    tokens_ptr,
    token_idx_ptr,
    q_ptr,
    s_ptr,
    M,
    K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    LIFT: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = rm < M
    tok = tl.load(token_idx_ptr + rm, mask=mask_m, other=0).to(tl.int64)
    k0 = pid_k * 128
    rk2 = (k0 // 2) + tl.arange(0, 64)
    rk16 = (k0 // 16) + tl.arange(0, 8)
    x_lo = tl.load(tokens_ptr + tok[:, None] * K + (rk2[None, :] * 2), mask=mask_m[:, None], other=0.0).to(tl.float32) * LIFT
    x_hi = tl.load(tokens_ptr + tok[:, None] * K + (rk2[None, :] * 2 + 1), mask=mask_m[:, None], other=0.0).to(tl.float32) * LIFT
    pmax = tl.maximum(tl.abs(x_lo), tl.abs(x_hi))
    bmax = tl.max(tl.reshape(pmax, [BLOCK_M, 8, 8]), axis=2)
    sc_f8 = tl.clamp(bmax / 6.0, 0.001953125, 448.0).to(tl.float8e4nv)
    inv_sc = tl.reshape(tl.broadcast_to((1.0 / sc_f8.to(tl.float32))[:, :, None], [BLOCK_M, 8, 8]), [BLOCK_M, 64])
    packed = _pack_e2m1x2(x_lo * inv_sc, x_hi * inv_sc)
    tl.store(q_ptr + rm[:, None] * (K // 2) + rk2[None, :], packed, mask=mask_m[:, None])
    tl.store(s_ptr + rm[:, None] * (K // 16) + rk16[None, :], sc_f8, mask=mask_m[:, None])


# ---------------------------------------------------------------------------
# 2. Fused Softcapped-SwiGLU Fwd + FP8 Save + NVFP4 Quantize of Output
#    Reads h13[M, 2*W] ONCE -> writes (g_fp8, u_fp8, sc) AND (a2_q[M, W/2], a2_s[M, W/16])!
# ---------------------------------------------------------------------------
@triton.jit(do_not_specialize=["n_rows", "stride_g", "stride_u", "alpha", "limit"])
def _glu_fwd_fp8save_nvfp4_kernel(
    gate_ptr,
    up_ptr,
    g_fp8_ptr,
    u_fp8_ptr,
    sc_ptr,
    aq_ptr,
    as_ptr,
    n_rows,
    width: tl.constexpr,
    stride_g,
    stride_u,
    alpha,
    limit,
    ACTIVATION: tl.constexpr,
    HALF_W_PAD: tl.constexpr,  # next_power_of_2(width // 2), e.g. 1024 for width=1152
    N_BLK16: tl.constexpr,     # HALF_W_PAD // 8, e.g. 128
    LIFT: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    rk2 = tl.arange(0, HALF_W_PAD)
    c_lo = rk2 * 2
    c_hi = c_lo + 1
    m_lo = c_lo < width
    m_hi = c_hi < width

    g_lo = tl.load(gate_ptr + row * stride_g + c_lo, mask=m_lo, other=0.0).to(tl.float32)
    g_hi = tl.load(gate_ptr + row * stride_g + c_hi, mask=m_hi, other=0.0).to(tl.float32)
    u_lo = tl.load(up_ptr + row * stride_u + c_lo, mask=m_lo, other=0.0).to(tl.float32)
    u_hi = tl.load(up_ptr + row * stride_u + c_hi, mask=m_hi, other=0.0).to(tl.float32)

    # Per-row FP8 save of gate and up for backward
    g_sc = tl.maximum(tl.max(tl.maximum(tl.abs(g_lo), tl.abs(g_hi))) / 448.0, 1e-12)
    u_sc = tl.maximum(tl.max(tl.maximum(tl.abs(u_lo), tl.abs(u_hi))) / 448.0, 1e-12)
    tl.store(sc_ptr + row * 2, g_sc)
    tl.store(sc_ptr + row * 2 + 1, u_sc)
    inv_g = 1.0 / g_sc
    inv_u = 1.0 / u_sc
    tl.store(g_fp8_ptr + row * width + c_lo, (g_lo * inv_g).to(tl.float8e4nv), mask=m_lo)
    tl.store(g_fp8_ptr + row * width + c_hi, (g_hi * inv_g).to(tl.float8e4nv), mask=m_hi)
    tl.store(u_fp8_ptr + row * width + c_lo, (u_lo * inv_u).to(tl.float8e4nv), mask=m_lo)
    tl.store(u_fp8_ptr + row * width + c_hi, (u_hi * inv_u).to(tl.float8e4nv), mask=m_hi)

    # Activation in FP32
    if ACTIVATION == 3:
        gc_lo = alpha * _tanh(g_lo / alpha) if alpha > 0.0 else g_lo
        gc_hi = alpha * _tanh(g_hi / alpha) if alpha > 0.0 else g_hi
        uc_lo = limit * _tanh(u_lo / limit) if limit > 0.0 else u_lo
        uc_hi = limit * _tanh(u_hi / limit) if limit > 0.0 else u_hi
        y_lo = gc_lo * tl.sigmoid(g_lo) * uc_lo * LIFT
        y_hi = gc_hi * tl.sigmoid(g_hi) * uc_hi * LIFT
    else:
        y_lo = g_lo * tl.sigmoid(g_lo) * u_lo * LIFT
        y_hi = g_hi * tl.sigmoid(g_hi) * u_hi * LIFT

    y_lo = tl.where(m_lo, y_lo, 0.0)
    y_hi = tl.where(m_hi, y_hi, 0.0)

    # Direct block-16 NVFP4 quantization in registers!
    pmax = tl.maximum(tl.abs(y_lo), tl.abs(y_hi))
    bmax = tl.max(tl.reshape(pmax, [N_BLK16, 8]), axis=1)
    sc_f8 = tl.clamp(bmax / 6.0, 0.001953125, 448.0).to(tl.float8e4nv)
    inv_sc = tl.reshape(tl.broadcast_to((1.0 / sc_f8.to(tl.float32))[:, None], [N_BLK16, 8]), [HALF_W_PAD])
    packed = _pack_e2m1x2(y_lo * inv_sc, y_hi * inv_sc)

    tl.store(aq_ptr + row * (width // 2) + rk2, packed, mask=(rk2 < (width // 2)))
    rk16 = tl.arange(0, N_BLK16)
    tl.store(as_ptr + row * (width // 16) + rk16, sc_f8, mask=(rk16 < (width // 16)))


# ---------------------------------------------------------------------------

@triton.jit(do_not_specialize=["n_rows", "stride_g", "stride_u"])
def _glu_fwd_fp8save_bf16_kernel(
    gate_ptr,
    up_ptr,
    g_fp8_ptr,
    u_fp8_ptr,
    sc_ptr,
    a2_out_ptr,
    n_rows,
    width: tl.constexpr,
    stride_g,
    stride_u,
    alpha,
    limit,
    ACTIVATION: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    cols = tl.arange(0, BLOCK_W)
    m = cols < width
    g = tl.load(gate_ptr + row * stride_g + cols, mask=m, other=0.0).to(tl.float32)
    u = tl.load(up_ptr + row * stride_u + cols, mask=m, other=0.0).to(tl.float32)

    g_sc = tl.maximum(tl.max(tl.abs(g)) / 448.0, 1e-12)
    u_sc = tl.maximum(tl.max(tl.abs(u)) / 448.0, 1e-12)
    tl.store(sc_ptr + row * 2, g_sc)
    tl.store(sc_ptr + row * 2 + 1, u_sc)
    tl.store(g_fp8_ptr + row * width + cols, (g * (1.0 / g_sc)).to(tl.float8e4nv), mask=m)
    tl.store(u_fp8_ptr + row * width + cols, (u * (1.0 / u_sc)).to(tl.float8e4nv), mask=m)

    if ACTIVATION == 3:
        gc = alpha * _tanh(g / alpha) if alpha > 0.0 else g
        uc = limit * _tanh(u / limit) if limit > 0.0 else u
        y = gc * tl.sigmoid(g) * uc
    else:
        y = g * tl.sigmoid(g) * u
    tl.store(a2_out_ptr + row * width + cols, y.to(a2_out_ptr.dtype.element_ty), mask=m)

# 3. Fused Weighted-Unpermute Backward (FP8 saved y2) + NVFP4 Quantize of d_expert_out!
# ---------------------------------------------------------------------------
@triton.jit(do_not_specialize=["n_rows", "grad_out_stride", "weight_grad"])
def _weighted_unpermute_bwd_fp8_nvfp4_kernel(
    grad_out_ptr,
    y2_fp8_ptr,
    y2_sc_ptr,
    weight_ptr,
    token_idx_ptr,
    dyq_ptr,
    dys_ptr,
    grad_weight_ptr,
    n_rows,
    hidden: tl.constexpr,
    grad_out_stride,
    weight_grad,
    HALF_H_PAD: tl.constexpr,  # next_power_of_2(hidden // 2), e.g. 2048 for hidden=2304
    N_BLK16: tl.constexpr,     # HALF_H_PAD // 8, e.g. 256
    LIFT: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    tok = tl.load(token_idx_ptr + row).to(tl.int64)
    w = tl.load(weight_ptr + row).to(tl.float32)
    rk2 = tl.arange(0, HALF_H_PAD)
    c_lo = rk2 * 2
    c_hi = c_lo + 1
    m_lo = c_lo < hidden
    m_hi = c_hi < hidden

    g_lo = tl.load(grad_out_ptr + tok * grad_out_stride + c_lo, mask=m_lo, other=0.0).to(tl.float32)
    g_hi = tl.load(grad_out_ptr + tok * grad_out_stride + c_hi, mask=m_hi, other=0.0).to(tl.float32)

    if weight_grad:
        ysc = tl.load(y2_sc_ptr + row).to(tl.float32)
        y_lo = tl.load(y2_fp8_ptr + row * hidden + c_lo, mask=m_lo, other=0.0).to(tl.float32) * ysc
        y_hi = tl.load(y2_fp8_ptr + row * hidden + c_hi, mask=m_hi, other=0.0).to(tl.float32) * ysc
        dot = tl.sum(g_lo * y_lo + g_hi * y_hi, axis=0)
        tl.store(grad_weight_ptr + row, dot)

    w_lift = w * LIFT
    d_lo = tl.where(m_lo, g_lo * w_lift, 0.0)
    d_hi = tl.where(m_hi, g_hi * w_lift, 0.0)
    pmax = tl.maximum(tl.abs(d_lo), tl.abs(d_hi))
    bmax = tl.max(tl.reshape(pmax, [N_BLK16, 8]), axis=1)
    sc_f8 = tl.clamp(bmax / 6.0, 0.001953125, 448.0).to(tl.float8e4nv)
    inv_sc = tl.reshape(tl.broadcast_to((1.0 / sc_f8.to(tl.float32))[:, None], [N_BLK16, 8]), [HALF_H_PAD])
    packed = _pack_e2m1x2(d_lo * inv_sc, d_hi * inv_sc)
    tl.store(dyq_ptr + row * (hidden // 2) + rk2, packed, mask=(rk2 < (hidden // 2)))
    rk16 = tl.arange(0, N_BLK16)
    tl.store(dys_ptr + row * (hidden // 16) + rk16, sc_f8, mask=(rk16 < (hidden // 16)))


# ---------------------------------------------------------------------------
# 4. Fused Softcapped-SwiGLU Bwd (FP8 saved gate/up) + NVFP4 Quantize of [dgate | dup]!
# ---------------------------------------------------------------------------
@triton.jit(do_not_specialize=["n_rows", "alpha", "limit"])
def _glu_bwd_fp8_nvfp4_kernel(
    g_fp8_ptr,
    u_fp8_ptr,
    sc_ptr,
    dout_ptr,
    dq_ptr,
    ds_ptr,
    n_rows,
    width: tl.constexpr,
    alpha,
    limit,
    ACTIVATION: tl.constexpr,
    HALF_W_PAD: tl.constexpr,
    N_BLK16: tl.constexpr,
    LIFT: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    rk2 = tl.arange(0, HALF_W_PAD)
    c_lo = rk2 * 2
    c_hi = c_lo + 1
    m_lo = c_lo < width
    m_hi = c_hi < width

    g_sc = tl.load(sc_ptr + row * 2)
    u_sc = tl.load(sc_ptr + row * 2 + 1)
    g_lo = tl.load(g_fp8_ptr + row * width + c_lo, mask=m_lo, other=0.0).to(tl.float32) * g_sc
    g_hi = tl.load(g_fp8_ptr + row * width + c_hi, mask=m_hi, other=0.0).to(tl.float32) * g_sc
    u_lo = tl.load(u_fp8_ptr + row * width + c_lo, mask=m_lo, other=0.0).to(tl.float32) * u_sc
    u_hi = tl.load(u_fp8_ptr + row * width + c_hi, mask=m_hi, other=0.0).to(tl.float32) * u_sc
    do_lo = tl.load(dout_ptr + row * width + c_lo, mask=m_lo, other=0.0).to(tl.float32)
    do_hi = tl.load(dout_ptr + row * width + c_hi, mask=m_hi, other=0.0).to(tl.float32)

    if ACTIVATION == 3:
        sig_lo = tl.sigmoid(g_lo)
        sig_hi = tl.sigmoid(g_hi)
        if alpha > 0.0:
            tg_lo = _tanh(g_lo / alpha)
            tg_hi = _tanh(g_hi / alpha)
            gc_lo, gc_hi = alpha * tg_lo, alpha * tg_hi
            dgc_lo, dgc_hi = 1.0 - tg_lo * tg_lo, 1.0 - tg_hi * tg_hi
        else:
            gc_lo, gc_hi = g_lo, g_hi
            dgc_lo = tl.full([HALF_W_PAD], 1.0, tl.float32)
            dgc_hi = tl.full([HALF_W_PAD], 1.0, tl.float32)
        if limit > 0.0:
            tu_lo = _tanh(u_lo / limit)
            tu_hi = _tanh(u_hi / limit)
            uc_lo, uc_hi = limit * tu_lo, limit * tu_hi
            duc_lo, duc_hi = 1.0 - tu_lo * tu_lo, 1.0 - tu_hi * tu_hi
        else:
            uc_lo, uc_hi = u_lo, u_hi
            duc_lo = tl.full([HALF_W_PAD], 1.0, tl.float32)
            duc_hi = tl.full([HALF_W_PAD], 1.0, tl.float32)
        dg_lo = do_lo * uc_lo * (dgc_lo * sig_lo + gc_lo * sig_lo * (1.0 - sig_lo)) * LIFT
        dg_hi = do_hi * uc_hi * (dgc_hi * sig_hi + gc_hi * sig_hi * (1.0 - sig_hi)) * LIFT
        du_lo = do_lo * (gc_lo * sig_lo) * duc_lo * LIFT
        du_hi = do_hi * (gc_hi * sig_hi) * duc_hi * LIFT
    else:
        sig_lo = tl.sigmoid(g_lo)
        sig_hi = tl.sigmoid(g_hi)
        dg_lo = do_lo * u_lo * (sig_lo * (1.0 + g_lo * (1.0 - sig_lo))) * LIFT
        dg_hi = do_hi * u_hi * (sig_hi * (1.0 + g_hi * (1.0 - sig_hi))) * LIFT
        du_lo = do_lo * (g_lo * sig_lo) * LIFT
        du_hi = do_hi * (g_hi * sig_hi) * LIFT

    dg_lo = tl.where(m_lo, dg_lo, 0.0)
    dg_hi = tl.where(m_hi, dg_hi, 0.0)
    du_lo = tl.where(m_lo, du_lo, 0.0)
    du_hi = tl.where(m_hi, du_hi, 0.0)

    # Quantize dgate -> [0 .. width/2), dup -> [width/2 .. width)
    w2 = width // 2
    w16 = width // 16
    row_q = row * width        # total packed bytes per row = (2*width)//2 = width
    row_s = row * (width // 8) # total scales per row = (2*width)//16 = width//8
    rk16 = tl.arange(0, N_BLK16)

    pmax_g = tl.maximum(tl.abs(dg_lo), tl.abs(dg_hi))
    bmax_g = tl.max(tl.reshape(pmax_g, [N_BLK16, 8]), axis=1)
    scg_f8 = tl.clamp(bmax_g / 6.0, 0.001953125, 448.0).to(tl.float8e4nv)
    inv_scg = tl.reshape(tl.broadcast_to((1.0 / scg_f8.to(tl.float32))[:, None], [N_BLK16, 8]), [HALF_W_PAD])
    tl.store(dq_ptr + row_q + rk2, _pack_e2m1x2(dg_lo * inv_scg, dg_hi * inv_scg), mask=(rk2 < w2))
    tl.store(ds_ptr + row_s + rk16, scg_f8, mask=(rk16 < w16))

    pmax_u = tl.maximum(tl.abs(du_lo), tl.abs(du_hi))
    bmax_u = tl.max(tl.reshape(pmax_u, [N_BLK16, 8]), axis=1)
    scu_f8 = tl.clamp(bmax_u / 6.0, 0.001953125, 448.0).to(tl.float8e4nv)
    inv_scu = tl.reshape(tl.broadcast_to((1.0 / scu_f8.to(tl.float32))[:, None], [N_BLK16, 8]), [HALF_W_PAD])
    tl.store(dq_ptr + row_q + w2 + rk2, _pack_e2m1x2(du_lo * inv_scu, du_hi * inv_scu), mask=(rk2 < w2))
    tl.store(ds_ptr + row_s + w16 + rk16, scu_f8, mask=(rk16 < w16))


def _nvfp4_gmm_prequant(
    aq: torch.Tensor, as_: torch.Tensor,
    w_data: torch.Tensor, w_scale: torch.Tensor, w_gscale: torch.Tensor,
    offs: torch.Tensor, E: int, N: int, K: int, out_dtype: torch.dtype, inv_lift: float,
) -> torch.Tensor:
    M = aq.shape[0]
    out = torch.empty((M, N), dtype=out_dtype, device=aq.device)
    if M == 0:
        return out
    launch_nvfp4_gmm_np(aq, as_, w_data, w_scale, w_gscale, out, offs, E, N, K, inv_lift)
    return out


class _SM120FusedNVFP4MoEBlock(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        tokens: torch.Tensor,
        sorted_weights: torch.Tensor,
        sorted_token_idx: torch.Tensor,
        inv_map: torch.Tensor,
        offs: torch.Tensor,
        w13_bank,
        w2_bank,
        combine: GluCombine,
        allow_bwd_bank: bool,
    ) -> torch.Tensor:
        t_c = tokens.contiguous()
        w_c = sorted_weights.to(t_c.dtype).contiguous()
        idx_c = sorted_token_idx.contiguous()
        offs_i32 = offs.to(torch.int32).contiguous()
        M = idx_c.shape[0]
        H = t_c.shape[-1]
        W = w2_bank.in_features
        E = w13_bank.num_experts
        dev = t_c.device

        if M == 0:
            ctx.empty = True
            ctx.t_shape = t_c.shape
            ctx.w_shape = w_c.shape
            ctx.t_dtype = t_c.dtype
            ctx.w_dtype = sorted_weights.dtype
            return torch.zeros((inv_map.shape[0], H), device=dev, dtype=t_c.dtype)

        kargs = _kernel_args(combine)
        act_code = int(kargs["ACTIVATION"])
        alpha = float(kargs["alpha"])
        limit = float(kargs["limit"])

        # 1-2. w13 GMM (exact MXFP8 forward for mxfp8 banks, fused gather+NVFP4 for nvfp4 banks!)
        if w13_bank.quant_format == "mxfp8":
            x_sorted = t_c.index_select(0, idx_c.long())
            x_q, x_s = quantize_act_mxfp8(x_sorted)
            del x_sorted
            h13 = torch.empty((M, 2 * W), dtype=t_c.dtype, device=dev)
            launch_mxfp8_gmm_np(x_q, x_s, w13_bank.data, w13_bank.scales, h13, offs_i32, E, 2 * W, H)
            del x_q, x_s
        elif M <= 16384:
            x_sorted = t_c.index_select(0, idx_c.long())
            h13 = torch.empty((M, 2 * W), dtype=t_c.dtype, device=dev)
            _nvfp4_ptx_f16_fwd_kernel[(_num_sms(dev),)](
                x_sorted, w13_bank.data, w13_bank.scales, w13_bank.global_scale.float(), h13, offs_i32,
                x_sorted.stride(0), x_sorted.stride(1),
                w13_bank.data.stride(0), w13_bank.data.stride(1), w13_bank.data.stride(2),
                w13_bank.scales.stride(0), w13_bank.scales.stride(1), w13_bank.scales.stride(2),
                h13.stride(0), h13.stride(1),
                E=E, N=2 * W, K=H, BM=64, BN=128, BK=128, num_warps=8, num_stages=3,
            )
            del x_sorted
        else:
            x_q = torch.empty((M, H // 2), dtype=torch.uint8, device=dev)
            x_s = torch.empty((M, H // 16), dtype=torch.float8_e4m3fn, device=dev)
            _gather_permute_nvfp4_kernel[(triton.cdiv(M, 32), H // 128)](
                t_c, idx_c, x_q, x_s, M, K=H, BLOCK_M=32, LIFT=_ACT_NVFP4_LIFT, num_warps=4,
            )
            h13 = _nvfp4_gmm_prequant(
                x_q, x_s, w13_bank.data, w13_bank.scales, w13_bank.global_scale.float(),
                offs_i32, E, 2 * W, H, t_c.dtype, 1.0 / _ACT_NVFP4_LIFT,
            )
            del x_q, x_s

        # 3-4. GLU + FP8 save + w2 GMM (exact MXFP8 forward for mxfp8 banks!)
        g_fp8 = torch.empty((M, W), dtype=torch.float8_e4m3fn, device=dev)
        u_fp8 = torch.empty((M, W), dtype=torch.float8_e4m3fn, device=dev)
        gu_sc = torch.empty((M, 2), dtype=torch.float32, device=dev)
        if w2_bank.quant_format == "mxfp8":
            a2 = torch.empty((M, W), dtype=t_c.dtype, device=dev)
            block_w = triton.next_power_of_2(W)
            _glu_fwd_fp8save_bf16_kernel[(M,)](
                h13[:, :W], h13[:, W:], g_fp8, u_fp8, gu_sc, a2,
                M, width=W, stride_g=h13.stride(0), stride_u=h13.stride(0),
                alpha=alpha, limit=limit, ACTIVATION=act_code,
                BLOCK_W=block_w, num_warps=(8 if block_w >= 2048 else 4),
            )
            del h13
            a2_q, a2_s = quantize_act_mxfp8(a2)
            del a2
            y2 = torch.empty((M, H), dtype=t_c.dtype, device=dev)
            launch_mxfp8_gmm_np(a2_q, a2_s, w2_bank.data, w2_bank.scales, y2, offs_i32, E, H, W)
            del a2_q, a2_s
        elif M <= 8192:
            a2 = torch.empty((M, W), dtype=t_c.dtype, device=dev)
            block_w = triton.next_power_of_2(W)
            _glu_fwd_fp8save_bf16_kernel[(M,)](
                h13[:, :W], h13[:, W:], g_fp8, u_fp8, gu_sc, a2,
                M, width=W, stride_g=h13.stride(0), stride_u=h13.stride(0),
                alpha=alpha, limit=limit, ACTIVATION=act_code,
                BLOCK_W=block_w, num_warps=(8 if block_w >= 2048 else 4),
            )
            del h13
            y2 = torch.empty((M, H), dtype=t_c.dtype, device=dev)
            _nvfp4_ptx_f16_fwd_kernel[(_num_sms(dev),)](
                a2, w2_bank.data, w2_bank.scales, w2_bank.global_scale.float(), y2, offs_i32,
                a2.stride(0), a2.stride(1),
                w2_bank.data.stride(0), w2_bank.data.stride(1), w2_bank.data.stride(2),
                w2_bank.scales.stride(0), w2_bank.scales.stride(1), w2_bank.scales.stride(2),
                y2.stride(0), y2.stride(1),
                E=E, N=H, K=W, BM=64, BN=128, BK=128, num_warps=8, num_stages=3,
            )
            del a2
        else:
            a2_q = torch.empty((M, W // 2), dtype=torch.uint8, device=dev)
            a2_s = torch.empty((M, W // 16), dtype=torch.float8_e4m3fn, device=dev)
            half_w_pad = triton.next_power_of_2(W // 2)
            n_blk16_w = half_w_pad // 8
            _glu_fwd_fp8save_nvfp4_kernel[(M,)](
                h13[:, :W], h13[:, W:], g_fp8, u_fp8, gu_sc, a2_q, a2_s,
                M, width=W, stride_g=h13.stride(0), stride_u=h13.stride(0),
                alpha=alpha, limit=limit, ACTIVATION=act_code,
                HALF_W_PAD=half_w_pad, N_BLK16=n_blk16_w, LIFT=_ACT_NVFP4_LIFT,
                num_warps=(8 if half_w_pad >= 1024 else 4),
            )
            del h13
            y2 = _nvfp4_gmm_prequant(
                a2_q, a2_s, w2_bank.data, w2_bank.scales, w2_bank.global_scale.float(),
                offs_i32, E, H, W, t_c.dtype, 1.0 / _ACT_NVFP4_LIFT,
            )
            del a2_q, a2_s

        # 5. Fused 1-pass weighted unpermute + rowwise FP8 save (eliminates 2nd 151 MB read of y2!)
        from halo.kernels.inkling2_gates import _get_sm120_inkling2_gates_ext
        _gext = _get_sm120_inkling2_gates_ext()
        if _gext is not None and y2.dtype == torch.bfloat16 and H % 8 == 0 and H <= 5120 and inv_map.shape[1] <= 16:
            out, y2_fp8, y2_sc = _gext.gather_reduce_quant_fp8(y2, inv_map, w_c)
        else:
            y2_fp8, y2_sc = quantize_rowwise_fp8(y2)
            out = _gather_reduce(y2, inv_map, w_c)
        del y2

        ctx.empty = False
        ctx.w13_bank = w13_bank
        ctx.w2_bank = w2_bank
        ctx.act_code = act_code
        ctx.alpha = alpha
        ctx.limit = limit
        ctx.W = W
        ctx.H = H
        ctx.E = E
        ctx.out_dtype = t_c.dtype
        ctx.w_dtype = sorted_weights.dtype
        ctx.allow_bwd_bank = allow_bwd_bank
        ctx.save_for_backward(g_fp8, u_fp8, gu_sc, y2_fp8, y2_sc.squeeze(-1).contiguous(), w_c, idx_c, inv_map, offs_i32)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        if ctx.empty:
            dx = torch.zeros(ctx.t_shape, device=grad_out.device, dtype=ctx.t_dtype) if ctx.needs_input_grad[0] else None
            dw = torch.zeros(ctx.w_shape, device=grad_out.device, dtype=ctx.w_dtype) if ctx.needs_input_grad[1] else None
            return dx, dw, None, None, None, None, None, None, None

        g_fp8, u_fp8, gu_sc, y2_fp8, y2_sc, w_c, idx_c, inv_map, offs_i32 = ctx.saved_tensors
        M = idx_c.shape[0]
        H, W, E = ctx.H, ctx.W, ctx.E
        dev = grad_out.device
        go_c = grad_out.contiguous()
        need_w = ctx.needs_input_grad[1]
        grad_w = torch.empty((M,), device=dev, dtype=ctx.w_dtype) if need_w else w_c

        can_transient = (
            ctx.w2_bank.quant_format == "nvfp4"
            and ctx.w13_bank.quant_format == "nvfp4"
            and H % 64 == 0 and W % 64 == 0
        )
        use_bwd_nvfp4 = (
            M <= 98304
            and (
                ctx.allow_bwd_bank
                or getattr(ctx.w2_bank.data, "_halo_bwd_nvfp4_bank", None) is not None
                or can_transient
            )
        )

        if use_bwd_nvfp4:
            bwd_lift = _pick_bwd_nvfp4_lift(M)
            inv_bwd_lift = 1.0 / bwd_lift
            # 1. Fused weighted unpermute bwd + NVFP4 quantize -> (dy2_q, dy2_s)
            dy2_q = torch.empty((M, H // 2), dtype=torch.uint8, device=dev)
            dy2_s = torch.empty((M, H // 16), dtype=torch.float8_e4m3fn, device=dev)
            half_h_pad = triton.next_power_of_2(H // 2)
            _weighted_unpermute_bwd_fp8_nvfp4_kernel[(M,)](
                go_c, y2_fp8, y2_sc, w_c, idx_c, dy2_q, dy2_s, grad_w,
                M, hidden=H, grad_out_stride=go_c.stride(0), weight_grad=need_w,
                HALF_H_PAD=half_h_pad, N_BLK16=half_h_pad // 8, LIFT=bwd_lift,
                num_warps=8,
            )
            # 2. w2_bwd NVFP4 GMM -> da2 [M, W]
            if ctx.allow_bwd_bank or getattr(ctx.w2_bank.data, "_halo_bwd_nvfp4_bank", None) is not None:
                b2q, b2s, b2gs = _get_or_build_bwd_nvfp4(ctx.w2_bank)
                _tmp_b2 = False
            else:
                b2q, b2s, b2gs = build_bwd_nvfp4_transient(ctx.w2_bank)
                _tmp_b2 = True
            da2 = _nvfp4_gmm_prequant(
                dy2_q, dy2_s, b2q, b2s, b2gs, offs_i32, E, W, H, ctx.out_dtype, inv_bwd_lift,
            )
            del dy2_q, dy2_s
            if _tmp_b2:
                del b2q, b2s

            # 3. Fused GLU bwd + NVFP4 quantize -> (dh13_q, dh13_s)
            dh13_q = torch.empty((M, W), dtype=torch.uint8, device=dev)
            dh13_s = torch.empty((M, W // 8), dtype=torch.float8_e4m3fn, device=dev)
            half_w_pad = triton.next_power_of_2(W // 2)
            _glu_bwd_fp8_nvfp4_kernel[(M,)](
                g_fp8, u_fp8, gu_sc, da2, dh13_q, dh13_s,
                M, width=W, alpha=ctx.alpha, limit=ctx.limit, ACTIVATION=ctx.act_code,
                HALF_W_PAD=half_w_pad, N_BLK16=half_w_pad // 8, LIFT=bwd_lift,
                num_warps=(8 if half_w_pad >= 1024 else 4),
            )
            del da2

            # 4. w13_bwd NVFP4 GMM -> dx_perm [M, H]
            if ctx.allow_bwd_bank or getattr(ctx.w13_bank.data, "_halo_bwd_nvfp4_bank", None) is not None:
                b13q, b13s, b13gs = _get_or_build_bwd_nvfp4(ctx.w13_bank)
                _tmp_b13 = False
            else:
                b13q, b13s, b13gs = build_bwd_nvfp4_transient(ctx.w13_bank)
                _tmp_b13 = True
            dx_perm = _nvfp4_gmm_prequant(
                dh13_q, dh13_s, b13q, b13s, b13gs, offs_i32, E, H, 2 * W, ctx.out_dtype, inv_bwd_lift,
            )
            del dh13_q, dh13_s
            if _tmp_b13:
                del b13q, b13s
        else:
            # Zero-extra-VRAM fallback for outer non-looped layers at high token counts (n_tokens >= 6144)!
            from halo.kernels.fused_glu import _glu_bwd_fp8_kernel
            from halo.kernels.moe_permute import _weighted_unpermute_bwd_fp8_kernel

            d_exp = torch.empty((M, H), device=dev, dtype=ctx.out_dtype)
            _weighted_unpermute_bwd_fp8_kernel[(M,)](
                go_c, y2_fp8, y2_sc, w_c, idx_c, d_exp, grad_w,
                H, go_c.stride(0), BLOCK_H=1024,
            )
            if ctx.w2_bank.quant_format == "mxfp8":
                from halo.kernels.sm120_nvfp4_moe import sm120_frozen_moe_bwd_dx
                da2 = sm120_frozen_moe_bwd_dx(d_exp, ctx.w2_bank, offs_i32, "adaptive")
                del d_exp
                dh13 = torch.empty((M, 2 * W), device=dev, dtype=ctx.out_dtype)
                block_w = triton.next_power_of_2(W)
                _glu_bwd_fp8_kernel[(M,)](
                    g_fp8, u_fp8, gu_sc, da2, dh13[:, :W], dh13[:, W:],
                    M, W, dh13.stride(0), dh13.stride(0),
                    alpha=ctx.alpha, limit=ctx.limit, ACTIVATION=ctx.act_code,
                    CLAMP_ACTIVATED=False, UP_PLUS_ONE=False,
                    BLOCK_W=block_w, num_warps=(8 if block_w >= 2048 else 4),
                )
                del da2
                dx_perm = sm120_frozen_moe_bwd_dx(dh13, ctx.w13_bank, offs_i32, "adaptive")
                del dh13
                dx = _gather_reduce(dx_perm, inv_map, None) if ctx.needs_input_grad[0] else None
                return dx, (grad_w if need_w else None), None, None, None, None, None, None, None
            n_sms = _num_sms(dev)
            da2 = torch.empty((M, W), device=dev, dtype=ctx.out_dtype)
            w2 = ctx.w2_bank
            _nvfp4_ptx_f16_bwd_dx_kernel[(n_sms,)](
                d_exp, w2.data, w2.scales, w2.global_scale.float(), da2, offs_i32,
                d_exp.stride(0), d_exp.stride(1),
                w2.data.stride(0), w2.data.stride(1), w2.data.stride(2),
                w2.scales.stride(0), w2.scales.stride(1), w2.scales.stride(2),
                da2.stride(0), da2.stride(1),
                E=E, N=H, K=W, BM=64, BN=128, BK=128, num_warps=8, num_stages=3,
            )
            del d_exp
            dh13 = torch.empty((M, 2 * W), device=dev, dtype=ctx.out_dtype)
            block_w = triton.next_power_of_2(W)
            _glu_bwd_fp8_kernel[(M,)](
                g_fp8, u_fp8, gu_sc, da2, dh13[:, :W], dh13[:, W:],
                M, W, dh13.stride(0), dh13.stride(0),
                ACTIVATION=ctx.act_code, alpha=ctx.alpha, limit=ctx.limit,
                CLAMP_ACTIVATED=False, UP_PLUS_ONE=False,
                BLOCK_W=block_w, num_warps=(4 if block_w <= 1024 else 8),
            )
            del da2
            dx_perm = torch.empty((M, H), device=dev, dtype=ctx.out_dtype)
            w13 = ctx.w13_bank
            _nvfp4_ptx_f16_bwd_dx_kernel[(n_sms,)](
                dh13, w13.data, w13.scales, w13.global_scale.float(), dx_perm, offs_i32,
                dh13.stride(0), dh13.stride(1),
                w13.data.stride(0), w13.data.stride(1), w13.data.stride(2),
                w13.scales.stride(0), w13.scales.stride(1), w13.scales.stride(2),
                dx_perm.stride(0), dx_perm.stride(1),
                E=E, N=2 * W, K=H, BM=64, BN=128, BK=128, num_warps=8, num_stages=3,
            )
            del dh13

        dx = _gather_reduce(dx_perm, inv_map, None) if ctx.needs_input_grad[0] else None
        return dx, (grad_w if need_w else None), None, None, None, None, None, None, None


def sm120_fused_nvfp4_moe_block(
    tokens: torch.Tensor,
    sorted_weights: torch.Tensor,
    sorted_token_idx: torch.Tensor,
    inv_map: torch.Tensor,
    offs: torch.Tensor,
    w13_bank,
    w2_bank,
    combine: GluCombine,
    allow_bwd_bank: bool = True,
) -> torch.Tensor:
    return _SM120FusedNVFP4MoEBlock.apply(
        tokens, sorted_weights, sorted_token_idx, inv_map, offs, w13_bank, w2_bank, combine, allow_bwd_bank
    )
