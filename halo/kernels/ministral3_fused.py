"""Fused Triton kernels for Ministral-3 / Mistral3 dense layers on Blackwell/Hopper:
- Exact Llama/Mistral RMSNorm & fused Residual-Add + RMSNorm (bf16 cast parity with Ministral3RMSNorm)
- Fused token-outer RoPE + Llama-4 position-dependent attention scaling
- Fused packed Gate+Up SwiGLU (reads contiguous [gate | up] from single packed GEMM)
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.env import env_flag


def ministral3_fused_enabled() -> bool:
    return env_flag("HALO_MINISTRAL3_FUSED", default=True)


def _use_triton(x: torch.Tensor) -> bool:
    return x.is_cuda and x.dtype in (torch.bfloat16, torch.float16, torch.float32)


@triton.jit
def _rmsnorm_fwd_kernel(
    X_ptr, W_ptr, Y_ptr, RSTD_ptr,
    stride_x, stride_y, N, eps,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(X_ptr + row * stride_x + cols, mask=mask, other=0.0)
    w = tl.load(W_ptr + cols, mask=mask, other=0.0)
    x_f32 = x.to(tl.float32)
    var = tl.sum(x_f32 * x_f32, axis=0) / N
    rstd = tl.rsqrt(var + eps)
    tl.store(RSTD_ptr + row, rstd)
    # Match Ministral3RMSNorm exactly: w * (x_f32 * rstd).to(input_dtype)
    x_norm = (x_f32 * rstd).to(x.dtype)
    y = (x_norm.to(tl.float32) * w.to(tl.float32)).to(x.dtype)
    tl.store(Y_ptr + row * stride_y + cols, y, mask=mask)


@triton.jit
def _res_add_rmsnorm_fwd_kernel(
    X_ptr, R_ptr, W_ptr, S_ptr, Y_ptr, RSTD_ptr,
    stride_x, stride_r, stride_s, stride_y, N, eps,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(X_ptr + row * stride_x + cols, mask=mask, other=0.0)
    r = tl.load(R_ptr + row * stride_r + cols, mask=mask, other=0.0)
    w = tl.load(W_ptr + cols, mask=mask, other=0.0)
    s = (x + r).to(x.dtype)
    tl.store(S_ptr + row * stride_s + cols, s, mask=mask)
    s_f32 = s.to(tl.float32)
    var = tl.sum(s_f32 * s_f32, axis=0) / N
    rstd = tl.rsqrt(var + eps)
    tl.store(RSTD_ptr + row, rstd)
    s_norm = (s_f32 * rstd).to(x.dtype)
    y = (s_norm.to(tl.float32) * w.to(tl.float32)).to(x.dtype)
    tl.store(Y_ptr + row * stride_y + cols, y, mask=mask)


@triton.jit
def _rmsnorm_bwd_dx_kernel(
    DY_ptr, X_ptr, W_ptr, RSTD_ptr, DX_ptr,
    stride_dy, stride_x, stride_dx, N,
    HAS_DS: tl.constexpr, DS_ptr, stride_ds,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    dy = tl.load(DY_ptr + row * stride_dy + cols, mask=mask, other=0.0).to(tl.float32)
    x = tl.load(X_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.load(RSTD_ptr + row)
    m = dy * w
    dot = tl.sum(m * x, axis=0)
    dx = rstd * (m - x * (rstd * rstd * dot / N))
    if HAS_DS:
        ds = tl.load(DS_ptr + row * stride_ds + cols, mask=mask, other=0.0).to(tl.float32)
        dx = dx + ds
    tl.store(DX_ptr + row * stride_dx + cols, dx, mask=mask)


class _FusedRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float):
        orig_shape = x.shape
        N = orig_shape[-1]
        x2 = x.reshape(-1, N).contiguous()
        M = x2.shape[0]
        y = torch.empty_like(x2)
        rstd = torch.empty((M,), device=x2.device, dtype=torch.float32)
        block_n = triton.next_power_of_2(N)
        num_warps = 8 if block_n >= 4096 else 4
        _rmsnorm_fwd_kernel[(M,)](x2, weight, y, rstd, x2.stride(0), y.stride(0), N, eps, BLOCK_N=block_n, num_warps=num_warps)
        ctx.save_for_backward(x2, weight, rstd)
        ctx.weight_req_grad = weight.requires_grad
        return y.view(orig_shape)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x2, weight, rstd = ctx.saved_tensors
        N = x2.shape[-1]
        M = x2.shape[0]
        dy2 = dy.reshape(-1, N).contiguous()
        dx = torch.empty_like(x2)
        block_n = triton.next_power_of_2(N)
        num_warps = 8 if block_n >= 4096 else 4
        _rmsnorm_bwd_dx_kernel[(M,)](
            dy2, x2, weight, rstd, dx,
            dy2.stride(0), x2.stride(0), dx.stride(0), N,
            HAS_DS=False, DS_ptr=dx, stride_ds=0,
            BLOCK_N=block_n, num_warps=num_warps,
        )
        dw = None
        if ctx.weight_req_grad:
            dw = (dy2.float() * (x2.float() * rstd.unsqueeze(1))).sum(dim=0).to(weight.dtype)
        return dx.view_as(dy), dw, None


class _FusedResAddRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float):
        orig_shape = x.shape
        N = orig_shape[-1]
        x2 = x.reshape(-1, N).contiguous()
        r2 = residual.reshape(-1, N).contiguous()
        M = x2.shape[0]
        s = torch.empty_like(x2)
        y = torch.empty_like(x2)
        rstd = torch.empty((M,), device=x2.device, dtype=torch.float32)
        block_n = triton.next_power_of_2(N)
        num_warps = 8 if block_n >= 4096 else 4
        _res_add_rmsnorm_fwd_kernel[(M,)](
            x2, r2, weight, s, y, rstd,
            x2.stride(0), r2.stride(0), s.stride(0), y.stride(0), N, eps,
            BLOCK_N=block_n, num_warps=num_warps,
        )
        ctx.save_for_backward(s, weight, rstd)
        ctx.weight_req_grad = weight.requires_grad
        return s.view(orig_shape), y.view(orig_shape)

    @staticmethod
    def backward(ctx, ds: torch.Tensor, dy: torch.Tensor):
        s2, weight, rstd = ctx.saved_tensors
        N = s2.shape[-1]
        M = s2.shape[0]
        dy2 = dy.reshape(-1, N).contiguous()
        ds2 = ds.reshape(-1, N).contiguous() if ds is not None else None
        dx = torch.empty_like(s2)
        block_n = triton.next_power_of_2(N)
        num_warps = 8 if block_n >= 4096 else 4
        _rmsnorm_bwd_dx_kernel[(M,)](
            dy2, s2, weight, rstd, dx,
            dy2.stride(0), s2.stride(0), dx.stride(0), N,
            HAS_DS=(ds2 is not None), DS_ptr=(ds2 if ds2 is not None else dx), stride_ds=(ds2.stride(0) if ds2 is not None else 0),
            BLOCK_N=block_n, num_warps=num_warps,
        )
        dw = None
        if ctx.weight_req_grad:
            dw = (dy2.float() * (s2.float() * rstd.unsqueeze(1))).sum(dim=0).to(weight.dtype)
        dx_v = dx.view_as(dy)
        return dx_v, dx_v, dw, None


def fused_ministral3_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    if _use_triton(x) and triton.next_power_of_2(x.shape[-1]) <= 16384:
        return _FusedRMSNormFn.apply(x, weight, float(eps))
    x_f32 = x.to(torch.float32)
    return weight * (x_f32 * torch.rsqrt(x_f32.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype)


def fused_ministral3_res_add_rmsnorm(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    if _use_triton(x) and triton.next_power_of_2(x.shape[-1]) <= 16384:
        return _FusedResAddRMSNormFn.apply(x, residual, weight, float(eps))
    s = x + residual
    return s, fused_ministral3_rmsnorm(s, weight, eps)


@triton.jit
def _packed_silu_mul_fwd_kernel(GU_ptr, Y_ptr, stride_gu, stride_y, inter_dim, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    blk = tl.program_id(1).to(tl.int64)
    offs = blk * BLOCK + tl.arange(0, BLOCK)
    mask = offs < inter_dim
    g = tl.load(GU_ptr + row * stride_gu + offs, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(GU_ptr + row * stride_gu + inter_dim + offs, mask=mask, other=0.0).to(tl.float32)
    y = (g * tl.sigmoid(g)) * u
    tl.store(Y_ptr + row * stride_y + offs, y, mask=mask)


@triton.jit
def _packed_silu_mul_bwd_kernel(DY_ptr, GU_ptr, DGU_ptr, stride_dy, stride_gu, stride_dgu, inter_dim, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    blk = tl.program_id(1).to(tl.int64)
    offs = blk * BLOCK + tl.arange(0, BLOCK)
    mask = offs < inter_dim
    dy = tl.load(DY_ptr + row * stride_dy + offs, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(GU_ptr + row * stride_gu + offs, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(GU_ptr + row * stride_gu + inter_dim + offs, mask=mask, other=0.0).to(tl.float32)
    sig = tl.sigmoid(g)
    silu_g = g * sig
    dg = dy * u * (sig * (1.0 + g * (1.0 - sig)))
    du = dy * silu_g
    tl.store(DGU_ptr + row * stride_dgu + offs, dg, mask=mask)
    tl.store(DGU_ptr + row * stride_dgu + inter_dim + offs, du, mask=mask)


class _FusedPackedSiLUMulFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gu: torch.Tensor):
        orig_shape = gu.shape
        inter_dim = orig_shape[-1] // 2
        gu2 = gu.reshape(-1, 2 * inter_dim).contiguous()
        M = gu2.shape[0]
        y = torch.empty((M, inter_dim), device=gu2.device, dtype=gu2.dtype)
        BLOCK = 1024
        grid = (M, triton.cdiv(inter_dim, BLOCK))
        _packed_silu_mul_fwd_kernel[grid](gu2, y, gu2.stride(0), y.stride(0), inter_dim, BLOCK=BLOCK, num_warps=4)
        ctx.save_for_backward(gu2)
        return y.view(*orig_shape[:-1], inter_dim)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        (gu2,) = ctx.saved_tensors
        inter_dim = gu2.shape[-1] // 2
        M = gu2.shape[0]
        dy2 = dy.reshape(-1, inter_dim).contiguous()
        dgu = torch.empty_like(gu2)
        BLOCK = 1024
        grid = (M, triton.cdiv(inter_dim, BLOCK))
        _packed_silu_mul_bwd_kernel[grid](dy2, gu2, dgu, dy2.stride(0), gu2.stride(0), dgu.stride(0), inter_dim, BLOCK=BLOCK, num_warps=4)
        return dgu.view(*dy.shape[:-1], 2 * inter_dim)


def fused_packed_silu_mul(gu: torch.Tensor) -> torch.Tensor:
    if _use_triton(gu):
        return _FusedPackedSiLUMulFn.apply(gu)
    g, u = gu.chunk(2, dim=-1)
    return torch.nn.functional.silu(g) * u


@triton.jit
def _rope_llama4_kernel(
    Q_ptr, K_ptr, COS_ptr, SIN_ptr, SCALE_ptr,
    QO_ptr, KO_ptr,
    q_sb, q_sh, q_ss,
    k_sb, k_sh, k_ss,
    qo_sb, qo_sh, qo_ss,
    ko_sb, ko_sh, ko_ss,
    c_sb, c_ss,
    sc_sb, sc_ss,
    Hq, Hk, S,
    HAS_SCALE: tl.constexpr,
    BACKWARD: tl.constexpr,
    HALF_D: tl.constexpr,
):
    pid_t = tl.program_id(0).to(tl.int64)  # b * S + s
    b = pid_t // S
    s = pid_t - b * S
    offs = tl.arange(0, HALF_D)

    c_base = b * c_sb + s * c_ss
    c0 = tl.load(COS_ptr + c_base + offs).to(tl.float32)
    c1 = tl.load(COS_ptr + c_base + HALF_D + offs).to(tl.float32)
    s0 = tl.load(SIN_ptr + c_base + offs).to(tl.float32)
    s1 = tl.load(SIN_ptr + c_base + HALF_D + offs).to(tl.float32)

    qscale = tl.load(SCALE_ptr + b * sc_sb + s * sc_ss).to(tl.float32) if HAS_SCALE else 1.0

    for h in range(Hq):
        qb = b * q_sb + h * q_sh + s * q_ss
        qob = b * qo_sb + h * qo_sh + s * qo_ss
        x0 = tl.load(Q_ptr + qb + offs).to(tl.float32)
        x1 = tl.load(Q_ptr + qb + HALF_D + offs).to(tl.float32)
        if not BACKWARD:
            y0 = (x0 * c0 - x1 * s0) * qscale
            y1 = (x1 * c1 + x0 * s1) * qscale
        else:
            x0s = x0 * qscale
            x1s = x1 * qscale
            y0 = x0s * c0 + x1s * s1
            y1 = x1s * c1 - x0s * s0
        tl.store(QO_ptr + qob + offs, y0)
        tl.store(QO_ptr + qob + HALF_D + offs, y1)

    for h in range(Hk):
        kb = b * k_sb + h * k_sh + s * k_ss
        kob = b * ko_sb + h * ko_sh + s * ko_ss
        x0 = tl.load(K_ptr + kb + offs).to(tl.float32)
        x1 = tl.load(K_ptr + kb + HALF_D + offs).to(tl.float32)
        if not BACKWARD:
            y0 = x0 * c0 - x1 * s0
            y1 = x1 * c1 + x0 * s1
        else:
            y0 = x0 * c0 + x1 * s1
            y1 = x1 * c1 - x0 * s0
        tl.store(KO_ptr + kob + offs, y0)
        tl.store(KO_ptr + kob + HALF_D + offs, y1)


class _FusedRopeLlama4Fn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        scale: torch.Tensor | None,
        out_bshd: bool = False,
    ):
        B, Hq, S, D = q.shape
        Hk = k.shape[1]
        half_d = D // 2
        # Read transposed [B, H, S, D] views directly without .contiguous() copy when head-dim stride == 1.
        q_in = q if q.stride(-1) == 1 else q.contiguous()
        k_in = k if k.stride(-1) == 1 else k.contiguous()
        cos_c = cos if cos.stride(-1) == 1 else cos.contiguous()
        sin_c = sin if sin.stride(-1) == 1 else sin.contiguous()
        # When out_bshd=True (FA2), allocate [B, S, H, D] contiguous storage and view as [B, H, S, D] so
        # kernel writes directly in FA2's native [B, S, H, D] layout with zero transpose copies.
        if out_bshd:
            qo = torch.empty((B, S, Hq, D), device=q.device, dtype=q.dtype).transpose(1, 2)
            ko = torch.empty((B, S, Hk, D), device=k.device, dtype=k.dtype).transpose(1, 2)
        else:
            qo = torch.empty((B, Hq, S, D), device=q.device, dtype=q.dtype)
            ko = torch.empty((B, Hk, S, D), device=k.device, dtype=k.dtype)
        has_scale = scale is not None
        if has_scale:
            sc2 = scale.reshape(-1, S)
            if not sc2.is_contiguous():
                sc2 = sc2.contiguous()
            sc_sb = 0 if sc2.shape[0] == 1 else sc2.stride(0)
            sc_ss = sc2.stride(1)
        else:
            sc2 = cos_c
            sc_sb = 0
            sc_ss = 0
        c_sb = 0 if cos_c.shape[0] == 1 else cos_c.stride(0)
        _rope_llama4_kernel[(B * S,)](
            q_in, k_in, cos_c, sin_c, sc2, qo, ko,
            q_in.stride(0), q_in.stride(1), q_in.stride(2),
            k_in.stride(0), k_in.stride(1), k_in.stride(2),
            qo.stride(0), qo.stride(1), qo.stride(2),
            ko.stride(0), ko.stride(1), ko.stride(2),
            c_sb, cos_c.stride(1),
            sc_sb, sc_ss,
            Hq, Hk, S,
            HAS_SCALE=has_scale, BACKWARD=False, HALF_D=half_d,
            num_warps=4,
        )
        ctx.has_scale = has_scale
        ctx.q_bshd = (q.stride(1) == D and q.stride(2) >= Hq * D)
        ctx.k_bshd = (k.stride(1) == D and k.stride(2) >= Hk * D)
        ctx.save_for_backward(cos_c, sin_c, sc2 if has_scale else cos_c)
        return qo, ko

    @staticmethod
    def backward(ctx, dq: torch.Tensor, dk: torch.Tensor):
        cos_c, sin_c, sc2 = ctx.saved_tensors
        B, Hq, S, D = dq.shape
        Hk = dk.shape[1]
        half_d = D // 2
        dq_in = dq if dq.stride(-1) == 1 else dq.contiguous()
        dk_in = dk if dk.stride(-1) == 1 else dk.contiguous()
        # Emit dqo/dko in [B, S, H, D] layout when inputs came from .transpose(1, 2) so downstream .transpose(1, 2).reshape is zero-copy.
        dqo = (
            torch.empty((B, S, Hq, D), device=dq.device, dtype=dq.dtype).transpose(1, 2)
            if ctx.q_bshd
            else torch.empty((B, Hq, S, D), device=dq.device, dtype=dq.dtype)
        )
        dko = (
            torch.empty((B, S, Hk, D), device=dk.device, dtype=dk.dtype).transpose(1, 2)
            if ctx.k_bshd
            else torch.empty((B, Hk, S, D), device=dk.device, dtype=dk.dtype)
        )
        c_sb = 0 if cos_c.shape[0] == 1 else cos_c.stride(0)
        sc_sb = 0 if (not ctx.has_scale or sc2.shape[0] == 1) else sc2.stride(0)
        sc_ss = sc2.stride(1) if ctx.has_scale else 0
        _rope_llama4_kernel[(B * S,)](
            dq_in, dk_in, cos_c, sin_c, sc2, dqo, dko,
            dq_in.stride(0), dq_in.stride(1), dq_in.stride(2),
            dk_in.stride(0), dk_in.stride(1), dk_in.stride(2),
            dqo.stride(0), dqo.stride(1), dqo.stride(2),
            dko.stride(0), dko.stride(1), dko.stride(2),
            c_sb, cos_c.stride(1),
            sc_sb, sc_ss,
            Hq, Hk, S,
            HAS_SCALE=ctx.has_scale, BACKWARD=True, HALF_D=half_d,
            num_warps=4,
        )
        return dqo, dko, None, None, None, None


def fused_ministral3_rope_scale(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    scale: torch.Tensor | None,
    *,
    out_bshd: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    D = q.shape[-1]
    if _use_triton(q) and (D % 2 == 0) and ((D // 2) & ((D // 2) - 1) == 0) and D <= 512:
        return _FusedRopeLlama4Fn.apply(q, k, cos, sin, scale, out_bshd)
    c = cos.unsqueeze(1)
    s = sin.unsqueeze(1)
    half = D // 2
    qr = torch.cat((-q[..., half:], q[..., :half]), dim=-1)
    kr = torch.cat((-k[..., half:], k[..., :half]), dim=-1)
    qo = (q * c) + (qr * s)
    ko = (k * c) + (kr * s)
    if scale is not None:
        qo = qo * scale.to(qo.dtype)
    return qo, ko


@triton.jit
def _packed_silu_mul_bwd_act_kernel(
    DY_ptr,
    GU_ptr,
    DGU_ptr,
    ACT_ptr,
    stride_dy,
    stride_gu,
    stride_dgu,
    stride_act,
    inter_dim,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    blk = tl.program_id(1).to(tl.int64)
    offs = blk * BLOCK + tl.arange(0, BLOCK)
    mask = offs < inter_dim
    dy = tl.load(DY_ptr + row * stride_dy + offs, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(GU_ptr + row * stride_gu + offs, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(GU_ptr + row * stride_gu + inter_dim + offs, mask=mask, other=0.0).to(tl.float32)
    sig = tl.sigmoid(g)
    silu_g = g * sig
    act = silu_g * u
    dg = dy * u * (sig * (1.0 + g * (1.0 - sig)))
    du = dy * silu_g
    tl.store(ACT_ptr + row * stride_act + offs, act, mask=mask)
    tl.store(DGU_ptr + row * stride_dgu + offs, dg, mask=mask)
    tl.store(DGU_ptr + row * stride_dgu + inter_dim + offs, du, mask=mask)


def fused_packed_silu_mul_fwd_raw(gu2: torch.Tensor) -> torch.Tensor:
    """Raw (non-autograd) forward ``silu(g) * u`` on 2D ``[M, 2*I]`` packed tensor."""
    inter_dim = gu2.shape[-1] // 2
    if _use_triton(gu2):
        gu_c = gu2 if gu2.is_contiguous() else gu2.contiguous()
        M = gu_c.shape[0]
        y = torch.empty((M, inter_dim), device=gu_c.device, dtype=gu_c.dtype)
        BLOCK = 1024
        grid = (M, triton.cdiv(inter_dim, BLOCK))
        _packed_silu_mul_fwd_kernel[grid](gu_c, y, gu_c.stride(0), y.stride(0), inter_dim, BLOCK=BLOCK, num_warps=4)
        return y
    g, u = gu2.chunk(2, dim=-1)
    return torch.nn.functional.silu(g) * u


def fused_packed_silu_mul_bwd_with_act(dy2: torch.Tensor, gu2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-pass backward returning ``(d_gu [M, 2*I], act [M, I])`` so MLP LoRA avoids saving ``act``."""
    inter_dim = gu2.shape[-1] // 2
    if _use_triton(gu2):
        gu_c = gu2 if gu2.is_contiguous() else gu2.contiguous()
        dy_c = dy2 if dy2.is_contiguous() else dy2.contiguous()
        M = gu_c.shape[0]
        dgu = torch.empty_like(gu_c)
        act = torch.empty((M, inter_dim), device=gu_c.device, dtype=gu_c.dtype)
        BLOCK = 1024
        grid = (M, triton.cdiv(inter_dim, BLOCK))
        _packed_silu_mul_bwd_act_kernel[grid](
            dy_c,
            gu_c,
            dgu,
            act,
            dy_c.stride(0),
            gu_c.stride(0),
            dgu.stride(0),
            act.stride(0),
            inter_dim,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return dgu, act
    g, u = gu2.chunk(2, dim=-1)
    g32 = g.float()
    u32 = u.float()
    dy32 = dy2.float()
    sig = torch.sigmoid(g32)
    silu_g = g32 * sig
    act = (silu_g * u32).to(gu2.dtype)
    dg = (dy32 * u32 * (sig * (1.0 + g32 * (1.0 - sig)))).to(gu2.dtype)
    du = (dy32 * silu_g).to(gu2.dtype)
    return torch.cat((dg, du), dim=-1), act


@triton.jit
def _packed_silu_mul_fwd_drop_kernel(
    GU_ptr,
    ACT_ptr,
    ACTD_ptr,
    stride_gu,
    stride_act,
    stride_actd,
    inter_dim,
    seed,
    drop_p,
    inv_keep,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    blk = tl.program_id(1).to(tl.int64)
    offs = blk * BLOCK + tl.arange(0, BLOCK)
    mask = offs < inter_dim
    g = tl.load(GU_ptr + row * stride_gu + offs, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(GU_ptr + row * stride_gu + inter_dim + offs, mask=mask, other=0.0).to(tl.float32)
    act = (g * tl.sigmoid(g)) * u
    tl.store(ACT_ptr + row * stride_act + offs, act, mask=mask)
    flat_idx = row * inter_dim + offs
    r = tl.rand(seed, flat_idx)
    act_d = tl.where(r >= drop_p, act * inv_keep, 0.0)
    tl.store(ACTD_ptr + row * stride_actd + offs, act_d, mask=mask)


@triton.jit
def _packed_silu_mul_bwd_act_drop_kernel(
    DY_BASE_ptr,
    DY_LORA_ptr,
    GU_ptr,
    DGU_ptr,
    ACTD_ptr,
    stride_dyb,
    stride_dyl,
    stride_gu,
    stride_dgu,
    stride_actd,
    inter_dim,
    seed,
    drop_p,
    inv_keep,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    blk = tl.program_id(1).to(tl.int64)
    offs = blk * BLOCK + tl.arange(0, BLOCK)
    mask = offs < inter_dim
    dy_b = tl.load(DY_BASE_ptr + row * stride_dyb + offs, mask=mask, other=0.0).to(tl.float32)
    dy_l = tl.load(DY_LORA_ptr + row * stride_dyl + offs, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(GU_ptr + row * stride_gu + offs, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(GU_ptr + row * stride_gu + inter_dim + offs, mask=mask, other=0.0).to(tl.float32)
    flat_idx = row * inter_dim + offs
    keep = tl.rand(seed, flat_idx) >= drop_p
    dy = dy_b + tl.where(keep, dy_l * inv_keep, 0.0)
    sig = tl.sigmoid(g)
    silu_g = g * sig
    act = silu_g * u
    act_d = tl.where(keep, act * inv_keep, 0.0)
    dg = dy * u * (sig * (1.0 + g * (1.0 - sig)))
    du = dy * silu_g
    tl.store(ACTD_ptr + row * stride_actd + offs, act_d, mask=mask)
    tl.store(DGU_ptr + row * stride_dgu + offs, dg, mask=mask)
    tl.store(DGU_ptr + row * stride_dgu + inter_dim + offs, du, mask=mask)


def fused_packed_silu_mul_fwd_drop_raw(
    gu2: torch.Tensor, seed: int, drop_p: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Raw forward returning ``(act [M, I], act_drop [M, I])`` with stateless Philox dropout (zero saved mask)."""
    inter_dim = gu2.shape[-1] // 2
    inv_keep = 1.0 / (1.0 - drop_p)
    if _use_triton(gu2):
        gu_c = gu2 if gu2.is_contiguous() else gu2.contiguous()
        M = gu_c.shape[0]
        act = torch.empty((M, inter_dim), device=gu_c.device, dtype=gu_c.dtype)
        act_d = torch.empty((M, inter_dim), device=gu_c.device, dtype=gu_c.dtype)
        BLOCK = 1024
        grid = (M, triton.cdiv(inter_dim, BLOCK))
        _packed_silu_mul_fwd_drop_kernel[grid](
            gu_c, act, act_d, gu_c.stride(0), act.stride(0), act_d.stride(0),
            inter_dim, int(seed), float(drop_p), float(inv_keep), BLOCK=BLOCK, num_warps=4,
        )
        return act, act_d
    g, u = gu2.chunk(2, dim=-1)
    act = torch.nn.functional.silu(g) * u
    gen = torch.Generator(device=gu2.device).manual_seed(int(seed) & 0x7FFFFFFF)
    keep = torch.rand(act.shape, generator=gen, device=gu2.device, dtype=torch.float32) >= drop_p
    act_d = torch.where(keep, (act.float() * inv_keep).to(act.dtype), torch.zeros_like(act))
    return act, act_d


def fused_packed_silu_mul_bwd_with_act_drop(
    dy_base: torch.Tensor, dy_lora: torch.Tensor, gu2: torch.Tensor, seed: int, drop_p: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-pass backward with stateless Philox dropout replay returning ``(d_gu [M, 2*I], act_drop [M, I])``."""
    inter_dim = gu2.shape[-1] // 2
    inv_keep = 1.0 / (1.0 - drop_p)
    if _use_triton(gu2):
        gu_c = gu2 if gu2.is_contiguous() else gu2.contiguous()
        dyb_c = dy_base if dy_base.is_contiguous() else dy_base.contiguous()
        dyl_c = dy_lora if dy_lora.is_contiguous() else dy_lora.contiguous()
        M = gu_c.shape[0]
        dgu = torch.empty_like(gu_c)
        act_d = torch.empty((M, inter_dim), device=gu_c.device, dtype=gu_c.dtype)
        BLOCK = 1024
        grid = (M, triton.cdiv(inter_dim, BLOCK))
        _packed_silu_mul_bwd_act_drop_kernel[grid](
            dyb_c, dyl_c, gu_c, dgu, act_d,
            dyb_c.stride(0), dyl_c.stride(0), gu_c.stride(0), dgu.stride(0), act_d.stride(0),
            inter_dim, int(seed), float(drop_p), float(inv_keep), BLOCK=BLOCK, num_warps=4,
        )
        return dgu, act_d
    g, u = gu2.chunk(2, dim=-1)
    g32, u32 = g.float(), u.float()
    gen = torch.Generator(device=gu2.device).manual_seed(int(seed) & 0x7FFFFFFF)
    keep = torch.rand(g.shape, generator=gen, device=gu2.device, dtype=torch.float32) >= drop_p
    dy32 = dy_base.float() + torch.where(keep, dy_lora.float() * inv_keep, 0.0)
    sig = torch.sigmoid(g32)
    silu_g = g32 * sig
    act = silu_g * u32
    act_d = torch.where(keep, (act * inv_keep).to(gu2.dtype), torch.zeros_like(g))
    dg = (dy32 * u32 * (sig * (1.0 + g32 * (1.0 - sig)))).to(gu2.dtype)
    du = (dy32 * silu_g).to(gu2.dtype)
    return torch.cat((dg, du), dim=-1), act_d


@triton.jit
def _philox_dropout_fwd_kernel(X_ptr, Y_ptr, n_elements, seed, drop_p, inv_keep, BLOCK: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(X_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    keep = tl.rand(seed, offs) >= drop_p
    y = tl.where(keep, x * inv_keep, 0.0)
    tl.store(Y_ptr + offs, y, mask=mask)


@triton.jit
def _philox_dropout_bwd_add_kernel(DST_ptr, SRC_ptr, n_elements, seed, drop_p, inv_keep, BLOCK: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    dst = tl.load(DST_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    src = tl.load(SRC_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    keep = tl.rand(seed, offs) >= drop_p
    out = dst + tl.where(keep, src * inv_keep, 0.0)
    tl.store(DST_ptr + offs, out, mask=mask)


def fused_philox_dropout_raw(x2: torch.Tensor, seed: int, drop_p: float) -> torch.Tensor:
    """Stateless Philox dropout returning a transient tensor (0 bytes of mask saved for backward)."""
    inv_keep = 1.0 / (1.0 - drop_p)
    if _use_triton(x2):
        x_c = x2 if x2.is_contiguous() else x2.contiguous()
        y = torch.empty_like(x_c)
        n = x_c.numel()
        BLOCK = 1024
        _philox_dropout_fwd_kernel[(triton.cdiv(n, BLOCK),)](
            x_c, y, n, int(seed), float(drop_p), float(inv_keep), BLOCK=BLOCK, num_warps=4
        )
        return y
    gen = torch.Generator(device=x2.device).manual_seed(int(seed) & 0x7FFFFFFF)
    keep = torch.rand(x2.shape, generator=gen, device=x2.device, dtype=torch.float32) >= drop_p
    return torch.where(keep, (x2.float() * inv_keep).to(x2.dtype), torch.zeros_like(x2))


def fused_philox_dropout_bwd_add_(dst: torch.Tensor, src: torch.Tensor, seed: int, drop_p: float) -> None:
    """In-place ``dst += dropout_bwd(src, seed, drop_p)`` matching :func:`fused_philox_dropout_raw`."""
    inv_keep = 1.0 / (1.0 - drop_p)
    if _use_triton(dst) and dst.is_contiguous():
        s_c = src if src.is_contiguous() else src.contiguous()
        n = dst.numel()
        BLOCK = 1024
        _philox_dropout_bwd_add_kernel[(triton.cdiv(n, BLOCK),)](
            dst, s_c, n, int(seed), float(drop_p), float(inv_keep), BLOCK=BLOCK, num_warps=4
        )
        return
    gen = torch.Generator(device=dst.device).manual_seed(int(seed) & 0x7FFFFFFF)
    keep = torch.rand(dst.shape, generator=gen, device=dst.device, dtype=torch.float32) >= drop_p
    dst.add_(torch.where(keep, (src.float() * inv_keep).to(dst.dtype), torch.zeros_like(dst)))
