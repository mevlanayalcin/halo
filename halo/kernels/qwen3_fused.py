"""Fused Triton kernels for dense Qwen3 decoder layers (``Qwen3-4B`` and ``qwen3`` family):

1. ``fused_qwen3_qk_norm_rope``: fuses Qwen3 per-head RMSNorm (with learnable ``q_norm.weight`` and
   ``k_norm.weight``) + NeoX half-split RoPE + zero-copy ``[B, S, H, D] -> [B, H, S, D]`` layout
   into a single forward and single backward Triton kernel with deterministic grid-reduced ``dq_w``/``dk_w``.
2. ``fused_qwen3_res_add_rmsnorm``: fuses ``mid = residual + sub_out`` and ``norm = rmsnorm(mid, w, eps)``
   into a single forward and single backward Triton kernel with shared ``d_residual = d_sub_out`` and
   deterministic grid-reduced ``dw``.
"""

from __future__ import annotations

import os
from typing import Any

import torch

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:
    _HAS_TRITON = False


def _env_flag(name: str, default: bool = True) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off")


def qwen3_fused_qk_rope_enabled() -> bool:
    return _HAS_TRITON and _env_flag("HALO_QWEN3_FUSED_QK_ROPE", True)


def qwen3_fused_res_norm_enabled() -> bool:
    return _HAS_TRITON and _env_flag("HALO_QWEN3_FUSED_RES_NORM", True)


if _HAS_TRITON:

    @triton.jit
    def _qwen3_qk_norm_rope_fwd_kernel(
        q_in_ptr,
        k_in_ptr,
        qw_ptr,
        kw_ptr,
        cos_ptr,
        sin_ptr,
        q_out_ptr,
        k_out_ptr,
        rstd_ptr,
        sqi_b,
        sqi_s,
        sqi_h,
        sqi_d,
        ski_b,
        ski_s,
        ski_h,
        ski_d,
        scos_b,
        scos_s,
        scos_d,
        ssin_b,
        ssin_s,
        ssin_d,
        sqo_b,
        sqo_h,
        sqo_s,
        sqo_d,
        sko_b,
        sko_h,
        sko_s,
        sko_d,
        S,
        Hq,
        Hkv,
        D: tl.constexpr,
        HALF_D: tl.constexpr,
        BLOCK_HALF: tl.constexpr,
        eps,
    ):
        pid_bs = tl.program_id(0)
        pid_h = tl.program_id(1)
        b = pid_bs // S
        s = pid_bs - b * S

        offs0 = tl.arange(0, BLOCK_HALF)
        offs1 = offs0 + HALF_D
        mask = offs0 < HALF_D

        is_q = pid_h < Hq
        h = tl.where(is_q, pid_h, pid_h - Hq)

        if is_q:
            base_in = q_in_ptr + b * sqi_b + s * sqi_s + h * sqi_h
            x0 = tl.load(base_in + offs0 * sqi_d, mask=mask, other=0.0).to(tl.float32)
            x1 = tl.load(base_in + offs1 * sqi_d, mask=mask, other=0.0).to(tl.float32)
            w0 = tl.load(qw_ptr + offs0, mask=mask, other=0.0).to(tl.float32)
            w1 = tl.load(qw_ptr + offs1, mask=mask, other=0.0).to(tl.float32)
        else:
            base_in = k_in_ptr + b * ski_b + s * ski_s + h * ski_h
            x0 = tl.load(base_in + offs0 * ski_d, mask=mask, other=0.0).to(tl.float32)
            x1 = tl.load(base_in + offs1 * ski_d, mask=mask, other=0.0).to(tl.float32)
            w0 = tl.load(kw_ptr + offs0, mask=mask, other=0.0).to(tl.float32)
            w1 = tl.load(kw_ptr + offs1, mask=mask, other=0.0).to(tl.float32)

        ss = tl.sum(x0 * x0 + x1 * x1, axis=0)
        rstd = tl.math.rsqrt(ss / D + eps)
        tl.store(rstd_ptr + pid_bs * (Hq + Hkv) + pid_h, rstd)

        # Exact Qwen3RMSNorm Llama casting: (x * rstd).to(input_dtype) * weight
        y0 = (x0 * rstd).to(q_in_ptr.dtype.element_ty).to(tl.float32) * w0
        y1 = (x1 * rstd).to(q_in_ptr.dtype.element_ty).to(tl.float32) * w1

        c_base = cos_ptr + b * scos_b + s * scos_s
        s_base = sin_ptr + b * ssin_b + s * ssin_s
        c0 = tl.load(c_base + offs0 * scos_d, mask=mask, other=1.0).to(tl.float32)
        c1 = tl.load(c_base + offs1 * scos_d, mask=mask, other=1.0).to(tl.float32)
        s0 = tl.load(s_base + offs0 * ssin_d, mask=mask, other=0.0).to(tl.float32)
        s1 = tl.load(s_base + offs1 * ssin_d, mask=mask, other=0.0).to(tl.float32)

        out0 = y0 * c0 - y1 * s0
        out1 = y1 * c1 + y0 * s1

        if is_q:
            base_out = q_out_ptr + b * sqo_b + h * sqo_h + s * sqo_s
            tl.store(base_out + offs0 * sqo_d, out0, mask=mask)
            tl.store(base_out + offs1 * sqo_d, out1, mask=mask)
        else:
            base_out = k_out_ptr + b * sko_b + h * sko_h + s * sko_s
            tl.store(base_out + offs0 * sko_d, out0, mask=mask)
            tl.store(base_out + offs1 * sko_d, out1, mask=mask)

    @triton.jit
    def _qwen3_qk_norm_rope_bwd_kernel(
        dq_out_ptr,
        dk_out_ptr,
        q_in_ptr,
        k_in_ptr,
        qw_ptr,
        kw_ptr,
        cos_ptr,
        sin_ptr,
        rstd_ptr,
        dq_in_ptr,
        dk_in_ptr,
        dqw_part_ptr,
        dkw_part_ptr,
        sdqo_b,
        sdqo_h,
        sdqo_s,
        sdqo_d,
        sdko_b,
        sdko_h,
        sdko_s,
        sdko_d,
        sqi_b,
        sqi_s,
        sqi_h,
        sqi_d,
        ski_b,
        ski_s,
        ski_h,
        ski_d,
        scos_b,
        scos_s,
        scos_d,
        ssin_b,
        ssin_s,
        ssin_d,
        sdqi_b,
        sdqi_s,
        sdqi_h,
        sdqi_d,
        sdki_b,
        sdki_s,
        sdki_h,
        sdki_d,
        N_BS,
        S,
        Hq,
        Hkv,
        NUM_PROGS,
        D: tl.constexpr,
        HALF_D: tl.constexpr,
        BLOCK_HALF: tl.constexpr,
        COMPUTE_DQW: tl.constexpr,
        COMPUTE_DKW: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs0 = tl.arange(0, BLOCK_HALF)
        offs1 = offs0 + HALF_D
        mask = offs0 < HALF_D

        qw0 = tl.load(qw_ptr + offs0, mask=mask, other=0.0).to(tl.float32)
        qw1 = tl.load(qw_ptr + offs1, mask=mask, other=0.0).to(tl.float32)
        kw0 = tl.load(kw_ptr + offs0, mask=mask, other=0.0).to(tl.float32)
        kw1 = tl.load(kw_ptr + offs1, mask=mask, other=0.0).to(tl.float32)

        acc_dqw0 = tl.zeros((BLOCK_HALF,), dtype=tl.float32)
        acc_dqw1 = tl.zeros((BLOCK_HALF,), dtype=tl.float32)
        acc_dkw0 = tl.zeros((BLOCK_HALF,), dtype=tl.float32)
        acc_dkw1 = tl.zeros((BLOCK_HALF,), dtype=tl.float32)

        H_tot = Hq + Hkv
        total_items = N_BS * H_tot
        for idx in range(pid, total_items, NUM_PROGS):
            pid_bs = idx // H_tot
            pid_h = idx - pid_bs * H_tot
            b = pid_bs // S
            s = pid_bs - b * S
            is_q = pid_h < Hq
            h = tl.where(is_q, pid_h, pid_h - Hq)

            rstd = tl.load(rstd_ptr + pid_bs * H_tot + pid_h)
            c_base = cos_ptr + b * scos_b + s * scos_s
            s_base = sin_ptr + b * ssin_b + s * ssin_s
            c0 = tl.load(c_base + offs0 * scos_d, mask=mask, other=1.0).to(tl.float32)
            c1 = tl.load(c_base + offs1 * scos_d, mask=mask, other=1.0).to(tl.float32)
            s0 = tl.load(s_base + offs0 * ssin_d, mask=mask, other=0.0).to(tl.float32)
            s1 = tl.load(s_base + offs1 * ssin_d, mask=mask, other=0.0).to(tl.float32)

            if is_q:
                bo = dq_out_ptr + b * sdqo_b + h * sdqo_h + s * sdqo_s
                do0 = tl.load(bo + offs0 * sdqo_d, mask=mask, other=0.0).to(tl.float32)
                do1 = tl.load(bo + offs1 * sdqo_d, mask=mask, other=0.0).to(tl.float32)
                bi = q_in_ptr + b * sqi_b + s * sqi_s + h * sqi_h
                x0 = tl.load(bi + offs0 * sqi_d, mask=mask, other=0.0).to(tl.float32)
                x1 = tl.load(bi + offs1 * sqi_d, mask=mask, other=0.0).to(tl.float32)

                # Inverse RoPE jacobian: dy0 = do0*c0 + do1*s1, dy1 = do1*c1 - do0*s0
                dy0 = do0 * c0 + do1 * s1
                dy1 = do1 * c1 - do0 * s0

                xn0 = x0 * rstd
                xn1 = x1 * rstd
                if COMPUTE_DQW:
                    acc_dqw0 += dy0 * xn0
                    acc_dqw1 += dy1 * xn1

                m0 = dy0 * qw0
                m1 = dy1 * qw1
                dot = tl.sum(m0 * xn0 + m1 * xn1, axis=0) / D
                dx0 = rstd * (m0 - xn0 * dot)
                dx1 = rstd * (m1 - xn1 * dot)

                bdi = dq_in_ptr + b * sdqi_b + s * sdqi_s + h * sdqi_h
                tl.store(bdi + offs0 * sdqi_d, dx0, mask=mask)
                tl.store(bdi + offs1 * sdqi_d, dx1, mask=mask)
            else:
                bo = dk_out_ptr + b * sdko_b + h * sdko_h + s * sdko_s
                do0 = tl.load(bo + offs0 * sdko_d, mask=mask, other=0.0).to(tl.float32)
                do1 = tl.load(bo + offs1 * sdko_d, mask=mask, other=0.0).to(tl.float32)
                bi = k_in_ptr + b * ski_b + s * ski_s + h * ski_h
                x0 = tl.load(bi + offs0 * ski_d, mask=mask, other=0.0).to(tl.float32)
                x1 = tl.load(bi + offs1 * ski_d, mask=mask, other=0.0).to(tl.float32)

                dy0 = do0 * c0 + do1 * s1
                dy1 = do1 * c1 - do0 * s0

                xn0 = x0 * rstd
                xn1 = x1 * rstd
                if COMPUTE_DKW:
                    acc_dkw0 += dy0 * xn0
                    acc_dkw1 += dy1 * xn1

                m0 = dy0 * kw0
                m1 = dy1 * kw1
                dot = tl.sum(m0 * xn0 + m1 * xn1, axis=0) / D
                dx0 = rstd * (m0 - xn0 * dot)
                dx1 = rstd * (m1 - xn1 * dot)

                bdi = dk_in_ptr + b * sdki_b + s * sdki_s + h * sdki_h
                tl.store(bdi + offs0 * sdki_d, dx0, mask=mask)
                tl.store(bdi + offs1 * sdki_d, dx1, mask=mask)

        if COMPUTE_DQW:
            tl.store(dqw_part_ptr + pid * D + offs0, acc_dqw0, mask=mask)
            tl.store(dqw_part_ptr + pid * D + offs1, acc_dqw1, mask=mask)
        if COMPUTE_DKW:
            tl.store(dkw_part_ptr + pid * D + offs0, acc_dkw0, mask=mask)
            tl.store(dkw_part_ptr + pid * D + offs1, acc_dkw1, mask=mask)

    @triton.jit
    def _qwen3_res_add_rmsnorm_fwd_kernel(
        res_ptr,
        sub_ptr,
        w_ptr,
        mid_ptr,
        out_ptr,
        rstd_ptr,
        s_res,
        s_sub,
        s_mid,
        s_out,
        H,
        eps,
        BLOCK_H: tl.constexpr,
    ):
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK_H)
        mask = offs < H

        r = tl.load(res_ptr + row * s_res + offs, mask=mask, other=0.0)
        u = tl.load(sub_ptr + row * s_sub + offs, mask=mask, other=0.0)
        mid = r + u
        tl.store(mid_ptr + row * s_mid + offs, mid, mask=mask)

        mf = mid.to(tl.float32)
        ss = tl.sum(mf * mf, axis=0)
        rstd = tl.math.rsqrt(ss / H + eps)
        tl.store(rstd_ptr + row, rstd)

        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        # Exact Qwen3RMSNorm Llama casting: (mid * rstd).to(input_dtype) * weight
        out = (mf * rstd).to(res_ptr.dtype.element_ty).to(tl.float32) * w
        tl.store(out_ptr + row * s_out + offs, out, mask=mask)

    @triton.jit
    def _qwen3_res_add_rmsnorm_bwd_kernel(
        dmid_ptr,
        dout_ptr,
        mid_ptr,
        w_ptr,
        rstd_ptr,
        dx_ptr,
        dw_part_ptr,
        s_dmid,
        s_dout,
        s_mid,
        s_dx,
        N,
        H,
        NUM_PROGS,
        BLOCK_H: tl.constexpr,
        COMPUTE_DW: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = tl.arange(0, BLOCK_H)
        mask = offs < H

        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        acc_dw = tl.zeros((BLOCK_H,), dtype=tl.float32)

        for row in range(pid, N, NUM_PROGS):
            dmid = tl.load(dmid_ptr + row * s_dmid + offs, mask=mask, other=0.0).to(tl.float32)
            dout = tl.load(dout_ptr + row * s_dout + offs, mask=mask, other=0.0).to(tl.float32)
            mid = tl.load(mid_ptr + row * s_mid + offs, mask=mask, other=0.0).to(tl.float32)
            rstd = tl.load(rstd_ptr + row)

            mn = mid * rstd
            if COMPUTE_DW:
                acc_dw += dout * mn

            m = dout * w
            dot = tl.sum(m * mn, axis=0) / H
            dx_norm = rstd * (m - mn * dot)
            dx_tot = dmid + dx_norm
            tl.store(dx_ptr + row * s_dx + offs, dx_tot, mask=mask)

        if COMPUTE_DW:
            tl.store(dw_part_ptr + pid * H + offs, acc_dw, mask=mask)


class _FusedQwen3QKNormRopeFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        q_in: torch.Tensor,
        k_in: torch.Tensor,
        q_w: torch.Tensor,
        k_w: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, S, Hq, D = q_in.shape
        Hkv = k_in.shape[2]
        half_d = D // 2
        block_half = triton.next_power_of_2(half_d)

        # Zero-copy [B, S, H, D] allocation returned as [B, H, S, D] view for zero-copy FlashAttention transpose!
        q_out = torch.empty((B, S, Hq, D), device=q_in.device, dtype=q_in.dtype).transpose(1, 2)
        k_out = torch.empty((B, S, Hkv, D), device=k_in.device, dtype=k_in.dtype).transpose(1, 2)
        rstd = torch.empty((B * S, Hq + Hkv), device=q_in.device, dtype=torch.float32)

        if cos.ndim == 2:
            scos = (0, cos.stride(0), cos.stride(1))
            ssin = (0, sin.stride(0), sin.stride(1))
        else:
            scos = (0 if cos.shape[0] == 1 else cos.stride(0), cos.stride(1), cos.stride(2))
            ssin = (0 if sin.shape[0] == 1 else sin.stride(0), sin.stride(1), sin.stride(2))

        grid = (B * S, Hq + Hkv)
        _qwen3_qk_norm_rope_fwd_kernel[grid](
            q_in,
            k_in,
            q_w,
            k_w,
            cos,
            sin,
            q_out,
            k_out,
            rstd,
            *q_in.stride(),
            *k_in.stride(),
            *scos,
            *ssin,
            *q_out.stride(),
            *k_out.stride(),
            S,
            Hq,
            Hkv,
            D=D,
            HALF_D=half_d,
            BLOCK_HALF=block_half,
            eps=eps,
            num_warps=4,
        )
        ctx.save_for_backward(q_in, k_in, q_w, k_w, cos, sin, rstd)
        return q_out, k_out

    @staticmethod
    def backward(ctx: Any, dq_out: torch.Tensor, dk_out: torch.Tensor):
        q_in, k_in, q_w, k_w, cos, sin, rstd = ctx.saved_tensors
        B, S, Hq, D = q_in.shape
        Hkv = k_in.shape[2]
        half_d = D // 2
        block_half = triton.next_power_of_2(half_d)

        dq_in = torch.empty_like(q_in)
        dk_in = torch.empty_like(k_in)

        if cos.ndim == 2:
            scos = (0, cos.stride(0), cos.stride(1))
            ssin = (0, sin.stride(0), sin.stride(1))
        else:
            scos = (0 if cos.shape[0] == 1 else cos.stride(0), cos.stride(1), cos.stride(2))
            ssin = (0 if sin.shape[0] == 1 else sin.stride(0), sin.stride(1), sin.stride(2))

        sm_count = torch.cuda.get_device_properties(q_in.device).multi_processor_count
        total_items = B * S * (Hq + Hkv)
        num_progs = min(total_items, max(sm_count * 4, 128))

        compute_dqw = bool(ctx.needs_input_grad[2])
        compute_dkw = bool(ctx.needs_input_grad[3])
        dqw_part = torch.empty((num_progs, D), device=q_in.device, dtype=torch.float32) if compute_dqw else rstd
        dkw_part = torch.empty((num_progs, D), device=q_in.device, dtype=torch.float32) if compute_dkw else rstd

        _qwen3_qk_norm_rope_bwd_kernel[(num_progs,)](
            dq_out,
            dk_out,
            q_in,
            k_in,
            q_w,
            k_w,
            cos,
            sin,
            rstd,
            dq_in,
            dk_in,
            dqw_part,
            dkw_part,
            *dq_out.stride(),
            *dk_out.stride(),
            *q_in.stride(),
            *k_in.stride(),
            *scos,
            *ssin,
            *dq_in.stride(),
            *dk_in.stride(),
            B * S,
            S,
            Hq,
            Hkv,
            num_progs,
            D=D,
            HALF_D=half_d,
            BLOCK_HALF=block_half,
            COMPUTE_DQW=compute_dqw,
            COMPUTE_DKW=compute_dkw,
            num_warps=4,
        )
        dq_w = dqw_part.sum(dim=0).to(q_w.dtype) if compute_dqw else None
        dk_w = dkw_part.sum(dim=0).to(k_w.dtype) if compute_dkw else None
        return dq_in, dk_in, dq_w, dk_w, None, None, None


class _FusedQwen3ResAddRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        residual: torch.Tensor,
        sub_out: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        orig_shape = residual.shape
        H = orig_shape[-1]
        res2d = residual.reshape(-1, H).contiguous()
        sub2d = sub_out.reshape(-1, H).contiguous()
        N = res2d.shape[0]
        block_h = triton.next_power_of_2(H)
        num_warps = 8 if block_h >= 4096 else 4

        mid2d = torch.empty_like(res2d)
        out2d = torch.empty_like(res2d)
        rstd = torch.empty((N,), device=residual.device, dtype=torch.float32)

        _qwen3_res_add_rmsnorm_fwd_kernel[(N,)](
            res2d,
            sub2d,
            weight,
            mid2d,
            out2d,
            rstd,
            res2d.stride(0),
            sub2d.stride(0),
            mid2d.stride(0),
            out2d.stride(0),
            H,
            eps,
            BLOCK_H=block_h,
            num_warps=num_warps,
        )
        ctx.save_for_backward(mid2d, weight, rstd)
        ctx.orig_shape = orig_shape
        ctx.block_h = block_h
        ctx.num_warps = num_warps
        return mid2d.view(orig_shape), out2d.view(orig_shape)

    @staticmethod
    def backward(ctx: Any, dmid: torch.Tensor, dout: torch.Tensor):
        mid2d, weight, rstd = ctx.saved_tensors
        orig_shape = ctx.orig_shape
        H = orig_shape[-1]
        N = mid2d.shape[0]
        dmid2d = dmid.reshape(-1, H).contiguous()
        dout2d = dout.reshape(-1, H).contiguous()

        sm_count = torch.cuda.get_device_properties(mid2d.device).multi_processor_count
        num_progs = min(N, max(sm_count * 2, 64))
        compute_dw = bool(ctx.needs_input_grad[2])

        dx2d = torch.empty_like(mid2d)
        dw_part = torch.empty((num_progs, H), device=mid2d.device, dtype=torch.float32) if compute_dw else rstd

        _qwen3_res_add_rmsnorm_bwd_kernel[(num_progs,)](
            dmid2d,
            dout2d,
            mid2d,
            weight,
            rstd,
            dx2d,
            dw_part,
            dmid2d.stride(0),
            dout2d.stride(0),
            mid2d.stride(0),
            dx2d.stride(0),
            N,
            H,
            num_progs,
            BLOCK_H=ctx.block_h,
            COMPUTE_DW=compute_dw,
            num_warps=ctx.num_warps,
        )
        dw = dw_part.sum(dim=0).to(weight.dtype) if compute_dw else None
        dx = dx2d.view(orig_shape)
        return dx, dx, dw, None


def fused_qwen3_qk_norm_rope(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    q_w: torch.Tensor,
    k_w: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused Qwen3 QK-RMSNorm + NeoX RoPE returning zero-copy ``[B, H, S, D]`` views."""
    return _FusedQwen3QKNormRopeFn.apply(q_in, k_in, q_w, k_w, cos, sin, float(eps))


def fused_qwen3_res_add_rmsnorm(
    residual: torch.Tensor,
    sub_out: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused ``mid = residual + sub_out`` and ``norm = rmsnorm(mid, weight, eps)``."""
    return _FusedQwen3ResAddRMSNormFn.apply(residual, sub_out, weight, float(eps))
