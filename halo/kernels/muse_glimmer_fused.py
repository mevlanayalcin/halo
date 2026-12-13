"""Fused Triton kernels for Meta Muse Glimmer (``meta-models/Muse-Glimmer-30B``) text decoder layers.

Replaces the three highest-overhead memory-bound sequences repeated across all 52 layers:
1. ``fused_muse_qk_norm_rope``: scale-free RMSNorm(Q) * qk_scale_factor + optional RoPE and
   scale-free RMSNorm(K) + optional RoPE directly from ``[B, S, H, D]`` to ``[B, H, S, D]``
   (and backward ``[B, H, S, D]`` -> ``[B, S, H, D]``), eliminating 2 full transpose copies and
   4 intermediate HBM passes per layer. Supports both RoPE and NoPE (``cos is None``) layers.
2. ``fused_centered_rmsnorm_res_add_centered_rmsnorm`` & ``fused_centered_rmsnorm_res_add``:
   fuses MuseGlimmerTextCenteredRMSNorm (``x * rsqrt(mean(x^2) + eps) * (1 + w)``) with
   residual addition and the following pre-MLP CenteredRMSNorm in 1 kernel fwd + 1 persistent
   atomic-free SM-strided kernel bwd.
3. ``fused_attn_gate_mul_sigmoid``: fuses ``attn_out.reshape(B, S, -1) * sigmoid(gate)`` over
   arbitrary-stride ``[B, S, H, D]`` attention output with zero ``.contiguous()`` copy and zero
   materialized ``sigmoid(gate)`` activation.

All three operators fall back to exact PyTorch fp32 math on CPU or when Triton is unavailable.
"""

from __future__ import annotations

from typing import Any

import torch

from halo.env import env_flag

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


def muse_glimmer_fused_enabled() -> bool:
    """Enabled by default; set ``HALO_MUSE_FUSED_KERNELS=0`` to force stock/Liger eager path."""
    return env_flag("HALO_MUSE_FUSED_KERNELS", default=True)


def _use_triton(tensor: torch.Tensor) -> bool:
    return _HAS_TRITON and tensor.is_cuda and muse_glimmer_fused_enabled()


if _HAS_TRITON:

    @triton.jit
    def _qk_norm_rope_fwd_kernel(
        q_ptr,
        k_ptr,
        cos_ptr,
        sin_ptr,
        q_out_ptr,
        k_out_ptr,
        rstd_ptr,
        sq_b,
        sq_s,
        sq_h,
        sq_d,
        sk_b,
        sk_s,
        sk_h,
        sk_d,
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
        HAS_ROPE: tl.constexpr,
        qk_scale,
        eps,
    ):
        pid_bs = tl.program_id(0)
        pid_h = tl.program_id(1)
        b = pid_bs // S
        s = pid_bs - b * S
        is_q = pid_h < Hq
        h = tl.where(is_q, pid_h, pid_h - Hq)

        offs = tl.arange(0, BLOCK_HALF)
        mask = offs < HALF_D

        if is_q:
            base = b * sq_b + s * sq_s + h * sq_h
            x1 = tl.load(q_ptr + base + offs * sq_d, mask=mask, other=0.0).to(tl.float32)
            x2 = tl.load(q_ptr + base + (offs + HALF_D) * sq_d, mask=mask, other=0.0).to(tl.float32)
            scale = qk_scale
        else:
            base = b * sk_b + s * sk_s + h * sk_h
            x1 = tl.load(k_ptr + base + offs * sk_d, mask=mask, other=0.0).to(tl.float32)
            x2 = tl.load(k_ptr + base + (offs + HALF_D) * sk_d, mask=mask, other=0.0).to(tl.float32)
            scale = 1.0

        sum_sq = tl.sum(x1 * x1 + x2 * x2, axis=0)
        rstd = tl.math.rsqrt(sum_sq / D + eps)
        tl.store(rstd_ptr + pid_bs * (Hq + Hkv) + pid_h, rstd)

        u1 = x1 * rstd * scale
        u2 = x2 * rstd * scale

        if HAS_ROPE:
            c_base = b * scos_b + s * scos_s
            s_base = b * ssin_b + s * ssin_s
            c1 = tl.load(cos_ptr + c_base + offs * scos_d, mask=mask, other=1.0).to(tl.float32)
            c2 = tl.load(cos_ptr + c_base + (offs + HALF_D) * scos_d, mask=mask, other=1.0).to(tl.float32)
            s1 = tl.load(sin_ptr + s_base + offs * ssin_d, mask=mask, other=0.0).to(tl.float32)
            s2 = tl.load(sin_ptr + s_base + (offs + HALF_D) * ssin_d, mask=mask, other=0.0).to(tl.float32)
            y1 = u1 * c1 - u2 * s1
            y2 = u2 * c2 + u1 * s2
        else:
            y1 = u1
            y2 = u2

        if is_q:
            obase = b * sqo_b + h * sqo_h + s * sqo_s
            tl.store(q_out_ptr + obase + offs * sqo_d, y1, mask=mask)
            tl.store(q_out_ptr + obase + (offs + HALF_D) * sqo_d, y2, mask=mask)
        else:
            obase = b * sko_b + h * sko_h + s * sko_s
            tl.store(k_out_ptr + obase + offs * sko_d, y1, mask=mask)
            tl.store(k_out_ptr + obase + (offs + HALF_D) * sko_d, y2, mask=mask)

    @triton.jit
    def _qk_norm_rope_bwd_kernel(
        dq_out_ptr,
        dk_out_ptr,
        q_ptr,
        k_ptr,
        cos_ptr,
        sin_ptr,
        rstd_ptr,
        dq_in_ptr,
        dk_in_ptr,
        sdqo_b,
        sdqo_h,
        sdqo_s,
        sdqo_d,
        sdko_b,
        sdko_h,
        sdko_s,
        sdko_d,
        sq_b,
        sq_s,
        sq_h,
        sq_d,
        sk_b,
        sk_s,
        sk_h,
        sk_d,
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
        S,
        Hq,
        Hkv,
        D: tl.constexpr,
        HALF_D: tl.constexpr,
        BLOCK_HALF: tl.constexpr,
        HAS_ROPE: tl.constexpr,
        qk_scale,
    ):
        pid_bs = tl.program_id(0)
        pid_h = tl.program_id(1)
        b = pid_bs // S
        s = pid_bs - b * S
        is_q = pid_h < Hq
        h = tl.where(is_q, pid_h, pid_h - Hq)

        offs = tl.arange(0, BLOCK_HALF)
        mask = offs < HALF_D

        if is_q:
            dbase = b * sdqo_b + h * sdqo_h + s * sdqo_s
            dy1 = tl.load(dq_out_ptr + dbase + offs * sdqo_d, mask=mask, other=0.0).to(tl.float32)
            dy2 = tl.load(dq_out_ptr + dbase + (offs + HALF_D) * sdqo_d, mask=mask, other=0.0).to(tl.float32)
            xbase = b * sq_b + s * sq_s + h * sq_h
            x1 = tl.load(q_ptr + xbase + offs * sq_d, mask=mask, other=0.0).to(tl.float32)
            x2 = tl.load(q_ptr + xbase + (offs + HALF_D) * sq_d, mask=mask, other=0.0).to(tl.float32)
            scale = qk_scale
        else:
            dbase = b * sdko_b + h * sdko_h + s * sdko_s
            dy1 = tl.load(dk_out_ptr + dbase + offs * sdko_d, mask=mask, other=0.0).to(tl.float32)
            dy2 = tl.load(dk_out_ptr + dbase + (offs + HALF_D) * sdko_d, mask=mask, other=0.0).to(tl.float32)
            xbase = b * sk_b + s * sk_s + h * sk_h
            x1 = tl.load(k_ptr + xbase + offs * sk_d, mask=mask, other=0.0).to(tl.float32)
            x2 = tl.load(k_ptr + xbase + (offs + HALF_D) * sk_d, mask=mask, other=0.0).to(tl.float32)
            scale = 1.0

        if HAS_ROPE:
            c_base = b * scos_b + s * scos_s
            s_base = b * ssin_b + s * ssin_s
            c1 = tl.load(cos_ptr + c_base + offs * scos_d, mask=mask, other=1.0).to(tl.float32)
            c2 = tl.load(cos_ptr + c_base + (offs + HALF_D) * scos_d, mask=mask, other=1.0).to(tl.float32)
            s1 = tl.load(sin_ptr + s_base + offs * ssin_d, mask=mask, other=0.0).to(tl.float32)
            s2 = tl.load(sin_ptr + s_base + (offs + HALF_D) * ssin_d, mask=mask, other=0.0).to(tl.float32)
            du1 = dy1 * c1 + dy2 * s2
            du2 = dy2 * c2 - dy1 * s1
        else:
            du1 = dy1
            du2 = dy2

        dn1 = du1 * scale
        dn2 = du2 * scale
        rstd = tl.load(rstd_ptr + pid_bs * (Hq + Hkv) + pid_h).to(tl.float32)
        dot = tl.sum(dn1 * x1 + dn2 * x2, axis=0) / D
        coeff = rstd * rstd * dot
        dx1 = rstd * (dn1 - x1 * coeff)
        dx2 = rstd * (dn2 - x2 * coeff)

        if is_q:
            obase = b * sdqi_b + s * sdqi_s + h * sdqi_h
            tl.store(dq_in_ptr + obase + offs * sdqi_d, dx1, mask=mask)
            tl.store(dq_in_ptr + obase + (offs + HALF_D) * sdqi_d, dx2, mask=mask)
        else:
            obase = b * sdki_b + s * sdki_s + h * sdki_h
            tl.store(dk_in_ptr + obase + offs * sdki_d, dx1, mask=mask)
            tl.store(dk_in_ptr + obase + (offs + HALF_D) * sdki_d, dx2, mask=mask)


    @triton.jit
    def _qk_norm_rope_fwd_vec_kernel(
        q_ptr,
        k_ptr,
        cos_ptr,
        sin_ptr,
        q_out_ptr,
        k_out_ptr,
        rstd_ptr,
        sq_b,
        sq_s,
        sq_h,
        sk_b,
        sk_s,
        sk_h,
        scos_b,
        scos_s,
        ssin_b,
        ssin_s,
        sqo_b,
        sqo_h,
        sqo_s,
        sko_b,
        sko_h,
        sko_s,
        S,
        Hq: tl.constexpr,
        Hkv: tl.constexpr,
        D: tl.constexpr,
        HALF_D: tl.constexpr,
        BLOCK_HALF: tl.constexpr,
        HAS_ROPE: tl.constexpr,
        qk_scale,
        eps,
    ):
        pid_bs = tl.program_id(0)
        b = pid_bs // S
        s = pid_bs - b * S
        offs = tl.arange(0, BLOCK_HALF)
        mask = offs < HALF_D

        if HAS_ROPE:
            c_base = b * scos_b + s * scos_s
            s_base = b * ssin_b + s * ssin_s
            c1 = tl.load(cos_ptr + c_base + offs, mask=mask, other=1.0).to(tl.float32)
            c2 = tl.load(cos_ptr + c_base + HALF_D + offs, mask=mask, other=1.0).to(tl.float32)
            s1 = tl.load(sin_ptr + s_base + offs, mask=mask, other=0.0).to(tl.float32)
            s2 = tl.load(sin_ptr + s_base + HALF_D + offs, mask=mask, other=0.0).to(tl.float32)

        q_tok = b * sq_b + s * sq_s
        qo_tok = b * sqo_b + s * sqo_s
        rstd_tok = pid_bs * (Hq + Hkv)
        for h in tl.static_range(0, Hq):
            base = q_tok + h * sq_h
            x1 = tl.load(q_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
            x2 = tl.load(q_ptr + base + HALF_D + offs, mask=mask, other=0.0).to(tl.float32)
            rstd = tl.math.rsqrt(tl.sum(x1 * x1 + x2 * x2, axis=0) / D + eps)
            tl.store(rstd_ptr + rstd_tok + h, rstd)
            u1 = x1 * rstd * qk_scale
            u2 = x2 * rstd * qk_scale
            if HAS_ROPE:
                y1 = u1 * c1 - u2 * s1
                y2 = u2 * c2 + u1 * s2
            else:
                y1 = u1
                y2 = u2
            obase = qo_tok + h * sqo_h
            tl.store(q_out_ptr + obase + offs, y1, mask=mask)
            tl.store(q_out_ptr + obase + HALF_D + offs, y2, mask=mask)

        k_tok = b * sk_b + s * sk_s
        ko_tok = b * sko_b + s * sko_s
        for h in tl.static_range(0, Hkv):
            base = k_tok + h * sk_h
            x1 = tl.load(k_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
            x2 = tl.load(k_ptr + base + HALF_D + offs, mask=mask, other=0.0).to(tl.float32)
            rstd = tl.math.rsqrt(tl.sum(x1 * x1 + x2 * x2, axis=0) / D + eps)
            tl.store(rstd_ptr + rstd_tok + Hq + h, rstd)
            u1 = x1 * rstd
            u2 = x2 * rstd
            if HAS_ROPE:
                y1 = u1 * c1 - u2 * s1
                y2 = u2 * c2 + u1 * s2
            else:
                y1 = u1
                y2 = u2
            obase = ko_tok + h * sko_h
            tl.store(k_out_ptr + obase + offs, y1, mask=mask)
            tl.store(k_out_ptr + obase + HALF_D + offs, y2, mask=mask)

    @triton.jit
    def _qk_norm_rope_bwd_vec_kernel(
        dq_out_ptr,
        dk_out_ptr,
        q_ptr,
        k_ptr,
        cos_ptr,
        sin_ptr,
        rstd_ptr,
        dq_in_ptr,
        dk_in_ptr,
        sdqo_b,
        sdqo_h,
        sdqo_s,
        sdko_b,
        sdko_h,
        sdko_s,
        sq_b,
        sq_s,
        sq_h,
        sk_b,
        sk_s,
        sk_h,
        scos_b,
        scos_s,
        ssin_b,
        ssin_s,
        sdqi_b,
        sdqi_s,
        sdqi_h,
        sdki_b,
        sdki_s,
        sdki_h,
        S,
        Hq: tl.constexpr,
        Hkv: tl.constexpr,
        D: tl.constexpr,
        HALF_D: tl.constexpr,
        BLOCK_HALF: tl.constexpr,
        HAS_ROPE: tl.constexpr,
        qk_scale,
    ):
        pid_bs = tl.program_id(0)
        b = pid_bs // S
        s = pid_bs - b * S
        offs = tl.arange(0, BLOCK_HALF)
        mask = offs < HALF_D

        if HAS_ROPE:
            c_base = b * scos_b + s * scos_s
            s_base = b * ssin_b + s * ssin_s
            c1 = tl.load(cos_ptr + c_base + offs, mask=mask, other=1.0).to(tl.float32)
            c2 = tl.load(cos_ptr + c_base + HALF_D + offs, mask=mask, other=1.0).to(tl.float32)
            s1 = tl.load(sin_ptr + s_base + offs, mask=mask, other=0.0).to(tl.float32)
            s2 = tl.load(sin_ptr + s_base + HALF_D + offs, mask=mask, other=0.0).to(tl.float32)

        dqo_tok = b * sdqo_b + s * sdqo_s
        q_tok = b * sq_b + s * sq_s
        dqi_tok = b * sdqi_b + s * sdqi_s
        rstd_tok = pid_bs * (Hq + Hkv)
        for h in tl.static_range(0, Hq):
            dbase = dqo_tok + h * sdqo_h
            dy1 = tl.load(dq_out_ptr + dbase + offs, mask=mask, other=0.0).to(tl.float32)
            dy2 = tl.load(dq_out_ptr + dbase + HALF_D + offs, mask=mask, other=0.0).to(tl.float32)
            xbase = q_tok + h * sq_h
            x1 = tl.load(q_ptr + xbase + offs, mask=mask, other=0.0).to(tl.float32)
            x2 = tl.load(q_ptr + xbase + HALF_D + offs, mask=mask, other=0.0).to(tl.float32)
            if HAS_ROPE:
                du1 = dy1 * c1 + dy2 * s2
                du2 = dy2 * c2 - dy1 * s1
            else:
                du1 = dy1
                du2 = dy2
            dn1 = du1 * qk_scale
            dn2 = du2 * qk_scale
            rstd = tl.load(rstd_ptr + rstd_tok + h).to(tl.float32)
            dot = tl.sum(dn1 * x1 + dn2 * x2, axis=0) / D
            coeff = rstd * rstd * dot
            dx1 = rstd * (dn1 - x1 * coeff)
            dx2 = rstd * (dn2 - x2 * coeff)
            obase = dqi_tok + h * sdqi_h
            tl.store(dq_in_ptr + obase + offs, dx1, mask=mask)
            tl.store(dq_in_ptr + obase + HALF_D + offs, dx2, mask=mask)

        dko_tok = b * sdko_b + s * sdko_s
        k_tok = b * sk_b + s * sk_s
        dki_tok = b * sdki_b + s * sdki_s
        for h in tl.static_range(0, Hkv):
            dbase = dko_tok + h * sdko_h
            dy1 = tl.load(dk_out_ptr + dbase + offs, mask=mask, other=0.0).to(tl.float32)
            dy2 = tl.load(dk_out_ptr + dbase + HALF_D + offs, mask=mask, other=0.0).to(tl.float32)
            xbase = k_tok + h * sk_h
            x1 = tl.load(k_ptr + xbase + offs, mask=mask, other=0.0).to(tl.float32)
            x2 = tl.load(k_ptr + xbase + HALF_D + offs, mask=mask, other=0.0).to(tl.float32)
            if HAS_ROPE:
                du1 = dy1 * c1 + dy2 * s2
                du2 = dy2 * c2 - dy1 * s1
            else:
                du1 = dy1
                du2 = dy2
            rstd = tl.load(rstd_ptr + rstd_tok + Hq + h).to(tl.float32)
            dot = tl.sum(du1 * x1 + du2 * x2, axis=0) / D
            coeff = rstd * rstd * dot
            dx1 = rstd * (du1 - x1 * coeff)
            dx2 = rstd * (du2 - x2 * coeff)
            obase = dki_tok + h * sdki_h
            tl.store(dk_in_ptr + obase + offs, dx1, mask=mask)
            tl.store(dk_in_ptr + obase + HALF_D + offs, dx2, mask=mask)

    @triton.jit
    def _centered_rmsnorm_res_pre_fwd_kernel(
        x_ptr,
        res_ptr,
        w1_ptr,
        w2_ptr,
        mid_ptr,
        out_ptr,
        r1_ptr,
        r2_ptr,
        stride_x,
        stride_res,
        stride_mid,
        stride_out,
        H,
        eps1,
        eps2,
        HAS_SECOND: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK_H)
        mask = offs < H

        x = tl.load(x_ptr + row * stride_x + offs, mask=mask, other=0.0).to(tl.float32)
        res = tl.load(res_ptr + row * stride_res + offs, mask=mask, other=0.0).to(tl.float32)
        w1 = tl.load(w1_ptr + offs, mask=mask, other=0.0).to(tl.float32)

        r1 = tl.math.rsqrt(tl.sum(x * x, axis=0) / H + eps1)
        tl.store(r1_ptr + row, r1)
        norm1 = (x * r1 * (1.0 + w1)).to(x_ptr.dtype.element_ty).to(tl.float32)
        mid_f32 = res + norm1
        mid_out = mid_f32.to(mid_ptr.dtype.element_ty)
        tl.store(mid_ptr + row * stride_mid + offs, mid_out, mask=mask)

        if HAS_SECOND:
            mid_cast = mid_out.to(tl.float32)
            w2 = tl.load(w2_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            r2 = tl.math.rsqrt(tl.sum(mid_cast * mid_cast, axis=0) / H + eps2)
            tl.store(r2_ptr + row, r2)
            out_f32 = mid_cast * r2 * (1.0 + w2)
            tl.store(out_ptr + row * stride_out + offs, out_f32, mask=mask)

    @triton.jit
    def _centered_rmsnorm_res_pre_bwd_kernel(
        dmid_ptr,
        dout_ptr,
        x_ptr,
        mid_ptr,
        w1_ptr,
        w2_ptr,
        r1_ptr,
        r2_ptr,
        dx_ptr,
        dres_ptr,
        dw1_part_ptr,
        dw2_part_ptr,
        stride_dmid,
        stride_dout,
        stride_x,
        stride_mid,
        stride_dx,
        stride_dres,
        N,
        H,
        HAS_SECOND: tl.constexpr,
        COMPUTE_DW1: tl.constexpr,
        COMPUTE_DW2: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        pid = tl.program_id(0)
        num_progs = tl.num_programs(0)
        offs = tl.arange(0, BLOCK_H)
        mask = offs < H

        w1 = tl.load(w1_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        w1_p1 = 1.0 + w1
        if COMPUTE_DW1:
            dw1_acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
        if HAS_SECOND:
            w2 = tl.load(w2_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            w2_p1 = 1.0 + w2
            if COMPUTE_DW2:
                dw2_acc = tl.zeros((BLOCK_H,), dtype=tl.float32)

        for row in range(pid, N, num_progs):
            dmid = tl.load(dmid_ptr + row * stride_dmid + offs, mask=mask, other=0.0).to(tl.float32)
            if HAS_SECOND:
                dout = tl.load(dout_ptr + row * stride_dout + offs, mask=mask, other=0.0).to(tl.float32)
                mid = tl.load(mid_ptr + row * stride_mid + offs, mask=mask, other=0.0).to(tl.float32)
                r2 = tl.load(r2_ptr + row).to(tl.float32)
                if COMPUTE_DW2:
                    dw2_acc += dout * (mid * r2)
                m2 = dout * w2_p1
                dot2 = tl.sum(m2 * mid, axis=0) / H
                dmid = dmid + r2 * (m2 - mid * (r2 * r2 * dot2))
                tl.store(dres_ptr + row * stride_dres + offs, dmid, mask=mask)

            x = tl.load(x_ptr + row * stride_x + offs, mask=mask, other=0.0).to(tl.float32)
            r1 = tl.load(r1_ptr + row).to(tl.float32)
            if COMPUTE_DW1:
                dw1_acc += dmid * (x * r1)
            m1 = dmid * w1_p1
            dot1 = tl.sum(m1 * x, axis=0) / H
            dx = r1 * (m1 - x * (r1 * r1 * dot1))
            tl.store(dx_ptr + row * stride_dx + offs, dx, mask=mask)

        if COMPUTE_DW1:
            tl.store(dw1_part_ptr + pid * H + offs, dw1_acc, mask=mask)
        if HAS_SECOND and COMPUTE_DW2:
            tl.store(dw2_part_ptr + pid * H + offs, dw2_acc, mask=mask)

    @triton.jit
    def _centered_rmsnorm_fwd_kernel(
        x_ptr,
        w_ptr,
        out_ptr,
        r_ptr,
        stride_x,
        stride_out,
        H,
        eps,
        BLOCK_H: tl.constexpr,
    ):
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK_H)
        mask = offs < H
        x = tl.load(x_ptr + row * stride_x + offs, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        r = tl.math.rsqrt(tl.sum(x * x, axis=0) / H + eps)
        tl.store(r_ptr + row, r)
        y = x * r * (1.0 + w)
        tl.store(out_ptr + row * stride_out + offs, y, mask=mask)

    @triton.jit
    def _centered_rmsnorm_bwd_kernel(
        dy_ptr,
        x_ptr,
        w_ptr,
        r_ptr,
        dx_ptr,
        dw_part_ptr,
        stride_dy,
        stride_x,
        stride_dx,
        N,
        H,
        COMPUTE_DW: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        pid = tl.program_id(0)
        num_progs = tl.num_programs(0)
        offs = tl.arange(0, BLOCK_H)
        mask = offs < H
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        w_p1 = 1.0 + w
        if COMPUTE_DW:
            dw_acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for row in range(pid, N, num_progs):
            dy = tl.load(dy_ptr + row * stride_dy + offs, mask=mask, other=0.0).to(tl.float32)
            x = tl.load(x_ptr + row * stride_x + offs, mask=mask, other=0.0).to(tl.float32)
            r = tl.load(r_ptr + row).to(tl.float32)
            if COMPUTE_DW:
                dw_acc += dy * (x * r)
            m = dy * w_p1
            dot = tl.sum(m * x, axis=0) / H
            dx = r * (m - x * (r * r * dot))
            tl.store(dx_ptr + row * stride_dx + offs, dx, mask=mask)
        if COMPUTE_DW:
            tl.store(dw_part_ptr + pid * H + offs, dw_acc, mask=mask)

    @triton.jit
    def _silu_mul_fwd_kernel(
        gate_ptr,
        up_ptr,
        out_ptr,
        numel,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < numel
        g = tl.load(gate_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(up_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        y = (g * tl.sigmoid(g)) * u
        tl.store(out_ptr + offs, y, mask=mask)

    @triton.jit
    def _silu_mul_bwd_kernel(
        dy_ptr,
        gate_ptr,
        up_ptr,
        dg_ptr,
        du_ptr,
        numel,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < numel
        dy = tl.load(dy_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(gate_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(up_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        sig = tl.sigmoid(g)
        silu_g = g * sig
        du = dy * silu_g
        dg = dy * u * sig * (1.0 + g * (1.0 - sig))
        tl.store(dg_ptr + offs, dg, mask=mask)
        tl.store(du_ptr + offs, du, mask=mask)

    @triton.jit
    def _attn_gate_mul_sigmoid_fwd_kernel(
        attn_ptr,
        gate_ptr,
        out_ptr,
        sa_b,
        sa_s,
        sa_h,
        sa_d,
        sg_b,
        sg_s,
        sg_c,
        so_b,
        so_s,
        so_c,
        S,
        H,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_bs = tl.program_id(0)
        pid_h = tl.program_id(1)
        b = pid_bs // S
        s = pid_bs - b * S
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        c_offs = pid_h * D + offs

        a = tl.load(attn_ptr + b * sa_b + s * sa_s + pid_h * sa_h + offs * sa_d, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(gate_ptr + b * sg_b + s * sg_s + c_offs * sg_c, mask=mask, other=0.0).to(tl.float32)
        y = a * tl.sigmoid(g)
        tl.store(out_ptr + b * so_b + s * so_s + c_offs * so_c, y, mask=mask)

    @triton.jit
    def _attn_gate_mul_sigmoid_bwd_kernel(
        dy_ptr,
        attn_ptr,
        gate_ptr,
        da_ptr,
        dg_ptr,
        sdy_b,
        sdy_s,
        sdy_c,
        sa_b,
        sa_s,
        sa_h,
        sa_d,
        sg_b,
        sg_s,
        sg_c,
        sda_b,
        sda_s,
        sda_h,
        sda_d,
        sdg_b,
        sdg_s,
        sdg_c,
        S,
        H,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_bs = tl.program_id(0)
        pid_h = tl.program_id(1)
        b = pid_bs // S
        s = pid_bs - b * S
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        c_offs = pid_h * D + offs

        dy = tl.load(dy_ptr + b * sdy_b + s * sdy_s + c_offs * sdy_c, mask=mask, other=0.0).to(tl.float32)
        a = tl.load(attn_ptr + b * sa_b + s * sa_s + pid_h * sa_h + offs * sa_d, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(gate_ptr + b * sg_b + s * sg_s + c_offs * sg_c, mask=mask, other=0.0).to(tl.float32)
        sig = tl.sigmoid(g)
        da = dy * sig
        dg = dy * a * sig * (1.0 - sig)
        tl.store(da_ptr + b * sda_b + s * sda_s + pid_h * sda_h + offs * sda_d, da, mask=mask)
        tl.store(dg_ptr + b * sdg_b + s * sdg_s + c_offs * sdg_c, dg, mask=mask)


class _FusedMuseQKNormRopeFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        q_in: torch.Tensor,
        k_in: torch.Tensor,
        cos: torch.Tensor | None,
        sin: torch.Tensor | None,
        qk_scale: float,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, S, Hq, D = q_in.shape
        Hkv = k_in.shape[2]
        half_d = D // 2
        block_half = triton.next_power_of_2(half_d)

        # Allocate in [B, S, H, D] layout and return a zero-copy [B, H, S, D] view:
        # Triton writes coalesced across heads, and FlashAttention-2/3 .transpose(1, 2) is zero-copy contiguous!
        q_out = torch.empty((B, S, Hq, D), device=q_in.device, dtype=q_in.dtype).transpose(1, 2)
        k_out = torch.empty((B, S, Hkv, D), device=k_in.device, dtype=k_in.dtype).transpose(1, 2)
        rstd = torch.empty((B * S, Hq + Hkv), device=q_in.device, dtype=torch.float32)

        has_rope = cos is not None and sin is not None
        cos_t = cos if has_rope else q_in
        sin_t = sin if has_rope else q_in
        if has_rope:
            if cos.ndim == 2:
                scos = (0, cos.stride(0), cos.stride(1))
                ssin = (0, sin.stride(0), sin.stride(1))
            else:
                scos = (0 if cos.shape[0] == 1 else cos.stride(0), cos.stride(1), cos.stride(2))
                ssin = (0 if sin.shape[0] == 1 else sin.stride(0), sin.stride(1), sin.stride(2))
        else:
            scos = (0, 0, 0)
            ssin = (0, 0, 0)

        use_vec = (
            B * S >= 256
            and q_in.stride(3) == 1
            and k_in.stride(3) == 1
            and q_out.stride(3) == 1
            and k_out.stride(3) == 1
            and (not has_rope or (scos[2] == 1 and ssin[2] == 1))
        )
        if use_vec:
            _qk_norm_rope_fwd_vec_kernel[(B * S,)](
                q_in,
                k_in,
                cos_t,
                sin_t,
                q_out,
                k_out,
                rstd,
                q_in.stride(0),
                q_in.stride(1),
                q_in.stride(2),
                k_in.stride(0),
                k_in.stride(1),
                k_in.stride(2),
                scos[0],
                scos[1],
                ssin[0],
                ssin[1],
                q_out.stride(0),
                q_out.stride(1),
                q_out.stride(2),
                k_out.stride(0),
                k_out.stride(1),
                k_out.stride(2),
                S,
                Hq=Hq,
                Hkv=Hkv,
                D=D,
                HALF_D=half_d,
                BLOCK_HALF=block_half,
                HAS_ROPE=has_rope,
                qk_scale=qk_scale,
                eps=eps,
                num_warps=4,
            )
        else:
            grid = (B * S, Hq + Hkv)
            _qk_norm_rope_fwd_kernel[grid](
                q_in,
                k_in,
                cos_t,
                sin_t,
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
                HAS_ROPE=has_rope,
                qk_scale=qk_scale,
                eps=eps,
                num_warps=4,
            )
        ctx.save_for_backward(q_in, k_in, rstd, *( (cos, sin) if has_rope else () ))
        ctx.has_rope = has_rope
        ctx.qk_scale = qk_scale
        return q_out, k_out

    @staticmethod
    def backward(ctx: Any, dq_out: torch.Tensor, dk_out: torch.Tensor):
        saved = ctx.saved_tensors
        q_in, k_in, rstd = saved[0], saved[1], saved[2]
        has_rope = ctx.has_rope
        cos = saved[3] if has_rope else None
        sin = saved[4] if has_rope else None

        B, S, Hq, D = q_in.shape
        Hkv = k_in.shape[2]
        half_d = D // 2
        block_half = triton.next_power_of_2(half_d)

        dq_in = torch.empty_like(q_in)
        dk_in = torch.empty_like(k_in)

        cos_t = cos if has_rope else q_in
        sin_t = sin if has_rope else q_in
        if has_rope:
            if cos.ndim == 2:
                scos = (0, cos.stride(0), cos.stride(1))
                ssin = (0, sin.stride(0), sin.stride(1))
            else:
                scos = (0 if cos.shape[0] == 1 else cos.stride(0), cos.stride(1), cos.stride(2))
                ssin = (0 if sin.shape[0] == 1 else sin.stride(0), sin.stride(1), sin.stride(2))
        else:
            scos = (0, 0, 0)
            ssin = (0, 0, 0)

        use_vec = (
            B * S >= 256
            and dq_out.stride(3) == 1
            and dk_out.stride(3) == 1
            and q_in.stride(3) == 1
            and k_in.stride(3) == 1
            and dq_in.stride(3) == 1
            and dk_in.stride(3) == 1
            and (not has_rope or (scos[2] == 1 and ssin[2] == 1))
        )
        if use_vec:
            _qk_norm_rope_bwd_vec_kernel[(B * S,)](
                dq_out,
                dk_out,
                q_in,
                k_in,
                cos_t,
                sin_t,
                rstd,
                dq_in,
                dk_in,
                dq_out.stride(0),
                dq_out.stride(1),
                dq_out.stride(2),
                dk_out.stride(0),
                dk_out.stride(1),
                dk_out.stride(2),
                q_in.stride(0),
                q_in.stride(1),
                q_in.stride(2),
                k_in.stride(0),
                k_in.stride(1),
                k_in.stride(2),
                scos[0],
                scos[1],
                ssin[0],
                ssin[1],
                dq_in.stride(0),
                dq_in.stride(1),
                dq_in.stride(2),
                dk_in.stride(0),
                dk_in.stride(1),
                dk_in.stride(2),
                S,
                Hq=Hq,
                Hkv=Hkv,
                D=D,
                HALF_D=half_d,
                BLOCK_HALF=block_half,
                HAS_ROPE=has_rope,
                qk_scale=ctx.qk_scale,
                num_warps=4,
            )
        else:
            grid = (B * S, Hq + Hkv)
            _qk_norm_rope_bwd_kernel[grid](
                dq_out,
                dk_out,
                q_in,
                k_in,
                cos_t,
                sin_t,
                rstd,
                dq_in,
                dk_in,
                *dq_out.stride(),
                *dk_out.stride(),
                *q_in.stride(),
                *k_in.stride(),
                *scos,
                *ssin,
                *dq_in.stride(),
                *dk_in.stride(),
                S,
                Hq,
                Hkv,
                D=D,
                HALF_D=half_d,
                BLOCK_HALF=block_half,
                HAS_ROPE=has_rope,
                qk_scale=ctx.qk_scale,
                num_warps=4,
            )
        return dq_in, dk_in, None, None, None, None


def fused_muse_qk_norm_rope(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    qk_scale: float,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Scale-free RMSNorm on Q (scaled by ``qk_scale``) and K plus optional RoPE.

    ``q_in`` is ``[B, S, Hq, D]``, ``k_in`` is ``[B, S, Hkv, D]``; returns ``[B, Hq, S, D]`` and ``[B, Hkv, S, D]``.
    """
    if _use_triton(q_in) and q_in.shape[-1] % 2 == 0 and q_in.shape[-1] <= 512:
        return _FusedMuseQKNormRopeFn.apply(q_in, k_in, cos, sin, float(qk_scale), float(eps))

    qf = q_in.float()
    kf = k_in.float()
    q_norm = (qf * torch.rsqrt(qf.pow(2).mean(-1, keepdim=True) + eps)).to(q_in.dtype) * qk_scale
    k_norm = (kf * torch.rsqrt(kf.pow(2).mean(-1, keepdim=True) + eps)).to(k_in.dtype)
    q_out = q_norm.transpose(1, 2)
    k_out = k_norm.transpose(1, 2)
    if cos is not None and sin is not None:
        c = cos.unsqueeze(1)
        s = sin.unsqueeze(1)
        half = q_out.shape[-1] // 2
        q_rot = torch.cat((-q_out[..., half:], q_out[..., :half]), dim=-1)
        k_rot = torch.cat((-k_out[..., half:], k_out[..., :half]), dim=-1)
        q_out = (q_out * c) + (q_rot * s)
        k_out = (k_out * c) + (k_rot * s)
    return q_out, k_out


def _centered_rmsnorm_eager(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    out = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * (1.0 + weight.float())
    return out.to(x.dtype)


class _FusedCenteredRMSNormResPreFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        residual: torch.Tensor,
        w1: torch.Tensor,
        eps1: float,
        w2: torch.Tensor | None,
        eps2: float,
    ):
        orig_shape = x.shape
        H = orig_shape[-1]
        x2d = x.reshape(-1, H).contiguous()
        res2d = residual.reshape(-1, H).contiguous()
        N = x2d.shape[0]
        block_h = triton.next_power_of_2(H)
        num_warps = 8 if block_h >= 4096 else 4

        has_second = w2 is not None
        mid2d = torch.empty_like(x2d)
        out2d = torch.empty_like(x2d) if has_second else mid2d
        r1 = torch.empty((N,), device=x.device, dtype=torch.float32)
        r2 = torch.empty((N,), device=x.device, dtype=torch.float32) if has_second else r1

        _centered_rmsnorm_res_pre_fwd_kernel[(N,)](
            x2d,
            res2d,
            w1,
            w2 if has_second else w1,
            mid2d,
            out2d,
            r1,
            r2,
            x2d.stride(0),
            res2d.stride(0),
            mid2d.stride(0),
            out2d.stride(0),
            H,
            eps1,
            eps2,
            HAS_SECOND=has_second,
            BLOCK_H=block_h,
            num_warps=num_warps,
        )
        ctx.has_second = has_second
        ctx.orig_shape = orig_shape
        ctx.block_h = block_h
        ctx.num_warps = num_warps
        if has_second:
            ctx.save_for_backward(x2d, mid2d, w1, w2, r1, r2)
            return mid2d.view(orig_shape), out2d.view(orig_shape)
        ctx.save_for_backward(x2d, w1, r1)
        return mid2d.view(orig_shape)

    @staticmethod
    def backward(ctx: Any, *grad_outputs: torch.Tensor):
        has_second = ctx.has_second
        orig_shape = ctx.orig_shape
        H = orig_shape[-1]
        if has_second:
            x2d, mid2d, w1, w2, r1, r2 = ctx.saved_tensors
            dmid2d = grad_outputs[0].reshape(-1, H).contiguous()
            dout2d = grad_outputs[1].reshape(-1, H).contiguous()
        else:
            x2d, w1, r1 = ctx.saved_tensors
            mid2d, w2, r2 = x2d, w1, r1
            dmid2d = grad_outputs[0].reshape(-1, H).contiguous()
            dout2d = dmid2d

        N = x2d.shape[0]
        compute_dw1 = bool(ctx.needs_input_grad[2])
        compute_dw2 = bool(has_second and ctx.needs_input_grad[4])
        if not compute_dw1 and not compute_dw2:
            num_progs = N
        else:
            sm_count = torch.cuda.get_device_properties(x2d.device).multi_processor_count
            num_progs = min(N, max(sm_count * 2, 64))

        dx2d = torch.empty_like(x2d)
        dres2d = torch.empty_like(x2d) if has_second else dmid2d
        dw1_part = torch.empty((num_progs, H), device=x2d.device, dtype=torch.float32) if compute_dw1 else r1
        dw2_part = torch.empty((num_progs, H), device=x2d.device, dtype=torch.float32) if compute_dw2 else r1

        _centered_rmsnorm_res_pre_bwd_kernel[(num_progs,)](
            dmid2d,
            dout2d,
            x2d,
            mid2d,
            w1,
            w2,
            r1,
            r2,
            dx2d,
            dres2d,
            dw1_part,
            dw2_part,
            dmid2d.stride(0),
            dout2d.stride(0),
            x2d.stride(0),
            mid2d.stride(0),
            dx2d.stride(0),
            dres2d.stride(0),
            N,
            H,
            HAS_SECOND=has_second,
            COMPUTE_DW1=compute_dw1,
            COMPUTE_DW2=compute_dw2,
            BLOCK_H=ctx.block_h,
            num_warps=ctx.num_warps,
        )
        dw1 = dw1_part.sum(dim=0).to(w1.dtype) if compute_dw1 else None
        if has_second:
            dw2 = dw2_part.sum(dim=0).to(w2.dtype) if compute_dw2 else None
            return dx2d.view(orig_shape), dres2d.view(orig_shape), dw1, None, dw2, None
        return dx2d.view(orig_shape), dmid2d.view(orig_shape), dw1, None, None, None


def fused_centered_rmsnorm_res_add_centered_rmsnorm(
    x: torch.Tensor,
    residual: torch.Tensor,
    w1: torch.Tensor,
    eps1: float,
    w2: torch.Tensor,
    eps2: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Computes ``mid = residual + centered_rmsnorm(x, w1, eps1)`` and ``out = centered_rmsnorm(mid, w2, eps2)``."""
    if _use_triton(x) and x.shape[-1] <= 16384:
        return _FusedCenteredRMSNormResPreFn.apply(x, residual, w1, float(eps1), w2, float(eps2))
    mid = residual + _centered_rmsnorm_eager(x, w1, eps1)
    out = _centered_rmsnorm_eager(mid, w2, eps2)
    return mid, out


def fused_centered_rmsnorm_res_add(
    x: torch.Tensor,
    residual: torch.Tensor,
    w1: torch.Tensor,
    eps1: float,
) -> torch.Tensor:
    """Computes ``residual + centered_rmsnorm(x, w1, eps1)``."""
    if _use_triton(x) and x.shape[-1] <= 16384:
        return _FusedCenteredRMSNormResPreFn.apply(x, residual, w1, float(eps1), None, 0.0)
    return residual + _centered_rmsnorm_eager(x, w1, eps1)


class _FusedAttnGateMulSigmoidFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, attn_out: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        B, S, H, D = attn_out.shape
        out = torch.empty((B, S, H * D), device=attn_out.device, dtype=attn_out.dtype)
        block_d = triton.next_power_of_2(D)
        _attn_gate_mul_sigmoid_fwd_kernel[(B * S, H)](
            attn_out,
            gate,
            out,
            *attn_out.stride(),
            *gate.stride(),
            *out.stride(),
            S,
            H,
            D=D,
            BLOCK_D=block_d,
            num_warps=4,
        )
        ctx.save_for_backward(attn_out, gate)
        return out

    @staticmethod
    def backward(ctx: Any, dy: torch.Tensor):
        attn_out, gate = ctx.saved_tensors
        B, S, H, D = attn_out.shape
        da = torch.empty_like(attn_out)
        dg = torch.empty_like(gate)
        block_d = triton.next_power_of_2(D)
        _attn_gate_mul_sigmoid_bwd_kernel[(B * S, H)](
            dy,
            attn_out,
            gate,
            da,
            dg,
            *dy.stride(),
            *attn_out.stride(),
            *gate.stride(),
            *da.stride(),
            *dg.stride(),
            S,
            H,
            D=D,
            BLOCK_D=block_d,
            num_warps=4,
        )
        return da, dg


def fused_attn_gate_mul_sigmoid(attn_out: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """Computes ``attn_out.reshape(B, S, -1) * torch.sigmoid(gate)`` without forcing a contiguous copy of ``attn_out``."""
    if _use_triton(attn_out) and attn_out.ndim == 4 and gate.ndim == 3 and attn_out.shape[-1] <= 512:
        return _FusedAttnGateMulSigmoidFn.apply(attn_out, gate)
    return attn_out.reshape(*attn_out.shape[:2], -1).contiguous() * torch.sigmoid(gate)



class _FusedCenteredRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        orig_shape = x.shape
        H = orig_shape[-1]
        x2d = x.reshape(-1, H).contiguous()
        N = x2d.shape[0]
        block_h = triton.next_power_of_2(H)
        num_warps = 8 if block_h >= 4096 else 4
        out2d = torch.empty_like(x2d)
        r = torch.empty((N,), device=x.device, dtype=torch.float32)
        _centered_rmsnorm_fwd_kernel[(N,)](
            x2d,
            weight,
            out2d,
            r,
            x2d.stride(0),
            out2d.stride(0),
            H,
            eps,
            BLOCK_H=block_h,
            num_warps=num_warps,
        )
        ctx.orig_shape = orig_shape
        ctx.block_h = block_h
        ctx.num_warps = num_warps
        ctx.save_for_backward(x2d, weight, r)
        return out2d.view(orig_shape)

    @staticmethod
    def backward(ctx: Any, dy: torch.Tensor):
        x2d, weight, r = ctx.saved_tensors
        orig_shape = ctx.orig_shape
        H = orig_shape[-1]
        dy2d = dy.reshape(-1, H).contiguous()
        N = x2d.shape[0]
        compute_dw = bool(ctx.needs_input_grad[1])
        if not compute_dw:
            num_progs = N
        else:
            sm_count = torch.cuda.get_device_properties(x2d.device).multi_processor_count
            num_progs = min(N, max(sm_count * 2, 64))
        dx2d = torch.empty_like(x2d)
        dw_part = torch.empty((num_progs, H), device=x2d.device, dtype=torch.float32) if compute_dw else r
        _centered_rmsnorm_bwd_kernel[(num_progs,)](
            dy2d,
            x2d,
            weight,
            r,
            dx2d,
            dw_part,
            dy2d.stride(0),
            x2d.stride(0),
            dx2d.stride(0),
            N,
            H,
            COMPUTE_DW=compute_dw,
            BLOCK_H=ctx.block_h,
            num_warps=ctx.num_warps,
        )
        dw = dw_part.sum(dim=0).to(weight.dtype) if compute_dw else None
        return dx2d.view(orig_shape), dw, None


def fused_centered_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Computes ``(x.float() * rsqrt(mean(x.float()^2) + eps) * (1 + weight.float())).to(x.dtype)``."""
    if _use_triton(x) and x.shape[-1] <= 16384:
        return _FusedCenteredRMSNormFn.apply(x, weight, float(eps))
    return _centered_rmsnorm_eager(x, weight, eps)


class _FusedSiLUMulFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        g_c = gate.contiguous()
        u_c = up.contiguous()
        out = torch.empty_like(g_c)
        numel = g_c.numel()
        if numel > 0:
            block = 1024
            grid = ((numel + block - 1) // block,)
            _silu_mul_fwd_kernel[grid](g_c, u_c, out, numel, BLOCK=block, num_warps=8)
        ctx.save_for_backward(g_c, u_c)
        return out

    @staticmethod
    def backward(ctx: Any, dy: torch.Tensor):
        g_c, u_c = ctx.saved_tensors
        dy_c = dy.contiguous()
        dg = torch.empty_like(g_c)
        du = torch.empty_like(u_c)
        numel = g_c.numel()
        if numel > 0:
            block = 1024
            grid = ((numel + block - 1) // block,)
            _silu_mul_bwd_kernel[grid](dy_c, g_c, u_c, dg, du, numel, BLOCK=block, num_warps=8)
        return dg, du


def fused_silu_mul(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Fused 1D Triton ``F.silu(gate) * up`` with exact fp32 sigmoid math and zero intermediate tensor."""
    if _use_triton(gate) and gate.shape == up.shape and gate.dtype == up.dtype:
        return _FusedSiLUMulFn.apply(gate, up)
    return torch.nn.functional.silu(gate) * up


if _HAS_TRITON:
    @triton.jit
    def _packed_silu_mul_fwd_kernel(
        gu_ptr,
        out_ptr,
        stride_gu_row,
        stride_out_row,
        inter_dim: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0)
        blk = tl.program_id(1)
        cols = blk * BLOCK + tl.arange(0, BLOCK)
        mask = cols < inter_dim
        base = row * stride_gu_row
        g = tl.load(gu_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(gu_ptr + base + inter_dim + cols, mask=mask, other=0.0).to(tl.float32)
        s = tl.sigmoid(g)
        y = g * s * u
        tl.store(out_ptr + row * stride_out_row + cols, y, mask=mask)

    @triton.jit
    def _packed_silu_mul_bwd_kernel(
        dy_ptr,
        gu_ptr,
        dgu_ptr,
        stride_dy_row,
        stride_gu_row,
        stride_dgu_row,
        inter_dim: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0)
        blk = tl.program_id(1)
        cols = blk * BLOCK + tl.arange(0, BLOCK)
        mask = cols < inter_dim
        g_base = row * stride_gu_row
        dy = tl.load(dy_ptr + row * stride_dy_row + cols, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(gu_ptr + g_base + cols, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(gu_ptr + g_base + inter_dim + cols, mask=mask, other=0.0).to(tl.float32)
        s = tl.sigmoid(g)
        gs = g * s
        dg = dy * u * (s * (1.0 + g * (1.0 - s)))
        du = dy * gs
        d_base = row * stride_dgu_row
        tl.store(dgu_ptr + d_base + cols, dg, mask=mask)
        tl.store(dgu_ptr + d_base + inter_dim + cols, du, mask=mask)


class _FusedPackedSiLUMulFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, gu: torch.Tensor) -> torch.Tensor:
        orig_shape = gu.shape[:-1]
        two_i = gu.shape[-1]
        inter_dim = two_i // 2
        gu2d = gu.reshape(-1, two_i)
        if not gu2d.is_contiguous():
            gu2d = gu2d.contiguous()
        M = gu2d.shape[0]
        out2d = torch.empty((M, inter_dim), device=gu.device, dtype=gu.dtype)
        if M > 0 and inter_dim > 0:
            block = 1024
            grid = (M, (inter_dim + block - 1) // block)
            _packed_silu_mul_fwd_kernel[grid](
                gu2d, out2d, gu2d.stride(0), out2d.stride(0), inter_dim=inter_dim, BLOCK=block, num_warps=8
            )
        ctx.save_for_backward(gu2d)
        ctx.orig_shape = orig_shape
        ctx.inter_dim = inter_dim
        return out2d.view(*orig_shape, inter_dim)

    @staticmethod
    def backward(ctx: Any, dy: torch.Tensor):
        (gu2d,) = ctx.saved_tensors
        inter_dim = ctx.inter_dim
        dy2d = dy.reshape(-1, inter_dim)
        if not dy2d.is_contiguous():
            dy2d = dy2d.contiguous()
        M = gu2d.shape[0]
        dgu2d = torch.empty_like(gu2d)
        if M > 0 and inter_dim > 0:
            block = 1024
            grid = (M, (inter_dim + block - 1) // block)
            _packed_silu_mul_bwd_kernel[grid](
                dy2d, gu2d, dgu2d, dy2d.stride(0), gu2d.stride(0), dgu2d.stride(0), inter_dim=inter_dim, BLOCK=block, num_warps=8
            )
        return dgu2d.view(*ctx.orig_shape, 2 * inter_dim)


def fused_packed_silu_mul(gu: torch.Tensor) -> torch.Tensor:
    """Zero-copy Triton ``F.silu(gu[..., :inter_dim]) * gu[..., inter_dim:]`` on contiguous packed ``[gate; up]`` projection output."""
    if _use_triton(gu) and gu.shape[-1] % 2 == 0:
        return _FusedPackedSiLUMulFn.apply(gu)
    g, u = gu.chunk(2, dim=-1)
    return torch.nn.functional.silu(g) * u


class _FrozenPackedMLPReplayFn(torch.autograd.Function):
    """Single-autograd-node frozen packed SwiGLU MLP with W_gu-only replay in backward.
    Saves only (x, w_gu, w_down) instead of [M, 2*inter_dim] gate_up (7x smaller activation footprint),
    skipping W_down recompute, z recompute, and torch.utils.checkpoint overhead."""

    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, w_gu: torch.Tensor, w_down: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape[:-1]
        x2d = x.reshape(-1, x.shape[-1])
        gu2d = torch.nn.functional.linear(x2d, w_gu)
        two_i = gu2d.shape[-1]
        inter_dim = two_i // 2
        if not gu2d.is_contiguous():
            gu2d = gu2d.contiguous()
        M = gu2d.shape[0]
        if _use_triton(gu2d) and two_i % 2 == 0:
            z2d = torch.empty((M, inter_dim), device=gu2d.device, dtype=gu2d.dtype)
            if M > 0 and inter_dim > 0:
                block = 1024
                grid = (M, (inter_dim + block - 1) // block)
                _packed_silu_mul_fwd_kernel[grid](
                    gu2d, z2d, gu2d.stride(0), z2d.stride(0), inter_dim=inter_dim, BLOCK=block, num_warps=8
                )
        else:
            g, u = gu2d.chunk(2, dim=-1)
            z2d = torch.nn.functional.silu(g) * u
        y2d = torch.nn.functional.linear(z2d, w_down)
        ctx.save_for_backward(x, w_gu, w_down)
        ctx.orig_shape = orig_shape
        return y2d.view(*orig_shape, w_down.shape[0])

    @staticmethod
    def backward(ctx: Any, dy: torch.Tensor):
        if not ctx.needs_input_grad[0]:
            return None, None, None
        x, w_gu, w_down = ctx.saved_tensors
        x2d = x.reshape(-1, x.shape[-1])
        dy2d = dy.reshape(-1, dy.shape[-1])
        gu2d = torch.nn.functional.linear(x2d, w_gu)
        if not gu2d.is_contiguous():
            gu2d = gu2d.contiguous()
        dz2d = dy2d @ w_down
        if not dz2d.is_contiguous():
            dz2d = dz2d.contiguous()
        two_i = gu2d.shape[-1]
        inter_dim = two_i // 2
        M = gu2d.shape[0]
        if _use_triton(gu2d) and two_i % 2 == 0:
            dgu2d = torch.empty_like(gu2d)
            if M > 0 and inter_dim > 0:
                block = 1024
                grid = (M, (inter_dim + block - 1) // block)
                _packed_silu_mul_bwd_kernel[grid](
                    dz2d, gu2d, dgu2d, dz2d.stride(0), gu2d.stride(0), dgu2d.stride(0), inter_dim=inter_dim, BLOCK=block, num_warps=8
                )
        else:
            gu_req = gu2d.detach().requires_grad_(True)
            with torch.enable_grad():
                g, u = gu_req.chunk(2, dim=-1)
                z = torch.nn.functional.silu(g) * u
                (dgu2d,) = torch.autograd.grad(z, gu_req, dz2d)
        dx2d = dgu2d @ w_gu
        return dx2d.view(*ctx.orig_shape, x.shape[-1]), None, None


def fused_frozen_packed_mlp_replay(x: torch.Tensor, w_gu: torch.Tensor, w_down: torch.Tensor) -> torch.Tensor:
    """Exact frozen packed SwiGLU MLP with W_gu-only backward replay (no W_down or z recompute)."""
    return _FrozenPackedMLPReplayFn.apply(x, w_gu, w_down)
