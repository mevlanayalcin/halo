"""Fused Triton kernels for dense Qwen3 decoder layers (``Qwen3-4B`` and ``qwen3`` family):

1. ``fused_qwen3_qk_norm_rope``: fuses Qwen3 per-head RMSNorm (with learnable ``q_norm.weight`` and
   ``k_norm.weight``) + NeoX half-split RoPE + zero-copy ``[B, S, H, D] -> [B, H, S, D]`` layout
   into a single forward and single backward Triton kernel with constexpr stride-1 vectorization,
   token-outer cos/sin reuse across all Q+K heads, and deterministic grid-reduced ``dq_w``/``dk_w``.
2. ``fused_qwen3_res_add_rmsnorm``: fuses ``mid = residual + sub_out`` and ``norm = rmsnorm(mid, w, eps)``
   into a single forward and single backward Triton kernel with shared ``d_residual = d_sub_out``.
"""

from __future__ import annotations

import os
from typing import Any

import torch

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None
    tl = None
    _HAS_TRITON = False


def _env_flag(name: str, default: bool) -> bool:
    v = os.environ.get(name)
    if v is None:
        return default
    return v.strip().lower() not in ("0", "false", "no", "off")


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
        ski_b,
        ski_s,
        ski_h,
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
        eps,
    ):
        # One CTA per token: loads cos/sin ONCE and sweeps all Hq + Hkv heads with constexpr stride-1 vectorization.
        pid_bs = tl.program_id(0)
        b = pid_bs // S
        s = pid_bs - b * S

        offs0 = tl.arange(0, BLOCK_HALF)
        offs1 = offs0 + HALF_D
        mask = offs0 < HALF_D

        c_base = cos_ptr + tl.cast(b, tl.int64) * scos_b + tl.cast(s, tl.int64) * scos_s
        s_base = sin_ptr + tl.cast(b, tl.int64) * ssin_b + tl.cast(s, tl.int64) * ssin_s
        c0 = tl.load(c_base + offs0, mask=mask, other=1.0).to(tl.float32)
        c1 = tl.load(c_base + offs1, mask=mask, other=1.0).to(tl.float32)
        s0 = tl.load(s_base + offs0, mask=mask, other=0.0).to(tl.float32)
        s1 = tl.load(s_base + offs1, mask=mask, other=0.0).to(tl.float32)

        qw0 = tl.load(qw_ptr + offs0, mask=mask, other=0.0).to(tl.float32)
        qw1 = tl.load(qw_ptr + offs1, mask=mask, other=0.0).to(tl.float32)

        H_tot: tl.constexpr = Hq + Hkv
        rstd_tok = rstd_ptr + tl.cast(pid_bs, tl.int64) * H_tot
        qi_tok = q_in_ptr + tl.cast(b, tl.int64) * sqi_b + tl.cast(s, tl.int64) * sqi_s
        qo_tok = q_out_ptr + tl.cast(b, tl.int64) * sqo_b + tl.cast(s, tl.int64) * sqo_s

        for h in range(Hq):
            base_in = qi_tok + tl.cast(h, tl.int64) * sqi_h
            x0 = tl.load(base_in + offs0, mask=mask, other=0.0).to(tl.float32)
            x1 = tl.load(base_in + offs1, mask=mask, other=0.0).to(tl.float32)

            ss = tl.sum(x0 * x0 + x1 * x1, axis=0)
            rstd = tl.math.rsqrt(ss / D + eps)
            tl.store(rstd_tok + h, rstd)

            # Exact Qwen3RMSNorm Llama casting: (x * rstd).to(input_dtype) * weight
            y0 = (x0 * rstd).to(q_in_ptr.dtype.element_ty).to(tl.float32) * qw0
            y1 = (x1 * rstd).to(q_in_ptr.dtype.element_ty).to(tl.float32) * qw1

            base_out = qo_tok + tl.cast(h, tl.int64) * sqo_h
            tl.store(base_out + offs0, y0 * c0 - y1 * s0, mask=mask)
            tl.store(base_out + offs1, y1 * c1 + y0 * s1, mask=mask)

        kw0 = tl.load(kw_ptr + offs0, mask=mask, other=0.0).to(tl.float32)
        kw1 = tl.load(kw_ptr + offs1, mask=mask, other=0.0).to(tl.float32)
        ki_tok = k_in_ptr + tl.cast(b, tl.int64) * ski_b + tl.cast(s, tl.int64) * ski_s
        ko_tok = k_out_ptr + tl.cast(b, tl.int64) * sko_b + tl.cast(s, tl.int64) * sko_s

        for h in range(Hkv):
            base_in = ki_tok + tl.cast(h, tl.int64) * ski_h
            x0 = tl.load(base_in + offs0, mask=mask, other=0.0).to(tl.float32)
            x1 = tl.load(base_in + offs1, mask=mask, other=0.0).to(tl.float32)

            ss = tl.sum(x0 * x0 + x1 * x1, axis=0)
            rstd = tl.math.rsqrt(ss / D + eps)
            tl.store(rstd_tok + Hq + h, rstd)

            y0 = (x0 * rstd).to(k_in_ptr.dtype.element_ty).to(tl.float32) * kw0
            y1 = (x1 * rstd).to(k_in_ptr.dtype.element_ty).to(tl.float32) * kw1

            base_out = ko_tok + tl.cast(h, tl.int64) * sko_h
            tl.store(base_out + offs0, y0 * c0 - y1 * s0, mask=mask)
            tl.store(base_out + offs1, y1 * c1 + y0 * s1, mask=mask)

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
        sdko_b,
        sdko_h,
        sdko_s,
        sqi_b,
        sqi_s,
        sqi_h,
        ski_b,
        ski_s,
        ski_h,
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
        N_BS,
        S,
        NUM_PROGS,
        Hq: tl.constexpr,
        Hkv: tl.constexpr,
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

        H_tot: tl.constexpr = Hq + Hkv

        # Token-outer loop: load cos/sin ONCE per token (40x fewer loads) + unbranched Q/K sweeps + constexpr stride-1.
        for pid_bs in range(pid, N_BS, NUM_PROGS):
            b = pid_bs // S
            s = pid_bs - b * S
            b64 = tl.cast(b, tl.int64)
            s64 = tl.cast(s, tl.int64)

            c_base = cos_ptr + b64 * scos_b + s64 * scos_s
            s_base = sin_ptr + b64 * ssin_b + s64 * ssin_s
            c0 = tl.load(c_base + offs0, mask=mask, other=1.0).to(tl.float32)
            c1 = tl.load(c_base + offs1, mask=mask, other=1.0).to(tl.float32)
            s0 = tl.load(s_base + offs0, mask=mask, other=0.0).to(tl.float32)
            s1 = tl.load(s_base + offs1, mask=mask, other=0.0).to(tl.float32)

            rstd_tok = rstd_ptr + tl.cast(pid_bs, tl.int64) * H_tot
            dqo_tok = dq_out_ptr + b64 * sdqo_b + s64 * sdqo_s
            qi_tok = q_in_ptr + b64 * sqi_b + s64 * sqi_s
            dqi_tok = dq_in_ptr + b64 * sdqi_b + s64 * sdqi_s

            for h in range(Hq):
                h64 = tl.cast(h, tl.int64)
                rstd = tl.load(rstd_tok + h)
                bo = dqo_tok + h64 * sdqo_h
                do0 = tl.load(bo + offs0, mask=mask, other=0.0).to(tl.float32)
                do1 = tl.load(bo + offs1, mask=mask, other=0.0).to(tl.float32)
                bi = qi_tok + h64 * sqi_h
                x0 = tl.load(bi + offs0, mask=mask, other=0.0).to(tl.float32)
                x1 = tl.load(bi + offs1, mask=mask, other=0.0).to(tl.float32)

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
                bdi = dqi_tok + h64 * sdqi_h
                tl.store(bdi + offs0, rstd * (m0 - xn0 * dot), mask=mask)
                tl.store(bdi + offs1, rstd * (m1 - xn1 * dot), mask=mask)

            dko_tok = dk_out_ptr + b64 * sdko_b + s64 * sdko_s
            ki_tok = k_in_ptr + b64 * ski_b + s64 * ski_s
            dki_tok = dk_in_ptr + b64 * sdki_b + s64 * sdki_s

            for h in range(Hkv):
                h64 = tl.cast(h, tl.int64)
                rstd = tl.load(rstd_tok + Hq + h)
                bo = dko_tok + h64 * sdko_h
                do0 = tl.load(bo + offs0, mask=mask, other=0.0).to(tl.float32)
                do1 = tl.load(bo + offs1, mask=mask, other=0.0).to(tl.float32)
                bi = ki_tok + h64 * ski_h
                x0 = tl.load(bi + offs0, mask=mask, other=0.0).to(tl.float32)
                x1 = tl.load(bi + offs1, mask=mask, other=0.0).to(tl.float32)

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
                bdi = dki_tok + h64 * sdki_h
                tl.store(bdi + offs0, rstd * (m0 - xn0 * dot), mask=mask)
                tl.store(bdi + offs1, rstd * (m1 - xn1 * dot), mask=mask)

        if COMPUTE_DQW:
            tl.store(dqw_part_ptr + tl.cast(pid, tl.int64) * D + offs0, acc_dqw0, mask=mask)
            tl.store(dqw_part_ptr + tl.cast(pid, tl.int64) * D + offs1, acc_dqw1, mask=mask)
        if COMPUTE_DKW:
            tl.store(dkw_part_ptr + tl.cast(pid, tl.int64) * D + offs0, acc_dkw0, mask=mask)
            tl.store(dkw_part_ptr + tl.cast(pid, tl.int64) * D + offs1, acc_dkw1, mask=mask)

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
        row64 = tl.cast(row, tl.int64)
        offs = tl.arange(0, BLOCK_H)
        mask = offs < H

        r = tl.load(res_ptr + row64 * s_res + offs, mask=mask, other=0.0)
        u = tl.load(sub_ptr + row64 * s_sub + offs, mask=mask, other=0.0)
        mid = r + u
        tl.store(mid_ptr + row64 * s_mid + offs, mid, mask=mask)

        mf = mid.to(tl.float32)
        ss = tl.sum(mf * mf, axis=0)
        rstd = tl.math.rsqrt(ss / H + eps)
        tl.store(rstd_ptr + row64, rstd)

        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        # Exact Qwen3RMSNorm Llama casting: (mid * rstd).to(input_dtype) * weight
        out = (mf * rstd).to(res_ptr.dtype.element_ty).to(tl.float32) * w
        tl.store(out_ptr + row64 * s_out + offs, out, mask=mask)

    @triton.jit
    def _qwen3_res_add_rmsnorm_bwd_kernel(
        dmid_ptr,
        dout_ptr,
        mid_ptr,
        w_ptr,
        rstd_ptr,
        dx_ptr,
        dw_part_ptr,
        s_dm,
        s_do,
        s_m,
        s_dx,
        N,
        H,
        NUM_PROGS,
        BLOCK_H: tl.constexpr,
        HAS_DMID: tl.constexpr,
        COMPUTE_DW: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = tl.arange(0, BLOCK_H)
        mask = offs < H

        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        acc_dw = tl.zeros((BLOCK_H,), dtype=tl.float32)

        for row in range(pid, N, NUM_PROGS):
            row64 = tl.cast(row, tl.int64)
            do = tl.load(dout_ptr + row64 * s_do + offs, mask=mask, other=0.0).to(tl.float32)
            m = tl.load(mid_ptr + row64 * s_m + offs, mask=mask, other=0.0).to(tl.float32)
            rstd = tl.load(rstd_ptr + row64)

            xn = m * rstd
            if COMPUTE_DW:
                acc_dw += do * xn

            mw = do * w
            dot = tl.sum(mw * xn, axis=0) / H
            dx = rstd * (mw - xn * dot)
            if HAS_DMID:
                dm = tl.load(dmid_ptr + row64 * s_dm + offs, mask=mask, other=0.0).to(tl.float32)
                dx = dx + dm
            tl.store(dx_ptr + row64 * s_dx + offs, dx, mask=mask)

        if COMPUTE_DW:
            tl.store(dw_part_ptr + tl.cast(pid, tl.int64) * H + offs, acc_dw, mask=mask)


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
        if q_in.stride(-1) != 1:
            q_in = q_in.contiguous()
        if k_in.stride(-1) != 1:
            k_in = k_in.contiguous()
        if cos.stride(-1) != 1:
            cos = cos.contiguous()
        if sin.stride(-1) != 1:
            sin = sin.contiguous()

        B, S, Hq, D = q_in.shape
        Hkv = k_in.shape[2]
        half_d = D // 2
        block_half = triton.next_power_of_2(half_d)
        num_warps = 2 if block_half <= 64 else 4

        q_out = torch.empty((B, Hq, S, D), device=q_in.device, dtype=q_in.dtype)
        k_out = torch.empty((B, Hkv, S, D), device=k_in.device, dtype=k_in.dtype)
        rstd = torch.empty((B * S, Hq + Hkv), device=q_in.device, dtype=torch.float32)

        if cos.ndim == 2:
            scos = (0, cos.stride(0))
            ssin = (0, sin.stride(0))
        else:
            scos = (0 if cos.shape[0] == 1 else cos.stride(0), cos.stride(1))
            ssin = (0 if sin.shape[0] == 1 else sin.stride(0), sin.stride(1))

        _qwen3_qk_norm_rope_fwd_kernel[(B * S,)](
            q_in,
            k_in,
            q_w,
            k_w,
            cos,
            sin,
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
            eps=eps,
            num_warps=num_warps,
        )
        ctx.save_for_backward(q_in, k_in, q_w, k_w, cos, sin, rstd)
        return q_out, k_out

    @staticmethod
    def backward(ctx: Any, dq_out: torch.Tensor, dk_out: torch.Tensor):
        q_in, k_in, q_w, k_w, cos, sin, rstd = ctx.saved_tensors
        if dq_out.stride(-1) != 1:
            dq_out = dq_out.contiguous()
        if dk_out.stride(-1) != 1:
            dk_out = dk_out.contiguous()

        B, S, Hq, D = q_in.shape
        Hkv = k_in.shape[2]
        half_d = D // 2
        block_half = triton.next_power_of_2(half_d)
        num_warps = 2 if block_half <= 64 else 4

        dq_in = torch.empty_like(q_in)
        dk_in = torch.empty_like(k_in)

        if cos.ndim == 2:
            scos = (0, cos.stride(0))
            ssin = (0, sin.stride(0))
        else:
            scos = (0 if cos.shape[0] == 1 else cos.stride(0), cos.stride(1))
            ssin = (0 if sin.shape[0] == 1 else sin.stride(0), sin.stride(1))

        sm_count = torch.cuda.get_device_properties(q_in.device).multi_processor_count
        n_bs = B * S
        num_progs = min(n_bs, max(sm_count * 4, 128))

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
            n_bs,
            S,
            num_progs,
            Hq=Hq,
            Hkv=Hkv,
            D=D,
            HALF_D=half_d,
            BLOCK_HALF=block_half,
            COMPUTE_DQW=compute_dqw,
            COMPUTE_DKW=compute_dkw,
            num_warps=num_warps,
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
        return mid2d.view(orig_shape), out2d.view(orig_shape)

    @staticmethod
    def backward(ctx: Any, d_mid: torch.Tensor | None, d_out: torch.Tensor | None):
        mid2d, weight, rstd = ctx.saved_tensors
        orig_shape = ctx.orig_shape
        N, H = mid2d.shape
        block_h = triton.next_power_of_2(H)
        num_warps = 8 if block_h >= 4096 else 4

        if d_out is None:
            if d_mid is None:
                return None, None, None, None
            dm = d_mid.contiguous()
            return (
                dm if ctx.needs_input_grad[0] else None,
                dm if ctx.needs_input_grad[1] else None,
                None,
                None,
            )

        do2d = d_out.reshape(-1, H).contiguous()
        has_dmid = d_mid is not None
        dm2d = d_mid.reshape(-1, H).contiguous() if has_dmid else do2d
        dx2d = torch.empty_like(mid2d)

        sm_count = torch.cuda.get_device_properties(mid2d.device).multi_processor_count
        num_progs = min(N, max(sm_count * 4, 128))
        compute_dw = bool(ctx.needs_input_grad[2])
        dw_part = torch.empty((num_progs, H), device=mid2d.device, dtype=torch.float32) if compute_dw else rstd

        _qwen3_res_add_rmsnorm_bwd_kernel[(num_progs,)](
            dm2d,
            do2d,
            mid2d,
            weight,
            rstd,
            dx2d,
            dw_part,
            dm2d.stride(0),
            do2d.stride(0),
            mid2d.stride(0),
            dx2d.stride(0),
            N,
            H,
            num_progs,
            BLOCK_H=block_h,
            HAS_DMID=has_dmid,
            COMPUTE_DW=compute_dw,
            num_warps=num_warps,
        )
        dx = dx2d.view(orig_shape)
        dw = dw_part.sum(dim=0).to(weight.dtype) if compute_dw else None
        return (
            dx if ctx.needs_input_grad[0] else None,
            dx if ctx.needs_input_grad[1] else None,
            dw,
            None,
        )


def fused_qwen3_qk_norm_rope(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    q_w: torch.Tensor,
    k_w: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _FusedQwen3QKNormRopeFn.apply(q_in, k_in, q_w, k_w, cos, sin, eps)


def fused_qwen3_res_add_rmsnorm(
    residual: torch.Tensor,
    sub_out: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _FusedQwen3ResAddRMSNormFn.apply(residual, sub_out, weight, eps)


def qwen3_packed_fullft_gu_enabled() -> bool:
    return _HAS_TRITON and _env_flag("HALO_QWEN3_PACKED_FULLFT_GU", True)


def qwen3_packed_fullft_qkv_enabled() -> bool:
    return _HAS_TRITON and _env_flag("HALO_QWEN3_PACKED_FULLFT_QKV", False)


if _HAS_TRITON:

    @triton.jit
    def _qwen3_packed_silu_mul_fwd_kernel(
        gu_ptr,
        out_ptr,
        stride_gu,
        stride_out,
        inter_dim,
        BLOCK_I: tl.constexpr,
    ):
        row = tl.program_id(0)
        col_blk = tl.program_id(1)
        row64 = tl.cast(row, tl.int64)
        offs = col_blk * BLOCK_I + tl.arange(0, BLOCK_I)
        mask = offs < inter_dim
        g = tl.load(gu_ptr + row64 * stride_gu + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(gu_ptr + row64 * stride_gu + inter_dim + offs, mask=mask, other=0.0).to(tl.float32)
        sig = tl.sigmoid(g)
        out = (g * sig) * u
        tl.store(out_ptr + row64 * stride_out + offs, out.to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _qwen3_packed_silu_mul_bwd_kernel(
        dout_ptr,
        gu_ptr,
        dgu_ptr,
        stride_do,
        stride_gu,
        stride_dgu,
        inter_dim,
        BLOCK_I: tl.constexpr,
    ):
        row = tl.program_id(0)
        col_blk = tl.program_id(1)
        row64 = tl.cast(row, tl.int64)
        offs = col_blk * BLOCK_I + tl.arange(0, BLOCK_I)
        mask = offs < inter_dim
        do = tl.load(dout_ptr + row64 * stride_do + offs, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(gu_ptr + row64 * stride_gu + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(gu_ptr + row64 * stride_gu + inter_dim + offs, mask=mask, other=0.0).to(tl.float32)
        sig = tl.sigmoid(g)
        silu_g = g * sig
        du = do * silu_g
        dg = do * u * (sig + silu_g * (1.0 - sig))
        tl.store(dgu_ptr + row64 * stride_dgu + offs, dg.to(dgu_ptr.dtype.element_ty), mask=mask)
        tl.store(dgu_ptr + row64 * stride_dgu + inter_dim + offs, du.to(dgu_ptr.dtype.element_ty), mask=mask)


class _PackedFullFTGateUpSwiGLUFn(torch.autograd.Function):
    """Single-autograd packed [W_gate; W_up] + SwiGLU for full fine-tune.
    ``w_gu`` shares backing storage with contiguous slices ``w_gate = w_gu[:inter_dim]`` and ``w_up = w_gu[inter_dim:]``,
    so in-place optimizer updates to ``w_gate``/``w_up`` update ``w_gu`` with zero copies."""

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        w_gate: torch.Tensor,
        w_up: torch.Tensor,
        w_gu: torch.Tensor,
    ) -> torch.Tensor:
        orig_shape = x.shape
        H = orig_shape[-1]
        inter_dim = w_gate.shape[0]
        x2d = x.reshape(-1, H)
        if not x2d.is_contiguous():
            x2d = x2d.contiguous()
        M = x2d.shape[0]
        gu = torch.mm(x2d, w_gu.t())
        out = torch.empty((M, inter_dim), device=x.device, dtype=x.dtype)
        block_i = 1024
        grid = (M, triton.cdiv(inter_dim, block_i))
        _qwen3_packed_silu_mul_fwd_kernel[grid](
            gu, out, gu.stride(0), out.stride(0), inter_dim, BLOCK_I=block_i, num_warps=4
        )
        ctx.save_for_backward(x2d, gu, w_gu)
        ctx.orig_shape = orig_shape
        ctx.inter_dim = inter_dim
        return out.view(*orig_shape[:-1], inter_dim)

    @staticmethod
    def backward(ctx: Any, dout: torch.Tensor):
        x2d, gu, w_gu = ctx.saved_tensors
        orig_shape = ctx.orig_shape
        inter_dim = ctx.inter_dim
        M = x2d.shape[0]
        do2d = dout.reshape(M, inter_dim)
        if not do2d.is_contiguous():
            do2d = do2d.contiguous()
        dgu = torch.empty_like(gu)
        block_i = 1024
        grid = (M, triton.cdiv(inter_dim, block_i))
        _qwen3_packed_silu_mul_bwd_kernel[grid](
            do2d, gu, dgu, do2d.stride(0), gu.stride(0), dgu.stride(0), inter_dim, BLOCK_I=block_i, num_warps=4
        )
        dx = torch.mm(dgu, w_gu).view(orig_shape) if ctx.needs_input_grad[0] else None
        if ctx.needs_input_grad[1] or ctx.needs_input_grad[2]:
            dw_gu = torch.mm(dgu.t(), x2d)
            dw_g = dw_gu[:inter_dim] if ctx.needs_input_grad[1] else None
            dw_u = dw_gu[inter_dim:] if ctx.needs_input_grad[2] else None
        else:
            dw_g = dw_u = None
        return dx, dw_g, dw_u, None


class _PackedFullFTQKVFn(torch.autograd.Function):
    """Single-autograd packed [W_q; W_k; W_v] projection for full fine-tune.
    ``w_qkv`` shares backing storage with contiguous slices ``w_q``, ``w_k``, ``w_v``."""

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        w_q: torch.Tensor,
        w_k: torch.Tensor,
        w_v: torch.Tensor,
        w_qkv: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        orig_shape = x.shape
        H = orig_shape[-1]
        dq, dk, dv = w_q.shape[0], w_k.shape[0], w_v.shape[0]
        x2d = x.reshape(-1, H)
        if not x2d.is_contiguous():
            x2d = x2d.contiguous()
        qkv = torch.mm(x2d, w_qkv.t())
        q_out, k_out, v_out = qkv.split((dq, dk, dv), dim=-1)
        prefix = orig_shape[:-1]
        ctx.save_for_backward(x2d, w_qkv)
        ctx.orig_shape = orig_shape
        ctx.dims = (dq, dk, dv)
        return q_out.view(*prefix, dq), k_out.view(*prefix, dk), v_out.view(*prefix, dv)

    @staticmethod
    def backward(ctx: Any, gq: torch.Tensor, gk: torch.Tensor, gv: torch.Tensor):
        x2d, w_qkv = ctx.saved_tensors
        orig_shape = ctx.orig_shape
        dq, dk, dv = ctx.dims
        M = x2d.shape[0]
        gqkv = torch.cat((gq.reshape(M, dq), gk.reshape(M, dk), gv.reshape(M, dv)), dim=-1)
        dx = torch.mm(gqkv, w_qkv).view(orig_shape) if ctx.needs_input_grad[0] else None
        if ctx.needs_input_grad[1] or ctx.needs_input_grad[2] or ctx.needs_input_grad[3]:
            dw_qkv = torch.mm(gqkv.t(), x2d)
            dw_q = dw_qkv[:dq] if ctx.needs_input_grad[1] else None
            dw_k = dw_qkv[dq : dq + dk] if ctx.needs_input_grad[2] else None
            dw_v = dw_qkv[dq + dk :] if ctx.needs_input_grad[3] else None
        else:
            dw_q = dw_k = dw_v = None
        return dx, dw_q, dw_k, dw_v, None


def fused_packed_fullft_gate_up_swiglu(
    x: torch.Tensor, w_gate: torch.Tensor, w_up: torch.Tensor, w_gu: torch.Tensor
) -> torch.Tensor:
    return _PackedFullFTGateUpSwiGLUFn.apply(x, w_gate, w_up, w_gu)


def fused_packed_fullft_qkv(
    x: torch.Tensor, w_q: torch.Tensor, w_k: torch.Tensor, w_v: torch.Tensor, w_qkv: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return _PackedFullFTQKVFn.apply(x, w_q, w_k, w_v, w_qkv)
