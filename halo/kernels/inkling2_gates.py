"""Fused Triton kernels for Inkling-2 & Inkling-2-Mini gating paths:

1. ``fused_dual_unweighted_rmsnorm_cat``: computes
   ``torch.cat([unweighted_rmsnorm(h, eps), unweighted_rmsnorm(msg, eps)], dim=-1).to(out_dtype)``
   in one pass (eliminating 4 fp32 full-hidden intermediates + concat + cast across 36 loop passes).
2. ``fused_tanh_message_gate_blend``: computes
   ``(1 - tanh(forget_logits.float())) * h.float() + tanh(msg_logits.float()) * msg.float()``
   in one pass (eliminating 6 fp32 full-hidden passes + saved tanh activations across 36 loop passes).
3. ``fused_gated_attn_output``: computes ``(attn_out.float() * sigmoid(gate_raw.float())).to(attn_out.dtype)``
   in one pass for ``Inkling2GatedOutputProjection`` and ``Inkling2LoopGatedOutputProjection``.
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



_SM120_GATES_EXT = None
_SM120_GATES_TRIED = False

def _get_sm120_inkling2_gates_ext():
    import os
    global _SM120_GATES_EXT, _SM120_GATES_TRIED
    if _SM120_GATES_TRIED:
        return _SM120_GATES_EXT
    _SM120_GATES_TRIED = True
    if os.environ.get("HALO_SM120_CUDA_GATES", "1") in ("0", "false", "False"):
        return None
    try:
        from pathlib import Path as _P
        from torch.utils.cpp_extension import load as _load_ext
        cu_path = _P(__file__).resolve().parent / "csrc" / "sm120_inkling2_gates.cu"
        if not cu_path.exists():
            return None
        os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "12.0")
        _SM120_GATES_EXT = _load_ext(
            name="sm120_inkling2_gates_v1",
            sources=[str(cu_path)],
            extra_cuda_cflags=["-O3", "--use_fast_math", "-lineinfo", "-arch=sm_120"],
            verbose=False,
        )
    except Exception:
        _SM120_GATES_EXT = None
    return _SM120_GATES_EXT

def inkling2_fused_gates_enabled() -> bool:
    """Enabled by default; set ``HALO_INKLING2_FUSED_GATES=0`` to force stock eager gating."""
    return env_flag("HALO_INKLING2_FUSED_GATES", default=True)


def _use_triton(tensor: torch.Tensor) -> bool:
    return _HAS_TRITON and tensor.is_cuda and inkling2_fused_gates_enabled()


if _HAS_TRITON:

    @triton.jit
    def _dual_rmsnorm_cat_fwd_kernel(
        h_ptr,
        m_ptr,
        out_ptr,
        rh_ptr,
        rm_ptr,
        sh,
        sm,
        so,
        H,
        eps,
        BLOCK_H: tl.constexpr,
    ):
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK_H)
        mask = offs < H

        h = tl.load(h_ptr + row * sh + offs, mask=mask, other=0.0).to(tl.float32)
        m = tl.load(m_ptr + row * sm + offs, mask=mask, other=0.0).to(tl.float32)

        rh = tl.math.rsqrt(tl.sum(h * h, axis=0) / H + eps)
        rm = tl.math.rsqrt(tl.sum(m * m, axis=0) / H + eps)
        tl.store(rh_ptr + row, rh)
        tl.store(rm_ptr + row, rm)

        out_base = row * so
        tl.store(out_ptr + out_base + offs, h * rh, mask=mask)
        tl.store(out_ptr + out_base + H + offs, m * rm, mask=mask)

    @triton.jit
    def _dual_rmsnorm_cat_bwd_kernel(
        dout_ptr,
        h_ptr,
        m_ptr,
        rh_ptr,
        rm_ptr,
        dh_ptr,
        dm_ptr,
        sdo,
        sh,
        sm,
        sdh,
        sdm,
        H,
        BLOCK_H: tl.constexpr,
    ):
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK_H)
        mask = offs < H

        do_base = row * sdo
        doh = tl.load(dout_ptr + do_base + offs, mask=mask, other=0.0).to(tl.float32)
        dom = tl.load(dout_ptr + do_base + H + offs, mask=mask, other=0.0).to(tl.float32)
        h = tl.load(h_ptr + row * sh + offs, mask=mask, other=0.0).to(tl.float32)
        m = tl.load(m_ptr + row * sm + offs, mask=mask, other=0.0).to(tl.float32)
        rh = tl.load(rh_ptr + row).to(tl.float32)
        rm = tl.load(rm_ptr + row).to(tl.float32)

        dot_h = tl.sum(doh * h, axis=0) / H
        dot_m = tl.sum(dom * m, axis=0) / H
        dh = rh * (doh - h * (rh * rh * dot_h))
        dm = rm * (dom - m * (rm * rm * dot_m))
        tl.store(dh_ptr + row * sdh + offs, dh, mask=mask)
        tl.store(dm_ptr + row * sdm + offs, dm, mask=mask)

    @triton.jit
    def _tanh_blend_fwd_kernel(
        h_ptr,
        m_ptr,
        f_ptr,
        g_ptr,
        out_ptr,
        n_elements,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        h = tl.load(h_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        m = tl.load(m_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        f = tl.load(f_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        tf = tl.extra.cuda.libdevice.tanh(f)
        tg = tl.extra.cuda.libdevice.tanh(g)
        y = (1.0 - tf) * h + tg * m
        tl.store(out_ptr + offs, y, mask=mask)

    @triton.jit
    def _tanh_blend_bwd_kernel(
        dy_ptr,
        h_ptr,
        m_ptr,
        f_ptr,
        g_ptr,
        dh_ptr,
        dm_ptr,
        df_ptr,
        dg_ptr,
        n_elements,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        dy = tl.load(dy_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        h = tl.load(h_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        m = tl.load(m_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        f = tl.load(f_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        tf = tl.extra.cuda.libdevice.tanh(f)
        tg = tl.extra.cuda.libdevice.tanh(g)
        tl.store(dh_ptr + offs, dy * (1.0 - tf), mask=mask)
        tl.store(dm_ptr + offs, dy * tg, mask=mask)
        tl.store(df_ptr + offs, -dy * h * (1.0 - tf * tf), mask=mask)
        tl.store(dg_ptr + offs, dy * m * (1.0 - tg * tg), mask=mask)

    @triton.jit
    def _mul_sigmoid_fwd_kernel(a_ptr, g_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        a = tl.load(a_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(out_ptr + offs, a * tl.sigmoid(g), mask=mask)

    @triton.jit
    def _mul_sigmoid_bwd_kernel(dy_ptr, a_ptr, g_ptr, da_ptr, dg_ptr, n_elements, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        dy = tl.load(dy_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        a = tl.load(a_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        s = tl.sigmoid(g)
        tl.store(da_ptr + offs, dy * s, mask=mask)
        tl.store(dg_ptr + offs, dy * a * s * (1.0 - s), mask=mask)


class _DualUnweightedRMSNormCatFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, h: torch.Tensor, m: torch.Tensor, eps: float, out_dtype: torch.dtype) -> torch.Tensor:
        orig_shape = h.shape
        H = orig_shape[-1]
        h2d = h.reshape(-1, H).contiguous()
        m2d = m.reshape(-1, H).contiguous()
        N = h2d.shape[0]
        block_h = triton.next_power_of_2(H)
        num_warps = 8 if block_h >= 4096 else 4

        out2d = torch.empty((N, 2 * H), device=h.device, dtype=out_dtype)
        rh = torch.empty((N,), device=h.device, dtype=torch.float32)
        rm = torch.empty((N,), device=h.device, dtype=torch.float32)
        _dual_rmsnorm_cat_fwd_kernel[(N,)](
            h2d,
            m2d,
            out2d,
            rh,
            rm,
            h2d.stride(0),
            m2d.stride(0),
            out2d.stride(0),
            H,
            eps,
            BLOCK_H=block_h,
            num_warps=num_warps,
        )
        ctx.save_for_backward(h2d, m2d, rh, rm)
        ctx.orig_shape = orig_shape
        ctx.block_h = block_h
        ctx.num_warps = num_warps
        return out2d.view(*orig_shape[:-1], 2 * H)

    @staticmethod
    def backward(ctx: Any, dout: torch.Tensor):
        h2d, m2d, rh, rm = ctx.saved_tensors
        orig_shape = ctx.orig_shape
        H = orig_shape[-1]
        dout2d = dout.reshape(-1, 2 * H).contiguous()
        N = h2d.shape[0]
        dh2d = torch.empty_like(h2d)
        dm2d = torch.empty_like(m2d)
        _dual_rmsnorm_cat_bwd_kernel[(N,)](
            dout2d,
            h2d,
            m2d,
            rh,
            rm,
            dh2d,
            dm2d,
            dout2d.stride(0),
            h2d.stride(0),
            m2d.stride(0),
            dh2d.stride(0),
            dm2d.stride(0),
            H,
            BLOCK_H=ctx.block_h,
            num_warps=ctx.num_warps,
        )
        return dh2d.view(orig_shape), dm2d.view(orig_shape), None, None


class _TanhMessageGateBlendFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, h: torch.Tensor, m: torch.Tensor, f_raw: torch.Tensor, g_raw: torch.Tensor) -> torch.Tensor:
        hc = h.contiguous()
        mc = m.contiguous()
        fc = f_raw.contiguous()
        gc = g_raw.contiguous()
        out = torch.empty(hc.shape, device=hc.device, dtype=torch.float32)
        n = hc.numel()
        block = 1024
        _tanh_blend_fwd_kernel[(triton.cdiv(n, block),)](hc, mc, fc, gc, out, n, BLOCK=block, num_warps=4)
        ctx.save_for_backward(hc, mc, fc, gc)
        return out

    @staticmethod
    def backward(ctx: Any, dy: torch.Tensor):
        hc, mc, fc, gc = ctx.saved_tensors
        dyc = dy.contiguous()
        dh = torch.empty_like(hc)
        dm = torch.empty_like(mc)
        df = torch.empty_like(fc)
        dg = torch.empty_like(gc)
        n = hc.numel()
        block = 1024
        _tanh_blend_bwd_kernel[(triton.cdiv(n, block),)](
            dyc, hc, mc, fc, gc, dh, dm, df, dg, n, BLOCK=block, num_warps=4
        )
        return dh, dm, df, dg


class _MulSigmoidFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, a: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        ac = a.contiguous()
        gc = g.contiguous()
        out = torch.empty_like(ac)
        n = ac.numel()
        block = 1024
        _mul_sigmoid_fwd_kernel[(triton.cdiv(n, block),)](ac, gc, out, n, BLOCK=block, num_warps=4)
        ctx.save_for_backward(ac, gc)
        return out

    @staticmethod
    def backward(ctx: Any, dy: torch.Tensor):
        ac, gc = ctx.saved_tensors
        dyc = dy.contiguous()
        da = torch.empty_like(ac)
        dg = torch.empty_like(gc)
        n = ac.numel()
        block = 1024
        _mul_sigmoid_bwd_kernel[(triton.cdiv(n, block),)](dyc, ac, gc, da, dg, n, BLOCK=block, num_warps=4)
        return da, dg


def fused_dual_unweighted_rmsnorm_cat(
    hidden_states: torch.Tensor, message: torch.Tensor, eps: float, out_dtype: torch.dtype
) -> torch.Tensor:
    if _use_triton(hidden_states) and hidden_states.shape == message.shape and hidden_states.shape[-1] <= 16384:
        return _DualUnweightedRMSNormCatFn.apply(hidden_states, message, float(eps), out_dtype)
    hf, mf = hidden_states.float(), message.float()
    nh = hf * torch.rsqrt(hf.square().mean(-1, keepdim=True) + eps)
    nm = mf * torch.rsqrt(mf.square().mean(-1, keepdim=True) + eps)
    return torch.cat([nh, nm], dim=-1).to(out_dtype)


def fused_tanh_message_gate_blend(
    hidden_states: torch.Tensor, message: torch.Tensor, forget_logits: torch.Tensor, message_logits: torch.Tensor
) -> torch.Tensor:
    if _use_triton(hidden_states) and hidden_states.shape == message.shape == forget_logits.shape == message_logits.shape:
        return _TanhMessageGateBlendFn.apply(hidden_states, message, forget_logits, message_logits)
    return (1.0 - torch.tanh(forget_logits.float())) * hidden_states.float() + torch.tanh(
        message_logits.float()
    ) * message.float()


def fused_gated_attn_output(attn_output: torch.Tensor, gate_logits: torch.Tensor) -> torch.Tensor:
    if _use_triton(attn_output) and attn_output.shape == gate_logits.shape:
        return _MulSigmoidFn.apply(attn_output, gate_logits)
    return (attn_output.float() * torch.sigmoid(gate_logits.float())).to(attn_output.dtype)


if _HAS_TRITON:

    @triton.jit
    def _l2_clip_fwd_kernel(
        x_ptr,
        scale_ptr,
        pos_ptr,
        out_ptr,
        S,
        H,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
        threshold,
        log_alpha,
        log_n_floor,
        POS_B_STRIDE,
        HAS_SCALE: tl.constexpr,
        HAS_LOG: tl.constexpr,
    ):
        pid_bs = tl.program_id(0)
        pid_h = tl.program_id(1)
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D

        row_base = (pid_bs * H + pid_h) * D
        x = tl.load(x_ptr + row_base + offs, mask=mask, other=0.0).to(tl.float32)
        if HAS_SCALE:
            sc = tl.load(scale_ptr + pid_h * D + offs, mask=mask, other=1.0).to(tl.float32)
            u = x * sc
        else:
            u = x

        norm = tl.sqrt(tl.sum(u * u, axis=0))
        factor = tl.minimum(threshold / (norm + 1e-6), 1.0)
        y = u * factor
        if HAS_LOG:
            y = y.to(out_ptr.dtype.element_ty).to(tl.float32)
            b = pid_bs // S
            s = pid_bs - b * S
            pos = tl.load(pos_ptr + b * POS_B_STRIDE + s).to(tl.float32)
            tau = 1.0 + log_alpha * tl.log(tl.maximum((pos + 1.0) / log_n_floor, 1.0))
            y = y * tau
        tl.store(out_ptr + row_base + offs, y.to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _l2_clip_bwd_dx_kernel(
        dy_ptr,
        x_ptr,
        scale_ptr,
        pos_ptr,
        dx_ptr,
        S,
        H,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
        threshold,
        log_alpha,
        log_n_floor,
        POS_B_STRIDE,
        HAS_SCALE: tl.constexpr,
        HAS_LOG: tl.constexpr,
    ):
        pid_bs = tl.program_id(0)
        pid_h = tl.program_id(1)
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D

        row_base = (pid_bs * H + pid_h) * D
        dy = tl.load(dy_ptr + row_base + offs, mask=mask, other=0.0).to(tl.float32)
        if HAS_LOG:
            b = pid_bs // S
            s = pid_bs - b * S
            pos = tl.load(pos_ptr + b * POS_B_STRIDE + s).to(tl.float32)
            tau = 1.0 + log_alpha * tl.log(tl.maximum((pos + 1.0) / log_n_floor, 1.0))
            dy = dy * tau

        x = tl.load(x_ptr + row_base + offs, mask=mask, other=0.0).to(tl.float32)
        if HAS_SCALE:
            sc = tl.load(scale_ptr + pid_h * D + offs, mask=mask, other=1.0).to(tl.float32)
            u = x * sc
        else:
            u = x

        norm = tl.sqrt(tl.sum(u * u, axis=0))
        denom = norm + 1e-6
        is_clipped = threshold < denom
        factor = tl.where(is_clipped, threshold / denom, 1.0)
        dot = tl.sum(dy * u, axis=0)
        coeff = tl.where(is_clipped, dot / (tl.maximum(norm, 1e-12) * denom), 0.0)
        du = factor * (dy - coeff * u)
        dx = du * sc if HAS_SCALE else du
        tl.store(dx_ptr + row_base + offs, dx.to(dx_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _l2_clip_bwd_dscale_kernel(
        dy_ptr,
        x_ptr,
        scale_ptr,
        pos_ptr,
        part_ds_ptr,
        BS,
        S,
        H,
        n_splits,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
        threshold,
        log_alpha,
        log_n_floor,
        POS_B_STRIDE,
        HAS_LOG: tl.constexpr,
    ):
        pid_h = tl.program_id(0)
        pid_s = tl.program_id(1)
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D

        sc = tl.load(scale_ptr + pid_h * D + offs, mask=mask, other=1.0).to(tl.float32)
        chunk = tl.cdiv(BS, n_splits)
        r0 = pid_s * chunk
        r1 = tl.minimum(r0 + chunk, BS)
        acc = tl.zeros((BLOCK_D,), dtype=tl.float32)

        for r in range(r0, r1):
            row_base = (r * H + pid_h) * D
            dy = tl.load(dy_ptr + row_base + offs, mask=mask, other=0.0).to(tl.float32)
            if HAS_LOG:
                b = r // S
                s = r - b * S
                pos = tl.load(pos_ptr + b * POS_B_STRIDE + s).to(tl.float32)
                tau = 1.0 + log_alpha * tl.log(tl.maximum((pos + 1.0) / log_n_floor, 1.0))
                dy = dy * tau
            x = tl.load(x_ptr + row_base + offs, mask=mask, other=0.0).to(tl.float32)
            u = x * sc
            norm = tl.sqrt(tl.sum(u * u, axis=0))
            denom = norm + 1e-6
            is_clipped = threshold < denom
            factor = tl.where(is_clipped, threshold / denom, 1.0)
            dot = tl.sum(dy * u, axis=0)
            coeff = tl.where(is_clipped, dot / (tl.maximum(norm, 1e-12) * denom), 0.0)
            du = factor * (dy - coeff * u)
            acc += du * x

        tl.store(part_ds_ptr + (pid_s * H + pid_h) * D + offs, acc, mask=mask)

    @triton.jit
    def _unweighted_rmsnorm_fwd_kernel(x_ptr, out_ptr, rstd_ptr, D: tl.constexpr, BLOCK_D: tl.constexpr, eps):
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        x = tl.load(x_ptr + row * D + offs, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.math.rsqrt(tl.sum(x * x, axis=0) / D + eps)
        tl.store(rstd_ptr + row, rstd)
        tl.store(out_ptr + row * D + offs, (x * rstd).to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _unweighted_rmsnorm_bwd_kernel(dy_ptr, x_ptr, rstd_ptr, dx_ptr, D: tl.constexpr, BLOCK_D: tl.constexpr):
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        dy = tl.load(dy_ptr + row * D + offs, mask=mask, other=0.0).to(tl.float32)
        x = tl.load(x_ptr + row * D + offs, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.load(rstd_ptr + row).to(tl.float32)
        coeff = (tl.sum(dy * x, axis=0) / D) * (rstd * rstd)
        dx = rstd * (dy - x * coeff)
        tl.store(dx_ptr + row * D + offs, dx.to(dx_ptr.dtype.element_ty), mask=mask)


class _FusedL2ClipFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        scale: torch.Tensor | None,
        position_ids: torch.Tensor | None,
        threshold: float,
        log_alpha: float,
        log_n_floor: float,
    ) -> torch.Tensor:
        xc = x.contiguous()
        B, S, H, D = xc.shape
        has_scale = scale is not None
        sc = scale.contiguous() if has_scale else xc.new_empty(1)
        has_log = position_ids is not None and log_alpha != 0.0
        pos_c = position_ids.contiguous() if has_log else xc.new_empty(1, dtype=torch.long)
        pos_b_stride = int(pos_c.stride(0)) if (has_log and pos_c.ndim == 2 and pos_c.shape[0] > 1) else 0

        ext = _get_sm120_inkling2_gates_ext() if (D == 128 and xc.dtype in (torch.bfloat16, torch.float32) and (not has_scale or sc.dtype in (torch.bfloat16, torch.float32)) and (not has_log or pos_c.dtype == torch.long)) else None
        if ext is not None:
            out = ext.l2_clip_d128_fwd(xc, sc if has_scale else None, pos_c if has_log else None, S, H, pos_b_stride, float(threshold), float(log_alpha), float(log_n_floor))
            ctx.save_for_backward(xc, sc if has_scale else None, pos_c if has_log else None)
            ctx.has_scale = has_scale
            ctx.has_log = has_log
            ctx.threshold = threshold
            ctx.log_alpha = log_alpha
            ctx.log_n_floor = log_n_floor
            ctx.pos_b_stride = pos_b_stride
            ctx.scale_dtype = scale.dtype if has_scale else None
            return out
        out = torch.empty_like(xc)
        block_d = triton.next_power_of_2(D)
        _l2_clip_fwd_kernel[(B * S, H)](
            xc,
            sc,
            pos_c,
            out,
            S,
            H,
            D=D,
            BLOCK_D=block_d,
            threshold=threshold,
            log_alpha=log_alpha,
            log_n_floor=log_n_floor,
            POS_B_STRIDE=pos_b_stride,
            HAS_SCALE=has_scale,
            HAS_LOG=has_log,
            num_warps=4 if block_d >= 128 else 2,
        )
        ctx.save_for_backward(xc, sc if has_scale else None, pos_c if has_log else None)
        ctx.has_scale = has_scale
        ctx.has_log = has_log
        ctx.threshold = threshold
        ctx.log_alpha = log_alpha
        ctx.log_n_floor = log_n_floor
        ctx.pos_b_stride = pos_b_stride
        ctx.scale_dtype = scale.dtype if has_scale else None
        return out

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        xc, sc, pos_c = ctx.saved_tensors
        dyc = dy.contiguous()
        B, S, H, D = xc.shape
        block_d = triton.next_power_of_2(D)
        dummy_sc = sc if ctx.has_scale else xc.new_empty(1)
        dummy_pos = pos_c if ctx.has_log else xc.new_empty(1, dtype=torch.long)

        dx = None
        if ctx.needs_input_grad[0]:
            ext = _get_sm120_inkling2_gates_ext() if (D == 128 and xc.dtype in (torch.bfloat16, torch.float32) and (not ctx.has_scale or sc.dtype in (torch.bfloat16, torch.float32)) and (not ctx.has_log or pos_c.dtype == torch.long)) else None
            if ext is not None:
                dx = ext.l2_clip_d128_bwd_dx(dyc, xc, sc if ctx.has_scale else None, pos_c if ctx.has_log else None, S, H, ctx.pos_b_stride, float(ctx.threshold), float(ctx.log_alpha), float(ctx.log_n_floor))
            else:
                dx = torch.empty_like(xc)
                _l2_clip_bwd_dx_kernel[(B * S, H)](
                    dyc,
                    xc,
                    dummy_sc,
                    dummy_pos,
                    dx,
                    S,
                    H,
                    D=D,
                    BLOCK_D=block_d,
                    threshold=ctx.threshold,
                    log_alpha=ctx.log_alpha,
                    log_n_floor=ctx.log_n_floor,
                    POS_B_STRIDE=ctx.pos_b_stride,
                    HAS_SCALE=ctx.has_scale,
                    HAS_LOG=ctx.has_log,
                    num_warps=4 if block_d >= 128 else 2,
                )


        dscale = None
        if ctx.has_scale and ctx.needs_input_grad[1]:
            bs = B * S
            n_splits = max(1, min(64, triton.cdiv(512, H), triton.cdiv(bs, 32)))
            part_ds = torch.empty((n_splits, H, D), device=xc.device, dtype=torch.float32)
            _l2_clip_bwd_dscale_kernel[(H, n_splits)](
                dyc,
                xc,
                sc,
                dummy_pos,
                part_ds,
                bs,
                S,
                H,
                n_splits,
                D=D,
                BLOCK_D=block_d,
                threshold=ctx.threshold,
                log_alpha=ctx.log_alpha,
                log_n_floor=ctx.log_n_floor,
                POS_B_STRIDE=ctx.pos_b_stride,
                HAS_LOG=ctx.has_log,
                num_warps=4 if block_d >= 128 else 2,
            )
            dscale = part_ds.sum(dim=0).to(ctx.scale_dtype)

        return dx, dscale, None, None, None, None


class _FusedUnweightedRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, eps: float) -> torch.Tensor:
        xc = x.contiguous()
        D = xc.shape[-1]
        rows = xc.numel() // D
        out = torch.empty_like(xc)
        rstd = torch.empty(rows, device=xc.device, dtype=torch.float32)
        block_d = triton.next_power_of_2(D)
        _unweighted_rmsnorm_fwd_kernel[(rows,)](
            xc, out, rstd, D=D, BLOCK_D=block_d, eps=eps, num_warps=4 if block_d >= 128 else 2
        )
        ctx.save_for_backward(xc, rstd)
        return out

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        xc, rstd = ctx.saved_tensors
        dyc = dy.contiguous()
        D = xc.shape[-1]
        rows = xc.numel() // D
        dx = torch.empty_like(xc)
        block_d = triton.next_power_of_2(D)
        _unweighted_rmsnorm_bwd_kernel[(rows,)](
            dyc, xc, rstd, dx, D=D, BLOCK_D=block_d, num_warps=4 if block_d >= 128 else 2
        )
        return dx, None


def fused_l2_clip(
    hidden_states: torch.Tensor,
    threshold: float,
    scale: torch.Tensor | None = None,
    position_ids: torch.Tensor | None = None,
    log_alpha: float = 0.0,
    log_n_floor: float = 1.0,
) -> torch.Tensor:
    if (
        _use_triton(hidden_states)
        and hidden_states.ndim == 4
        and hidden_states.shape[-1] <= 512
        and (scale is None or scale.shape == hidden_states.shape[-2:])
    ):
        return _FusedL2ClipFn.apply(
            hidden_states, scale, position_ids, float(threshold), float(log_alpha), float(log_n_floor)
        )
    input_dtype = hidden_states.dtype
    h = hidden_states.float()
    if scale is not None:
        h = h * scale.float()
    norm = torch.linalg.vector_norm(h, dim=-1, keepdim=True)
    clipped = (h * (threshold / (norm + 1e-6)).clamp(max=1.0)).to(input_dtype)
    if position_ids is not None and log_alpha != 0.0:
        tau = 1.0 + log_alpha * torch.log(((position_ids + 1).float() / log_n_floor).clamp(min=1.0))
        return (clipped.float() * tau[..., None, None]).to(input_dtype)
    return clipped


def fused_unweighted_rmsnorm(hidden_states: torch.Tensor, eps: float) -> torch.Tensor:
    if _use_triton(hidden_states) and hidden_states.shape[-1] <= 4096:
        return _FusedUnweightedRMSNormFn.apply(hidden_states, float(eps))
    input_dtype = hidden_states.dtype
    h = hidden_states.float()
    return (h * torch.rsqrt(h.square().mean(-1, keepdim=True) + eps)).to(input_dtype)


# ---------------------------------------------------------------------------
# Weapon #9B: Fused weighted RMSNorm+cast & fused tanh message-gate blend+RMSNorm+cast
# (eliminates fp32 norm intermediates, trailing .to(bf16) passes, and frozen-weight dw under LoRA)
# ---------------------------------------------------------------------------
if _HAS_TRITON:

    @triton.jit
    def _weighted_rmsnorm_cast_fwd_kernel(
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
        r = tl.rsqrt(tl.sum(x * x, axis=0) / H + eps)
        tl.store(r_ptr + row, r)
        y = x * r * w
        tl.store(out_ptr + row * stride_out + offs, y.to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _weighted_rmsnorm_cast_bwd_kernel(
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
        if COMPUTE_DW:
            dw_acc = tl.zeros((BLOCK_H,), dtype=tl.float32)

        for row in range(pid, N, num_progs):
            dy = tl.load(dy_ptr + row * stride_dy + offs, mask=mask, other=0.0).to(tl.float32)
            x = tl.load(x_ptr + row * stride_x + offs, mask=mask, other=0.0).to(tl.float32)
            r = tl.load(r_ptr + row).to(tl.float32)
            if COMPUTE_DW:
                dw_acc += dy * (x * r)
            m = dy * w
            dot = tl.sum(m * x, axis=0) / H
            dx = r * (m - x * (r * r * dot))
            tl.store(dx_ptr + row * stride_dx + offs, dx.to(dx_ptr.dtype.element_ty), mask=mask)

        if COMPUTE_DW:
            tl.store(dw_part_ptr + pid * H + offs, dw_acc, mask=mask)

    @triton.jit
    def _tanh_blend_rmsnorm_fwd_kernel(
        h_ptr,
        m_ptr,
        f_ptr,
        g_ptr,
        w_ptr,
        out_ptr,
        r_ptr,
        stride_h,
        stride_m,
        stride_f,
        stride_g,
        stride_out,
        H,
        eps,
        BLOCK_H: tl.constexpr,
    ):
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK_H)
        mask = offs < H
        h = tl.load(h_ptr + row * stride_h + offs, mask=mask, other=0.0).to(tl.float32)
        m = tl.load(m_ptr + row * stride_m + offs, mask=mask, other=0.0).to(tl.float32)
        f = tl.load(f_ptr + row * stride_f + offs, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(g_ptr + row * stride_g + offs, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)

        ef = tl.exp(-2.0 * tl.abs(f))
        tf = tl.where(f >= 0.0, (1.0 - ef) / (1.0 + ef), (ef - 1.0) / (1.0 + ef))
        eg = tl.exp(-2.0 * tl.abs(g))
        tg = tl.where(g >= 0.0, (1.0 - eg) / (1.0 + eg), (eg - 1.0) / (1.0 + eg))

        u = (1.0 - tf) * h + tg * m
        r = tl.rsqrt(tl.sum(u * u, axis=0) / H + eps)
        tl.store(r_ptr + row, r)
        y = u * r * w
        tl.store(out_ptr + row * stride_out + offs, y.to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _tanh_blend_rmsnorm_bwd_kernel(
        dy_ptr,
        h_ptr,
        m_ptr,
        f_ptr,
        g_ptr,
        w_ptr,
        r_ptr,
        dh_ptr,
        dm_ptr,
        df_ptr,
        dg_ptr,
        dw_part_ptr,
        stride_dy,
        stride_h,
        stride_m,
        stride_f,
        stride_g,
        stride_dh,
        stride_dm,
        stride_df,
        stride_dg,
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
        if COMPUTE_DW:
            dw_acc = tl.zeros((BLOCK_H,), dtype=tl.float32)

        for row in range(pid, N, num_progs):
            dy = tl.load(dy_ptr + row * stride_dy + offs, mask=mask, other=0.0).to(tl.float32)
            h = tl.load(h_ptr + row * stride_h + offs, mask=mask, other=0.0).to(tl.float32)
            m = tl.load(m_ptr + row * stride_m + offs, mask=mask, other=0.0).to(tl.float32)
            f = tl.load(f_ptr + row * stride_f + offs, mask=mask, other=0.0).to(tl.float32)
            g = tl.load(g_ptr + row * stride_g + offs, mask=mask, other=0.0).to(tl.float32)
            r = tl.load(r_ptr + row).to(tl.float32)

            ef = tl.exp(-2.0 * tl.abs(f))
            tf = tl.where(f >= 0.0, (1.0 - ef) / (1.0 + ef), (ef - 1.0) / (1.0 + ef))
            eg = tl.exp(-2.0 * tl.abs(g))
            tg = tl.where(g >= 0.0, (1.0 - eg) / (1.0 + eg), (eg - 1.0) / (1.0 + eg))

            u = (1.0 - tf) * h + tg * m
            if COMPUTE_DW:
                dw_acc += dy * (u * r)
            mw = dy * w
            dot = tl.sum(mw * u, axis=0) / H
            du = r * (mw - u * (r * r * dot))

            dh = du * (1.0 - tf)
            dm = du * tg
            df = -du * h * (1.0 - tf * tf)
            dg = du * m * (1.0 - tg * tg)
            tl.store(dh_ptr + row * stride_dh + offs, dh.to(dh_ptr.dtype.element_ty), mask=mask)
            tl.store(dm_ptr + row * stride_dm + offs, dm.to(dm_ptr.dtype.element_ty), mask=mask)
            tl.store(df_ptr + row * stride_df + offs, df.to(df_ptr.dtype.element_ty), mask=mask)
            tl.store(dg_ptr + row * stride_dg + offs, dg.to(dg_ptr.dtype.element_ty), mask=mask)

        if COMPUTE_DW:
            tl.store(dw_part_ptr + pid * H + offs, dw_acc, mask=mask)


class _WeightedRMSNormCastFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, w: torch.Tensor, eps: float, out_dtype: torch.dtype) -> torch.Tensor:
        orig_shape = x.shape
        H = orig_shape[-1]
        x2d = x.reshape(-1, H).contiguous()
        N = x2d.shape[0]
        block_h = triton.next_power_of_2(H)
        num_warps = 8 if block_h >= 4096 else 4
        out2d = torch.empty((N, H), device=x2d.device, dtype=out_dtype)
        r = torch.empty((N,), device=x2d.device, dtype=torch.float32)
        _weighted_rmsnorm_cast_fwd_kernel[(N,)](
            x2d, w, out2d, r, x2d.stride(0), out2d.stride(0), H, eps, BLOCK_H=block_h, num_warps=num_warps
        )
        ctx.save_for_backward(x2d, w, r)
        ctx.orig_shape = orig_shape
        ctx.block_h = block_h
        ctx.num_warps = num_warps
        return out2d.view(orig_shape)

    @staticmethod
    def backward(ctx: Any, dy: torch.Tensor):
        x2d, w, r = ctx.saved_tensors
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
        _weighted_rmsnorm_cast_bwd_kernel[(num_progs,)](
            dy2d,
            x2d,
            w,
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
        dw = dw_part.sum(dim=0).to(w.dtype) if compute_dw else None
        return dx2d.view(orig_shape), dw, None, None


class _TanhBlendRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        h: torch.Tensor,
        m: torch.Tensor,
        f_raw: torch.Tensor,
        g_raw: torch.Tensor,
        w: torch.Tensor,
        eps: float,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        orig_shape = h.shape
        H = orig_shape[-1]
        h2d = h.reshape(-1, H).contiguous()
        m2d = m.reshape(-1, H).contiguous()
        f2d = f_raw.reshape(-1, H).contiguous()
        g2d = g_raw.reshape(-1, H).contiguous()
        N = h2d.shape[0]
        block_h = triton.next_power_of_2(H)
        num_warps = 8 if block_h >= 4096 else 4
        out2d = torch.empty((N, H), device=h2d.device, dtype=out_dtype)
        r = torch.empty((N,), device=h2d.device, dtype=torch.float32)
        _tanh_blend_rmsnorm_fwd_kernel[(N,)](
            h2d,
            m2d,
            f2d,
            g2d,
            w,
            out2d,
            r,
            h2d.stride(0),
            m2d.stride(0),
            f2d.stride(0),
            g2d.stride(0),
            out2d.stride(0),
            H,
            eps,
            BLOCK_H=block_h,
            num_warps=num_warps,
        )
        ctx.save_for_backward(h2d, m2d, f2d, g2d, w, r)
        ctx.orig_shape = orig_shape
        ctx.block_h = block_h
        ctx.num_warps = num_warps
        return out2d.view(orig_shape)

    @staticmethod
    def backward(ctx: Any, dy: torch.Tensor):
        h2d, m2d, f2d, g2d, w, r = ctx.saved_tensors
        orig_shape = ctx.orig_shape
        H = orig_shape[-1]
        dy2d = dy.reshape(-1, H).contiguous()
        N = h2d.shape[0]
        compute_dw = bool(ctx.needs_input_grad[4])
        if not compute_dw:
            num_progs = N
        else:
            sm_count = torch.cuda.get_device_properties(h2d.device).multi_processor_count
            num_progs = min(N, max(sm_count * 2, 64))
        dh2d = torch.empty_like(h2d)
        dm2d = torch.empty_like(m2d)
        df2d = torch.empty_like(f2d)
        dg2d = torch.empty_like(g2d)
        dw_part = torch.empty((num_progs, H), device=h2d.device, dtype=torch.float32) if compute_dw else r
        _tanh_blend_rmsnorm_bwd_kernel[(num_progs,)](
            dy2d,
            h2d,
            m2d,
            f2d,
            g2d,
            w,
            r,
            dh2d,
            dm2d,
            df2d,
            dg2d,
            dw_part,
            dy2d.stride(0),
            h2d.stride(0),
            m2d.stride(0),
            f2d.stride(0),
            g2d.stride(0),
            dh2d.stride(0),
            dm2d.stride(0),
            df2d.stride(0),
            dg2d.stride(0),
            N,
            H,
            COMPUTE_DW=compute_dw,
            BLOCK_H=ctx.block_h,
            num_warps=ctx.num_warps,
        )
        dw = dw_part.sum(dim=0).to(w.dtype) if compute_dw else None
        return dh2d.view(orig_shape), dm2d.view(orig_shape), df2d.view(orig_shape), dg2d.view(orig_shape), dw, None, None


def fused_weighted_rmsnorm_cast(
    hidden_states: torch.Tensor, weight: torch.Tensor, eps: float, out_dtype: torch.dtype | None = None
) -> torch.Tensor:
    target_dtype = hidden_states.dtype if out_dtype is None else out_dtype
    if _use_triton(hidden_states) and hidden_states.shape[-1] <= 16384 and hidden_states.numel() > 0:
        return _WeightedRMSNormCastFn.apply(hidden_states, weight, float(eps), target_dtype)
    xf = hidden_states.float()
    r = torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)
    return (xf * r * weight.float()).to(target_dtype)


def fused_tanh_message_gate_blend_rmsnorm(
    hidden_states: torch.Tensor,
    message: torch.Tensor,
    forget_logits: torch.Tensor,
    message_logits: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    if (
        _use_triton(hidden_states)
        and hidden_states.shape == message.shape == forget_logits.shape == message_logits.shape
        and hidden_states.shape[-1] <= 16384
        and hidden_states.numel() > 0
    ):
        return _TanhBlendRMSNormFn.apply(
            hidden_states, message, forget_logits, message_logits, weight, float(eps), out_dtype
        )
    u = (1.0 - torch.tanh(forget_logits.float())) * hidden_states.float() + torch.tanh(
        message_logits.float()
    ) * message.float()
    r = torch.rsqrt(u.square().mean(-1, keepdim=True) + eps)
    return (u * r * weight.float()).to(out_dtype)


if _HAS_TRITON:

    @triton.jit
    def _dual_rmsnorm_cat_3way_fwd_kernel(
        h0_ptr, h1_ptr, h2_ptr,
        m0_ptr, m1_ptr, m2_ptr,
        out_ptr, rh_ptr, rm_ptr,
        sh0, sh1, sh2,
        sm0, sm1, sm2,
        so_b, so_r,
        H,
        eps0, eps1, eps2,
        BLOCK_H: tl.constexpr,
    ):
        row = tl.program_id(0)
        br = tl.program_id(1)
        offs = tl.arange(0, BLOCK_H)
        mask = offs < H
        if br == 0:
            h = tl.load(h0_ptr + row * sh0 + offs, mask=mask, other=0.0).to(tl.float32)
            m = tl.load(m0_ptr + row * sm0 + offs, mask=mask, other=0.0).to(tl.float32)
            eps = eps0
        elif br == 1:
            h = tl.load(h1_ptr + row * sh1 + offs, mask=mask, other=0.0).to(tl.float32)
            m = tl.load(m1_ptr + row * sm1 + offs, mask=mask, other=0.0).to(tl.float32)
            eps = eps1
        else:
            h = tl.load(h2_ptr + row * sh2 + offs, mask=mask, other=0.0).to(tl.float32)
            m = tl.load(m2_ptr + row * sm2 + offs, mask=mask, other=0.0).to(tl.float32)
            eps = eps2
        rh = tl.rsqrt(tl.sum(h * h, axis=0) / H + eps)
        rm = tl.rsqrt(tl.sum(m * m, axis=0) / H + eps)
        r_idx = br * tl.num_programs(0) + row
        tl.store(rh_ptr + r_idx, rh)
        tl.store(rm_ptr + r_idx, rm)
        out_base = br * so_b + row * so_r
        tl.store(out_ptr + out_base + offs, (h * rh).to(out_ptr.dtype.element_ty), mask=mask)
        tl.store(out_ptr + out_base + H + offs, (m * rm).to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _dual_rmsnorm_cat_3way_bwd_kernel(
        dout_ptr,
        h0_ptr, h1_ptr, h2_ptr,
        m0_ptr, m1_ptr, m2_ptr,
        rh_ptr, rm_ptr,
        dh0_ptr, dh1_ptr, dh2_ptr,
        dm0_ptr, dm1_ptr, dm2_ptr,
        sdo_b, sdo_r,
        sh0, sh1, sh2,
        sm0, sm1, sm2,
        sdh0, sdh1, sdh2,
        sdm0, sdm1, sdm2,
        H,
        BLOCK_H: tl.constexpr,
    ):
        row = tl.program_id(0)
        br = tl.program_id(1)
        offs = tl.arange(0, BLOCK_H)
        mask = offs < H
        do_base = br * sdo_b + row * sdo_r
        doh = tl.load(dout_ptr + do_base + offs, mask=mask, other=0.0).to(tl.float32)
        dom = tl.load(dout_ptr + do_base + H + offs, mask=mask, other=0.0).to(tl.float32)
        r_idx = br * tl.num_programs(0) + row
        rh = tl.load(rh_ptr + r_idx).to(tl.float32)
        rm = tl.load(rm_ptr + r_idx).to(tl.float32)
        if br == 0:
            h = tl.load(h0_ptr + row * sh0 + offs, mask=mask, other=0.0).to(tl.float32)
            m = tl.load(m0_ptr + row * sm0 + offs, mask=mask, other=0.0).to(tl.float32)
        elif br == 1:
            h = tl.load(h1_ptr + row * sh1 + offs, mask=mask, other=0.0).to(tl.float32)
            m = tl.load(m1_ptr + row * sm1 + offs, mask=mask, other=0.0).to(tl.float32)
        else:
            h = tl.load(h2_ptr + row * sh2 + offs, mask=mask, other=0.0).to(tl.float32)
            m = tl.load(m2_ptr + row * sm2 + offs, mask=mask, other=0.0).to(tl.float32)
        dot_h = tl.sum(doh * h, axis=0) / H
        dot_m = tl.sum(dom * m, axis=0) / H
        dh = rh * (doh - h * (rh * rh * dot_h))
        dm = rm * (dom - m * (rm * rm * dot_m))
        if br == 0:
            tl.store(dh0_ptr + row * sdh0 + offs, dh.to(dh0_ptr.dtype.element_ty), mask=mask)
            tl.store(dm0_ptr + row * sdm0 + offs, dm.to(dm0_ptr.dtype.element_ty), mask=mask)
        elif br == 1:
            tl.store(dh1_ptr + row * sdh1 + offs, dh.to(dh1_ptr.dtype.element_ty), mask=mask)
            tl.store(dm1_ptr + row * sdm1 + offs, dm.to(dm1_ptr.dtype.element_ty), mask=mask)
        else:
            tl.store(dh2_ptr + row * sdh2 + offs, dh.to(dh2_ptr.dtype.element_ty), mask=mask)
            tl.store(dm2_ptr + row * sdm2 + offs, dm.to(dm2_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _tanh_blend_rmsnorm_packed_3way_fwd_kernel(
        h0_ptr, h1_ptr, h2_ptr,
        m0_ptr, m1_ptr, m2_ptr,
        fm_ptr,
        w0_ptr, w1_ptr, w2_ptr,
        o0_ptr, o1_ptr, o2_ptr,
        r_ptr,
        sh0, sh1, sh2,
        sm0, sm1, sm2,
        sfm_b, sfm_r,
        so0, so1, so2,
        H,
        eps0, eps1, eps2,
        BLOCK_H: tl.constexpr,
    ):
        row = tl.program_id(0)
        br = tl.program_id(1)
        offs = tl.arange(0, BLOCK_H)
        mask = offs < H
        fm_base = br * sfm_b + row * sfm_r
        f = tl.load(fm_ptr + fm_base + offs, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(fm_ptr + fm_base + H + offs, mask=mask, other=0.0).to(tl.float32)
        if br == 0:
            h = tl.load(h0_ptr + row * sh0 + offs, mask=mask, other=0.0).to(tl.float32)
            m = tl.load(m0_ptr + row * sm0 + offs, mask=mask, other=0.0).to(tl.float32)
            w = tl.load(w0_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            eps = eps0
        elif br == 1:
            h = tl.load(h1_ptr + row * sh1 + offs, mask=mask, other=0.0).to(tl.float32)
            m = tl.load(m1_ptr + row * sm1 + offs, mask=mask, other=0.0).to(tl.float32)
            w = tl.load(w1_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            eps = eps1
        else:
            h = tl.load(h2_ptr + row * sh2 + offs, mask=mask, other=0.0).to(tl.float32)
            m = tl.load(m2_ptr + row * sm2 + offs, mask=mask, other=0.0).to(tl.float32)
            w = tl.load(w2_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            eps = eps2
        ef = tl.exp(-2.0 * tl.abs(f))
        tf = tl.where(f >= 0.0, (1.0 - ef) / (1.0 + ef), (ef - 1.0) / (1.0 + ef))
        eg = tl.exp(-2.0 * tl.abs(g))
        tg = tl.where(g >= 0.0, (1.0 - eg) / (1.0 + eg), (eg - 1.0) / (1.0 + eg))
        u = (1.0 - tf) * h + tg * m
        r = tl.rsqrt(tl.sum(u * u, axis=0) / H + eps)
        tl.store(r_ptr + br * tl.num_programs(0) + row, r)
        y = u * r * w
        if br == 0:
            tl.store(o0_ptr + row * so0 + offs, y.to(o0_ptr.dtype.element_ty), mask=mask)
        elif br == 1:
            tl.store(o1_ptr + row * so1 + offs, y.to(o1_ptr.dtype.element_ty), mask=mask)
        else:
            tl.store(o2_ptr + row * so2 + offs, y.to(o2_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _tanh_blend_rmsnorm_packed_3way_bwd_kernel(
        dy0_ptr, dy1_ptr, dy2_ptr,
        h0_ptr, h1_ptr, h2_ptr,
        m0_ptr, m1_ptr, m2_ptr,
        fm_ptr,
        w0_ptr, w1_ptr, w2_ptr,
        r_ptr,
        dh0_ptr, dh1_ptr, dh2_ptr,
        dm0_ptr, dm1_ptr, dm2_ptr,
        dfm_ptr,
        dw0_part_ptr, dw1_part_ptr, dw2_part_ptr,
        sdy0, sdy1, sdy2,
        sh0, sh1, sh2,
        sm0, sm1, sm2,
        sfm_b, sfm_r,
        sdh0, sdh1, sdh2,
        sdm0, sdm1, sdm2,
        sdfm_b, sdfm_r,
        N,
        H,
        COMPUTE_DW: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        pid = tl.program_id(0)
        br = tl.program_id(1)
        num_progs = tl.num_programs(0)
        offs = tl.arange(0, BLOCK_H)
        mask = offs < H
        if br == 0:
            w = tl.load(w0_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        elif br == 1:
            w = tl.load(w1_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        else:
            w = tl.load(w2_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        if COMPUTE_DW:
            dw_acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for row in range(pid, N, num_progs):
            fm_base = br * sfm_b + row * sfm_r
            f = tl.load(fm_ptr + fm_base + offs, mask=mask, other=0.0).to(tl.float32)
            g = tl.load(fm_ptr + fm_base + H + offs, mask=mask, other=0.0).to(tl.float32)
            r = tl.load(r_ptr + br * N + row).to(tl.float32)
            if br == 0:
                dy = tl.load(dy0_ptr + row * sdy0 + offs, mask=mask, other=0.0).to(tl.float32)
                h = tl.load(h0_ptr + row * sh0 + offs, mask=mask, other=0.0).to(tl.float32)
                m = tl.load(m0_ptr + row * sm0 + offs, mask=mask, other=0.0).to(tl.float32)
            elif br == 1:
                dy = tl.load(dy1_ptr + row * sdy1 + offs, mask=mask, other=0.0).to(tl.float32)
                h = tl.load(h1_ptr + row * sh1 + offs, mask=mask, other=0.0).to(tl.float32)
                m = tl.load(m1_ptr + row * sm1 + offs, mask=mask, other=0.0).to(tl.float32)
            else:
                dy = tl.load(dy2_ptr + row * sdy2 + offs, mask=mask, other=0.0).to(tl.float32)
                h = tl.load(h2_ptr + row * sh2 + offs, mask=mask, other=0.0).to(tl.float32)
                m = tl.load(m2_ptr + row * sm2 + offs, mask=mask, other=0.0).to(tl.float32)
            ef = tl.exp(-2.0 * tl.abs(f))
            tf = tl.where(f >= 0.0, (1.0 - ef) / (1.0 + ef), (ef - 1.0) / (1.0 + ef))
            eg = tl.exp(-2.0 * tl.abs(g))
            tg = tl.where(g >= 0.0, (1.0 - eg) / (1.0 + eg), (eg - 1.0) / (1.0 + eg))
            u = (1.0 - tf) * h + tg * m
            if COMPUTE_DW:
                dw_acc += dy * (u * r)
            mw = dy * w
            dot = tl.sum(mw * u, axis=0) / H
            du = r * (mw - u * (r * r * dot))
            dh = du * (1.0 - tf)
            dm = du * tg
            df = -du * h * (1.0 - tf * tf)
            dg = du * m * (1.0 - tg * tg)
            dfm_base = br * sdfm_b + row * sdfm_r
            tl.store(dfm_ptr + dfm_base + offs, df.to(dfm_ptr.dtype.element_ty), mask=mask)
            tl.store(dfm_ptr + dfm_base + H + offs, dg.to(dfm_ptr.dtype.element_ty), mask=mask)
            if br == 0:
                tl.store(dh0_ptr + row * sdh0 + offs, dh.to(dh0_ptr.dtype.element_ty), mask=mask)
                tl.store(dm0_ptr + row * sdm0 + offs, dm.to(dm0_ptr.dtype.element_ty), mask=mask)
            elif br == 1:
                tl.store(dh1_ptr + row * sdh1 + offs, dh.to(dh1_ptr.dtype.element_ty), mask=mask)
                tl.store(dm1_ptr + row * sdm1 + offs, dm.to(dm1_ptr.dtype.element_ty), mask=mask)
            else:
                tl.store(dh2_ptr + row * sdh2 + offs, dh.to(dh2_ptr.dtype.element_ty), mask=mask)
                tl.store(dm2_ptr + row * sdm2 + offs, dm.to(dm2_ptr.dtype.element_ty), mask=mask)
        if COMPUTE_DW:
            if br == 0:
                tl.store(dw0_part_ptr + pid * H + offs, dw_acc, mask=mask)
            elif br == 1:
                tl.store(dw1_part_ptr + pid * H + offs, dw_acc, mask=mask)
            else:
                tl.store(dw2_part_ptr + pid * H + offs, dw_acc, mask=mask)


class _DualUnweightedRMSNormCat3WayFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, h0, h1, h2, m0, m1, m2, eps0: float, eps1: float, eps2: float, out_dtype: torch.dtype):
        orig_shape = h0.shape
        H = orig_shape[-1]
        h0_2d = h0.reshape(-1, H).contiguous()
        h1_2d = h0_2d if h1.data_ptr() == h0.data_ptr() and h1.shape == h0.shape and h1.stride() == h0.stride() else h1.reshape(-1, H).contiguous()
        h2_2d = h0_2d if h2.data_ptr() == h0.data_ptr() and h2.shape == h0.shape and h2.stride() == h0.stride() else h2.reshape(-1, H).contiguous()
        m0_2d = m0.reshape(-1, H).contiguous()
        m1_2d = m1.reshape(-1, H).contiguous()
        m2_2d = m2.reshape(-1, H).contiguous()
        N = h0_2d.shape[0]
        block_h = triton.next_power_of_2(H)
        num_warps = 8 if block_h >= 4096 else 4
        out3 = torch.empty((3, N, 2 * H), device=h0_2d.device, dtype=out_dtype)
        rh = torch.empty((3, N), device=h0_2d.device, dtype=torch.float32)
        rm = torch.empty((3, N), device=h0_2d.device, dtype=torch.float32)
        _dual_rmsnorm_cat_3way_fwd_kernel[(N, 3)](
            h0_2d, h1_2d, h2_2d, m0_2d, m1_2d, m2_2d,
            out3, rh, rm,
            h0_2d.stride(0), h1_2d.stride(0), h2_2d.stride(0),
            m0_2d.stride(0), m1_2d.stride(0), m2_2d.stride(0),
            out3.stride(0), out3.stride(1),
            H, eps0, eps1, eps2, BLOCK_H=block_h, num_warps=num_warps,
        )
        ctx.save_for_backward(h0_2d, h1_2d, h2_2d, m0_2d, m1_2d, m2_2d, rh, rm)
        ctx.orig_shape = orig_shape
        ctx.block_h = block_h
        ctx.num_warps = num_warps
        return out3

    @staticmethod
    def backward(ctx: Any, dout3: torch.Tensor):
        h0_2d, h1_2d, h2_2d, m0_2d, m1_2d, m2_2d, rh, rm = ctx.saved_tensors
        orig_shape = ctx.orig_shape
        H = orig_shape[-1]
        N = h0_2d.shape[0]
        dout3_c = dout3.contiguous()
        dh0 = torch.empty_like(h0_2d)
        dh1 = torch.empty_like(h1_2d)
        dh2 = torch.empty_like(h2_2d)
        dm0 = torch.empty_like(m0_2d)
        dm1 = torch.empty_like(m1_2d)
        dm2 = torch.empty_like(m2_2d)
        _dual_rmsnorm_cat_3way_bwd_kernel[(N, 3)](
            dout3_c, h0_2d, h1_2d, h2_2d, m0_2d, m1_2d, m2_2d, rh, rm,
            dh0, dh1, dh2, dm0, dm1, dm2,
            dout3_c.stride(0), dout3_c.stride(1),
            h0_2d.stride(0), h1_2d.stride(0), h2_2d.stride(0),
            m0_2d.stride(0), m1_2d.stride(0), m2_2d.stride(0),
            dh0.stride(0), dh1.stride(0), dh2.stride(0),
            dm0.stride(0), dm1.stride(0), dm2.stride(0),
            H, BLOCK_H=ctx.block_h, num_warps=ctx.num_warps,
        )
        return (
            dh0.view(orig_shape), dh1.view(orig_shape), dh2.view(orig_shape),
            dm0.view(orig_shape), dm1.view(orig_shape), dm2.view(orig_shape),
            None, None, None, None,
        )


class _TanhBlendRMSNormPacked3WayFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, h0, h1, h2, m0, m1, m2, fm3, w0, w1, w2, eps0: float, eps1: float, eps2: float, out_dtype: torch.dtype):
        orig_shape = h0.shape
        H = orig_shape[-1]
        h0_2d = h0.reshape(-1, H).contiguous()
        h1_2d = h0_2d if h1.data_ptr() == h0.data_ptr() and h1.shape == h0.shape and h1.stride() == h0.stride() else h1.reshape(-1, H).contiguous()
        h2_2d = h0_2d if h2.data_ptr() == h0.data_ptr() and h2.shape == h0.shape and h2.stride() == h0.stride() else h2.reshape(-1, H).contiguous()
        m0_2d = m0.reshape(-1, H).contiguous()
        m1_2d = m1.reshape(-1, H).contiguous()
        m2_2d = m2.reshape(-1, H).contiguous()
        fm3_c = fm3.contiguous()
        N = h0_2d.shape[0]
        block_h = triton.next_power_of_2(H)
        num_warps = 8 if block_h >= 4096 else 4
        o0 = torch.empty((N, H), device=h0_2d.device, dtype=out_dtype)
        o1 = torch.empty((N, H), device=h0_2d.device, dtype=out_dtype)
        o2 = torch.empty((N, H), device=h0_2d.device, dtype=out_dtype)
        r = torch.empty((3, N), device=h0_2d.device, dtype=torch.float32)
        _tanh_blend_rmsnorm_packed_3way_fwd_kernel[(N, 3)](
            h0_2d, h1_2d, h2_2d, m0_2d, m1_2d, m2_2d, fm3_c, w0, w1, w2,
            o0, o1, o2, r,
            h0_2d.stride(0), h1_2d.stride(0), h2_2d.stride(0),
            m0_2d.stride(0), m1_2d.stride(0), m2_2d.stride(0),
            fm3_c.stride(0), fm3_c.stride(1),
            o0.stride(0), o1.stride(0), o2.stride(0),
            H, eps0, eps1, eps2, BLOCK_H=block_h, num_warps=num_warps,
        )
        ctx.save_for_backward(h0_2d, h1_2d, h2_2d, m0_2d, m1_2d, m2_2d, fm3_c, w0, w1, w2, r)
        ctx.orig_shape = orig_shape
        ctx.block_h = block_h
        ctx.num_warps = num_warps
        return o0.view(orig_shape), o1.view(orig_shape), o2.view(orig_shape)

    @staticmethod
    def backward(ctx: Any, dy0: torch.Tensor, dy1: torch.Tensor, dy2: torch.Tensor):
        h0_2d, h1_2d, h2_2d, m0_2d, m1_2d, m2_2d, fm3_c, w0, w1, w2, r = ctx.saved_tensors
        orig_shape = ctx.orig_shape
        H = orig_shape[-1]
        N = h0_2d.shape[0]
        dy0_2d = dy0.reshape(-1, H).contiguous()
        dy1_2d = dy1.reshape(-1, H).contiguous()
        dy2_2d = dy2.reshape(-1, H).contiguous()
        compute_dw = bool(ctx.needs_input_grad[7] or ctx.needs_input_grad[8] or ctx.needs_input_grad[9])
        if not compute_dw:
            num_progs = N
        else:
            sm_count = torch.cuda.get_device_properties(h0_2d.device).multi_processor_count
            num_progs = min(N, max(sm_count * 2, 64))
        dh0 = torch.empty_like(h0_2d)
        dh1 = torch.empty_like(h1_2d)
        dh2 = torch.empty_like(h2_2d)
        dm0 = torch.empty_like(m0_2d)
        dm1 = torch.empty_like(m1_2d)
        dm2 = torch.empty_like(m2_2d)
        dfm3 = torch.empty_like(fm3_c)
        dw0_p = torch.empty((num_progs, H), device=h0_2d.device, dtype=torch.float32) if compute_dw else r
        dw1_p = torch.empty((num_progs, H), device=h0_2d.device, dtype=torch.float32) if compute_dw else r
        dw2_p = torch.empty((num_progs, H), device=h0_2d.device, dtype=torch.float32) if compute_dw else r
        _tanh_blend_rmsnorm_packed_3way_bwd_kernel[(num_progs, 3)](
            dy0_2d, dy1_2d, dy2_2d,
            h0_2d, h1_2d, h2_2d, m0_2d, m1_2d, m2_2d, fm3_c, w0, w1, w2, r,
            dh0, dh1, dh2, dm0, dm1, dm2, dfm3,
            dw0_p, dw1_p, dw2_p,
            dy0_2d.stride(0), dy1_2d.stride(0), dy2_2d.stride(0),
            h0_2d.stride(0), h1_2d.stride(0), h2_2d.stride(0),
            m0_2d.stride(0), m1_2d.stride(0), m2_2d.stride(0),
            fm3_c.stride(0), fm3_c.stride(1),
            dh0.stride(0), dh1.stride(0), dh2.stride(0),
            dm0.stride(0), dm1.stride(0), dm2.stride(0),
            dfm3.stride(0), dfm3.stride(1),
            N, H, COMPUTE_DW=compute_dw, BLOCK_H=ctx.block_h, num_warps=ctx.num_warps,
        )
        dw0 = dw0_p.sum(dim=0).to(w0.dtype) if ctx.needs_input_grad[7] else None
        dw1 = dw1_p.sum(dim=0).to(w1.dtype) if ctx.needs_input_grad[8] else None
        dw2 = dw2_p.sum(dim=0).to(w2.dtype) if ctx.needs_input_grad[9] else None
        return (
            dh0.view(orig_shape), dh1.view(orig_shape), dh2.view(orig_shape),
            dm0.view(orig_shape), dm1.view(orig_shape), dm2.view(orig_shape),
            dfm3, dw0, dw1, dw2, None, None, None, None,
        )




class _DualUnweightedRMSNormCat3WaySharedHFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, h, m0, m1, m2, eps0: float, eps1: float, eps2: float, out_dtype: torch.dtype):
        orig_shape = h.shape
        H = orig_shape[-1]
        h_2d = h.reshape(-1, H).contiguous()
        m0_2d = m0.reshape(-1, H).contiguous()
        m1_2d = m1.reshape(-1, H).contiguous()
        m2_2d = m2.reshape(-1, H).contiguous()
        ext = _get_sm120_inkling2_gates_ext()
        out3, rh, rm = ext.dual_rmsnorm_cat_3way_shared_h_fwd(
            h_2d, m0_2d, m1_2d, m2_2d, float(eps0), float(eps1), float(eps2), out_dtype == torch.bfloat16
        )
        ctx.save_for_backward(h_2d, m0_2d, m1_2d, m2_2d, rh, rm)
        ctx.orig_shape = orig_shape
        return out3

    @staticmethod
    def backward(ctx: Any, dout3: torch.Tensor):
        h_2d, m0_2d, m1_2d, m2_2d, rh, rm = ctx.saved_tensors
        orig_shape = ctx.orig_shape
        ext = _get_sm120_inkling2_gates_ext()
        dh, dm0, dm1, dm2 = ext.dual_rmsnorm_cat_3way_shared_h_bwd(
            dout3.contiguous(), h_2d, m0_2d, m1_2d, m2_2d, rh, rm
        )
        return (
            dh.view(orig_shape), dm0.view(orig_shape), dm1.view(orig_shape), dm2.view(orig_shape),
            None, None, None, None,
        )


class _TanhBlendRMSNormPacked3WaySharedHFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, h, m0, m1, m2, fm3, w0, w1, w2, eps0: float, eps1: float, eps2: float, out_dtype: torch.dtype):
        orig_shape = h.shape
        H = orig_shape[-1]
        h_2d = h.reshape(-1, H).contiguous()
        m0_2d = m0.reshape(-1, H).contiguous()
        m1_2d = m1.reshape(-1, H).contiguous()
        m2_2d = m2.reshape(-1, H).contiguous()
        fm3_c = fm3.contiguous()
        ext = _get_sm120_inkling2_gates_ext()
        o0, o1, o2, r = ext.tanh_blend_rmsnorm_3way_shared_h_fwd(
            h_2d, m0_2d, m1_2d, m2_2d, fm3_c, w0.contiguous(), w1.contiguous(), w2.contiguous(),
            float(eps0), float(eps1), float(eps2), out_dtype == torch.bfloat16,
        )
        ctx.save_for_backward(h_2d, m0_2d, m1_2d, m2_2d, fm3_c, w0.contiguous(), w1.contiguous(), w2.contiguous(), r)
        ctx.orig_shape = orig_shape
        return o0.view(orig_shape), o1.view(orig_shape), o2.view(orig_shape)

    @staticmethod
    def backward(ctx: Any, dy0: torch.Tensor, dy1: torch.Tensor, dy2: torch.Tensor):
        h_2d, m0_2d, m1_2d, m2_2d, fm3_c, w0, w1, w2, r = ctx.saved_tensors
        orig_shape = ctx.orig_shape
        H = orig_shape[-1]
        ext = _get_sm120_inkling2_gates_ext()
        dh, dm0, dm1, dm2, dfm3 = ext.tanh_blend_rmsnorm_3way_shared_h_bwd_nodw(
            dy0.reshape(-1, H).contiguous(), dy1.reshape(-1, H).contiguous(), dy2.reshape(-1, H).contiguous(),
            h_2d, m0_2d, m1_2d, m2_2d, fm3_c, w0, w1, w2, r,
        )
        return (
            dh.view(orig_shape), dm0.view(orig_shape), dm1.view(orig_shape), dm2.view(orig_shape),
            dfm3, None, None, None, None, None, None, None,
        )

def fused_dual_unweighted_rmsnorm_cat_3way(
    h0: torch.Tensor, h1: torch.Tensor, h2: torch.Tensor,
    m0: torch.Tensor, m1: torch.Tensor, m2: torch.Tensor,
    eps0: float, eps1: float, eps2: float, out_dtype: torch.dtype,
) -> torch.Tensor:
    if (
        h0 is h1 and h0 is h2 and h0.is_cuda and h0.shape[-1] % 8 == 0 and h0.numel() > 0
        and h0.dtype in (torch.bfloat16, torch.float32) and m0.dtype in (torch.bfloat16, torch.float32)
        and m0.dtype == m1.dtype == m2.dtype and out_dtype in (torch.bfloat16, torch.float32)
        and _get_sm120_inkling2_gates_ext() is not None
    ):
        return _DualUnweightedRMSNormCat3WaySharedHFn.apply(h0, m0, m1, m2, float(eps0), float(eps1), float(eps2), out_dtype)
    if _use_triton(h0) and h0.shape == h1.shape == h2.shape == m0.shape == m1.shape == m2.shape and h0.shape[-1] <= 16384 and h0.numel() > 0:
        return _DualUnweightedRMSNormCat3WayFn.apply(h0, h1, h2, m0, m1, m2, float(eps0), float(eps1), float(eps2), out_dtype)
    return torch.stack([
        fused_dual_unweighted_rmsnorm_cat(h0, m0, eps0, out_dtype).reshape(-1, 2 * h0.shape[-1]),
        fused_dual_unweighted_rmsnorm_cat(h1, m1, eps1, out_dtype).reshape(-1, 2 * h0.shape[-1]),
        fused_dual_unweighted_rmsnorm_cat(h2, m2, eps2, out_dtype).reshape(-1, 2 * h0.shape[-1]),
    ], dim=0)



class _TanhBlendRMSNormPacked3WaySharedHRecomputeFMFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, h, m0, m1, m2, gh3, w_fm_t, w0, w1, w2, eps0: float, eps1: float, eps2: float, out_dtype: torch.dtype):
        orig_shape = h.shape
        H = orig_shape[-1]
        h_2d = h.reshape(-1, H).contiguous()
        m0_2d = m0.reshape(-1, H).contiguous()
        m1_2d = m1.reshape(-1, H).contiguous()
        m2_2d = m2.reshape(-1, H).contiguous()
        fm3 = torch.bmm(gh3, w_fm_t)
        ext = _get_sm120_inkling2_gates_ext()
        w0_c, w1_c, w2_c = w0.contiguous(), w1.contiguous(), w2.contiguous()
        o0, o1, o2, r = ext.tanh_blend_rmsnorm_3way_shared_h_fwd(
            h_2d, m0_2d, m1_2d, m2_2d, fm3, w0_c, w1_c, w2_c,
            float(eps0), float(eps1), float(eps2), out_dtype == torch.bfloat16,
        )
        del fm3
        ctx.save_for_backward(h_2d, m0_2d, m1_2d, m2_2d, gh3, w0_c, w1_c, w2_c, r)
        ctx.w_fm_t = w_fm_t
        ctx.orig_shape = orig_shape
        return o0.view(orig_shape), o1.view(orig_shape), o2.view(orig_shape)

    @staticmethod
    def backward(ctx: Any, dy0: torch.Tensor, dy1: torch.Tensor, dy2: torch.Tensor):
        h_2d, m0_2d, m1_2d, m2_2d, gh3, w0_c, w1_c, w2_c, r = ctx.saved_tensors
        orig_shape = ctx.orig_shape
        H = orig_shape[-1]
        w_fm_t = ctx.w_fm_t
        fm3 = torch.bmm(gh3, w_fm_t)
        ext = _get_sm120_inkling2_gates_ext()
        dh, dm0, dm1, dm2, dfm3 = ext.tanh_blend_rmsnorm_3way_shared_h_bwd_nodw(
            dy0.reshape(-1, H).contiguous(), dy1.reshape(-1, H).contiguous(), dy2.reshape(-1, H).contiguous(),
            h_2d, m0_2d, m1_2d, m2_2d, fm3, w0_c, w1_c, w2_c, r,
        )
        del fm3
        dgh3 = torch.bmm(dfm3, w_fm_t.transpose(1, 2))
        del dfm3
        return (
            dh.view(orig_shape), dm0.view(orig_shape), dm1.view(orig_shape), dm2.view(orig_shape),
            dgh3, None, None, None, None, None, None, None, None,
        )


def fused_tanh_blend_rmsnorm_3way_from_gh3(
    h0: torch.Tensor, h1: torch.Tensor, h2: torch.Tensor,
    m0: torch.Tensor, m1: torch.Tensor, m2: torch.Tensor,
    gh3: torch.Tensor, w_fm_t: torch.Tensor,
    w0: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor,
    eps0: float, eps1: float, eps2: float, out_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if (
        h0 is h1 and h0 is h2 and h0.is_cuda and h0.shape[-1] % 8 == 0 and h0.numel() > 0
        and (not w0.requires_grad) and (not w1.requires_grad) and (not w2.requires_grad)
        and h0.dtype in (torch.bfloat16, torch.float32) and m0.dtype in (torch.bfloat16, torch.float32)
        and m0.dtype == m1.dtype == m2.dtype and gh3.dtype == torch.bfloat16 and w_fm_t.dtype == torch.bfloat16
        and w0.dtype == w1.dtype == w2.dtype and w0.dtype in (torch.bfloat16, torch.float32)
        and out_dtype == torch.bfloat16
        and _get_sm120_inkling2_gates_ext() is not None
    ):
        return _TanhBlendRMSNormPacked3WaySharedHRecomputeFMFn.apply(
            h0, m0, m1, m2, gh3, w_fm_t, w0, w1, w2, float(eps0), float(eps1), float(eps2), out_dtype
        )
    fm_3 = torch.bmm(gh3, w_fm_t)
    return fused_tanh_blend_rmsnorm_packed_3way(
        h0, h1, h2, m0, m1, m2, fm_3, w0, w1, w2, eps0, eps1, eps2, out_dtype
    )

def fused_tanh_blend_rmsnorm_packed_3way(
    h0: torch.Tensor, h1: torch.Tensor, h2: torch.Tensor,
    m0: torch.Tensor, m1: torch.Tensor, m2: torch.Tensor,
    fm3: torch.Tensor,
    w0: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor,
    eps0: float, eps1: float, eps2: float, out_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if (
        h0 is h1 and h0 is h2 and h0.is_cuda and h0.shape[-1] % 8 == 0 and h0.numel() > 0
        and (not w0.requires_grad) and (not w1.requires_grad) and (not w2.requires_grad)
        and h0.dtype in (torch.bfloat16, torch.float32) and m0.dtype in (torch.bfloat16, torch.float32)
        and m0.dtype == m1.dtype == m2.dtype and fm3.dtype == torch.bfloat16
        and w0.dtype == w1.dtype == w2.dtype and w0.dtype in (torch.bfloat16, torch.float32)
        and out_dtype == torch.bfloat16
        and _get_sm120_inkling2_gates_ext() is not None
    ):
        return _TanhBlendRMSNormPacked3WaySharedHFn.apply(
            h0, m0, m1, m2, fm3, w0, w1, w2, float(eps0), float(eps1), float(eps2), out_dtype
        )
    if _use_triton(h0) and h0.shape == h1.shape == h2.shape == m0.shape == m1.shape == m2.shape and h0.shape[-1] <= 16384 and h0.numel() > 0:
        return _TanhBlendRMSNormPacked3WayFn.apply(
            h0, h1, h2, m0, m1, m2, fm3, w0, w1, w2, float(eps0), float(eps1), float(eps2), out_dtype
        )
    H = h0.shape[-1]
    s = h0.shape
    return (
        fused_tanh_message_gate_blend_rmsnorm(h0, m0, fm3[0, :, :H].view(s), fm3[0, :, H:].view(s), w0, eps0, out_dtype),
        fused_tanh_message_gate_blend_rmsnorm(h1, m1, fm3[1, :, :H].view(s), fm3[1, :, H:].view(s), w1, eps1, out_dtype),
        fused_tanh_message_gate_blend_rmsnorm(h2, m2, fm3[2, :, :H].view(s), fm3[2, :, H:].view(s), w2, eps2, out_dtype),
    )
