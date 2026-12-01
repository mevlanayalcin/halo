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

import os
from typing import Any

import torch

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


def inkling2_fused_gates_enabled() -> bool:
    """Enabled by default; set ``HALO_INKLING2_FUSED_GATES=0`` to force stock eager gating."""
    return os.environ.get("HALO_INKLING2_FUSED_GATES", "1").strip().lower() not in ("0", "false", "no", "off")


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
