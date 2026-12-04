"""Fused Triton norm+residual kernels for Gemma 4 (``Gemma4TextDecoderLayer``).

Replaces 8 separate eager/native norm+residual+scale passes per MoE layer with 2 fused Triton passes:
1. ``fused_gemma4_post_attn_res_pre_ffn``: ``mid = residual + post_attn_norm(attn_out)``,
   ``mlp_in = pre_ffn_norm_1(mid)``, and optionally ``moe_in = pre_ffn_norm_2(mid)``.
2. ``fused_gemma4_post_ffn_merge_res_scale``:
   ``out = (residual + post_ffn_norm(post_ffn_norm_1(mlp_out) + post_ffn_norm_2(moe_out))) * layer_scalar``
   with register-only recomputation in backward (eliminating 3 ``[B, S, H]`` intermediate tensors and 5 HBM round-trips).

Disable with ``HALO_GEMMA4_FUSED_NORMS=0``.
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
    _HAS_TRITON = False


def gemma4_fused_norms_enabled() -> bool:
    return os.environ.get("HALO_GEMMA4_FUSED_NORMS", "0").strip().lower() not in ("0", "false", "no", "off")


def _use_triton(x: torch.Tensor) -> bool:
    return _HAS_TRITON and x.is_cuda and x.shape[-1] <= 16384


def _gemma4_rmsnorm_eager(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * w.float()).to(x.dtype)


if _HAS_TRITON:

    @triton.jit
    def _post_attn_res_pre_ffn_fwd_kernel(
        a_ptr,
        res_ptr,
        wpa_ptr,
        wp1_ptr,
        wp2_ptr,
        mid_ptr,
        out1_ptr,
        out2_ptr,
        rpa_ptr,
        rp1_ptr,
        rp2_ptr,
        stride_a,
        stride_res,
        stride_mid,
        stride_o1,
        stride_o2,
        H,
        eps_pa,
        eps_p1,
        eps_p2,
        HAS_SECOND: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_H)
        mask = offs < H

        a = tl.load(a_ptr + row * stride_a + offs, mask=mask, other=0.0).to(tl.float32)
        res = tl.load(res_ptr + row * stride_res + offs, mask=mask, other=0.0).to(tl.float32)
        wpa = tl.load(wpa_ptr + offs, mask=mask, other=0.0).to(tl.float32)

        rpa = tl.math.rsqrt(tl.sum(a * a, axis=0) / H + eps_pa)
        tl.store(rpa_ptr + row, rpa)
        norm_pa = (a * rpa * wpa).to(a_ptr.dtype.element_ty).to(tl.float32)
        mid_out = (res + norm_pa).to(mid_ptr.dtype.element_ty)
        tl.store(mid_ptr + row * stride_mid + offs, mid_out, mask=mask)

        mid_f = mid_out.to(tl.float32)
        mean_sq = tl.sum(mid_f * mid_f, axis=0) / H
        rp1 = tl.math.rsqrt(mean_sq + eps_p1)
        tl.store(rp1_ptr + row, rp1)
        wp1 = tl.load(wp1_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(out1_ptr + row * stride_o1 + offs, mid_f * rp1 * wp1, mask=mask)

        if HAS_SECOND:
            rp2 = tl.math.rsqrt(mean_sq + eps_p2)
            tl.store(rp2_ptr + row, rp2)
            wp2 = tl.load(wp2_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            tl.store(out2_ptr + row * stride_o2 + offs, mid_f * rp2 * wp2, mask=mask)

    @triton.jit
    def _post_attn_res_pre_ffn_bwd_kernel(
        dmid_ptr,
        do1_ptr,
        do2_ptr,
        a_ptr,
        mid_ptr,
        wpa_ptr,
        wp1_ptr,
        wp2_ptr,
        rpa_ptr,
        rp1_ptr,
        rp2_ptr,
        da_ptr,
        dres_ptr,
        dwpa_part_ptr,
        dwp1_part_ptr,
        dwp2_part_ptr,
        stride_dmid,
        stride_do1,
        stride_do2,
        stride_a,
        stride_mid,
        stride_da,
        stride_dres,
        N,
        H,
        HAS_SECOND: tl.constexpr,
        COMPUTE_DWPA: tl.constexpr,
        COMPUTE_DWP1: tl.constexpr,
        COMPUTE_DWP2: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        num_progs = tl.num_programs(0)
        offs = tl.arange(0, BLOCK_H)
        mask = offs < H

        wpa = tl.load(wpa_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        wp1 = tl.load(wp1_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        if COMPUTE_DWPA:
            dwpa_acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
        if COMPUTE_DWP1:
            dwp1_acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
        if HAS_SECOND:
            wp2 = tl.load(wp2_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            if COMPUTE_DWP2:
                dwp2_acc = tl.zeros((BLOCK_H,), dtype=tl.float32)

        for row in range(pid, N, num_progs):
            dmid = tl.load(dmid_ptr + row * stride_dmid + offs, mask=mask, other=0.0).to(tl.float32)
            mid = tl.load(mid_ptr + row * stride_mid + offs, mask=mask, other=0.0).to(tl.float32)

            do1 = tl.load(do1_ptr + row * stride_do1 + offs, mask=mask, other=0.0).to(tl.float32)
            rp1 = tl.load(rp1_ptr + row).to(tl.float32)
            if COMPUTE_DWP1:
                dwp1_acc += do1 * (mid * rp1)
            m1 = do1 * wp1
            dot1 = tl.sum(m1 * mid, axis=0) / H
            dmid = dmid + rp1 * (m1 - mid * (rp1 * rp1 * dot1))

            if HAS_SECOND:
                do2 = tl.load(do2_ptr + row * stride_do2 + offs, mask=mask, other=0.0).to(tl.float32)
                rp2 = tl.load(rp2_ptr + row).to(tl.float32)
                if COMPUTE_DWP2:
                    dwp2_acc += do2 * (mid * rp2)
                m2 = do2 * wp2
                dot2 = tl.sum(m2 * mid, axis=0) / H
                dmid = dmid + rp2 * (m2 - mid * (rp2 * rp2 * dot2))

            tl.store(dres_ptr + row * stride_dres + offs, dmid, mask=mask)

            a = tl.load(a_ptr + row * stride_a + offs, mask=mask, other=0.0).to(tl.float32)
            rpa = tl.load(rpa_ptr + row).to(tl.float32)
            if COMPUTE_DWPA:
                dwpa_acc += dmid * (a * rpa)
            ma = dmid * wpa
            dota = tl.sum(ma * a, axis=0) / H
            da = rpa * (ma - a * (rpa * rpa * dota))
            tl.store(da_ptr + row * stride_da + offs, da, mask=mask)

        if COMPUTE_DWPA:
            tl.store(dwpa_part_ptr + pid * H + offs, dwpa_acc, mask=mask)
        if COMPUTE_DWP1:
            tl.store(dwp1_part_ptr + pid * H + offs, dwp1_acc, mask=mask)
        if HAS_SECOND and COMPUTE_DWP2:
            tl.store(dwp2_part_ptr + pid * H + offs, dwp2_acc, mask=mask)

    @triton.jit
    def _post_ffn_merge_res_scale_fwd_kernel(
        m1_ptr,
        m2_ptr,
        res_ptr,
        w1_ptr,
        w2_ptr,
        wpf_ptr,
        scale_ptr,
        out_ptr,
        r1_ptr,
        r2_ptr,
        rpf_ptr,
        stride_m1,
        stride_m2,
        stride_res,
        stride_out,
        H,
        eps1,
        eps2,
        eps_pf,
        HAS_SCALE: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_H)
        mask = offs < H

        m1 = tl.load(m1_ptr + row * stride_m1 + offs, mask=mask, other=0.0).to(tl.float32)
        m2 = tl.load(m2_ptr + row * stride_m2 + offs, mask=mask, other=0.0).to(tl.float32)
        res = tl.load(res_ptr + row * stride_res + offs, mask=mask, other=0.0).to(tl.float32)
        w1 = tl.load(w1_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        w2 = tl.load(w2_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        wpf = tl.load(wpf_ptr + offs, mask=mask, other=0.0).to(tl.float32)

        r1 = tl.math.rsqrt(tl.sum(m1 * m1, axis=0) / H + eps1)
        r2 = tl.math.rsqrt(tl.sum(m2 * m2, axis=0) / H + eps2)
        tl.store(r1_ptr + row, r1)
        tl.store(r2_ptr + row, r2)

        h1 = (m1 * r1 * w1).to(m1_ptr.dtype.element_ty).to(tl.float32)
        h2 = (m2 * r2 * w2).to(m2_ptr.dtype.element_ty).to(tl.float32)
        hsum = (h1 + h2).to(m1_ptr.dtype.element_ty).to(tl.float32)

        rpf = tl.math.rsqrt(tl.sum(hsum * hsum, axis=0) / H + eps_pf)
        tl.store(rpf_ptr + row, rpf)
        hpost = (hsum * rpf * wpf).to(m1_ptr.dtype.element_ty).to(tl.float32)

        out_f = (res + hpost).to(out_ptr.dtype.element_ty).to(tl.float32)
        if HAS_SCALE:
            s = tl.load(scale_ptr).to(tl.float32)
            out_f = out_f * s
        tl.store(out_ptr + row * stride_out + offs, out_f, mask=mask)

    @triton.jit
    def _post_ffn_merge_res_scale_bwd_kernel(
        dy_ptr,
        m1_ptr,
        m2_ptr,
        w1_ptr,
        w2_ptr,
        wpf_ptr,
        scale_ptr,
        r1_ptr,
        r2_ptr,
        rpf_ptr,
        dm1_ptr,
        dm2_ptr,
        dres_ptr,
        dw1_part_ptr,
        dw2_part_ptr,
        dwpf_part_ptr,
        stride_dy,
        stride_m1,
        stride_m2,
        stride_dm1,
        stride_dm2,
        stride_dres,
        N,
        H,
        HAS_SCALE: tl.constexpr,
        COMPUTE_DW1: tl.constexpr,
        COMPUTE_DW2: tl.constexpr,
        COMPUTE_DWPF: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        num_progs = tl.num_programs(0)
        offs = tl.arange(0, BLOCK_H)
        mask = offs < H

        w1 = tl.load(w1_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        w2 = tl.load(w2_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        wpf = tl.load(wpf_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        s = tl.load(scale_ptr).to(tl.float32) if HAS_SCALE else 1.0

        if COMPUTE_DW1:
            dw1_acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
        if COMPUTE_DW2:
            dw2_acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
        if COMPUTE_DWPF:
            dwpf_acc = tl.zeros((BLOCK_H,), dtype=tl.float32)

        for row in range(pid, N, num_progs):
            dy = tl.load(dy_ptr + row * stride_dy + offs, mask=mask, other=0.0).to(tl.float32)
            if HAS_SCALE:
                dy = dy * s
            tl.store(dres_ptr + row * stride_dres + offs, dy, mask=mask)

            m1 = tl.load(m1_ptr + row * stride_m1 + offs, mask=mask, other=0.0).to(tl.float32)
            m2 = tl.load(m2_ptr + row * stride_m2 + offs, mask=mask, other=0.0).to(tl.float32)
            r1 = tl.load(r1_ptr + row).to(tl.float32)
            r2 = tl.load(r2_ptr + row).to(tl.float32)
            rpf = tl.load(rpf_ptr + row).to(tl.float32)

            h1 = (m1 * r1 * w1).to(m1_ptr.dtype.element_ty).to(tl.float32)
            h2 = (m2 * r2 * w2).to(m2_ptr.dtype.element_ty).to(tl.float32)
            hsum = (h1 + h2).to(m1_ptr.dtype.element_ty).to(tl.float32)

            if COMPUTE_DWPF:
                dwpf_acc += dy * (hsum * rpf)
            mpf = dy * wpf
            dot_pf = tl.sum(mpf * hsum, axis=0) / H
            dhsum = rpf * (mpf - hsum * (rpf * rpf * dot_pf))

            if COMPUTE_DW1:
                dw1_acc += dhsum * (m1 * r1)
            mm1 = dhsum * w1
            dot1 = tl.sum(mm1 * m1, axis=0) / H
            dm1 = r1 * (mm1 - m1 * (r1 * r1 * dot1))
            tl.store(dm1_ptr + row * stride_dm1 + offs, dm1, mask=mask)

            if COMPUTE_DW2:
                dw2_acc += dhsum * (m2 * r2)
            mm2 = dhsum * w2
            dot2 = tl.sum(mm2 * m2, axis=0) / H
            dm2 = r2 * (mm2 - m2 * (r2 * r2 * dot2))
            tl.store(dm2_ptr + row * stride_dm2 + offs, dm2, mask=mask)

        if COMPUTE_DW1:
            tl.store(dw1_part_ptr + pid * H + offs, dw1_acc, mask=mask)
        if COMPUTE_DW2:
            tl.store(dw2_part_ptr + pid * H + offs, dw2_acc, mask=mask)
        if COMPUTE_DWPF:
            tl.store(dwpf_part_ptr + pid * H + offs, dwpf_acc, mask=mask)


class _FusedPostAttnResPreFFNFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        attn_out: torch.Tensor,
        residual: torch.Tensor,
        w_pa: torch.Tensor,
        eps_pa: float,
        w_p1: torch.Tensor,
        eps_p1: float,
        w_p2: torch.Tensor | None,
        eps_p2: float,
    ):
        orig_shape = attn_out.shape
        H = orig_shape[-1]
        a2d = attn_out.reshape(-1, H).contiguous()
        res2d = residual.reshape(-1, H).contiguous()
        N = a2d.shape[0]
        block_h = triton.next_power_of_2(H)
        num_warps = 8 if block_h >= 4096 else 4
        has_second = w_p2 is not None

        mid2d = torch.empty_like(a2d)
        o1_2d = torch.empty_like(a2d)
        o2_2d = torch.empty_like(a2d) if has_second else o1_2d
        rpa = torch.empty((N,), device=a2d.device, dtype=torch.float32)
        rp1 = torch.empty((N,), device=a2d.device, dtype=torch.float32)
        rp2 = torch.empty((N,), device=a2d.device, dtype=torch.float32) if has_second else rp1

        _post_attn_res_pre_ffn_fwd_kernel[(N,)](
            a2d,
            res2d,
            w_pa,
            w_p1,
            w_p2 if has_second else w_p1,
            mid2d,
            o1_2d,
            o2_2d,
            rpa,
            rp1,
            rp2,
            a2d.stride(0),
            res2d.stride(0),
            mid2d.stride(0),
            o1_2d.stride(0),
            o2_2d.stride(0),
            H,
            eps_pa,
            eps_p1,
            eps_p2,
            HAS_SECOND=has_second,
            BLOCK_H=block_h,
            num_warps=num_warps,
        )
        ctx.orig_shape = orig_shape
        ctx.has_second = has_second
        ctx.block_h = block_h
        ctx.num_warps = num_warps
        if has_second:
            ctx.save_for_backward(a2d, mid2d, w_pa, w_p1, w_p2, rpa, rp1, rp2)
            return mid2d.view(orig_shape), o1_2d.view(orig_shape), o2_2d.view(orig_shape)
        ctx.save_for_backward(a2d, mid2d, w_pa, w_p1, rpa, rp1)
        return mid2d.view(orig_shape), o1_2d.view(orig_shape)

    @staticmethod
    def backward(ctx: Any, *grad_outputs: torch.Tensor):
        has_second = ctx.has_second
        orig_shape = ctx.orig_shape
        H = orig_shape[-1]
        if has_second:
            a2d, mid2d, w_pa, w_p1, w_p2, rpa, rp1, rp2 = ctx.saved_tensors
            dmid2d = grad_outputs[0].reshape(-1, H).contiguous()
            do1_2d = grad_outputs[1].reshape(-1, H).contiguous()
            do2_2d = grad_outputs[2].reshape(-1, H).contiguous()
        else:
            a2d, mid2d, w_pa, w_p1, rpa, rp1 = ctx.saved_tensors
            w_p2, rp2 = w_p1, rp1
            dmid2d = grad_outputs[0].reshape(-1, H).contiguous()
            do1_2d = grad_outputs[1].reshape(-1, H).contiguous()
            do2_2d = do1_2d

        N = a2d.shape[0]
        compute_dwpa = bool(ctx.needs_input_grad[2])
        compute_dwp1 = bool(ctx.needs_input_grad[4])
        compute_dwp2 = bool(has_second and ctx.needs_input_grad[6])
        sm_count = torch.cuda.get_device_properties(a2d.device).multi_processor_count
        num_progs = min(N, max(sm_count * 2, 64))

        da2d = torch.empty_like(a2d)
        dres2d = torch.empty_like(a2d)
        dwpa_part = torch.empty((num_progs, H), device=a2d.device, dtype=torch.float32) if compute_dwpa else rpa
        dwp1_part = torch.empty((num_progs, H), device=a2d.device, dtype=torch.float32) if compute_dwp1 else rpa
        dwp2_part = torch.empty((num_progs, H), device=a2d.device, dtype=torch.float32) if compute_dwp2 else rpa

        _post_attn_res_pre_ffn_bwd_kernel[(num_progs,)](
            dmid2d,
            do1_2d,
            do2_2d,
            a2d,
            mid2d,
            w_pa,
            w_p1,
            w_p2,
            rpa,
            rp1,
            rp2,
            da2d,
            dres2d,
            dwpa_part,
            dwp1_part,
            dwp2_part,
            dmid2d.stride(0),
            do1_2d.stride(0),
            do2_2d.stride(0),
            a2d.stride(0),
            mid2d.stride(0),
            da2d.stride(0),
            dres2d.stride(0),
            N,
            H,
            HAS_SECOND=has_second,
            COMPUTE_DWPA=compute_dwpa,
            COMPUTE_DWP1=compute_dwp1,
            COMPUTE_DWP2=compute_dwp2,
            BLOCK_H=ctx.block_h,
            num_warps=ctx.num_warps,
        )
        dwpa = dwpa_part.sum(dim=0).to(w_pa.dtype) if compute_dwpa else None
        dwp1 = dwp1_part.sum(dim=0).to(w_p1.dtype) if compute_dwp1 else None
        dwp2 = dwp2_part.sum(dim=0).to(w_p2.dtype) if compute_dwp2 else None
        return da2d.view(orig_shape), dres2d.view(orig_shape), dwpa, None, dwp1, None, dwp2, None


class _FusedPostFFNMergeResScaleFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        mlp_out: torch.Tensor,
        moe_out: torch.Tensor,
        residual: torch.Tensor,
        w1: torch.Tensor,
        eps1: float,
        w2: torch.Tensor,
        eps2: float,
        wpf: torch.Tensor,
        eps_pf: float,
        layer_scalar: torch.Tensor | None,
    ) -> torch.Tensor:
        orig_shape = mlp_out.shape
        H = orig_shape[-1]
        m1_2d = mlp_out.reshape(-1, H).contiguous()
        m2_2d = moe_out.reshape(-1, H).contiguous()
        res2d = residual.reshape(-1, H).contiguous()
        N = m1_2d.shape[0]
        block_h = triton.next_power_of_2(H)
        num_warps = 8 if block_h >= 4096 else 4
        has_scale = layer_scalar is not None

        out2d = torch.empty_like(m1_2d)
        r1 = torch.empty((N,), device=m1_2d.device, dtype=torch.float32)
        r2 = torch.empty((N,), device=m1_2d.device, dtype=torch.float32)
        rpf = torch.empty((N,), device=m1_2d.device, dtype=torch.float32)

        _post_ffn_merge_res_scale_fwd_kernel[(N,)](
            m1_2d,
            m2_2d,
            res2d,
            w1,
            w2,
            wpf,
            layer_scalar if has_scale else r1,
            out2d,
            r1,
            r2,
            rpf,
            m1_2d.stride(0),
            m2_2d.stride(0),
            res2d.stride(0),
            out2d.stride(0),
            H,
            eps1,
            eps2,
            eps_pf,
            HAS_SCALE=has_scale,
            BLOCK_H=block_h,
            num_warps=num_warps,
        )
        ctx.orig_shape = orig_shape
        ctx.has_scale = has_scale
        ctx.block_h = block_h
        ctx.num_warps = num_warps
        if has_scale:
            ctx.save_for_backward(m1_2d, m2_2d, w1, w2, wpf, layer_scalar, r1, r2, rpf)
        else:
            ctx.save_for_backward(m1_2d, m2_2d, w1, w2, wpf, r1, r2, rpf)
        return out2d.view(orig_shape)

    @staticmethod
    def backward(ctx: Any, dy: torch.Tensor):
        has_scale = ctx.has_scale
        orig_shape = ctx.orig_shape
        H = orig_shape[-1]
        if has_scale:
            m1_2d, m2_2d, w1, w2, wpf, layer_scalar, r1, r2, rpf = ctx.saved_tensors
        else:
            m1_2d, m2_2d, w1, w2, wpf, r1, r2, rpf = ctx.saved_tensors
            layer_scalar = r1

        dy2d = dy.reshape(-1, H).contiguous()
        N = m1_2d.shape[0]
        compute_dw1 = bool(ctx.needs_input_grad[3])
        compute_dw2 = bool(ctx.needs_input_grad[5])
        compute_dwpf = bool(ctx.needs_input_grad[7])
        sm_count = torch.cuda.get_device_properties(m1_2d.device).multi_processor_count
        num_progs = min(N, max(sm_count * 2, 64))

        dm1_2d = torch.empty_like(m1_2d)
        dm2_2d = torch.empty_like(m2_2d)
        dres2d = torch.empty_like(m1_2d)
        dw1_part = torch.empty((num_progs, H), device=m1_2d.device, dtype=torch.float32) if compute_dw1 else r1
        dw2_part = torch.empty((num_progs, H), device=m1_2d.device, dtype=torch.float32) if compute_dw2 else r1
        dwpf_part = torch.empty((num_progs, H), device=m1_2d.device, dtype=torch.float32) if compute_dwpf else r1

        _post_ffn_merge_res_scale_bwd_kernel[(num_progs,)](
            dy2d,
            m1_2d,
            m2_2d,
            w1,
            w2,
            wpf,
            layer_scalar,
            r1,
            r2,
            rpf,
            dm1_2d,
            dm2_2d,
            dres2d,
            dw1_part,
            dw2_part,
            dwpf_part,
            dy2d.stride(0),
            m1_2d.stride(0),
            m2_2d.stride(0),
            dm1_2d.stride(0),
            dm2_2d.stride(0),
            dres2d.stride(0),
            N,
            H,
            HAS_SCALE=has_scale,
            COMPUTE_DW1=compute_dw1,
            COMPUTE_DW2=compute_dw2,
            COMPUTE_DWPF=compute_dwpf,
            BLOCK_H=ctx.block_h,
            num_warps=ctx.num_warps,
        )
        dw1 = dw1_part.sum(dim=0).to(w1.dtype) if compute_dw1 else None
        dw2 = dw2_part.sum(dim=0).to(w2.dtype) if compute_dw2 else None
        dwpf = dwpf_part.sum(dim=0).to(wpf.dtype) if compute_dwpf else None
        return (
            dm1_2d.view(orig_shape),
            dm2_2d.view(orig_shape),
            dres2d.view(orig_shape),
            dw1,
            None,
            dw2,
            None,
            dwpf,
            None,
            None,
        )


def fused_gemma4_post_attn_res_pre_ffn(
    attn_out: torch.Tensor,
    residual: torch.Tensor,
    w_pa: torch.Tensor,
    eps_pa: float,
    w_p1: torch.Tensor,
    eps_p1: float,
    w_p2: torch.Tensor | None = None,
    eps_p2: float = 0.0,
):
    if gemma4_fused_norms_enabled() and _use_triton(attn_out):
        return _FusedPostAttnResPreFFNFn.apply(
            attn_out, residual, w_pa, float(eps_pa), w_p1, float(eps_p1), w_p2, float(eps_p2)
        )
    mid = residual + _gemma4_rmsnorm_eager(attn_out, w_pa, eps_pa)
    o1 = _gemma4_rmsnorm_eager(mid, w_p1, eps_p1)
    if w_p2 is not None:
        return mid, o1, _gemma4_rmsnorm_eager(mid, w_p2, eps_p2)
    return mid, o1


def fused_gemma4_post_ffn_merge_res_scale(
    mlp_out: torch.Tensor,
    moe_out: torch.Tensor,
    residual: torch.Tensor,
    w1: torch.Tensor,
    eps1: float,
    w2: torch.Tensor,
    eps2: float,
    wpf: torch.Tensor,
    eps_pf: float,
    layer_scalar: torch.Tensor | None = None,
) -> torch.Tensor:
    if (
        gemma4_fused_norms_enabled()
        and _use_triton(mlp_out)
        and (layer_scalar is None or (layer_scalar.numel() == 1 and not layer_scalar.requires_grad))
    ):
        return _FusedPostFFNMergeResScaleFn.apply(
            mlp_out, moe_out, residual, w1, float(eps1), w2, float(eps2), wpf, float(eps_pf), layer_scalar
        )
    h1 = _gemma4_rmsnorm_eager(mlp_out, w1, eps1)
    h2 = _gemma4_rmsnorm_eager(moe_out, w2, eps2)
    out = residual + _gemma4_rmsnorm_eager(h1 + h2, wpf, eps_pf)
    if layer_scalar is not None:
        out = out * layer_scalar
    return out
