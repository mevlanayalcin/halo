"""Atomic-free fused Triton kernel for Nemotron-H's grouped gated RMSNorm.

``NemotronHRMSNormGated`` multiplies ``hidden_states`` by ``silu(gate)`` in fp32, normalizes each group of
``group_size`` channels independently, casts back to ``hidden_states.dtype``, and multiplies by ``weight``.
Upstream runs eight eager PyTorch ops and caches multiple fp32 activation tensors per Mamba layer; this kernel fuses
the forward into one HBM pass (saving only the scalar per-group ``rstd``) and recomputes the gate in a persistent,
atomic-free backward kernel. Disable with ``HALO_NEMOTRON_NORM_KERNEL=0``.
"""

from __future__ import annotations

import os

import torch
import triton
import triton.language as tl

_MAX_GROUP_BLOCK = 8192


def nemotron_norm_kernel_enabled() -> bool:
    return os.environ.get("HALO_NEMOTRON_NORM_KERNEL", "1").strip().lower() not in ("0", "false", "no", "off")


@triton.jit
def _grouped_rms_norm_gated_fwd_kernel(
    x_ptr,
    g_ptr,
    w_ptr,
    y_ptr,
    rstd_ptr,
    stride_xm,
    stride_gm,
    stride_ym,
    n_groups,
    group_size,
    eps,
    HAS_GATE: tl.constexpr,
    BLOCK_G: tl.constexpr,
):
    row = tl.program_id(0)
    grp = tl.program_id(1)
    offs = tl.arange(0, BLOCK_G)
    mask = offs < group_size
    ch = grp * group_size + offs

    x = tl.load(x_ptr + row * stride_xm + ch, mask=mask, other=0.0)
    z = x.to(tl.float32)
    if HAS_GATE:
        g = tl.load(g_ptr + row * stride_gm + ch, mask=mask, other=0.0).to(tl.float32)
        z = z * (g * tl.sigmoid(g))

    var = tl.sum(z * z, axis=0) / group_size
    rstd = tl.math.rsqrt(var + eps)
    tl.store(rstd_ptr + row * n_groups + grp, rstd)

    y_norm = (z * rstd).to(x_ptr.dtype.element_ty)
    w = tl.load(w_ptr + ch, mask=mask, other=0.0)
    out = w * y_norm
    tl.store(y_ptr + row * stride_ym + ch, out.to(y_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _grouped_rms_norm_gated_bwd_kernel(
    x_ptr,
    g_ptr,
    w_ptr,
    rstd_ptr,
    dy_ptr,
    dx_ptr,
    dg_ptr,
    dw_partial_ptr,
    stride_xm,
    stride_gm,
    stride_dym,
    stride_dxm,
    stride_dgm,
    stride_dw_chunk,
    n_rows,
    n_groups,
    group_size,
    num_chunks,
    HAS_GATE: tl.constexpr,
    NEEDS_X: tl.constexpr,
    NEEDS_G: tl.constexpr,
    NEEDS_W: tl.constexpr,
    BLOCK_G: tl.constexpr,
):
    chunk_id = tl.program_id(0)
    grp = tl.program_id(1)
    offs = tl.arange(0, BLOCK_G)
    mask = offs < group_size
    ch = grp * group_size + offs

    w_raw = tl.load(w_ptr + ch, mask=mask, other=0.0)
    w_f32 = w_raw.to(tl.float32)
    dw_acc = tl.zeros([BLOCK_G], dtype=tl.float32)

    inv_gs = 1.0 / group_size
    row_start = chunk_id
    for row in range(row_start, n_rows, num_chunks):
        x_raw = tl.load(x_ptr + row * stride_xm + ch, mask=mask, other=0.0)
        x_f32 = x_raw.to(tl.float32)
        dy_raw = tl.load(dy_ptr + row * stride_dym + ch, mask=mask, other=0.0)
        dy_f32 = dy_raw.to(tl.float32)
        rstd = tl.load(rstd_ptr + row * n_groups + grp)

        if HAS_GATE:
            g_f32 = tl.load(g_ptr + row * stride_gm + ch, mask=mask, other=0.0).to(tl.float32)
            sig = tl.sigmoid(g_f32)
            silu_g = g_f32 * sig
            z = x_f32 * silu_g
        else:
            sig = 0.0
            silu_g = 1.0
            g_f32 = 0.0
            z = x_f32

        y_norm_f32 = z * rstd
        if NEEDS_W:
            y_norm_cast = y_norm_f32.to(x_ptr.dtype.element_ty).to(tl.float32)
            dw_acc += dy_f32 * y_norm_cast

        if NEEDS_X or NEEDS_G:
            dy_w = dy_f32 * w_f32
            c = tl.sum(dy_w * y_norm_f32, axis=0) * inv_gs
            dz = rstd * (dy_w - y_norm_f32 * c)
            if HAS_GATE:
                if NEEDS_X:
                    tl.store(dx_ptr + row * stride_dxm + ch, (dz * silu_g).to(dx_ptr.dtype.element_ty), mask=mask)
                if NEEDS_G:
                    dsilu_g = sig * (1.0 + g_f32 * (1.0 - sig))
                    tl.store(
                        dg_ptr + row * stride_dgm + ch,
                        (dz * x_f32 * dsilu_g).to(dg_ptr.dtype.element_ty),
                        mask=mask,
                    )
            elif NEEDS_X:
                tl.store(dx_ptr + row * stride_dxm + ch, dz.to(dx_ptr.dtype.element_ty), mask=mask)

    if NEEDS_W:
        tl.store(dw_partial_ptr + chunk_id * stride_dw_chunk + ch, dw_acc, mask=mask)


class _NemotronGroupedRMSNormGated(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        gate: torch.Tensor | None,
        weight: torch.Tensor,
        group_size: int,
        eps: float,
    ) -> torch.Tensor:
        orig_shape = hidden_states.shape
        last_dim = orig_shape[-1]
        n_groups = last_dim // group_size
        x_2d = hidden_states.reshape(-1, last_dim).contiguous()
        n_rows = x_2d.shape[0]
        has_gate = gate is not None
        g_2d = gate.reshape(-1, last_dim).contiguous() if has_gate else x_2d
        w_c = weight.contiguous()

        out_dtype = torch.promote_types(hidden_states.dtype, weight.dtype)
        y_2d = torch.empty((n_rows, last_dim), device=x_2d.device, dtype=out_dtype)
        rstd = torch.empty((n_rows, n_groups), device=x_2d.device, dtype=torch.float32)

        block_g = triton.next_power_of_2(group_size)
        num_warps = 4 if block_g <= 512 else (8 if block_g <= 2048 else 16)
        _grouped_rms_norm_gated_fwd_kernel[(n_rows, n_groups)](
            x_2d,
            g_2d,
            w_c,
            y_2d,
            rstd,
            x_2d.stride(0),
            g_2d.stride(0),
            y_2d.stride(0),
            n_groups,
            group_size,
            float(eps),
            HAS_GATE=has_gate,
            BLOCK_G=block_g,
            num_warps=num_warps,
        )

        if has_gate:
            ctx.save_for_backward(x_2d, g_2d, w_c, rstd)
        else:
            ctx.save_for_backward(x_2d, w_c, rstd)
        ctx.has_gate = has_gate
        ctx.orig_shape = orig_shape
        ctx.group_size = group_size
        ctx.n_groups = n_groups
        return y_2d.view(orig_shape)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        has_gate = ctx.has_gate
        if has_gate:
            x_2d, g_2d, w_c, rstd = ctx.saved_tensors
        else:
            x_2d, w_c, rstd = ctx.saved_tensors
            g_2d = x_2d

        needs_x, needs_g, needs_w = ctx.needs_input_grad[0], (has_gate and ctx.needs_input_grad[1]), ctx.needs_input_grad[2]
        n_rows, last_dim = x_2d.shape
        group_size = ctx.group_size
        n_groups = ctx.n_groups
        dy_2d = grad_output.reshape(n_rows, last_dim).contiguous()

        dx_2d = torch.empty_like(x_2d) if needs_x else x_2d
        dg_2d = torch.empty_like(g_2d) if needs_g else g_2d

        sm_count = torch.cuda.get_device_properties(x_2d.device).multi_processor_count
        # Target enough persistent chunks so (num_chunks * n_groups) saturates all SMs with low partial-sum overhead.
        target_chunks = max(1, (sm_count * 4 + n_groups - 1) // n_groups)
        num_chunks = min(n_rows, target_chunks) if n_rows > 0 else 1
        dw_partial = (
            torch.empty((num_chunks, last_dim), device=x_2d.device, dtype=torch.float32)
            if needs_w
            else torch.empty((1, 1), device=x_2d.device, dtype=torch.float32)
        )

        block_g = triton.next_power_of_2(group_size)
        num_warps = 4 if block_g <= 512 else (8 if block_g <= 2048 else 16)
        if n_rows > 0:
            _grouped_rms_norm_gated_bwd_kernel[(num_chunks, n_groups)](
                x_2d,
                g_2d,
                w_c,
                rstd,
                dy_2d,
                dx_2d,
                dg_2d,
                dw_partial,
                x_2d.stride(0),
                g_2d.stride(0),
                dy_2d.stride(0),
                dx_2d.stride(0),
                dg_2d.stride(0),
                dw_partial.stride(0),
                n_rows,
                n_groups,
                group_size,
                num_chunks,
                HAS_GATE=has_gate,
                NEEDS_X=needs_x,
                NEEDS_G=needs_g,
                NEEDS_W=needs_w,
                BLOCK_G=block_g,
                num_warps=num_warps,
            )

        dx = dx_2d.view(ctx.orig_shape) if needs_x else None
        dg = dg_2d.view(ctx.orig_shape) if needs_g else None
        dw = (
            (dw_partial.sum(dim=0) if n_rows > 0 else torch.zeros_like(w_c, dtype=torch.float32)).to(w_c.dtype)
            if needs_w
            else None
        )
        return dx, dg, dw, None, None


def fused_nemotron_grouped_rms_norm_gated(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    group_size: int,
    eps: float,
    gate: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Fused grouped gated RMSNorm on CUDA when eligible, or ``None`` to let the caller run eager."""
    if not nemotron_norm_kernel_enabled() or not hidden_states.is_cuda:
        return None
    if hidden_states.numel() == 0 or group_size <= 0 or group_size > _MAX_GROUP_BLOCK:
        return None
    if hidden_states.shape[-1] % group_size != 0:
        return None
    if gate is not None and gate.shape != hidden_states.shape:
        return None
    return _NemotronGroupedRMSNormGated.apply(hidden_states, gate, weight, group_size, eps)
