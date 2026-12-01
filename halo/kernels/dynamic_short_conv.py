"""Atomic-free fused Triton kernel for Inkling 2's DynamicShortConvolution (unpacked and packed sequences),
eliminating the fp32 ``unfold`` and ``[B, S, H, K]`` weight materialization in forward and backward."""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

from halo.env import env_flag


def inkling2_dyn_conv_kernel_enabled() -> bool:
    return env_flag("HALO_INKLING2_DYN_CONV_KERNEL", True)


@triton.jit
def _dyn_conv_fwd_kernel(
    x_ptr,
    dyn_ptr,
    static_ptr,
    mask_ptr,
    pos_ptr,
    out_ptr,
    seq_len,
    hidden,
    num_heads,
    head_dim,
    inv_sqrt,
    K: tl.constexpr,
    HAS_MASK: tl.constexpr,
    HAS_POS: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    pid_t = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_b = tl.program_id(2)

    offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    m_t = offs_t < seq_len
    m_h = offs_h < hidden
    head_idx = offs_h // head_dim

    base_x = pid_b * seq_len * hidden
    base_d = pid_b * seq_len * num_heads * K
    base_m = pid_b * seq_len

    x_cur = tl.load(
        x_ptr + base_x + offs_t[:, None] * hidden + offs_h[None, :],
        mask=m_t[:, None] & m_h[None, :],
        other=0.0,
    ).to(tl.float32)

    pos_t = tl.load(pos_ptr + offs_t, mask=m_t, other=0) if HAS_POS else offs_t

    acc = tl.zeros((BLOCK_T, BLOCK_H), dtype=tl.float32)
    for k in tl.static_range(K):
        t_src = offs_t - k
        valid_src = m_t & (t_src >= 0) & (pos_t >= k)
        c_src = tl.load(
            x_ptr + base_x + tl.maximum(t_src, 0)[:, None] * hidden + offs_h[None, :],
            mask=valid_src[:, None] & m_h[None, :],
            other=0.0,
        ).to(tl.float32)
        if HAS_MASK:
            cm = tl.load(mask_ptr + base_m + tl.maximum(t_src, 0), mask=valid_src, other=0.0).to(tl.float32)
            c_src = c_src * cm[:, None]
        w_s = tl.load(static_ptr + k * hidden + offs_h, mask=m_h, other=0.0).to(tl.float32)
        w_d = tl.load(
            dyn_ptr + base_d + offs_t[:, None] * (num_heads * K) + head_idx[None, :] * K + k,
            mask=valid_src[:, None] & m_h[None, :],
            other=0.0,
        ).to(tl.float32)
        acc += tl.where(valid_src[:, None], c_src * (w_s[None, :] + w_d), 0.0)

    out = (acc + x_cur) * inv_sqrt
    tl.store(
        out_ptr + base_x + offs_t[:, None] * hidden + offs_h[None, :],
        out.to(out_ptr.dtype.element_ty),
        mask=m_t[:, None] & m_h[None, :],
    )


@triton.jit
def _dyn_conv_bwd_dx_kernel(
    dy_ptr,
    dyn_ptr,
    static_ptr,
    mask_ptr,
    pos_ptr,
    dx_ptr,
    seq_len,
    hidden,
    num_heads,
    head_dim,
    inv_sqrt,
    K: tl.constexpr,
    HAS_MASK: tl.constexpr,
    HAS_POS: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    pid_t = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_b = tl.program_id(2)

    offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    m_t = offs_t < seq_len
    m_h = offs_h < hidden
    head_idx = offs_h // head_dim

    base_x = pid_b * seq_len * hidden
    base_d = pid_b * seq_len * num_heads * K
    base_m = pid_b * seq_len

    g_cur = (
        tl.load(
            dy_ptr + base_x + offs_t[:, None] * hidden + offs_h[None, :],
            mask=m_t[:, None] & m_h[None, :],
            other=0.0,
        ).to(tl.float32)
        * inv_sqrt
    )

    grad_c = tl.zeros((BLOCK_T, BLOCK_H), dtype=tl.float32)
    for k in tl.static_range(K):
        t_dst = offs_t + k
        in_bounds = m_t & (t_dst < seq_len)
        t_clamped = tl.minimum(t_dst, seq_len - 1)
        if HAS_POS:
            pos_dst = tl.load(pos_ptr + t_clamped, mask=in_bounds, other=0)
            valid_dst = in_bounds & (pos_dst >= k)
        else:
            valid_dst = in_bounds
        g_dst = (
            tl.load(
                dy_ptr + base_x + t_clamped[:, None] * hidden + offs_h[None, :],
                mask=valid_dst[:, None] & m_h[None, :],
                other=0.0,
            ).to(tl.float32)
            * inv_sqrt
        )
        w_s = tl.load(static_ptr + k * hidden + offs_h, mask=m_h, other=0.0).to(tl.float32)
        w_d = tl.load(
            dyn_ptr + base_d + t_clamped[:, None] * (num_heads * K) + head_idx[None, :] * K + k,
            mask=valid_dst[:, None] & m_h[None, :],
            other=0.0,
        ).to(tl.float32)
        grad_c += tl.where(valid_dst[:, None], g_dst * (w_s[None, :] + w_d), 0.0)

    if HAS_MASK:
        cm = tl.load(mask_ptr + base_m + offs_t, mask=m_t, other=0.0).to(tl.float32)
        grad_c = grad_c * cm[:, None]

    tl.store(
        dx_ptr + base_x + offs_t[:, None] * hidden + offs_h[None, :],
        (g_cur + grad_c).to(dx_ptr.dtype.element_ty),
        mask=m_t[:, None] & m_h[None, :],
    )


@triton.jit
def _dyn_conv_bwd_ddyn_kernel(
    x_ptr,
    dy_ptr,
    mask_ptr,
    pos_ptr,
    ddyn_ptr,
    seq_len,
    hidden,
    num_heads,
    head_dim,
    inv_sqrt,
    K: tl.constexpr,
    HAS_MASK: tl.constexpr,
    HAS_POS: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_HD: tl.constexpr,
):
    pid_t = tl.program_id(0)
    pid_head = tl.program_id(1)
    pid_b = tl.program_id(2)

    offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    m_t = offs_t < seq_len
    base_x = pid_b * seq_len * hidden
    base_d = pid_b * seq_len * num_heads * K
    base_m = pid_b * seq_len
    h_start = pid_head * head_dim

    pos_t = tl.load(pos_ptr + offs_t, mask=m_t, other=0) if HAS_POS else offs_t

    for k in tl.static_range(K):
        t_src = offs_t - k
        valid_src = m_t & (t_src >= 0) & (pos_t >= k)
        acc = tl.zeros((BLOCK_T,), dtype=tl.float32)
        for h_off in range(0, head_dim, BLOCK_HD):
            offs_hd = h_off + tl.arange(0, BLOCK_HD)
            m_hd = offs_hd < head_dim
            h_idx = h_start + offs_hd
            g = (
                tl.load(
                    dy_ptr + base_x + offs_t[:, None] * hidden + h_idx[None, :],
                    mask=valid_src[:, None] & m_hd[None, :],
                    other=0.0,
                ).to(tl.float32)
                * inv_sqrt
            )
            c = tl.load(
                x_ptr + base_x + tl.maximum(t_src, 0)[:, None] * hidden + h_idx[None, :],
                mask=valid_src[:, None] & m_hd[None, :],
                other=0.0,
            ).to(tl.float32)
            acc += tl.sum(g * c, axis=1)
        if HAS_MASK:
            cm = tl.load(mask_ptr + base_m + tl.maximum(t_src, 0), mask=valid_src, other=0.0).to(tl.float32)
            acc = acc * cm
        tl.store(
            ddyn_ptr + base_d + offs_t * (num_heads * K) + pid_head * K + k,
            acc.to(ddyn_ptr.dtype.element_ty),
            mask=m_t,
        )


@triton.jit
def _dyn_conv_bwd_dstatic_kernel(
    x_ptr,
    dy_ptr,
    mask_ptr,
    pos_ptr,
    partial_ptr,
    batch_size,
    seq_len,
    hidden,
    inv_sqrt,
    chunk_t,
    K: tl.constexpr,
    HAS_MASK: tl.constexpr,
    HAS_POS: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    pid_chunk = tl.program_id(0)
    pid_h = tl.program_id(1)
    k = tl.program_id(2)

    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    m_h = offs_h < hidden
    total = batch_size * seq_len
    start = pid_chunk * chunk_t
    end = tl.minimum(start + chunk_t, total)

    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    idx = start
    while idx < end:
        offs_flat = idx + tl.arange(0, BLOCK_T)
        m_f = offs_flat < end
        b_idx = offs_flat // seq_len
        t_idx = offs_flat - b_idx * seq_len
        t_src = t_idx - k
        if HAS_POS:
            pos_t = tl.load(pos_ptr + t_idx, mask=m_f, other=0)
            valid = m_f & (t_src >= 0) & (pos_t >= k)
        else:
            valid = m_f & (t_src >= 0)
        g = (
            tl.load(
                dy_ptr + (b_idx * seq_len + t_idx)[:, None] * hidden + offs_h[None, :],
                mask=valid[:, None] & m_h[None, :],
                other=0.0,
            ).to(tl.float32)
            * inv_sqrt
        )
        c = tl.load(
            x_ptr + (b_idx * seq_len + tl.maximum(t_src, 0))[:, None] * hidden + offs_h[None, :],
            mask=valid[:, None] & m_h[None, :],
            other=0.0,
        ).to(tl.float32)
        if HAS_MASK:
            cm = tl.load(mask_ptr + b_idx * seq_len + tl.maximum(t_src, 0), mask=valid, other=0.0).to(tl.float32)
            c = c * cm[:, None]
        acc += tl.sum(g * c, axis=0)
        idx += BLOCK_T

    tl.store(partial_ptr + (pid_chunk * K + k) * hidden + offs_h, acc, mask=m_h)


class _FusedDynamicShortConvFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        dynamic_weights: torch.Tensor,
        static_weight: torch.Tensor,
        conv_mask: torch.Tensor | None,
        positions: torch.Tensor | None,
    ) -> torch.Tensor:
        x_c = hidden_states.contiguous()
        dyn_c = dynamic_weights.contiguous()
        static_c = static_weight.contiguous()
        batch_size, seq_len, hidden = x_c.shape
        num_heads, kernel_size = dyn_c.shape[2], dyn_c.shape[3]
        head_dim = hidden // num_heads
        inv_sqrt = 1.0 / math.sqrt(2 * kernel_size + 1)

        has_mask = conv_mask is not None
        mask_c = conv_mask.contiguous() if has_mask else x_c
        has_pos = positions is not None
        pos_c = positions.contiguous() if has_pos else x_c

        out = torch.empty_like(x_c)
        block_t = 32
        block_h = min(128, triton.next_power_of_2(head_dim))
        _dyn_conv_fwd_kernel[(triton.cdiv(seq_len, block_t), triton.cdiv(hidden, block_h), batch_size)](
            x_c,
            dyn_c,
            static_c,
            mask_c,
            pos_c,
            out,
            seq_len,
            hidden,
            num_heads,
            head_dim,
            inv_sqrt,
            K=kernel_size,
            HAS_MASK=has_mask,
            HAS_POS=has_pos,
            BLOCK_T=block_t,
            BLOCK_H=block_h,
            num_warps=4,
        )
        if any(ctx.needs_input_grad[:3]):
            ctx.save_for_backward(x_c, dyn_c, static_c, mask_c if has_mask else None, pos_c if has_pos else None)
            ctx.meta = (batch_size, seq_len, hidden, num_heads, head_dim, kernel_size, inv_sqrt)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_c, dyn_c, static_c, mask_c, pos_c = ctx.saved_tensors
        batch_size, seq_len, hidden, num_heads, head_dim, kernel_size, inv_sqrt = ctx.meta
        dy_c = grad_out.contiguous()
        has_mask = mask_c is not None
        has_pos = pos_c is not None
        m_arg = mask_c if has_mask else x_c
        p_arg = pos_c if has_pos else x_c

        dx = None
        if ctx.needs_input_grad[0]:
            dx = torch.empty_like(x_c)
            block_t = 32
            block_h = min(128, triton.next_power_of_2(head_dim))
            _dyn_conv_bwd_dx_kernel[(triton.cdiv(seq_len, block_t), triton.cdiv(hidden, block_h), batch_size)](
                dy_c,
                dyn_c,
                static_c,
                m_arg,
                p_arg,
                dx,
                seq_len,
                hidden,
                num_heads,
                head_dim,
                inv_sqrt,
                K=kernel_size,
                HAS_MASK=has_mask,
                HAS_POS=has_pos,
                BLOCK_T=block_t,
                BLOCK_H=block_h,
                num_warps=4,
            )

        ddyn = None
        if ctx.needs_input_grad[1]:
            ddyn = torch.empty_like(dyn_c)
            block_hd = min(128, triton.next_power_of_2(head_dim))
            _dyn_conv_bwd_ddyn_kernel[(triton.cdiv(seq_len, 16), num_heads, batch_size)](
                x_c,
                dy_c,
                m_arg,
                p_arg,
                ddyn,
                seq_len,
                hidden,
                num_heads,
                head_dim,
                inv_sqrt,
                K=kernel_size,
                HAS_MASK=has_mask,
                HAS_POS=has_pos,
                BLOCK_T=16,
                BLOCK_HD=block_hd,
                num_warps=4,
            )

        dstatic = None
        if ctx.needs_input_grad[2]:
            total = batch_size * seq_len
            n_chunks = min(64, max(1, triton.cdiv(total, 256)))
            chunk_t = triton.cdiv(total, n_chunks)
            partial = torch.empty((n_chunks, kernel_size, hidden), device=x_c.device, dtype=torch.float32)
            _dyn_conv_bwd_dstatic_kernel[(n_chunks, triton.cdiv(hidden, 128), kernel_size)](
                x_c,
                dy_c,
                m_arg,
                p_arg,
                partial,
                batch_size,
                seq_len,
                hidden,
                inv_sqrt,
                chunk_t,
                K=kernel_size,
                HAS_MASK=has_mask,
                HAS_POS=has_pos,
                BLOCK_T=32,
                BLOCK_H=128,
                num_warps=4,
            )
            dstatic = partial.sum(dim=0).to(static_c.dtype)

        return dx, ddyn, dstatic, None, None


def fused_dynamic_short_conv(
    hidden_states: torch.Tensor,
    dynamic_weights: torch.Tensor,
    static_weight: torch.Tensor,
    conv_mask: torch.Tensor | None = None,
    positions: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Runs the atomic-free Triton DynamicShortConvolution on CUDA, or returns ``None`` for eager fallback."""
    if not (hidden_states.is_cuda and inkling2_dyn_conv_kernel_enabled()):
        return None
    kernel_size = dynamic_weights.shape[-1]
    if kernel_size > 16 or hidden_states.shape[-1] % dynamic_weights.shape[-2] != 0:
        return None
    if conv_mask is not None and conv_mask.dim() != 2:
        return None
    return _FusedDynamicShortConvFn.apply(hidden_states, dynamic_weights, static_weight, conv_mask, positions)
