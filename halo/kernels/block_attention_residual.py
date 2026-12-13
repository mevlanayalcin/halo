"""Atomic-free Triton kernels for Inkling 2's block-attention and message-attention residuals, fusing RMS normalization,
block-query attention and weighted state mixing without materializing the stacked fp32 block tensor."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.env import env_flag

_MAX_BLOCK_H = 4096
_BWD_PARTITIONS = 128
_bar_norm_modes: dict[type, tuple[bool, bool]] = {}


def block_attention_residual_kernel_enabled() -> bool:
    return env_flag("HALO_INKLING2_BAR_KERNEL", True)


def _block_h(hidden: int) -> int:
    return min(_MAX_BLOCK_H, max(64, triton.next_power_of_2(hidden)))


def _probe_norm_mode(norm: torch.nn.Module) -> tuple[bool, bool] | None:
    """Returns ``(has_weight, gemma_one_plus_weight)`` for a standard or Gemma-style RMSNorm, else ``None``."""
    norm_cls = type(norm)
    cached = _bar_norm_modes.get(norm_cls)
    if cached is not None:
        return cached
    weight = getattr(norm, "weight", None)
    eps = getattr(norm, "eps", getattr(norm, "variance_epsilon", None))
    if eps is None:
        return None
    if weight is None:
        _bar_norm_modes[norm_cls] = (False, False)
        return (False, False)
    if weight.ndim != 1:
        return None
    # Distinguish Gemma-style ``x * rstd * (1 + w)`` from standard ``x * rstd * w`` using the module's own forward.
    with torch.no_grad():
        probe = torch.ones((1, weight.shape[0]), device=weight.device, dtype=torch.float32)
        out = norm(probe).float()
        w = weight.detach().float()
        rstd = torch.rsqrt(probe.pow(2).mean(-1, keepdim=True) + float(eps))
        std_err = (out - probe * rstd * w).abs().max().item()
        gemma_err = (out - probe * rstd * (1.0 + w)).abs().max().item()
    if min(std_err, gemma_err) > 1e-2:
        return None
    mode = (True, gemma_err < std_err)
    _bar_norm_modes[norm_cls] = mode
    return mode


@triton.jit(do_not_specialize=["T", "H", "eps", "inv_sqrt_h"])
def _bar_fwd_stats_kernel(
    block_ptr,
    partial_ptr,
    norm_w_ptr,
    query_ptr,
    weights_ptr,
    inv_rms_ptr,
    T,
    H,
    eps,
    inv_sqrt_h,
    K: tl.constexpr,
    M: tl.constexpr,
    M_PAD: tl.constexpr,
    Q: tl.constexpr,
    Q_PAD: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    GEMMA_NORM: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Single-read pass per token over all M = K + 1 block states for all Q queries simultaneously."""
    t = tl.program_id(0).to(tl.int64)
    if t >= T:
        return
    k_idx = tl.arange(0, M_PAD)
    q_idx = tl.arange(0, Q_PAD)
    q_mask = q_idx < Q
    logits_mat = tl.full([M_PAD, Q_PAD], -1.0e30, dtype=tl.float32)

    for k in tl.static_range(M):
        acc_sq = tl.zeros([BLOCK_H], dtype=tl.float32)
        acc_dot = tl.zeros([Q_PAD, BLOCK_H], dtype=tl.float32)
        for h0 in range(0, H, BLOCK_H):
            offs = h0 + tl.arange(0, BLOCK_H)
            mask = offs < H
            if k < K:
                x = tl.load(block_ptr + (t * K + k) * H + offs, mask=mask, other=0.0).to(tl.float32)
            else:
                x = tl.load(partial_ptr + t * H + offs, mask=mask, other=0.0).to(tl.float32)
            acc_sq += x * x
            if HAS_WEIGHT:
                w = tl.load(norm_w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
                xw = x * (1.0 + w) if GEMMA_NORM else x * w
            else:
                xw = x
            qv = tl.load(
                query_ptr + q_idx[:, None] * H + offs[None, :],
                mask=q_mask[:, None] & mask[None, :],
                other=0.0,
            ).to(tl.float32)
            acc_dot += xw[None, :] * qv
        ir = tl.rsqrt(tl.sum(acc_sq, axis=0) / H + eps)
        tl.store(inv_rms_ptr + t * M + k, ir)
        logit_k = tl.sum(acc_dot, axis=1) * ir * inv_sqrt_h
        logits_mat = tl.where((k_idx[:, None] == k) & q_mask[None, :], logit_k[None, :], logits_mat)

    m_val = tl.max(logits_mat, axis=0)
    exps = tl.where((k_idx[:, None] < M) & q_mask[None, :], tl.exp(logits_mat - m_val[None, :]), 0.0)
    probs = exps / tl.maximum(tl.sum(exps, axis=0)[None, :], 1.0e-30)
    tl.store(
        weights_ptr + (t * M + k_idx[:, None]) * Q + q_idx[None, :],
        probs,
        mask=(k_idx[:, None] < M) & q_mask[None, :],
    )


@triton.jit(do_not_specialize=["T", "H"])
def _bar_fwd_mix_kernel(
    block_ptr,
    partial_ptr,
    norm_w_ptr,
    weights_ptr,
    inv_rms_ptr,
    out_ptr,
    T,
    H,
    K: tl.constexpr,
    M: tl.constexpr,
    Q: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    GEMMA_NORM: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Tiled over (T, cdiv(H, BLOCK_H)) to mix normalized block states into Q output streams."""
    t = tl.program_id(0).to(tl.int64)
    h_blk = tl.program_id(1).to(tl.int64)
    offs = h_blk * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = offs < H
    if HAS_WEIGHT:
        nw = tl.load(norm_w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        nw = (1.0 + nw) if GEMMA_NORM else nw
    if Q == 1:
        acc0 = tl.zeros([BLOCK_H], dtype=tl.float32)
        for k in tl.static_range(M):
            ir = tl.load(inv_rms_ptr + t * M + k)
            wk0 = tl.load(weights_ptr + (t * M + k) * Q)
            if k < K:
                x = tl.load(block_ptr + (t * K + k) * H + offs, mask=mask, other=0.0).to(tl.float32)
            else:
                x = tl.load(partial_ptr + t * H + offs, mask=mask, other=0.0).to(tl.float32)
            n = (x * ir * nw) if HAS_WEIGHT else (x * ir)
            acc0 += wk0 * n
        tl.store(out_ptr + t * H + offs, acc0, mask=mask)
    elif Q == 4:
        acc0 = tl.zeros([BLOCK_H], dtype=tl.float32)
        acc1 = tl.zeros([BLOCK_H], dtype=tl.float32)
        acc2 = tl.zeros([BLOCK_H], dtype=tl.float32)
        acc3 = tl.zeros([BLOCK_H], dtype=tl.float32)
        for k in tl.static_range(M):
            ir = tl.load(inv_rms_ptr + t * M + k)
            w_base = weights_ptr + (t * M + k) * 4
            w0 = tl.load(w_base)
            w1 = tl.load(w_base + 1)
            w2 = tl.load(w_base + 2)
            w3 = tl.load(w_base + 3)
            if k < K:
                x = tl.load(block_ptr + (t * K + k) * H + offs, mask=mask, other=0.0).to(tl.float32)
            else:
                x = tl.load(partial_ptr + t * H + offs, mask=mask, other=0.0).to(tl.float32)
            n = (x * ir * nw) if HAS_WEIGHT else (x * ir)
            acc0 += w0 * n
            acc1 += w1 * n
            acc2 += w2 * n
            acc3 += w3 * n
        tl.store(out_ptr + (0 * T + t) * H + offs, acc0, mask=mask)
        tl.store(out_ptr + (1 * T + t) * H + offs, acc1, mask=mask)
        tl.store(out_ptr + (2 * T + t) * H + offs, acc2, mask=mask)
        tl.store(out_ptr + (3 * T + t) * H + offs, acc3, mask=mask)
    else:
        for q in tl.static_range(Q):
            acc = tl.zeros([BLOCK_H], dtype=tl.float32)
            for k in tl.static_range(M):
                ir = tl.load(inv_rms_ptr + t * M + k)
                wkq = tl.load(weights_ptr + (t * M + k) * Q + q)
                if k < K:
                    x = tl.load(block_ptr + (t * K + k) * H + offs, mask=mask, other=0.0).to(tl.float32)
                else:
                    x = tl.load(partial_ptr + t * H + offs, mask=mask, other=0.0).to(tl.float32)
                n = (x * ir * nw) if HAS_WEIGHT else (x * ir)
                acc += wkq * n
            tl.store(out_ptr + (q * T + t) * H + offs, acc, mask=mask)


@triton.jit(do_not_specialize=["T", "H", "inv_sqrt_h"])
def _bar_bwd_dlogits_kernel(
    block_ptr,
    partial_ptr,
    norm_w_ptr,
    dout_ptr,
    weights_ptr,
    inv_rms_ptr,
    dlogits_ptr,
    T,
    H,
    inv_sqrt_h,
    K: tl.constexpr,
    M: tl.constexpr,
    M_PAD: tl.constexpr,
    Q: tl.constexpr,
    Q_PAD: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    GEMMA_NORM: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Single-read softmax backward across all Q queries per token."""
    t = tl.program_id(0).to(tl.int64)
    if t >= T:
        return
    k_idx = tl.arange(0, M_PAD)
    q_idx = tl.arange(0, Q_PAD)
    q_mask = q_idx < Q
    dw_mat = tl.zeros([M_PAD, Q_PAD], dtype=tl.float32)
    w_mat = tl.load(
        weights_ptr + (t * M + k_idx[:, None]) * Q + q_idx[None, :],
        mask=(k_idx[:, None] < M) & q_mask[None, :],
        other=0.0,
    )
    for k in tl.static_range(M):
        ir = tl.load(inv_rms_ptr + t * M + k)
        acc = tl.zeros([Q_PAD, BLOCK_H], dtype=tl.float32)
        for h0 in range(0, H, BLOCK_H):
            offs = h0 + tl.arange(0, BLOCK_H)
            mask = offs < H
            if k < K:
                x = tl.load(block_ptr + (t * K + k) * H + offs, mask=mask, other=0.0).to(tl.float32)
            else:
                x = tl.load(partial_ptr + t * H + offs, mask=mask, other=0.0).to(tl.float32)
            n = x * ir
            if HAS_WEIGHT:
                nw = tl.load(norm_w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
                n = n * (1.0 + nw) if GEMMA_NORM else n * nw
            do = tl.load(
                dout_ptr + (q_idx[:, None] * T + t) * H + offs[None, :],
                mask=q_mask[:, None] & mask[None, :],
                other=0.0,
            ).to(tl.float32)
            acc += do * n[None, :]
        dw_k = tl.sum(acc, axis=1)
        dw_mat = tl.where((k_idx[:, None] == k) & q_mask[None, :], dw_k[None, :], dw_mat)
    wdw = tl.sum(w_mat * dw_mat, axis=0)
    dlogits = w_mat * (dw_mat - wdw[None, :]) * inv_sqrt_h
    tl.store(
        dlogits_ptr + (t * M + k_idx[:, None]) * Q + q_idx[None, :],
        dlogits,
        mask=(k_idx[:, None] < M) & q_mask[None, :],
    )


@triton.jit(do_not_specialize=["T", "H"])
def _bar_bwd_dx_kernel(
    block_ptr,
    partial_ptr,
    norm_w_ptr,
    query_ptr,
    dout_ptr,
    weights_ptr,
    inv_rms_ptr,
    dlogits_ptr,
    dblock_ptr,
    dpartial_ptr,
    T,
    H,
    K: tl.constexpr,
    M: tl.constexpr,
    Q: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    GEMMA_NORM: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Atomic-free input gradient pass for block_states and partial_block_states."""
    t = tl.program_id(0).to(tl.int64)
    if t >= T:
        return
    if H <= BLOCK_H:
        offs = tl.arange(0, BLOCK_H)
        mask = offs < H
        if HAS_WEIGHT:
            nw = tl.load(norm_w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            nw_eff = (1.0 + nw) if GEMMA_NORM else nw
        for k in tl.static_range(M):
            ir = tl.load(inv_rms_ptr + t * M + k)
            if k < K:
                x = tl.load(block_ptr + (t * K + k) * H + offs, mask=mask, other=0.0).to(tl.float32)
            else:
                x = tl.load(partial_ptr + t * H + offs, mask=mask, other=0.0).to(tl.float32)
            dn = tl.zeros([BLOCK_H], dtype=tl.float32)
            for q in tl.static_range(Q):
                wkq = tl.load(weights_ptr + (t * M + k) * Q + q)
                dlkq = tl.load(dlogits_ptr + (t * M + k) * Q + q)
                do = tl.load(dout_ptr + (q * T + t) * H + offs, mask=mask, other=0.0).to(tl.float32)
                qv = tl.load(query_ptr + q * H + offs, mask=mask, other=0.0).to(tl.float32)
                dn += wkq * do + dlkq * qv
            g = (dn * nw_eff) if HAS_WEIGHT else dn
            c_k = (ir * ir * ir / H) * tl.sum(g * x, axis=0)
            dx = ir * g - c_k * x
            if k < K:
                tl.store(dblock_ptr + (t * K + k) * H + offs, dx.to(dblock_ptr.dtype.element_ty), mask=mask)
            else:
                tl.store(dpartial_ptr + t * H + offs, dx.to(dpartial_ptr.dtype.element_ty), mask=mask)
    else:
        for k in tl.static_range(M):
            ir = tl.load(inv_rms_ptr + t * M + k)
            acc_gx = tl.zeros([BLOCK_H], dtype=tl.float32)
            for h0 in range(0, H, BLOCK_H):
                offs = h0 + tl.arange(0, BLOCK_H)
                mask = offs < H
                if k < K:
                    x = tl.load(block_ptr + (t * K + k) * H + offs, mask=mask, other=0.0).to(tl.float32)
                else:
                    x = tl.load(partial_ptr + t * H + offs, mask=mask, other=0.0).to(tl.float32)
                dn = tl.zeros([BLOCK_H], dtype=tl.float32)
                for q in tl.static_range(Q):
                    wkq = tl.load(weights_ptr + (t * M + k) * Q + q)
                    dlkq = tl.load(dlogits_ptr + (t * M + k) * Q + q)
                    do = tl.load(dout_ptr + (q * T + t) * H + offs, mask=mask, other=0.0).to(tl.float32)
                    qv = tl.load(query_ptr + q * H + offs, mask=mask, other=0.0).to(tl.float32)
                    dn += wkq * do + dlkq * qv
                if HAS_WEIGHT:
                    nw = tl.load(norm_w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
                    g = dn * ((1.0 + nw) if GEMMA_NORM else nw)
                else:
                    g = dn
                acc_gx += g * x
            c_k = (ir * ir * ir / H) * tl.sum(acc_gx, axis=0)

            for h0 in range(0, H, BLOCK_H):
                offs = h0 + tl.arange(0, BLOCK_H)
                mask = offs < H
                if k < K:
                    x = tl.load(block_ptr + (t * K + k) * H + offs, mask=mask, other=0.0).to(tl.float32)
                else:
                    x = tl.load(partial_ptr + t * H + offs, mask=mask, other=0.0).to(tl.float32)
                dn = tl.zeros([BLOCK_H], dtype=tl.float32)
                for q in tl.static_range(Q):
                    wkq = tl.load(weights_ptr + (t * M + k) * Q + q)
                    dlkq = tl.load(dlogits_ptr + (t * M + k) * Q + q)
                    do = tl.load(dout_ptr + (q * T + t) * H + offs, mask=mask, other=0.0).to(tl.float32)
                    qv = tl.load(query_ptr + q * H + offs, mask=mask, other=0.0).to(tl.float32)
                    dn += wkq * do + dlkq * qv
                if HAS_WEIGHT:
                    nw = tl.load(norm_w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
                    g = dn * ((1.0 + nw) if GEMMA_NORM else nw)
                else:
                    g = dn
                dx = ir * g - c_k * x
                if k < K:
                    tl.store(dblock_ptr + (t * K + k) * H + offs, dx.to(dblock_ptr.dtype.element_ty), mask=mask)
                else:
                    tl.store(dpartial_ptr + t * H + offs, dx.to(dpartial_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["T", "H", "N_PART"])
def _bar_bwd_param_grads_kernel(
    block_ptr,
    partial_ptr,
    norm_w_ptr,
    query_ptr,
    dout_ptr,
    weights_ptr,
    inv_rms_ptr,
    dlogits_ptr,
    dquery_part_ptr,
    dnormw_part_ptr,
    T,
    H,
    N_PART,
    K: tl.constexpr,
    M: tl.constexpr,
    Q: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    GEMMA_NORM: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """100% atomic-free deterministic partial reduction for dquery [N_PART, Q, H] and dnorm_w [N_PART, H]."""
    part = tl.program_id(0).to(tl.int64)
    h_blk = tl.program_id(1).to(tl.int64)
    offs = h_blk * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = offs < H

    rows_per = (T + N_PART - 1) // N_PART
    t_start = part * rows_per
    t_end = tl.minimum(t_start + rows_per, T)

    if HAS_WEIGHT:
        nw = tl.load(norm_w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        nw_eff = (1.0 + nw) if GEMMA_NORM else nw
        dnw_acc = tl.zeros([BLOCK_H], dtype=tl.float32)

    # Accumulate each query's gradient cleanly in registers; zero atomics!
    for q in tl.static_range(Q):
        dq_acc = tl.zeros([BLOCK_H], dtype=tl.float32)
        for t in range(t_start, t_end):
            for k in tl.static_range(M):
                ir = tl.load(inv_rms_ptr + t * M + k)
                dlkq = tl.load(dlogits_ptr + (t * M + k) * Q + q)
                if k < K:
                    x = tl.load(block_ptr + (t * K + k) * H + offs, mask=mask, other=0.0).to(tl.float32)
                else:
                    x = tl.load(partial_ptr + t * H + offs, mask=mask, other=0.0).to(tl.float32)
                n = (x * ir * nw_eff) if HAS_WEIGHT else (x * ir)
                dq_acc += dlkq * n
        tl.store(dquery_part_ptr + (part * Q + q) * H + offs, dq_acc, mask=mask)

    if HAS_WEIGHT:
        for t in range(t_start, t_end):
            for k in tl.static_range(M):
                ir = tl.load(inv_rms_ptr + t * M + k)
                if k < K:
                    x = tl.load(block_ptr + (t * K + k) * H + offs, mask=mask, other=0.0).to(tl.float32)
                else:
                    x = tl.load(partial_ptr + t * H + offs, mask=mask, other=0.0).to(tl.float32)
                dn = tl.zeros([BLOCK_H], dtype=tl.float32)
                for q in tl.static_range(Q):
                    wkq = tl.load(weights_ptr + (t * M + k) * Q + q)
                    dlkq = tl.load(dlogits_ptr + (t * M + k) * Q + q)
                    do = tl.load(dout_ptr + (q * T + t) * H + offs, mask=mask, other=0.0).to(tl.float32)
                    qv = tl.load(query_ptr + q * H + offs, mask=mask, other=0.0).to(tl.float32)
                    dn += wkq * do + dlkq * qv
                dnw_acc += dn * (x * ir)
        tl.store(dnormw_part_ptr + part * H + offs, dnw_acc, mask=mask)


class _FusedBlockAttentionResidual(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        block_states: torch.Tensor,
        partial: torch.Tensor,
        norm_weight: torch.Tensor | None,
        query: torch.Tensor,
        eps: float,
        gemma_norm: bool,
    ) -> torch.Tensor:
        orig_bs_shape = block_states.shape
        orig_p_shape = partial.shape
        k_blocks, hidden = orig_bs_shape[-2], orig_bs_shape[-1]
        tokens = orig_p_shape[:-1].numel()
        q_2d = query.float().reshape(-1, hidden).contiguous()
        num_q = q_2d.shape[0]
        total_m = k_blocks + 1
        m_pad = max(16, triton.next_power_of_2(total_m))
        q_pad = max(4, triton.next_power_of_2(num_q))
        block_h = _block_h(hidden)

        bs_flat = block_states.reshape(tokens, k_blocks, hidden).contiguous()
        p_flat = partial.reshape(tokens, hidden).contiguous()
        has_w = norm_weight is not None
        nw = norm_weight.float().contiguous() if has_w else torch.empty(1, device=partial.device, dtype=torch.float32)

        out = torch.empty((num_q, tokens, hidden), device=partial.device, dtype=torch.float32)
        weights = torch.empty((tokens, total_m, num_q), device=partial.device, dtype=torch.float32)
        inv_rms = torch.empty((tokens, total_m), device=partial.device, dtype=torch.float32)
        inv_sqrt_h = hidden**-0.5

        _bar_fwd_stats_kernel[(tokens,)](
            bs_flat,
            p_flat,
            nw,
            q_2d,
            weights,
            inv_rms,
            tokens,
            hidden,
            float(eps),
            inv_sqrt_h,
            K=k_blocks,
            M=total_m,
            M_PAD=m_pad,
            Q=num_q,
            Q_PAD=q_pad,
            HAS_WEIGHT=has_w,
            GEMMA_NORM=gemma_norm,
            BLOCK_H=block_h,
            num_warps=(8 if block_h >= 2048 else 4),
        )
        _bar_fwd_mix_kernel[(tokens, triton.cdiv(hidden, block_h))](
            bs_flat,
            p_flat,
            nw,
            weights,
            inv_rms,
            out,
            tokens,
            hidden,
            K=k_blocks,
            M=total_m,
            Q=num_q,
            HAS_WEIGHT=has_w,
            GEMMA_NORM=gemma_norm,
            BLOCK_H=block_h,
            num_warps=(8 if block_h >= 2048 else 4),
        )
        ctx.save_for_backward(bs_flat, p_flat, nw if has_w else None, q_2d, weights, inv_rms)
        ctx.meta = (
            orig_bs_shape,
            orig_p_shape,
            query.shape,
            query.dtype,
            norm_weight.dtype if has_w else None,
            has_w,
            gemma_norm,
            k_blocks,
            total_m,
            m_pad,
            num_q,
            q_pad,
            hidden,
            tokens,
            block_h,
        )
        return out.view(num_q, *orig_p_shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        bs_flat, p_flat, nw, q_2d, weights, inv_rms = ctx.saved_tensors
        (
            orig_bs_shape,
            orig_p_shape,
            query_shape,
            query_dtype,
            norm_dtype,
            has_w,
            gemma_norm,
            k_blocks,
            total_m,
            m_pad,
            num_q,
            q_pad,
            hidden,
            tokens,
            block_h,
        ) = ctx.meta
        dout = grad_out.reshape(num_q, tokens, hidden).contiguous()
        dlogits = torch.empty((tokens, total_m, num_q), device=dout.device, dtype=torch.float32)
        nw_arg = nw if has_w else torch.empty(1, device=dout.device, dtype=torch.float32)

        _bar_bwd_dlogits_kernel[(tokens,)](
            bs_flat,
            p_flat,
            nw_arg,
            dout,
            weights,
            inv_rms,
            dlogits,
            tokens,
            hidden,
            hidden**-0.5,
            K=k_blocks,
            M=total_m,
            M_PAD=m_pad,
            Q=num_q,
            Q_PAD=q_pad,
            HAS_WEIGHT=has_w,
            GEMMA_NORM=gemma_norm,
            BLOCK_H=block_h,
            num_warps=(8 if block_h >= 2048 else 4),
        )

        need_x = ctx.needs_input_grad[0] or ctx.needs_input_grad[1]
        dblock = torch.empty_like(bs_flat) if need_x else None
        dpartial = torch.empty_like(p_flat) if need_x else None
        if need_x:
            _bar_bwd_dx_kernel[(tokens,)](
                bs_flat,
                p_flat,
                nw_arg,
                q_2d,
                dout,
                weights,
                inv_rms,
                dlogits,
                dblock,
                dpartial,
                tokens,
                hidden,
                K=k_blocks,
                M=total_m,
                Q=num_q,
                HAS_WEIGHT=has_w,
                GEMMA_NORM=gemma_norm,
                BLOCK_H=block_h,
                num_warps=(8 if block_h >= 2048 else 4),
            )

        need_param = ctx.needs_input_grad[3] or (has_w and ctx.needs_input_grad[2])
        dquery = None
        dnormw = None
        if need_param:
            n_part = min(tokens, _BWD_PARTITIONS)
            dquery_part = torch.empty((n_part, num_q, hidden), device=dout.device, dtype=torch.float32)
            dnormw_part = (
                torch.empty((n_part, hidden), device=dout.device, dtype=torch.float32)
                if has_w
                else torch.empty(1, device=dout.device, dtype=torch.float32)
            )
            _bar_bwd_param_grads_kernel[(n_part, triton.cdiv(hidden, block_h))](
                bs_flat,
                p_flat,
                nw_arg,
                q_2d,
                dout,
                weights,
                inv_rms,
                dlogits,
                dquery_part,
                dnormw_part,
                tokens,
                hidden,
                n_part,
                K=k_blocks,
                M=total_m,
                Q=num_q,
                HAS_WEIGHT=has_w,
                GEMMA_NORM=gemma_norm,
                BLOCK_H=block_h,
                num_warps=(8 if block_h >= 2048 else 4),
            )
            if ctx.needs_input_grad[3]:
                dquery = dquery_part.sum(dim=0).view(query_shape).to(query_dtype)
            if has_w and ctx.needs_input_grad[2]:
                dnormw = dnormw_part.sum(dim=0).to(norm_dtype)

        return (
            dblock.view(orig_bs_shape) if (dblock is not None and ctx.needs_input_grad[0]) else None,
            dpartial.view(orig_p_shape) if (dpartial is not None and ctx.needs_input_grad[1]) else None,
            dnormw,
            dquery,
            None,
            None,
        )



import os as _os
_SM120_BAR_EXT = None
_SM120_BAR_TRIED = False


def _get_sm120_bar_ext():
    global _SM120_BAR_EXT, _SM120_BAR_TRIED
    if _SM120_BAR_TRIED:
        return _SM120_BAR_EXT
    _SM120_BAR_TRIED = True
    if _os.environ.get("HALO_SM120_CUDA_BAR", "1") in ("0", "false", "False"):
        return None
    try:
        from pathlib import Path as _P
        from torch.utils.cpp_extension import load as _load_ext
        cu_path = _P(__file__).resolve().parent / "csrc" / "sm120_bar.cu"
        if not cu_path.exists():
            return None
        _os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "12.0")
        _SM120_BAR_EXT = _load_ext(
            name="sm120_bar_v4",
            sources=[str(cu_path)],
            extra_cuda_cflags=["-O3", "--use_fast_math", "-lineinfo", "-arch=sm_120"],
            verbose=False,
        )
    except Exception:
        _SM120_BAR_EXT = None
    return _SM120_BAR_EXT


class _FusedBlockAttentionResidualCUDA(torch.autograd.Function):
    @staticmethod
    def forward(ctx, block_states, partial, norm_weight, query, eps, gemma_norm):
        ext = _get_sm120_bar_ext()
        orig_bs_shape = block_states.shape
        orig_p_shape = partial.shape
        hidden = orig_p_shape[-1]
        k_blocks = orig_bs_shape[-2]
        tokens = partial.numel() // hidden
        bs_c = block_states.contiguous().view(tokens, k_blocks, hidden)
        p_c = partial.contiguous().view(tokens, hidden)
        # Mixed-dtype native support in sm120_bar_v3 — ZERO .float() copy!
        nw_f32 = norm_weight.float().contiguous() if norm_weight is not None else None
        q_f32 = query.float().contiguous().view(-1, hidden)
        out_bf16 = env_flag("HALO_INKLING2_BAR_BF16_OUT", True) and (block_states.dtype == torch.bfloat16 or partial.dtype == torch.bfloat16)
        out, weights, inv_rms = ext.fwd(bs_c, p_c, nw_f32, q_f32, float(eps), bool(gemma_norm), bool(out_bf16))
        ctx.save_for_backward(bs_c, p_c, nw_f32, q_f32, weights, inv_rms)
        ctx.orig_bs_shape = orig_bs_shape
        ctx.orig_p_shape = orig_p_shape
        ctx.orig_bs_dtype = block_states.dtype
        ctx.orig_p_dtype = partial.dtype
        ctx.query_shape = query.shape
        ctx.query_dtype = query.dtype
        ctx.norm_dtype = norm_weight.dtype if norm_weight is not None else torch.float32
        ctx.gemma_norm = bool(gemma_norm)
        ctx.has_w = norm_weight is not None
        return out.view(q_f32.shape[0], *orig_p_shape)

    @staticmethod
    def backward(ctx, grad_out):
        ext = _get_sm120_bar_ext()
        bs_c, p_c, nw_f32, q_f32, weights, inv_rms = ctx.saved_tensors
        tokens, k_blocks, hidden = bs_c.shape
        num_q = q_f32.shape[0]
        dout_c = (grad_out if grad_out.dtype in (torch.bfloat16, torch.float32) else grad_out.float()).contiguous().view(num_q, tokens, hidden)
        need_params = (ctx.has_w and ctx.needs_input_grad[2]) or ctx.needs_input_grad[3]
        dblock, dpartial, dlogits = ext.bwd(
            bs_c, p_c, nw_f32, q_f32, dout_c, weights, inv_rms, ctx.gemma_norm, need_params
        )
        dout_f32 = dout_c
        dnormw = None
        dquery = None
        if need_params:
            n_part = min(_BWD_PARTITIONS, tokens)
            block_h = _block_h(hidden)
            dquery_part = torch.zeros((n_part, num_q, hidden), device=bs_c.device, dtype=torch.float32)
            dnormw_part = torch.zeros((n_part, hidden), device=bs_c.device, dtype=torch.float32) if ctx.has_w else dquery_part
            nw_arg = nw_f32 if ctx.has_w else p_c
            _bar_bwd_dparams_kernel[(n_part, triton.cdiv(hidden, block_h))](
                bs_c, p_c, nw_arg, q_f32, dout_f32, weights, inv_rms, dlogits,
                dquery_part, dnormw_part, tokens, hidden, n_part,
                K=k_blocks, M=k_blocks + 1, Q=num_q, HAS_WEIGHT=ctx.has_w,
                GEMMA_NORM=ctx.gemma_norm, BLOCK_H=block_h,
                num_warps=(8 if block_h >= 2048 else 4),
            )
            if ctx.needs_input_grad[3]:
                dquery = dquery_part.sum(dim=0).view(ctx.query_shape).to(ctx.query_dtype)
            if ctx.has_w and ctx.needs_input_grad[2]:
                dnormw = dnormw_part.sum(dim=0).to(ctx.norm_dtype)
        return (
            dblock.to(ctx.orig_bs_dtype).view(ctx.orig_bs_shape) if ctx.needs_input_grad[0] else None,
            dpartial.to(ctx.orig_p_dtype).view(ctx.orig_p_shape) if ctx.needs_input_grad[1] else None,
            dnormw, dquery, None, None,
        )


def fused_block_attention_residual(
    block_states: torch.Tensor,
    partial_block_states: torch.Tensor,
    norm: torch.nn.Module,
    query: torch.Tensor,
) -> torch.Tensor | None:
    """Returns ``[Q, *partial.shape]`` fp32 via fused Triton kernels, or ``None`` when eager fallback applies."""
    if not (block_states.is_cuda and block_attention_residual_kernel_enabled()):
        return None
    mode = _probe_norm_mode(norm)
    if mode is None:
        return None
    has_weight, gemma_norm = mode
    weight = norm.weight if has_weight else None
    eps = float(getattr(norm, "eps", getattr(norm, "variance_epsilon", 1e-6)))
    hidden = partial_block_states.shape[-1]
    k_blocks = block_states.shape[-2]
    num_q = query.numel() // hidden
    if (
        hidden <= 3072 and hidden % 4 == 0
        and k_blocks + 1 <= 16
        and num_q in (1, 2, 4)
        and partial_block_states.dtype in (torch.float32, torch.bfloat16)
        and block_states.dtype in (torch.float32, torch.bfloat16)
        and _get_sm120_bar_ext() is not None
    ):
        return _FusedBlockAttentionResidualCUDA.apply(block_states, partial_block_states, weight, query, eps, gemma_norm)
    return _FusedBlockAttentionResidual.apply(block_states, partial_block_states, weight, query, eps, gemma_norm)
