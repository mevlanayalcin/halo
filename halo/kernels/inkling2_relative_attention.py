"""Atomic-free FlashAttention Triton kernel for Inkling 2 / Inkling-2-Mini relative-logit attention with
query-conditioned sinks, sliding windows, padding masks, and packed-document isolation.

Unlike compiled FlexAttention (which gathers ``position_bias`` with indirect random loads and scatters
``dposition_bias`` with ``O(S^2)`` atomics under small 32x64 backward tiles), this kernel exploits the
bijection ``r = q - k`` for ``0 <= r < rel_extent``:
- KV blocks with ``q - k >= rel_extent`` skip ``position_bias`` completely (zero bias memory traffic).
- Within the ``rel_extent`` band, each ``(b, h, q, k)`` maps 1-to-1 to ``(b, h, q, q - k)``, so ``dposition_bias``
  is written by direct coalesced ``tl.store`` in the Q-parallel ``dQ`` kernel with zero atomics.
- Query-conditioned sinks are absorbed analytically into the online softmax initialization (``m = sink, l = 1``),
  avoiding ``-inf`` edge cases and yielding exact ``d_sink = -exp(sink - lse) * (dO . O)``.
- ``dK`` / ``dV`` loop over each KV head's GQA query group inside one CTA, keeping GQA accumulation atomic-free.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.env import env_flag

_RCP_LN2 = 1.4426950408889634
_RCP_LN2_TL = tl.constexpr(1.4426950408889634)


def inkling2_rel_attn_kernel_enabled() -> bool:
    """Whether Inkling 2 / Inkling-2-Mini attention runs the fused atomic-free Triton kernel."""
    return env_flag("HALO_INKLING2_REL_ATTN_KERNEL", True)


@triton.jit
def _inkling2_rel_attn_fwd_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    pb_ptr,
    sink_ptr,
    first_ptr,
    valid_ptr,
    out_ptr,
    lse2_ptr,
    stride_qb,
    stride_qh,
    stride_qm,
    stride_kb,
    stride_kh,
    stride_kn,
    stride_vb,
    stride_vh,
    stride_vn,
    stride_pbb,
    stride_pbh,
    stride_pbq,
    stride_pbe,
    stride_sb,
    stride_sh,
    stride_sq,
    stride_fb,
    stride_validb,
    stride_ob,
    stride_oh,
    stride_om,
    stride_lb,
    stride_lh,
    seq_len,
    rel_extent,
    qk_scale,
    GQA_GROUP: tl.constexpr,
    HAS_VALID: tl.constexpr,
    IS_FP32: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_b = tl.program_id(2)
    pid_kv = pid_h // GQA_GROUP

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    valid_m = offs_m < seq_len

    q_base = q_ptr + pid_b * stride_qb + pid_h * stride_qh
    k_base = k_ptr + pid_b * stride_kb + pid_kv * stride_kh
    v_base = v_ptr + pid_b * stride_vb + pid_kv * stride_vh
    pb_base = pb_ptr + pid_b * stride_pbb + pid_h * stride_pbh

    q_tile = tl.load(q_base + offs_m[:, None] * stride_qm + offs_d[None, :], mask=valid_m[:, None], other=0.0)
    first_q = tl.load(first_ptr + pid_b * stride_fb + offs_m, mask=valid_m, other=seq_len)
    sink_i = tl.load(sink_ptr + pid_b * stride_sb + pid_h * stride_sh + offs_m * stride_sq, mask=valid_m, other=0.0).to(
        tl.float32
    )

    m_i = sink_i * _RCP_LN2_TL
    l_i = tl.full([BLOCK_M], 1.0, dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    q_start = pid_m * BLOCK_M
    q_end = tl.minimum(q_start + BLOCK_M, seq_len)
    first_min = tl.min(first_q, axis=0)
    k_start = (first_min // BLOCK_N) * BLOCK_N
    k_start = tl.maximum(k_start, 0)

    for k0 in range(k_start, q_end, BLOCK_N):
        offs_n = k0 + tl.arange(0, BLOCK_N)
        valid_n = offs_n < seq_len
        k_tile = tl.load(k_base + offs_n[:, None] * stride_kn + offs_d[None, :], mask=valid_n[:, None], other=0.0)
        v_tile = tl.load(v_base + offs_n[:, None] * stride_vn + offs_d[None, :], mask=valid_n[:, None], other=0.0)

        if IS_FP32:
            qk = tl.dot(q_tile, tl.trans(k_tile), input_precision="ieee") * qk_scale
        else:
            qk = tl.dot(q_tile, tl.trans(k_tile)) * qk_scale

        mask = valid_m[:, None] & valid_n[None, :] & (offs_n[None, :] <= offs_m[:, None]) & (
            offs_n[None, :] >= first_q[:, None]
        )
        if HAS_VALID:
            v_k = tl.load(valid_ptr + pid_b * stride_validb + offs_n, mask=valid_n, other=0)
            mask = mask & (v_k[None, :] > 0)

        # Only touch position_bias when this tile intersects 0 <= q - k < rel_extent.
        if (q_start - (k0 + BLOCK_N - 1)) < rel_extent:
            dist = offs_m[:, None] - offs_n[None, :]
            in_rel = mask & (dist >= 0) & (dist < rel_extent)
            safe_dist = tl.where(in_rel, dist, 0)
            pb_val = tl.load(
                pb_base + offs_m[:, None] * stride_pbq + safe_dist * stride_pbe,
                mask=in_rel,
                other=0.0,
            ).to(tl.float32)
            qk = qk + pb_val * _RCP_LN2_TL

        qk = tl.where(mask, qk, float("-inf"))
        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.math.exp2(qk - m_ij[:, None])
        alpha = tl.math.exp2(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        if IS_FP32:
            acc = acc * alpha[:, None] + tl.dot(p, v_tile, input_precision="ieee")
        else:
            acc = acc * alpha[:, None] + tl.dot(p.to(v_tile.dtype), v_tile)
        m_i = m_ij

    out_tile = acc / l_i[:, None]
    lse2 = m_i + tl.math.log2(l_i)

    out_base = out_ptr + pid_b * stride_ob + pid_h * stride_oh
    tl.store(
        out_base + offs_m[:, None] * stride_om + offs_d[None, :],
        out_tile.to(out_ptr.dtype.element_ty),
        mask=valid_m[:, None],
    )
    tl.store(lse2_ptr + pid_b * stride_lb + pid_h * stride_lh + offs_m, lse2, mask=valid_m)


@triton.jit
def _inkling2_bwd_prep_kernel(
    out_ptr,
    dout_ptr,
    sink_ptr,
    lse2_ptr,
    delta_ptr,
    dsink_ptr,
    stride_ob,
    stride_oh,
    stride_om,
    stride_dob,
    stride_doh,
    stride_dom,
    stride_sb,
    stride_sh,
    stride_sq,
    stride_lb,
    stride_lh,
    seq_len,
    NEEDS_SINK_GRAD: tl.constexpr,
    BLOCK_M: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_b = tl.program_id(2)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    valid_m = offs_m < seq_len

    o_tile = tl.load(
        out_ptr + pid_b * stride_ob + pid_h * stride_oh + offs_m[:, None] * stride_om + offs_d[None, :],
        mask=valid_m[:, None],
        other=0.0,
    ).to(tl.float32)
    do_tile = tl.load(
        dout_ptr + pid_b * stride_dob + pid_h * stride_doh + offs_m[:, None] * stride_dom + offs_d[None, :],
        mask=valid_m[:, None],
        other=0.0,
    ).to(tl.float32)
    delta = tl.sum(o_tile * do_tile, axis=1)
    tl.store(delta_ptr + pid_b * stride_lb + pid_h * stride_lh + offs_m, delta, mask=valid_m)

    if NEEDS_SINK_GRAD:
        sink_i = tl.load(
            sink_ptr + pid_b * stride_sb + pid_h * stride_sh + offs_m * stride_sq, mask=valid_m, other=0.0
        ).to(tl.float32)
        lse2 = tl.load(lse2_ptr + pid_b * stride_lb + pid_h * stride_lh + offs_m, mask=valid_m, other=0.0)
        dsink = -tl.math.exp2(sink_i * _RCP_LN2_TL - lse2) * delta
        tl.store(
            dsink_ptr + pid_b * stride_sb + pid_h * stride_sh + offs_m * stride_sq,
            dsink.to(dsink_ptr.dtype.element_ty),
            mask=valid_m,
        )


@triton.jit
def _inkling2_bwd_dq_dpb_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    pb_ptr,
    do_ptr,
    lse2_ptr,
    delta_ptr,
    first_ptr,
    valid_ptr,
    dq_ptr,
    dpb_ptr,
    stride_qb,
    stride_qh,
    stride_qm,
    stride_kb,
    stride_kh,
    stride_kn,
    stride_vb,
    stride_vh,
    stride_vn,
    stride_pbb,
    stride_pbh,
    stride_pbq,
    stride_pbe,
    stride_dob,
    stride_doh,
    stride_dom,
    stride_lb,
    stride_lh,
    stride_fb,
    stride_validb,
    stride_dqb,
    stride_dqh,
    stride_dqm,
    stride_dpbb,
    stride_dpbh,
    stride_dpbq,
    stride_dpbe,
    seq_len,
    rel_extent,
    scaling,
    qk_scale,
    GQA_GROUP: tl.constexpr,
    HAS_VALID: tl.constexpr,
    NEEDS_Q_GRAD: tl.constexpr,
    NEEDS_PB_GRAD: tl.constexpr,
    IS_FP32: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_b = tl.program_id(2)
    pid_kv = pid_h // GQA_GROUP

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    valid_m = offs_m < seq_len

    q_base = q_ptr + pid_b * stride_qb + pid_h * stride_qh
    k_base = k_ptr + pid_b * stride_kb + pid_kv * stride_kh
    v_base = v_ptr + pid_b * stride_vb + pid_kv * stride_vh
    pb_base = pb_ptr + pid_b * stride_pbb + pid_h * stride_pbh
    do_base = do_ptr + pid_b * stride_dob + pid_h * stride_doh

    q_tile = tl.load(q_base + offs_m[:, None] * stride_qm + offs_d[None, :], mask=valid_m[:, None], other=0.0)
    do_tile = tl.load(do_base + offs_m[:, None] * stride_dom + offs_d[None, :], mask=valid_m[:, None], other=0.0)
    lse2 = tl.load(lse2_ptr + pid_b * stride_lb + pid_h * stride_lh + offs_m, mask=valid_m, other=0.0)
    delta = tl.load(delta_ptr + pid_b * stride_lb + pid_h * stride_lh + offs_m, mask=valid_m, other=0.0)
    first_q = tl.load(first_ptr + pid_b * stride_fb + offs_m, mask=valid_m, other=seq_len)

    dq_acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    q_start = pid_m * BLOCK_M
    q_end = tl.minimum(q_start + BLOCK_M, seq_len)
    first_min = tl.min(first_q, axis=0)
    k_start = (first_min // BLOCK_N) * BLOCK_N
    k_start = tl.maximum(k_start, 0)

    if NEEDS_PB_GRAD:
        dpb_base = dpb_ptr + pid_b * stride_dpbb + pid_h * stride_dpbh

    for k0 in range(k_start, q_end, BLOCK_N):
        offs_n = k0 + tl.arange(0, BLOCK_N)
        valid_n = offs_n < seq_len
        k_tile = tl.load(k_base + offs_n[:, None] * stride_kn + offs_d[None, :], mask=valid_n[:, None], other=0.0)
        v_tile = tl.load(v_base + offs_n[:, None] * stride_vn + offs_d[None, :], mask=valid_n[:, None], other=0.0)

        if IS_FP32:
            qk = tl.dot(q_tile, tl.trans(k_tile), input_precision="ieee") * qk_scale
        else:
            qk = tl.dot(q_tile, tl.trans(k_tile)) * qk_scale

        mask = valid_m[:, None] & valid_n[None, :] & (offs_n[None, :] <= offs_m[:, None]) & (
            offs_n[None, :] >= first_q[:, None]
        )
        if HAS_VALID:
            v_k = tl.load(valid_ptr + pid_b * stride_validb + offs_n, mask=valid_n, other=0)
            mask = mask & (v_k[None, :] > 0)

        in_band = (q_start - (k0 + BLOCK_N - 1)) < rel_extent
        if in_band:
            dist = offs_m[:, None] - offs_n[None, :]
            in_rel = mask & (dist >= 0) & (dist < rel_extent)
            safe_dist = tl.where(in_rel, dist, 0)
            pb_val = tl.load(
                pb_base + offs_m[:, None] * stride_pbq + safe_dist * stride_pbe,
                mask=in_rel,
                other=0.0,
            ).to(tl.float32)
            qk = qk + pb_val * _RCP_LN2_TL

        p = tl.where(mask, tl.math.exp2(qk - lse2[:, None]), 0.0)
        if IS_FP32:
            dp = tl.dot(do_tile, tl.trans(v_tile), input_precision="ieee")
        else:
            dp = tl.dot(do_tile, tl.trans(v_tile))
        ds = p * (dp - delta[:, None])

        if NEEDS_PB_GRAD:  # noqa: SIM102
            if in_band:
                dist_b = offs_m[:, None] - offs_n[None, :]
                in_rel_b = mask & (dist_b >= 0) & (dist_b < rel_extent)
                safe_dist_b = tl.where(in_rel_b, dist_b, 0)
                tl.store(
                    dpb_base + offs_m[:, None] * stride_dpbq + safe_dist_b * stride_dpbe,
                    ds.to(dpb_ptr.dtype.element_ty),
                    mask=in_rel_b,
                )

        if NEEDS_Q_GRAD:
            if IS_FP32:
                dq_acc += tl.dot(ds, k_tile, input_precision="ieee")
            else:
                dq_acc += tl.dot(ds.to(k_tile.dtype), k_tile)

    if NEEDS_Q_GRAD:
        dq_base = dq_ptr + pid_b * stride_dqb + pid_h * stride_dqh
        tl.store(
            dq_base + offs_m[:, None] * stride_dqm + offs_d[None, :],
            (dq_acc * scaling).to(dq_ptr.dtype.element_ty),
            mask=valid_m[:, None],
        )


@triton.jit
def _inkling2_bwd_dkdv_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    pb_ptr,
    do_ptr,
    lse2_ptr,
    delta_ptr,
    first_ptr,
    last_q_ptr,
    valid_ptr,
    dk_ptr,
    dv_ptr,
    stride_qb,
    stride_qh,
    stride_qm,
    stride_kb,
    stride_kh,
    stride_kn,
    stride_vb,
    stride_vh,
    stride_vn,
    stride_pbb,
    stride_pbh,
    stride_pbq,
    stride_pbe,
    stride_dob,
    stride_doh,
    stride_dom,
    stride_lb,
    stride_lh,
    stride_fb,
    stride_validb,
    stride_dkb,
    stride_dkh,
    stride_dkn,
    stride_dvb,
    stride_dvh,
    stride_dvn,
    seq_len,
    rel_extent,
    scaling,
    qk_scale,
    GQA_GROUP: tl.constexpr,
    HAS_VALID: tl.constexpr,
    IS_FP32: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_kv = tl.program_id(1)
    pid_b = tl.program_id(2)

    k0 = pid_n * BLOCK_N
    offs_n = k0 + tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)
    valid_n = offs_n < seq_len

    k_base = k_ptr + pid_b * stride_kb + pid_kv * stride_kh
    v_base = v_ptr + pid_b * stride_vb + pid_kv * stride_vh
    k_tile = tl.load(k_base + offs_n[:, None] * stride_kn + offs_d[None, :], mask=valid_n[:, None], other=0.0)
    v_tile = tl.load(v_base + offs_n[:, None] * stride_vn + offs_d[None, :], mask=valid_n[:, None], other=0.0)

    if HAS_VALID:
        v_k = tl.load(valid_ptr + pid_b * stride_validb + offs_n, mask=valid_n, other=0)
        key_ok = valid_n & (v_k > 0)
    else:
        key_ok = valid_n

    k_last = tl.minimum(k0 + BLOCK_N - 1, seq_len - 1)
    q_end = tl.load(last_q_ptr + pid_b * stride_fb + k_last)
    q_start = (k0 // BLOCK_M) * BLOCK_M

    dk_acc = tl.zeros([BLOCK_N, HEAD_DIM], dtype=tl.float32)
    dv_acc = tl.zeros([BLOCK_N, HEAD_DIM], dtype=tl.float32)

    for g in range(GQA_GROUP):
        pid_h = pid_kv * GQA_GROUP + g
        q_base = q_ptr + pid_b * stride_qb + pid_h * stride_qh
        do_base = do_ptr + pid_b * stride_dob + pid_h * stride_doh
        pb_base = pb_ptr + pid_b * stride_pbb + pid_h * stride_pbh
        l_base = lse2_ptr + pid_b * stride_lb + pid_h * stride_lh
        d_base = delta_ptr + pid_b * stride_lb + pid_h * stride_lh

        for q0 in range(q_start, q_end, BLOCK_M):
            offs_m = q0 + tl.arange(0, BLOCK_M)
            valid_m = offs_m < seq_len

            q_tile = tl.load(q_base + offs_m[:, None] * stride_qm + offs_d[None, :], mask=valid_m[:, None], other=0.0)
            do_tile = tl.load(
                do_base + offs_m[:, None] * stride_dom + offs_d[None, :], mask=valid_m[:, None], other=0.0
            )
            lse2 = tl.load(l_base + offs_m, mask=valid_m, other=0.0)
            delta = tl.load(d_base + offs_m, mask=valid_m, other=0.0)
            first_q = tl.load(first_ptr + pid_b * stride_fb + offs_m, mask=valid_m, other=seq_len)

            if IS_FP32:
                qk = tl.dot(q_tile, tl.trans(k_tile), input_precision="ieee") * qk_scale
            else:
                qk = tl.dot(q_tile, tl.trans(k_tile)) * qk_scale

            mask = (
                valid_m[:, None]
                & key_ok[None, :]
                & (offs_n[None, :] <= offs_m[:, None])
                & (offs_n[None, :] >= first_q[:, None])
            )

            if (q0 - (k0 + BLOCK_N - 1)) < rel_extent:
                dist = offs_m[:, None] - offs_n[None, :]
                in_rel = mask & (dist >= 0) & (dist < rel_extent)
                safe_dist = tl.where(in_rel, dist, 0)
                pb_val = tl.load(
                    pb_base + offs_m[:, None] * stride_pbq + safe_dist * stride_pbe,
                    mask=in_rel,
                    other=0.0,
                ).to(tl.float32)
                qk = qk + pb_val * _RCP_LN2_TL

            p = tl.where(mask, tl.math.exp2(qk - lse2[:, None]), 0.0)
            if IS_FP32:
                dv_acc += tl.dot(tl.trans(p), do_tile, input_precision="ieee")
                dp = tl.dot(do_tile, tl.trans(v_tile), input_precision="ieee")
                ds = p * (dp - delta[:, None])
                dk_acc += tl.dot(tl.trans(ds), q_tile, input_precision="ieee")
            else:
                dv_acc += tl.dot(tl.trans(p.to(do_tile.dtype)), do_tile)
                dp = tl.dot(do_tile, tl.trans(v_tile))
                ds = p * (dp - delta[:, None])
                dk_acc += tl.dot(tl.trans(ds.to(q_tile.dtype)), q_tile)

    dk_base = dk_ptr + pid_b * stride_dkb + pid_kv * stride_dkh
    dv_base = dv_ptr + pid_b * stride_dvb + pid_kv * stride_dvh
    tl.store(
        dk_base + offs_n[:, None] * stride_dkn + offs_d[None, :],
        (dk_acc * scaling).to(dk_ptr.dtype.element_ty),
        mask=valid_n[:, None],
    )
    tl.store(
        dv_base + offs_n[:, None] * stride_dvn + offs_d[None, :],
        dv_acc.to(dv_ptr.dtype.element_ty),
        mask=valid_n[:, None],
    )


class _Inkling2RelativeAttention(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        pb: torch.Tensor,
        sinks: torch.Tensor,
        first: torch.Tensor,
        valid: torch.Tensor | None,
        scaling: float,
    ) -> torch.Tensor:
        q_c = q.contiguous()
        k_c = k.contiguous()
        v_c = v.contiguous()
        sinks_c = sinks.squeeze(-1).contiguous()
        first_c = first.contiguous()
        has_valid = valid is not None
        valid_c = valid.contiguous() if has_valid else first_c

        batch, heads, seq_len, head_dim = q_c.shape
        kv_heads = k_c.shape[1]
        gqa_group = heads // kv_heads
        rel_extent = pb.shape[-1]
        is_fp32 = q_c.dtype == torch.float32
        block_m = 32 if is_fp32 else 64
        block_n = 32 if is_fp32 else 64
        num_warps = 4
        num_stages = 2 if is_fp32 else 3

        out = torch.empty_like(q_c)
        lse2 = torch.empty((batch, heads, seq_len), device=q_c.device, dtype=torch.float32)

        grid = (triton.cdiv(seq_len, block_m), heads, batch)
        _inkling2_rel_attn_fwd_kernel[grid](
            q_c,
            k_c,
            v_c,
            pb,
            sinks_c,
            first_c,
            valid_c,
            out,
            lse2,
            q_c.stride(0),
            q_c.stride(1),
            q_c.stride(2),
            k_c.stride(0),
            k_c.stride(1),
            k_c.stride(2),
            v_c.stride(0),
            v_c.stride(1),
            v_c.stride(2),
            pb.stride(0),
            pb.stride(1),
            pb.stride(2),
            pb.stride(3),
            sinks_c.stride(0),
            sinks_c.stride(1),
            sinks_c.stride(2),
            first_c.stride(0),
            valid_c.stride(0),
            out.stride(0),
            out.stride(1),
            out.stride(2),
            lse2.stride(0),
            lse2.stride(1),
            seq_len,
            rel_extent,
            scaling * _RCP_LN2,
            GQA_GROUP=gqa_group,
            HAS_VALID=has_valid,
            IS_FP32=is_fp32,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            HEAD_DIM=head_dim,
            num_warps=num_warps,
            num_stages=num_stages,
        )

        if any(ctx.needs_input_grad[:5]):
            ctx.save_for_backward(q_c, k_c, v_c, pb, sinks_c, out, lse2, first_c, valid_c if has_valid else torch.empty(0, device=q_c.device))
            ctx.has_valid = has_valid
            ctx.scaling = scaling
            ctx.sinks_shape = sinks.shape
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        q_c, k_c, v_c, pb, sinks_c, out, lse2, first_c, valid_saved = ctx.saved_tensors
        has_valid = ctx.has_valid
        valid_c = valid_saved if has_valid else first_c
        scaling = ctx.scaling

        do_c = grad_out.contiguous()
        batch, heads, seq_len, head_dim = q_c.shape
        kv_heads = k_c.shape[1]
        gqa_group = heads // kv_heads
        rel_extent = pb.shape[-1]
        is_fp32 = q_c.dtype == torch.float32
        block_m = 32 if is_fp32 else 64
        block_n = 32 if is_fp32 else 64
        num_warps = 4
        num_stages = 2

        needs_q, needs_k, needs_v, needs_pb, needs_sink = ctx.needs_input_grad[:5]

        delta = torch.empty((batch, heads, seq_len), device=q_c.device, dtype=torch.float32)
        dsink_c = torch.empty_like(sinks_c) if needs_sink else sinks_c
        grid_m = (triton.cdiv(seq_len, block_m), heads, batch)
        _inkling2_bwd_prep_kernel[grid_m](
            out,
            do_c,
            sinks_c,
            lse2,
            delta,
            dsink_c,
            out.stride(0),
            out.stride(1),
            out.stride(2),
            do_c.stride(0),
            do_c.stride(1),
            do_c.stride(2),
            sinks_c.stride(0),
            sinks_c.stride(1),
            sinks_c.stride(2),
            lse2.stride(0),
            lse2.stride(1),
            seq_len,
            NEEDS_SINK_GRAD=needs_sink,
            BLOCK_M=block_m,
            HEAD_DIM=head_dim,
            num_warps=4,
        )

        dq = torch.empty_like(q_c) if needs_q else None
        dpb = (
            torch.zeros((batch, seq_len, heads, rel_extent), device=pb.device, dtype=pb.dtype).transpose(1, 2)
            if needs_pb
            else None
        )
        if needs_q or needs_pb:
            dq_arg = dq if needs_q else q_c
            dpb_arg = dpb if needs_pb else pb
            _inkling2_bwd_dq_dpb_kernel[grid_m](
                q_c,
                k_c,
                v_c,
                pb,
                do_c,
                lse2,
                delta,
                first_c,
                valid_c,
                dq_arg,
                dpb_arg,
                q_c.stride(0),
                q_c.stride(1),
                q_c.stride(2),
                k_c.stride(0),
                k_c.stride(1),
                k_c.stride(2),
                v_c.stride(0),
                v_c.stride(1),
                v_c.stride(2),
                pb.stride(0),
                pb.stride(1),
                pb.stride(2),
                pb.stride(3),
                do_c.stride(0),
                do_c.stride(1),
                do_c.stride(2),
                lse2.stride(0),
                lse2.stride(1),
                first_c.stride(0),
                valid_c.stride(0),
                dq_arg.stride(0),
                dq_arg.stride(1),
                dq_arg.stride(2),
                dpb_arg.stride(0),
                dpb_arg.stride(1),
                dpb_arg.stride(2),
                dpb_arg.stride(3),
                seq_len,
                rel_extent,
                scaling,
                scaling * _RCP_LN2,
                GQA_GROUP=gqa_group,
                HAS_VALID=has_valid,
                NEEDS_Q_GRAD=needs_q,
                NEEDS_PB_GRAD=needs_pb,
                IS_FP32=is_fp32,
                BLOCK_M=block_m,
                BLOCK_N=block_n,
                HEAD_DIM=head_dim,
                num_warps=num_warps,
                num_stages=num_stages,
            )

        dk = dv = None
        if needs_k or needs_v:
            dk = torch.empty_like(k_c)
            dv = torch.empty_like(v_c)
            idx = torch.arange(seq_len, device=first_c.device, dtype=first_c.dtype).unsqueeze(0).expand(batch, -1)
            last_q = torch.searchsorted(first_c, idx.contiguous(), side="right").to(torch.int32).contiguous()
            grid_n = (triton.cdiv(seq_len, block_n), kv_heads, batch)
            _inkling2_bwd_dkdv_kernel[grid_n](
                q_c,
                k_c,
                v_c,
                pb,
                do_c,
                lse2,
                delta,
                first_c,
                last_q,
                valid_c,
                dk,
                dv,
                q_c.stride(0),
                q_c.stride(1),
                q_c.stride(2),
                k_c.stride(0),
                k_c.stride(1),
                k_c.stride(2),
                v_c.stride(0),
                v_c.stride(1),
                v_c.stride(2),
                pb.stride(0),
                pb.stride(1),
                pb.stride(2),
                pb.stride(3),
                do_c.stride(0),
                do_c.stride(1),
                do_c.stride(2),
                lse2.stride(0),
                lse2.stride(1),
                first_c.stride(0),
                valid_c.stride(0),
                dk.stride(0),
                dk.stride(1),
                dk.stride(2),
                dv.stride(0),
                dv.stride(1),
                dv.stride(2),
                seq_len,
                rel_extent,
                scaling,
                scaling * _RCP_LN2,
                GQA_GROUP=gqa_group,
                HAS_VALID=has_valid,
                IS_FP32=is_fp32,
                BLOCK_M=block_m,
                BLOCK_N=block_n,
                HEAD_DIM=head_dim,
                num_warps=num_warps,
                num_stages=num_stages,
            )

        dsink = dsink_c.reshape(ctx.sinks_shape) if needs_sink else None
        return dq, dk, dv, dpb, dsink, None, None, None


def fused_inkling2_relative_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    position_bias: torch.Tensor,
    sinks: torch.Tensor,
    first: torch.Tensor,
    valid: torch.Tensor | None,
    scaling: float,
) -> torch.Tensor | None:
    """Fused atomic-free relative-logit FlashAttention with analytic sinks on CUDA, or ``None`` if unsupported."""
    if not (query.is_cuda and inkling2_rel_attn_kernel_enabled()):
        return None
    head_dim = query.shape[-1]
    heads, kv_heads = query.shape[1], key.shape[1]
    if head_dim < 16 or head_dim > 256 or (head_dim & (head_dim - 1)) != 0 or heads % kv_heads != 0:
        return None
    if query.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return None
    return _Inkling2RelativeAttention.apply(query, key, value, position_bias, sinks, first, valid, scaling)
