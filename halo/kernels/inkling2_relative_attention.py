"""Atomic-free FlashAttention Triton kernel for Inkling 2 / Inkling-2-Mini relative-logit attention with
query-conditioned sinks, sliding windows, padding masks, and packed-document isolation.

Unlike compiled FlexAttention (which gathers ``position_bias`` with indirect random loads and scatters
``dposition_bias`` with ``O(S^2)`` atomics under small 32x64 backward tiles), this kernel exploits the
bijection ``r = q - k`` for ``0 <= r < rel_extent``:
- 3-way split loops isolate pure-interior KV/Q tiles (90%+ of full-attention FLOPs) with zero causal masking,
  zero ``first_q`` checks, zero ``position_bias`` loads, and zero ``dposition_bias`` stores.
- Within the ``rel_extent`` band, each ``(b, h, q, k)`` maps 1-to-1 to ``(b, h, q, q - k)``, so ``dposition_bias``
  is written by direct coalesced ``tl.store`` in the Q-parallel ``dQ`` kernel with zero atomics.
- Query-conditioned sinks are absorbed analytically into the online softmax initialization (``m = sink, l = 1``),
  avoiding ``-inf`` edge cases and yielding exact ``d_sink = -exp(sink - lse) * (dO . O)``.
- ``dK`` / ``dV`` parallelize across every query head (``heads`` CTAs instead of ``kv_heads`` sequential loops),
  reducing in fp32 across ``GQA_GROUP`` atomics-free, while forward and ``dQ`` schedule heavy late-Q CTAs first
  to eliminate causal wave-tail quantization.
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
    num_m,
    GQA_GROUP: tl.constexpr,
    HAS_VALID: tl.constexpr,
    IS_FP32: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    # Schedule heaviest (late-Q) causal CTAs first to avoid wave-tail stalls.
    pid_m = (num_m - 1) - tl.program_id(0)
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
    first_max = tl.max(first_q, axis=0)
    k_start = tl.maximum((first_min // BLOCK_N) * BLOCK_N, 0)

    if HAS_VALID:
        int_start = q_end
        int_end = q_end
    else:
        raw_int_start = ((first_max + BLOCK_N - 1) // BLOCK_N) * BLOCK_N
        band_limit = tl.minimum(q_start - rel_extent + 1, q_start)
        raw_int_end = (band_limit // BLOCK_N) * BLOCK_N
        int_start = tl.minimum(tl.maximum(raw_int_start, k_start), q_end)
        int_end = tl.minimum(tl.maximum(raw_int_end, int_start), q_end)

    # Loop 1: boundary start tiles (0-1 tile when doc/window starts mid-block) or full masked path if HAS_VALID.
    for k0 in range(k_start, int_start, BLOCK_N):
        offs_n = k0 + tl.arange(0, BLOCK_N)
        valid_n = offs_n < seq_len
        k_tile = tl.load(k_base + offs_n[:, None] * stride_kn + offs_d[None, :], mask=valid_n[:, None], other=0.0)
        v_tile = tl.load(v_base + offs_n[:, None] * stride_vn + offs_d[None, :], mask=valid_n[:, None], other=0.0)

        if IS_FP32:
            qk = tl.dot(q_tile, tl.trans(k_tile), input_precision="ieee") * qk_scale
        else:
            qk = tl.dot(q_tile, tl.trans(k_tile)) * qk_scale

        mask = (
            valid_m[:, None]
            & valid_n[None, :]
            & (offs_n[None, :] <= offs_m[:, None])
            & (offs_n[None, :] >= first_q[:, None])
        )
        if HAS_VALID:
            v_k = tl.load(valid_ptr + pid_b * stride_validb + offs_n, mask=valid_n, other=0)
            mask = mask & (v_k[None, :] > 0)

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

    # Loop 2: pure-interior KV tiles (zero mask, zero first_q check, zero position_bias traffic).
    for k0 in range(int_start, int_end, BLOCK_N):
        offs_n = k0 + tl.arange(0, BLOCK_N)
        k_tile = tl.load(k_base + offs_n[:, None] * stride_kn + offs_d[None, :])
        v_tile = tl.load(v_base + offs_n[:, None] * stride_vn + offs_d[None, :])

        if IS_FP32:
            qk = tl.dot(q_tile, tl.trans(k_tile), input_precision="ieee") * qk_scale
        else:
            qk = tl.dot(q_tile, tl.trans(k_tile)) * qk_scale

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.math.exp2(qk - m_ij[:, None])
        alpha = tl.math.exp2(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        if IS_FP32:
            acc = acc * alpha[:, None] + tl.dot(p, v_tile, input_precision="ieee")
        else:
            acc = acc * alpha[:, None] + tl.dot(p.to(v_tile.dtype), v_tile)
        m_i = m_ij

    # Loop 3: relative-bias band + causal diagonal tiles.
    for k0 in range(int_end, q_end, BLOCK_N):
        offs_n = k0 + tl.arange(0, BLOCK_N)
        valid_n = offs_n < seq_len
        k_tile = tl.load(k_base + offs_n[:, None] * stride_kn + offs_d[None, :], mask=valid_n[:, None], other=0.0)
        v_tile = tl.load(v_base + offs_n[:, None] * stride_vn + offs_d[None, :], mask=valid_n[:, None], other=0.0)

        if IS_FP32:
            qk = tl.dot(q_tile, tl.trans(k_tile), input_precision="ieee") * qk_scale
        else:
            qk = tl.dot(q_tile, tl.trans(k_tile)) * qk_scale

        mask = (
            valid_m[:, None]
            & valid_n[None, :]
            & (offs_n[None, :] <= offs_m[:, None])
            & (offs_n[None, :] >= first_q[:, None])
        )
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
    num_m,
    GQA_GROUP: tl.constexpr,
    HAS_VALID: tl.constexpr,
    NEEDS_Q_GRAD: tl.constexpr,
    NEEDS_PB_GRAD: tl.constexpr,
    IS_FP32: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    pid_m = (num_m - 1) - tl.program_id(0)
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
    first_max = tl.max(first_q, axis=0)
    k_start = tl.maximum((first_min // BLOCK_N) * BLOCK_N, 0)

    if HAS_VALID:
        int_start = q_end
        int_end = q_end
    else:
        raw_int_start = ((first_max + BLOCK_N - 1) // BLOCK_N) * BLOCK_N
        band_limit = tl.minimum(q_start - rel_extent + 1, q_start)
        raw_int_end = (band_limit // BLOCK_N) * BLOCK_N
        int_start = tl.minimum(tl.maximum(raw_int_start, k_start), q_end)
        int_end = tl.minimum(tl.maximum(raw_int_end, int_start), q_end)

    if NEEDS_PB_GRAD:
        dpb_base = dpb_ptr + pid_b * stride_dpbb + pid_h * stride_dpbh

    # Loop 1: boundary start tiles (or full masked loop if HAS_VALID).
    for k0 in range(k_start, int_start, BLOCK_N):
        offs_n = k0 + tl.arange(0, BLOCK_N)
        valid_n = offs_n < seq_len
        k_tile = tl.load(k_base + offs_n[:, None] * stride_kn + offs_d[None, :], mask=valid_n[:, None], other=0.0)
        v_tile = tl.load(v_base + offs_n[:, None] * stride_vn + offs_d[None, :], mask=valid_n[:, None], other=0.0)

        if IS_FP32:
            qk = tl.dot(q_tile, tl.trans(k_tile), input_precision="ieee") * qk_scale
        else:
            qk = tl.dot(q_tile, tl.trans(k_tile)) * qk_scale

        mask = (
            valid_m[:, None]
            & valid_n[None, :]
            & (offs_n[None, :] <= offs_m[:, None])
            & (offs_n[None, :] >= first_q[:, None])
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

    # Loop 2: pure-interior tiles (only needed when NEEDS_Q_GRAD; zero mask, zero pb/dpb).
    if NEEDS_Q_GRAD:
        for k0 in range(int_start, int_end, BLOCK_N):
            offs_n = k0 + tl.arange(0, BLOCK_N)
            k_tile = tl.load(k_base + offs_n[:, None] * stride_kn + offs_d[None, :])
            v_tile = tl.load(v_base + offs_n[:, None] * stride_vn + offs_d[None, :])

            if IS_FP32:
                qk = tl.dot(q_tile, tl.trans(k_tile), input_precision="ieee") * qk_scale
                p = tl.math.exp2(qk - lse2[:, None])
                dp = tl.dot(do_tile, tl.trans(v_tile), input_precision="ieee")
                ds = p * (dp - delta[:, None])
                dq_acc += tl.dot(ds, k_tile, input_precision="ieee")
            else:
                qk = tl.dot(q_tile, tl.trans(k_tile)) * qk_scale
                p = tl.math.exp2(qk - lse2[:, None])
                dp = tl.dot(do_tile, tl.trans(v_tile))
                ds = p * (dp - delta[:, None])
                dq_acc += tl.dot(ds.to(k_tile.dtype), k_tile)

    # Loop 3: relative-bias band + causal diagonal tiles.
    for k0 in range(int_end, q_end, BLOCK_N):
        offs_n = k0 + tl.arange(0, BLOCK_N)
        valid_n = offs_n < seq_len
        k_tile = tl.load(k_base + offs_n[:, None] * stride_kn + offs_d[None, :], mask=valid_n[:, None], other=0.0)
        v_tile = tl.load(v_base + offs_n[:, None] * stride_vn + offs_d[None, :], mask=valid_n[:, None], other=0.0)

        if IS_FP32:
            qk = tl.dot(q_tile, tl.trans(k_tile), input_precision="ieee") * qk_scale
        else:
            qk = tl.dot(q_tile, tl.trans(k_tile)) * qk_scale

        mask = (
            valid_m[:, None]
            & valid_n[None, :]
            & (offs_n[None, :] <= offs_m[:, None])
            & (offs_n[None, :] >= first_q[:, None])
        )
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
def _inkling2_bwd_dkdv_per_head_kernel(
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
    # Parallel across EVERY Q head (pid_h) — 4x-8x more parallelism and shorter causal tail!
    pid_n = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_b = tl.program_id(2)
    pid_kv = pid_h // GQA_GROUP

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

    k_first = tl.minimum(k0, seq_len - 1)
    k_last = tl.minimum(k0 + BLOCK_N - 1, seq_len - 1)
    q_end_first = tl.load(last_q_ptr + pid_b * stride_fb + k_first)
    q_end = tl.load(last_q_ptr + pid_b * stride_fb + k_last)
    q_start = (k0 // BLOCK_M) * BLOCK_M

    if HAS_VALID or (k0 + BLOCK_N > seq_len):
        band_q_end = q_end
        int_q_end = q_end
    else:
        min_int_q = tl.maximum(k0 + BLOCK_N - 1 + rel_extent, k0 + BLOCK_N)
        raw_band_end = ((min_int_q + BLOCK_M - 1) // BLOCK_M) * BLOCK_M
        raw_int_end = (tl.minimum(q_end_first, seq_len) // BLOCK_M) * BLOCK_M
        band_q_end = tl.minimum(tl.maximum(raw_band_end, q_start), q_end)
        int_q_end = tl.minimum(tl.maximum(raw_int_end, band_q_end), q_end)

    dk_acc = tl.zeros([BLOCK_N, HEAD_DIM], dtype=tl.float32)
    dv_acc = tl.zeros([BLOCK_N, HEAD_DIM], dtype=tl.float32)

    q_base = q_ptr + pid_b * stride_qb + pid_h * stride_qh
    do_base = do_ptr + pid_b * stride_dob + pid_h * stride_doh
    pb_base = pb_ptr + pid_b * stride_pbb + pid_h * stride_pbh
    l_base = lse2_ptr + pid_b * stride_lb + pid_h * stride_lh
    d_base = delta_ptr + pid_b * stride_lb + pid_h * stride_lh

    # Loop 1: causal diagonal + relative-bias band tiles (or full masked loop if HAS_VALID / partial K tile).
    for q0 in range(q_start, band_q_end, BLOCK_M):
        offs_m = q0 + tl.arange(0, BLOCK_M)
        valid_m = offs_m < seq_len

        q_tile = tl.load(q_base + offs_m[:, None] * stride_qm + offs_d[None, :], mask=valid_m[:, None], other=0.0)
        do_tile = tl.load(do_base + offs_m[:, None] * stride_dom + offs_d[None, :], mask=valid_m[:, None], other=0.0)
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

    # Loop 2: pure-interior Q tiles (zero mask, zero first_q load, zero position_bias traffic).
    for q0 in range(band_q_end, int_q_end, BLOCK_M):
        offs_m = q0 + tl.arange(0, BLOCK_M)
        q_tile = tl.load(q_base + offs_m[:, None] * stride_qm + offs_d[None, :])
        do_tile = tl.load(do_base + offs_m[:, None] * stride_dom + offs_d[None, :])
        lse2 = tl.load(l_base + offs_m)
        delta = tl.load(d_base + offs_m)

        if IS_FP32:
            qk = tl.dot(q_tile, tl.trans(k_tile), input_precision="ieee") * qk_scale
            p = tl.math.exp2(qk - lse2[:, None])
            dv_acc += tl.dot(tl.trans(p), do_tile, input_precision="ieee")
            dp = tl.dot(do_tile, tl.trans(v_tile), input_precision="ieee")
            ds = p * (dp - delta[:, None])
            dk_acc += tl.dot(tl.trans(ds), q_tile, input_precision="ieee")
        else:
            qk = tl.dot(q_tile, tl.trans(k_tile)) * qk_scale
            p = tl.math.exp2(qk - lse2[:, None])
            dv_acc += tl.dot(tl.trans(p.to(do_tile.dtype)), do_tile)
            dp = tl.dot(do_tile, tl.trans(v_tile))
            ds = p * (dp - delta[:, None])
            dk_acc += tl.dot(tl.trans(ds.to(q_tile.dtype)), q_tile)

    # Loop 3: tail Q tiles (crossing packed doc boundary or seq_len).
    for q0 in range(int_q_end, q_end, BLOCK_M):
        offs_m = q0 + tl.arange(0, BLOCK_M)
        valid_m = offs_m < seq_len

        q_tile = tl.load(q_base + offs_m[:, None] * stride_qm + offs_d[None, :], mask=valid_m[:, None], other=0.0)
        do_tile = tl.load(do_base + offs_m[:, None] * stride_dom + offs_d[None, :], mask=valid_m[:, None], other=0.0)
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

    dk_base = dk_ptr + pid_b * stride_dkb + pid_h * stride_dkh
    dv_base = dv_ptr + pid_b * stride_dvb + pid_h * stride_dvh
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
        smem_optin = torch.cuda.get_device_properties(q_c.device).shared_memory_per_block_optin
        if is_fp32:
            block_m, block_n, num_warps, num_stages = 32, 32, 4, 2
        elif head_dim <= 128 and smem_optin >= 140000:
            block_m, block_n, num_warps, num_stages = 128, 64, 8, 3
        elif head_dim <= 128:
            block_m, block_n, num_warps, num_stages = 128, 64, 8, 2
        else:
            block_m, block_n, num_warps, num_stages = 64, 64, 4, 2

        out = torch.empty_like(q_c)
        lse2 = torch.empty((batch, heads, seq_len), device=q_c.device, dtype=torch.float32)

        num_m = triton.cdiv(seq_len, block_m)
        grid = (num_m, heads, batch)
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
            num_m,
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
            ctx.save_for_backward(
                q_c,
                k_c,
                v_c,
                pb,
                sinks_c,
                out,
                lse2,
                first_c,
                valid_c if has_valid else torch.empty(0, device=q_c.device),
            )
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
        num_m = triton.cdiv(seq_len, block_m)
        grid_m = (num_m, heads, batch)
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
                num_m,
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

        dk = None
        dv = None
        if needs_k or needs_v:
            # ``first_c[b, q]`` is monotonic non-decreasing in ``q``; ``last_q[b, k]`` is the exclusive upper bound
            # of queries that may attend to ``k`` (``searchsorted(..., side="right")``).
            k_indices = torch.arange(seq_len, device=q_c.device, dtype=first_c.dtype).unsqueeze(0).expand(batch, -1)
            last_q = torch.searchsorted(first_c, k_indices, right=True).to(torch.int32).contiguous()

            if gqa_group == 1:
                dk_buf = torch.empty_like(k_c)
                dv_buf = torch.empty_like(v_c)
            else:
                dk_buf = torch.empty((batch, heads, seq_len, head_dim), device=k_c.device, dtype=torch.float32)
                dv_buf = torch.empty((batch, heads, seq_len, head_dim), device=v_c.device, dtype=torch.float32)

            grid_n = (triton.cdiv(seq_len, block_n), heads, batch)
            _inkling2_bwd_dkdv_per_head_kernel[grid_n](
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
                dk_buf,
                dv_buf,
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
                dk_buf.stride(0),
                dk_buf.stride(1),
                dk_buf.stride(2),
                dv_buf.stride(0),
                dv_buf.stride(1),
                dv_buf.stride(2),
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
            if gqa_group == 1:
                dk = dk_buf if needs_k else None
                dv = dv_buf if needs_v else None
            else:
                if needs_k:
                    dk = dk_buf.view(batch, kv_heads, gqa_group, seq_len, head_dim).sum(dim=2).to(k_c.dtype)
                if needs_v:
                    dv = dv_buf.view(batch, kv_heads, gqa_group, seq_len, head_dim).sum(dim=2).to(v_c.dtype)

        dsink = dsink_c.view(ctx.sinks_shape) if needs_sink else None
        return dq, dk, dv, dpb, dsink, None, None, None


def fused_inkling2_relative_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    position_bias: torch.Tensor,
    sinks: torch.Tensor,
    first_query: torch.Tensor,
    valid: torch.Tensor | None,
    scaling: float,
) -> torch.Tensor | None:
    """Run the atomic-free Triton Inkling 2 relative-logit attention kernel when shapes/devices are eligible,
    else return ``None`` so the caller falls back to compiled FlexAttention."""
    if not (inkling2_rel_attn_kernel_enabled() and query.is_cuda):
        return None
    if query.ndim != 4 or key.ndim != 4 or value.ndim != 4:
        return None
    head_dim = query.shape[-1]
    if head_dim not in (32, 64, 128, 256) or key.shape[-1] != head_dim or value.shape[-1] != head_dim:
        return None
    if query.shape[2] != key.shape[2] or key.shape[2] != value.shape[2]:
        return None
    if query.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return None
    if query.shape[1] % key.shape[1] != 0:
        return None
    if query.dtype in (torch.bfloat16, torch.float16) and torch.cuda.get_device_capability(query.device)[0] >= 12:
        from halo.kernels.inkling2_rel_attn_fp8 import (
            _Inkling2RelativeAttentionCUDAFP8,
            _Inkling2RelativeAttentionFP8,
            _get_sm120_flash_rel_attn_ext,
            inkling2_fp8_attn_enabled,
        )
        if inkling2_fp8_attn_enabled():
            if (
                getattr(position_bias, "_halo_rel_proj", None) is not None
                and head_dim == 128
                and position_bias.shape[-1] == 16
                and _get_sm120_flash_rel_attn_ext() is not None
            ):
                return _Inkling2RelativeAttentionCUDAFP8.apply(
                    query, key, value, position_bias, sinks, first_query.to(torch.int32), valid, float(scaling)
                )
            return _Inkling2RelativeAttentionFP8.apply(
                query, key, value, position_bias, sinks, first_query.to(torch.int32), valid, float(scaling)
            )
    return _Inkling2RelativeAttention.apply(
        query, key, value, position_bias, sinks, first_query.to(torch.int32), valid, float(scaling)
    )
