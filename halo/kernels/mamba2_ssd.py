"""Hybrid cuBLAS + Triton chunked Mamba-2 SSD scan for Nemotron-H: native-grouped Tensor Core contractions paired
with fused Triton cumsum, state passing, causal decay masking, and in-kernel ``seq_idx`` document isolation."""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from halo.env import env_flag


def nemotron_ssd_kernel_enabled() -> bool:
    return env_flag("HALO_NEMOTRON_SSD_KERNEL", True)


def _bmm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """``torch.bmm`` with strict IEEE fp32 (autocast-immune) on fp32 inputs; direct Tensor Core cuBLAS on bf16/fp16."""
    if a.dtype == torch.float32:
        matmul = torch.backends.cuda.matmul
        prev_prec = getattr(matmul, "fp32_precision", None)
        with torch.autocast(device_type=a.device.type, enabled=False):
            if prev_prec is not None and prev_prec != "ieee":
                matmul.fp32_precision = "ieee"
                try:
                    return torch.bmm(a, b)
                finally:
                    matmul.fp32_precision = prev_prec
            if prev_prec is None and matmul.allow_tf32:
                matmul.allow_tf32 = False
                try:
                    return torch.bmm(a, b)
                finally:
                    matmul.allow_tf32 = True
            return torch.bmm(a, b)
    return torch.bmm(a, b)


@triton.jit
def _chunk_cumsum_fwd_kernel(
    dt_ptr,
    a_ptr,
    dt_bias_ptr,
    seq_idx_ptr,
    dt_out_ptr,
    da_cs_ptr,
    length,
    heads,
    nchunks,
    stride_dtb,
    stride_dtl,
    stride_dth,
    stride_seq_b,
    dt_min,
    dt_max,
    DT_SOFTPLUS: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    Q: tl.constexpr,
):
    pid_c = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_b = tl.program_id(2).to(tl.int64)
    offs_q = tl.arange(0, Q)
    l_offs = pid_c * Q + offs_q
    valid = l_offs < length

    dt_raw = tl.load(dt_ptr + pid_b * stride_dtb + l_offs * stride_dtl + pid_h * stride_dth, mask=valid, other=0.0)
    bias = tl.load(dt_bias_ptr + pid_h).to(dt_raw.dtype)
    dt_val = (dt_raw + bias).to(tl.float32)
    if DT_SOFTPLUS:
        dt_val = tl.where(dt_val > 20.0, dt_val, libdevice.log1p(libdevice.exp(dt_val)))
    dt_val = tl.minimum(tl.maximum(dt_val, dt_min), dt_max)
    dt_val = tl.where(valid, dt_val, 0.0)

    a_val = tl.load(a_ptr + pid_h).to(tl.float32)
    da_cs = tl.cumsum(dt_val.to(tl.float64) * a_val.to(tl.float64), axis=0)

    out_base = ((pid_b * nchunks + pid_c) * heads + pid_h) * Q
    tl.store(dt_out_ptr + out_base + offs_q, dt_val)
    tl.store(da_cs_ptr + out_base + offs_q, da_cs)


@triton.jit
def _scale_x_grouped_kernel(
    x_ptr,
    dt_out_ptr,
    da_cs_ptr,
    seq_idx_ptr,
    x_dec_ptr,
    x_dt_ptr,
    length,
    heads,
    groups,
    nchunks,
    stride_xb,
    stride_xl,
    stride_xh,
    stride_seq_b,
    HAS_SEQ_IDX: tl.constexpr,
    HPG: tl.constexpr,
    Q: tl.constexpr,
    P: tl.constexpr,
):
    pid_c = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_b = tl.program_id(2).to(tl.int64)
    pid_g = pid_h // HPG
    pid_qh = pid_h % HPG

    offs_q = tl.arange(0, Q)
    offs_p = tl.arange(0, P)
    l_offs = pid_c * Q + offs_q
    valid = l_offs < length

    cs_base = ((pid_b * nchunks + pid_c) * heads + pid_h) * Q
    dt_q = tl.load(dt_out_ptr + cs_base + offs_q)
    da_q = tl.load(da_cs_ptr + cs_base + offs_q)
    da_last = tl.load(da_cs_ptr + cs_base + (Q - 1))

    decay = libdevice.exp(tl.minimum((da_last - da_q).to(tl.float32), 0.0)) * dt_q
    if HAS_SEQ_IDX:
        seq_q = tl.load(seq_idx_ptr + pid_b * stride_seq_b + l_offs, mask=valid, other=-1)
        last_l = tl.minimum((pid_c + 1) * Q - 1, length - 1)
        seq_last = tl.load(seq_idx_ptr + pid_b * stride_seq_b + last_l)
        decay = tl.where((seq_q == seq_last) & valid, decay, 0.0)
    else:
        decay = tl.where(valid, decay, 0.0)

    x_tile = tl.load(
        x_ptr + pid_b * stride_xb + l_offs[:, None] * stride_xl + pid_h * stride_xh + offs_p[None, :],
        mask=valid[:, None],
        other=0.0,
    ).to(tl.float32)

    xdt_base = ((pid_b * nchunks + pid_c) * heads + pid_h) * Q * P
    tl.store(
        x_dt_ptr + xdt_base + offs_q[:, None] * P + offs_p[None, :],
        (x_tile * dt_q[:, None]).to(x_dt_ptr.dtype.element_ty),
    )
    xdec_base = ((pid_b * nchunks + pid_c) * groups + pid_g) * Q * HPG * P + pid_qh * P
    tl.store(
        x_dec_ptr + xdec_base + offs_q[:, None] * (HPG * P) + offs_p[None, :],
        (x_tile * decay[:, None]).to(x_dec_ptr.dtype.element_ty),
    )


@triton.jit
def _state_passing_fwd_kernel(
    states_ptr,
    da_cs_ptr,
    seq_idx_ptr,
    prev_ptr,
    prev_fp32_ptr,
    length,
    heads,
    groups,
    nchunks,
    stride_seq_b,
    HAS_SEQ_IDX: tl.constexpr,
    HPG: tl.constexpr,
    Q: tl.constexpr,
    N: tl.constexpr,
    P: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_P: tl.constexpr,
):
    pid_tile = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_b = tl.program_id(2).to(tl.int64)
    pid_g = pid_h // HPG
    pid_qh = pid_h % HPG

    n_p_tiles = P // BLOCK_P
    tn = pid_tile // n_p_tiles
    tp = pid_tile % n_p_tiles
    offs_n = tn * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_p = tp * BLOCK_P + tl.arange(0, BLOCK_P)

    chunk_stride = tl.cast(groups, tl.int64) * N * HPG * P
    base_bgh = (pid_b * nchunks * groups + pid_g) * N * HPG * P + pid_qh * P
    tile_off = offs_n[:, None] * (HPG * P) + offs_p[None, :]

    acc = tl.zeros([BLOCK_N, BLOCK_P], dtype=tl.float32)
    for c in range(nchunks):
        c_off = tl.cast(c, tl.int64) * chunk_stride
        tl.store(prev_fp32_ptr + base_bgh + c_off + tile_off, acc)
        tl.store(prev_ptr + base_bgh + c_off + tile_off, acc.to(prev_ptr.dtype.element_ty))

        da_last = tl.load(da_cs_ptr + ((pid_b * nchunks + c) * heads + pid_h) * Q + (Q - 1))
        scale = libdevice.exp(tl.minimum(da_last.to(tl.float32), 0.0))
        if HAS_SEQ_IDX:
            first_l = c * Q
            last_l = tl.minimum((c + 1) * Q - 1, length - 1)
            seq_prev = tl.load(seq_idx_ptr + pid_b * stride_seq_b + first_l - 1) if c > 0 else -2
            seq_last = tl.load(seq_idx_ptr + pid_b * stride_seq_b + last_l)
            scale = tl.where(seq_prev == seq_last, scale, 0.0)

        st = tl.load(states_ptr + base_bgh + c_off + tile_off).to(tl.float32)
        acc = acc * scale + st


@triton.jit
def _build_m_causal_kernel(
    cb_ptr,
    da_cs_ptr,
    seq_idx_ptr,
    m_ptr,
    length,
    heads,
    groups,
    nchunks,
    stride_seq_b,
    HAS_SEQ_IDX: tl.constexpr,
    HPG: tl.constexpr,
    Q: tl.constexpr,
):
    pid_c = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_b = tl.program_id(2).to(tl.int64)
    pid_g = pid_h // HPG
    offs_q = tl.arange(0, Q)

    da_q = tl.load(da_cs_ptr + ((pid_b * nchunks + pid_c) * heads + pid_h) * Q + offs_q)
    cb_base = ((pid_b * nchunks + pid_c) * groups + pid_g) * Q * Q
    cb = tl.load(cb_ptr + cb_base + offs_q[:, None] * Q + offs_q[None, :]).to(tl.float32)

    causal = offs_q[:, None] >= offs_q[None, :]
    if HAS_SEQ_IDX:
        l_offs = pid_c * Q + offs_q
        valid = l_offs < length
        seq_q = tl.load(seq_idx_ptr + pid_b * stride_seq_b + l_offs, mask=valid, other=-1)
        causal = causal & (seq_q[:, None] == seq_q[None, :]) & valid[:, None] & valid[None, :]
    diff = tl.where(causal, (da_q[:, None] - da_q[None, :]).to(tl.float32), -1.0e30)
    m_val = tl.where(causal, cb * libdevice.exp(tl.minimum(diff, 0.0)), 0.0)

    m_base = ((pid_b * nchunks + pid_c) * heads + pid_h) * Q * Q
    tl.store(m_ptr + m_base + offs_q[:, None] * Q + offs_q[None, :], m_val.to(m_ptr.dtype.element_ty))


@triton.jit
def _fwd_epilogue_kernel(
    y_diag_ptr,
    y_off_ptr,
    x_ptr,
    d_ptr,
    da_cs_ptr,
    seq_idx_ptr,
    out_ptr,
    length,
    heads,
    groups,
    nchunks,
    stride_xb,
    stride_xl,
    stride_xh,
    stride_seq_b,
    HAS_SEQ_IDX: tl.constexpr,
    HPG: tl.constexpr,
    Q: tl.constexpr,
    P: tl.constexpr,
):
    pid_c = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_b = tl.program_id(2).to(tl.int64)
    pid_g = pid_h // HPG
    pid_qh = pid_h % HPG

    offs_q = tl.arange(0, Q)
    offs_p = tl.arange(0, P)
    l_offs = pid_c * Q + offs_q
    valid = l_offs < length

    da_q = tl.load(da_cs_ptr + ((pid_b * nchunks + pid_c) * heads + pid_h) * Q + offs_q)
    off_scale = libdevice.exp(tl.minimum(da_q.to(tl.float32), 0.0))
    if HAS_SEQ_IDX:
        seq_q = tl.load(seq_idx_ptr + pid_b * stride_seq_b + l_offs, mask=valid, other=-1)
        seq_prev = tl.load(seq_idx_ptr + pid_b * stride_seq_b + pid_c * Q - 1) if pid_c > 0 else -2
        off_scale = tl.where((seq_q == seq_prev) & valid, off_scale, 0.0)

    d_val = tl.load(d_ptr + pid_h).to(tl.float32)
    yd_base = ((pid_b * nchunks + pid_c) * heads + pid_h) * Q * P
    y_diag = tl.load(y_diag_ptr + yd_base + offs_q[:, None] * P + offs_p[None, :]).to(tl.float32)

    yo_base = ((pid_b * nchunks + pid_c) * groups + pid_g) * Q * HPG * P + pid_qh * P
    y_off = tl.load(y_off_ptr + yo_base + offs_q[:, None] * (HPG * P) + offs_p[None, :]).to(tl.float32)

    x_tile = tl.load(
        x_ptr + pid_b * stride_xb + l_offs[:, None] * stride_xl + pid_h * stride_xh + offs_p[None, :],
        mask=valid[:, None],
        other=0.0,
    ).to(tl.float32)

    out = y_diag + y_off * off_scale[:, None] + d_val * x_tile
    tl.store(
        out_ptr + pid_b * (length * heads * P) + l_offs[:, None] * (heads * P) + pid_h * P + offs_p[None, :],
        out,
        mask=valid[:, None],
    )


@triton.jit
def _bwd_prep_dout_kernel(
    dout_ptr,
    y_off_ptr,
    x_ptr,
    da_cs_ptr,
    seq_idx_ptr,
    dout_off_ptr,
    dout_c_ptr,
    dda_off_ptr,
    dd_part_ptr,
    length,
    heads,
    groups,
    nchunks,
    stride_dob,
    stride_dol,
    stride_doh,
    stride_xb,
    stride_xl,
    stride_xh,
    stride_seq_b,
    HAS_SEQ_IDX: tl.constexpr,
    HPG: tl.constexpr,
    Q: tl.constexpr,
    P: tl.constexpr,
):
    pid_c = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_b = tl.program_id(2).to(tl.int64)
    pid_g = pid_h // HPG
    pid_qh = pid_h % HPG

    offs_q = tl.arange(0, Q)
    offs_p = tl.arange(0, P)
    l_offs = pid_c * Q + offs_q
    valid = l_offs < length

    da_q = tl.load(da_cs_ptr + ((pid_b * nchunks + pid_c) * heads + pid_h) * Q + offs_q)
    off_scale = libdevice.exp(tl.minimum(da_q.to(tl.float32), 0.0))
    if HAS_SEQ_IDX:
        seq_q = tl.load(seq_idx_ptr + pid_b * stride_seq_b + l_offs, mask=valid, other=-1)
        seq_prev = tl.load(seq_idx_ptr + pid_b * stride_seq_b + pid_c * Q - 1) if pid_c > 0 else -2
        off_scale = tl.where((seq_q == seq_prev) & valid, off_scale, 0.0)
    else:
        off_scale = tl.where(valid, off_scale, 0.0)

    do_tile = tl.load(
        dout_ptr + pid_b * stride_dob + l_offs[:, None] * stride_dol + pid_h * stride_doh + offs_p[None, :],
        mask=valid[:, None],
        other=0.0,
    ).to(tl.float32)
    x_tile = tl.load(
        x_ptr + pid_b * stride_xb + l_offs[:, None] * stride_xl + pid_h * stride_xh + offs_p[None, :],
        mask=valid[:, None],
        other=0.0,
    ).to(tl.float32)

    yo_base = ((pid_b * nchunks + pid_c) * groups + pid_g) * Q * HPG * P + pid_qh * P
    y_off = tl.load(y_off_ptr + yo_base + offs_q[:, None] * (HPG * P) + offs_p[None, :]).to(tl.float32)

    do_off = do_tile * off_scale[:, None]
    tl.store(
        dout_off_ptr + yo_base + offs_q[:, None] * (HPG * P) + offs_p[None, :],
        do_off.to(dout_off_ptr.dtype.element_ty),
    )

    doc_base = ((pid_b * nchunks + pid_c) * heads + pid_h) * Q * P
    tl.store(
        dout_c_ptr + doc_base + offs_q[:, None] * P + offs_p[None, :],
        do_tile.to(dout_c_ptr.dtype.element_ty),
    )

    tl.store(dda_off_ptr + ((pid_b * nchunks + pid_c) * heads + pid_h) * Q + offs_q, tl.sum(do_off * y_off, axis=1))
    tl.store(dd_part_ptr + (pid_b * nchunks + pid_c) * heads + pid_h, tl.sum(do_tile * x_tile))


@triton.jit
def _state_passing_bwd_kernel(
    prev_fp32_ptr,
    dprev_ptr,
    da_cs_ptr,
    seq_idx_ptr,
    dstates_ptr,
    dda_chunk_part,
    length,
    heads,
    groups,
    nchunks,
    stride_seq_b,
    HAS_SEQ_IDX: tl.constexpr,
    HPG: tl.constexpr,
    Q: tl.constexpr,
    N: tl.constexpr,
    P: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_P: tl.constexpr,
):
    pid_tile = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_b = tl.program_id(2).to(tl.int64)
    pid_g = pid_h // HPG
    pid_qh = pid_h % HPG

    n_p_tiles = P // BLOCK_P
    n_tiles = (N // BLOCK_N) * n_p_tiles
    tn = pid_tile // n_p_tiles
    tp = pid_tile % n_p_tiles
    offs_n = tn * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_p = tp * BLOCK_P + tl.arange(0, BLOCK_P)

    chunk_stride = tl.cast(groups, tl.int64) * N * HPG * P
    base_bgh = (pid_b * nchunks * groups + pid_g) * N * HPG * P + pid_qh * P
    tile_off = offs_n[:, None] * (HPG * P) + offs_p[None, :]

    dacc = tl.zeros([BLOCK_N, BLOCK_P], dtype=tl.float32)
    for c_rev in range(nchunks):
        c = nchunks - 1 - c_rev
        c_off = tl.cast(c, tl.int64) * chunk_stride
        tl.store(dstates_ptr + base_bgh + c_off + tile_off, dacc.to(dstates_ptr.dtype.element_ty))

        da_last = tl.load(da_cs_ptr + ((pid_b * nchunks + c) * heads + pid_h) * Q + (Q - 1))
        scale = libdevice.exp(tl.minimum(da_last.to(tl.float32), 0.0))
        if HAS_SEQ_IDX:
            first_l = c * Q
            last_l = tl.minimum((c + 1) * Q - 1, length - 1)
            seq_prev = tl.load(seq_idx_ptr + pid_b * stride_seq_b + first_l - 1) if c > 0 else -2
            seq_last = tl.load(seq_idx_ptr + pid_b * stride_seq_b + last_l)
            scale = tl.where(seq_prev == seq_last, scale, 0.0)

        prev_t = tl.load(prev_fp32_ptr + base_bgh + c_off + tile_off)
        dda_c = tl.sum(dacc * prev_t) * scale
        tl.store(dda_chunk_part + ((pid_b * nchunks + c) * heads + pid_h) * n_tiles + pid_tile, dda_c)

        dp = tl.load(dprev_ptr + base_bgh + c_off + tile_off).to(tl.float32)
        dacc = dacc * scale + dp


@triton.jit
def _bwd_dm_to_dcb_and_dda_kernel(
    dm_raw_ptr,
    cb_ptr,
    da_cs_ptr,
    seq_idx_ptr,
    dcb_h_ptr,
    dda_diag_ptr,
    length,
    heads,
    groups,
    nchunks,
    stride_seq_b,
    HAS_SEQ_IDX: tl.constexpr,
    HPG: tl.constexpr,
    Q: tl.constexpr,
):
    pid_c = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_b = tl.program_id(2).to(tl.int64)
    pid_g = pid_h // HPG
    offs_q = tl.arange(0, Q)

    cs_base = ((pid_b * nchunks + pid_c) * heads + pid_h) * Q
    da_q = tl.load(da_cs_ptr + cs_base + offs_q)

    dm_base = ((pid_b * nchunks + pid_c) * heads + pid_h) * Q * Q
    dm_raw = tl.load(dm_raw_ptr + dm_base + offs_q[:, None] * Q + offs_q[None, :]).to(tl.float32)

    cb_base = ((pid_b * nchunks + pid_c) * groups + pid_g) * Q * Q
    cb = tl.load(cb_ptr + cb_base + offs_q[:, None] * Q + offs_q[None, :]).to(tl.float32)

    causal = offs_q[:, None] >= offs_q[None, :]
    if HAS_SEQ_IDX:
        l_offs = pid_c * Q + offs_q
        valid = l_offs < length
        seq_q = tl.load(seq_idx_ptr + pid_b * stride_seq_b + l_offs, mask=valid, other=-1)
        causal = causal & (seq_q[:, None] == seq_q[None, :]) & valid[:, None] & valid[None, :]

    diff = tl.where(causal, (da_q[:, None] - da_q[None, :]).to(tl.float32), -1.0e30)
    l_qs = tl.where(causal, libdevice.exp(tl.minimum(diff, 0.0)), 0.0)
    dcb_h = dm_raw * l_qs
    # Diagonal i == j has L[i, i] == 1 (constant w.r.t. da_cs); exclude it before summing to avoid huge fp32 cancellation.
    dl_term = tl.where(offs_q[:, None] > offs_q[None, :], dcb_h * cb, 0.0).to(tl.float64)
    dda_diag = tl.sum(dl_term, axis=1) - tl.sum(dl_term, axis=0)

    tl.store(dcb_h_ptr + dm_base + offs_q[:, None] * Q + offs_q[None, :], dcb_h.to(dcb_h_ptr.dtype.element_ty))
    tl.store(dda_diag_ptr + cs_base + offs_q, dda_diag)


@triton.jit
def _bwd_final_dx_ddt_da_kernel(
    x_ptr,
    dt_ptr,
    dt_bias_ptr,
    a_ptr,
    d_ptr,
    dt_out_ptr,
    da_cs_ptr,
    seq_idx_ptr,
    dx_diag_ptr,
    dx_state_ptr,
    dout_ptr,
    dda_off_ptr,
    dda_diag_ptr,
    dda_chunk_ptr,
    dx_out_ptr,
    ddt_out_ptr,
    da_part_ptr,
    ddt_bias_part,
    length,
    heads,
    groups,
    nchunks,
    stride_xb,
    stride_xl,
    stride_xh,
    stride_dtb,
    stride_dtl,
    stride_dth,
    stride_dob,
    stride_dol,
    stride_doh,
    stride_seq_b,
    dt_min,
    dt_max,
    DT_SOFTPLUS: tl.constexpr,
    HAS_SEQ_IDX: tl.constexpr,
    HPG: tl.constexpr,
    Q: tl.constexpr,
    P: tl.constexpr,
):
    pid_c = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_b = tl.program_id(2).to(tl.int64)
    pid_g = pid_h // HPG
    pid_qh = pid_h % HPG

    offs_q = tl.arange(0, Q)
    offs_p = tl.arange(0, P)
    l_offs = pid_c * Q + offs_q
    valid = l_offs < length

    cs_base = ((pid_b * nchunks + pid_c) * heads + pid_h) * Q
    dt_q = tl.load(dt_out_ptr + cs_base + offs_q)
    da_q = tl.load(da_cs_ptr + cs_base + offs_q)
    da_last = tl.load(da_cs_ptr + cs_base + (Q - 1))

    decay = libdevice.exp(tl.minimum((da_last - da_q).to(tl.float32), 0.0))
    if HAS_SEQ_IDX:
        seq_q = tl.load(seq_idx_ptr + pid_b * stride_seq_b + l_offs, mask=valid, other=-1)
        last_l = tl.minimum((pid_c + 1) * Q - 1, length - 1)
        seq_last = tl.load(seq_idx_ptr + pid_b * stride_seq_b + last_l)
        decay = tl.where((seq_q == seq_last) & valid, decay, 0.0)
    else:
        decay = tl.where(valid, decay, 0.0)

    x_tile = tl.load(
        x_ptr + pid_b * stride_xb + l_offs[:, None] * stride_xl + pid_h * stride_xh + offs_p[None, :],
        mask=valid[:, None],
        other=0.0,
    ).to(tl.float32)
    do_tile = tl.load(
        dout_ptr + pid_b * stride_dob + l_offs[:, None] * stride_dol + pid_h * stride_doh + offs_p[None, :],
        mask=valid[:, None],
        other=0.0,
    ).to(tl.float32)

    dxd_base = ((pid_b * nchunks + pid_c) * heads + pid_h) * Q * P
    dx_diag = tl.load(dx_diag_ptr + dxd_base + offs_q[:, None] * P + offs_p[None, :]).to(tl.float32)

    dxs_base = ((pid_b * nchunks + pid_c) * groups + pid_g) * Q * HPG * P + pid_qh * P
    dx_state = tl.load(dx_state_ptr + dxs_base + offs_q[:, None] * (HPG * P) + offs_p[None, :]).to(tl.float32)

    d_val = tl.load(d_ptr + pid_h).to(tl.float32)
    a_val = tl.load(a_ptr + pid_h).to(tl.float32)

    dx_scaled = dx_diag + dx_state * decay[:, None]
    dx_total = dx_scaled * dt_q[:, None] + d_val * do_tile
    tl.store(
        dx_out_ptr + ((pid_b * length + l_offs[:, None]) * heads + pid_h) * P + offs_p[None, :],
        dx_total.to(dx_out_ptr.dtype.element_ty),
        mask=valid[:, None],
    )

    ddt_direct = tl.sum(dx_scaled * x_tile, axis=1)
    state_dot = (tl.sum(dx_state * x_tile, axis=1) * dt_q * decay).to(tl.float64)
    dda_off = tl.load(dda_off_ptr + cs_base + offs_q).to(tl.float64)
    dda_diag = tl.load(dda_diag_ptr + cs_base + offs_q).to(tl.float64)
    dda_c_scalar = tl.load(dda_chunk_ptr + (pid_b * nchunks + pid_c) * heads + pid_h).to(tl.float64)
    dda_last_add = tl.sum(state_dot, axis=0) + dda_c_scalar

    dda_cs = dda_off + dda_diag - state_dot
    dda_cs = tl.where(offs_q == (Q - 1), dda_cs + dda_last_add, dda_cs)
    dda = tl.where(valid, tl.cumsum(dda_cs, axis=0, reverse=True).to(tl.float32), 0.0)

    tl.store(da_part_ptr + (pid_b * nchunks + pid_c) * heads + pid_h, tl.sum(dda * dt_q, axis=0))
    ddt_post = dda * a_val + ddt_direct

    dt_raw = tl.load(dt_ptr + pid_b * stride_dtb + l_offs * stride_dtl + pid_h * stride_dth, mask=valid, other=0.0)
    bias = tl.load(dt_bias_ptr + pid_h).to(dt_raw.dtype)
    dt_in = (dt_raw + bias).to(tl.float32)
    if DT_SOFTPLUS:
        sp = tl.where(dt_in > 20.0, dt_in, libdevice.log1p(libdevice.exp(dt_in)))
        in_clamp = (sp >= dt_min) & (sp <= dt_max)
        sp_grad = tl.where(dt_in > 20.0, 1.0, tl.sigmoid(dt_in))
        ddt_pre = tl.where(in_clamp & valid, ddt_post * sp_grad, 0.0)
    else:
        in_clamp = (dt_in >= dt_min) & (dt_in <= dt_max)
        ddt_pre = tl.where(in_clamp & valid, ddt_post, 0.0)

    tl.store(
        ddt_out_ptr + (pid_b * length + l_offs) * heads + pid_h,
        ddt_pre.to(ddt_out_ptr.dtype.element_ty),
        mask=valid,
    )
    tl.store(ddt_bias_part + (pid_b * nchunks + pid_c) * heads + pid_h, tl.sum(ddt_pre, axis=0))


class _HybridMamba2SSD(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        dt: torch.Tensor,
        a_param: torch.Tensor,
        b_mat: torch.Tensor,
        c_mat: torch.Tensor,
        d_param: torch.Tensor,
        dt_bias: torch.Tensor,
        chunk_size: int,
        dt_softplus: bool,
        dt_limit: tuple[float, float],
        seq_idx: torch.Tensor | None,
        comp_dtype: torch.dtype,
    ) -> torch.Tensor:
        if x.stride(-1) != 1:
            x = x.contiguous()
        if dt.stride(-1) != 1:
            dt = dt.contiguous()
        batch, length, heads, head_dim = x.shape
        groups, state_size = b_mat.shape[2], b_mat.shape[3]
        hpg = heads // groups
        q_size = chunk_size
        nchunks = (length + q_size - 1) // q_size
        pad = nchunks * q_size - length
        has_seq = seq_idx is not None
        seq_t = seq_idx.contiguous().int() if has_seq else torch.empty(1, device=x.device, dtype=torch.int32)
        stride_seq_b = 0 if (not has_seq or seq_t.ndim < 2 or seq_t.shape[0] == 1) else seq_t.stride(0)

        if comp_dtype == torch.float32:
            dt_ref = dt + dt_bias.to(dt.dtype)
            if dt_softplus:
                dt_ref = F.softplus(dt_ref)
            dt_ref = torch.clamp(dt_ref, min=dt_limit[0], max=dt_limit[1]).float()
            dt_pad = F.pad(dt_ref, (0, 0, 0, pad)) if pad > 0 else dt_ref
            dt_out = dt_pad.reshape(batch, nchunks, q_size, heads).permute(0, 1, 3, 2).contiguous()
            da_f32 = dt_out * a_param.float()[None, None, :, None]
            da_cs_state = torch.cumsum(da_f32, dim=-1)
            da_cs = torch.cumsum(dt_out.double() * a_param.double()[None, None, :, None], dim=-1)
        else:
            dt_out = torch.empty((batch, nchunks, heads, q_size), device=x.device, dtype=torch.float32)
            da_cs = torch.empty((batch, nchunks, heads, q_size), device=x.device, dtype=torch.float64)
            _chunk_cumsum_fwd_kernel[(nchunks, heads, batch)](
                dt,
                a_param,
                dt_bias,
                seq_t,
                dt_out,
                da_cs,
                length,
                heads,
                nchunks,
                dt.stride(0),
                dt.stride(1),
                dt.stride(2),
                stride_seq_b,
                float(dt_limit[0]),
                float(min(dt_limit[1], 1e30)),
                DT_SOFTPLUS=dt_softplus,
                HAS_SEQ_IDX=has_seq,
                Q=q_size,
            )
            da_cs_state = da_cs

        x_dec = torch.empty((batch, nchunks, groups, q_size, hpg, head_dim), device=x.device, dtype=comp_dtype)
        x_dt = torch.empty((batch, nchunks, heads, q_size, head_dim), device=x.device, dtype=comp_dtype)
        _scale_x_grouped_kernel[(nchunks, heads, batch)](
            x,
            dt_out,
            da_cs_state,
            seq_t,
            x_dec,
            x_dt,
            length,
            heads,
            groups,
            nchunks,
            x.stride(0),
            x.stride(1),
            x.stride(2),
            stride_seq_b,
            HAS_SEQ_IDX=has_seq,
            HPG=hpg,
            Q=q_size,
            P=head_dim,
            num_warps=4,
        )

        bp = F.pad(b_mat, (0, 0, 0, 0, 0, pad)) if pad > 0 else b_mat
        cp = F.pad(c_mat, (0, 0, 0, 0, 0, pad)) if pad > 0 else c_mat
        bg = bp.reshape(batch, nchunks, q_size, groups, state_size).permute(0, 1, 3, 2, 4).to(comp_dtype).contiguous()
        cg = cp.reshape(batch, nchunks, q_size, groups, state_size).permute(0, 1, 3, 2, 4).to(comp_dtype).contiguous()
        bcg = batch * nchunks * groups
        bch = batch * nchunks * heads

        states = _bmm(bg.view(bcg, q_size, state_size).transpose(1, 2), x_dec.view(bcg, q_size, hpg * head_dim))

        prev_c = torch.empty((batch, nchunks, groups, state_size, hpg, head_dim), device=x.device, dtype=comp_dtype)
        prev_f = torch.empty((batch, nchunks, groups, state_size, hpg, head_dim), device=x.device, dtype=torch.float32)
        bn = min(32, state_size)
        bp_tile = min(32, head_dim)
        n_tiles = (state_size // bn) * (head_dim // bp_tile)
        _state_passing_fwd_kernel[(n_tiles, heads, batch)](
            states,
            da_cs_state,
            seq_t,
            prev_c,
            prev_f,
            length,
            heads,
            groups,
            nchunks,
            stride_seq_b,
            HAS_SEQ_IDX=has_seq,
            HPG=hpg,
            Q=q_size,
            N=state_size,
            P=head_dim,
            BLOCK_N=bn,
            BLOCK_P=bp_tile,
            num_warps=4,
        )
        del states

        y_off_raw = _bmm(cg.view(bcg, q_size, state_size), prev_c.view(bcg, state_size, hpg * head_dim))
        del prev_c

        cb = _bmm(cg.view(bcg, q_size, state_size), bg.view(bcg, q_size, state_size).transpose(1, 2))
        m_mat = torch.empty((batch, nchunks, heads, q_size, q_size), device=x.device, dtype=comp_dtype)
        _build_m_causal_kernel[(nchunks, heads, batch)](
            cb,
            da_cs,
            seq_t,
            m_mat,
            length,
            heads,
            groups,
            nchunks,
            stride_seq_b,
            HAS_SEQ_IDX=has_seq,
            HPG=hpg,
            Q=q_size,
            num_warps=4,
        )
        y_diag = _bmm(m_mat.view(bch, q_size, q_size), x_dt.view(bch, q_size, head_dim))

        out = torch.empty((batch, length, heads, head_dim), device=x.device, dtype=torch.float32)
        _fwd_epilogue_kernel[(nchunks, heads, batch)](
            y_diag,
            y_off_raw,
            x,
            d_param,
            da_cs_state,
            seq_t,
            out,
            length,
            heads,
            groups,
            nchunks,
            x.stride(0),
            x.stride(1),
            x.stride(2),
            stride_seq_b,
            HAS_SEQ_IDX=has_seq,
            HPG=hpg,
            Q=q_size,
            P=head_dim,
            num_warps=4,
        )

        if any(ctx.needs_input_grad[:7]):
            ctx.save_for_backward(
                x,
                dt,
                a_param,
                bg,
                cg,
                d_param,
                dt_bias,
                dt_out,
                da_cs,
                prev_f,
                y_off_raw,
                cb,
                m_mat,
                x_dec,
                x_dt,
                seq_t if has_seq else None,
            )
            ctx.meta = (q_size, dt_softplus, dt_limit, has_seq, comp_dtype, b_mat.dtype, c_mat.dtype)
        return out

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        (
            x,
            dt,
            a_param,
            bg,
            cg,
            d_param,
            dt_bias,
            dt_out,
            da_cs,
            prev_f,
            y_off_raw,
            cb,
            m_mat,
            x_dec,
            x_dt,
            seq_t,
        ) = ctx.saved_tensors
        q_size, dt_softplus, dt_limit, has_seq, comp_dtype, b_dtype, c_dtype = ctx.meta
        batch, length, heads, head_dim = x.shape
        groups, state_size = bg.shape[2], bg.shape[4]
        hpg = heads // groups
        nchunks = bg.shape[1]
        bcg = batch * nchunks * groups
        bch = batch * nchunks * heads
        dout = dout.contiguous()
        seq_arg = seq_t if has_seq else torch.empty(1, device=x.device, dtype=torch.int32)
        stride_seq_b = 0 if (not has_seq or seq_arg.ndim < 2 or seq_arg.shape[0] == 1) else seq_arg.stride(0)

        dout_off = torch.empty((batch, nchunks, groups, q_size, hpg, head_dim), device=x.device, dtype=comp_dtype)
        dout_c = torch.empty((batch, nchunks, heads, q_size, head_dim), device=x.device, dtype=comp_dtype)
        dda_off = torch.empty((batch, nchunks, heads, q_size), device=x.device, dtype=torch.float64)
        dd_part = torch.empty((batch, nchunks, heads), device=x.device, dtype=torch.float32)
        da_cs_state = torch.cumsum(dt_out * a_param.float()[None, None, :, None], dim=-1) if comp_dtype == torch.float32 else da_cs
        _bwd_prep_dout_kernel[(nchunks, heads, batch)](
            dout,
            y_off_raw,
            x,
            da_cs_state,
            seq_arg,
            dout_off,
            dout_c,
            dda_off,
            dd_part,
            length,
            heads,
            groups,
            nchunks,
            dout.stride(0),
            dout.stride(1),
            dout.stride(2),
            x.stride(0),
            x.stride(1),
            x.stride(2),
            stride_seq_b,
            HAS_SEQ_IDX=has_seq,
            HPG=hpg,
            Q=q_size,
            P=head_dim,
            num_warps=4,
        )

        dprev = _bmm(cg.view(bcg, q_size, state_size).transpose(1, 2), dout_off.view(bcg, q_size, hpg * head_dim))

        dstates = torch.empty((batch, nchunks, groups, state_size, hpg, head_dim), device=x.device, dtype=comp_dtype)
        bn = min(32, state_size)
        bp_tile = min(32, head_dim)
        n_tiles = (state_size // bn) * (head_dim // bp_tile)
        dda_chunk_part = torch.empty((batch, nchunks, heads, n_tiles), device=x.device, dtype=torch.float32)
        _state_passing_bwd_kernel[(n_tiles, heads, batch)](
            prev_f,
            dprev,
            da_cs_state,
            seq_arg,
            dstates,
            dda_chunk_part,
            length,
            heads,
            groups,
            nchunks,
            stride_seq_b,
            HAS_SEQ_IDX=has_seq,
            HPG=hpg,
            Q=q_size,
            N=state_size,
            P=head_dim,
            BLOCK_N=bn,
            BLOCK_P=bp_tile,
            num_warps=4,
        )
        dda_chunk = dda_chunk_part.sum(dim=-1)
        del dprev, dda_chunk_part

        dm_raw = _bmm(dout_c.view(bch, q_size, head_dim), x_dt.view(bch, q_size, head_dim).transpose(1, 2))
        dcb_h = torch.empty((batch, nchunks, heads, q_size, q_size), device=x.device, dtype=comp_dtype)
        dda_diag = torch.empty((batch, nchunks, heads, q_size), device=x.device, dtype=torch.float64)
        _bwd_dm_to_dcb_and_dda_kernel[(nchunks, heads, batch)](
            dm_raw,
            cb,
            da_cs,
            seq_arg,
            dcb_h,
            dda_diag,
            length,
            heads,
            groups,
            nchunks,
            stride_seq_b,
            HAS_SEQ_IDX=has_seq,
            HPG=hpg,
            Q=q_size,
            num_warps=4,
        )
        del dm_raw
        dcb_g = dcb_h.view(batch, nchunks, groups, hpg, q_size, q_size).sum(dim=3, dtype=torch.float32).to(comp_dtype).view(bcg, q_size, q_size)
        del dcb_h

        dx_diag = _bmm(m_mat.view(bch, q_size, q_size).transpose(1, 2), dout_c.view(bch, q_size, head_dim))
        dx_state = _bmm(bg.view(bcg, q_size, state_size), dstates.view(bcg, state_size, hpg * head_dim))

        dc_g = _bmm(dout_off.view(bcg, q_size, hpg * head_dim), prev_f.to(comp_dtype).view(bcg, state_size, hpg * head_dim).transpose(1, 2)).float()
        dc_g.add_(_bmm(dcb_g, bg.view(bcg, q_size, state_size)).float())

        db_g = _bmm(x_dec.view(bcg, q_size, hpg * head_dim), dstates.view(bcg, state_size, hpg * head_dim).transpose(1, 2)).float()
        db_g.add_(_bmm(dcb_g.transpose(1, 2), cg.view(bcg, q_size, state_size)).float())

        db = db_g.view(batch, nchunks, groups, q_size, state_size).permute(0, 1, 3, 2, 4).reshape(batch, nchunks * q_size, groups, state_size)[:, :length].to(b_dtype).contiguous()
        dc = dc_g.view(batch, nchunks, groups, q_size, state_size).permute(0, 1, 3, 2, 4).reshape(batch, nchunks * q_size, groups, state_size)[:, :length].to(c_dtype).contiguous()

        dx = torch.empty((batch, length, heads, head_dim), device=x.device, dtype=x.dtype)
        ddt = torch.empty((batch, length, heads), device=dt.device, dtype=dt.dtype)
        da_part = torch.empty((batch, nchunks, heads), device=x.device, dtype=torch.float32)
        ddt_bias_part = torch.empty((batch, nchunks, heads), device=x.device, dtype=torch.float32)
        _bwd_final_dx_ddt_da_kernel[(nchunks, heads, batch)](
            x,
            dt,
            dt_bias,
            a_param,
            d_param,
            dt_out,
            da_cs_state,
            seq_arg,
            dx_diag,
            dx_state,
            dout,
            dda_off,
            dda_diag,
            dda_chunk,
            dx,
            ddt,
            da_part,
            ddt_bias_part,
            length,
            heads,
            groups,
            nchunks,
            x.stride(0),
            x.stride(1),
            x.stride(2),
            dt.stride(0),
            dt.stride(1),
            dt.stride(2),
            dout.stride(0),
            dout.stride(1),
            dout.stride(2),
            stride_seq_b,
            float(dt_limit[0]),
            float(min(dt_limit[1], 1e30)),
            DT_SOFTPLUS=dt_softplus,
            HAS_SEQ_IDX=has_seq,
            HPG=hpg,
            Q=q_size,
            P=head_dim,
            num_warps=4,
        )
        da = da_part.sum(dim=(0, 1)).to(a_param.dtype)
        dd = dd_part.sum(dim=(0, 1)).to(d_param.dtype)
        ddt_bias = ddt_bias_part.sum(dim=(0, 1)).to(dt_bias.dtype)
        return dx, ddt, da, db, dc, dd, ddt_bias, None, None, None, None, None


def hybrid_mamba2_chunk_scan(
    hidden_states: torch.Tensor,
    dt: torch.Tensor,
    a_param: torch.Tensor,
    b_mat: torch.Tensor,
    c_mat: torch.Tensor,
    chunk_size: int,
    d_param: torch.Tensor,
    dt_bias: torch.Tensor,
    dt_softplus: bool,
    dt_limit: tuple[float, float],
    seq_idx: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Runs the hybrid cuBLAS+Triton SSD scan on CUDA, or returns ``None`` when eager fallback applies."""
    if not (hidden_states.is_cuda and nemotron_ssd_kernel_enabled()):
        return None
    heads, head_dim = hidden_states.shape[2], hidden_states.shape[3]
    groups, state_size = b_mat.shape[2], b_mat.shape[3]
    if heads % groups != 0 or (head_dim & (head_dim - 1)) != 0 or (state_size & (state_size - 1)) != 0:
        return None
    big_gpu = torch.cuda.get_device_properties(hidden_states.device).total_memory >= 30 * 2**30
    q_size = chunk_size if (big_gpu and (chunk_size & (chunk_size - 1)) == 0 and chunk_size <= 128) else (64 if chunk_size >= 64 else triton.next_power_of_2(chunk_size))
    comp_dtype = hidden_states.dtype if hidden_states.dtype in (torch.bfloat16, torch.float16, torch.float32) else torch.float32
    return _HybridMamba2SSD.apply(
        hidden_states,
        dt,
        a_param,
        b_mat,
        c_mat,
        d_param,
        dt_bias,
        q_size,
        dt_softplus,
        dt_limit,
        seq_idx,
        comp_dtype,
    )
