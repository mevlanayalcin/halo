"""SM120+ FP8 FlashAttention Triton kernels (fwd + bwd) for Inkling-2 relative-logit attention.

Uses fast 2D parallel per-head FP8 quantization, 128x128 fwd / 128x64 bwd tiles, and
reversed rel_proj (+1 coalesced stride along offs_n for pb loads and dpb stores).
"""

from __future__ import annotations

import os
import torch
import triton
import triton.language as tl

_RCP_LN2 = 1.4426950408889634
_RCP_LN2_TL = tl.constexpr(1.4426950408889634)
_REL_PROJ_REV_CACHE: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}


def inkling2_fp8_attn_enabled() -> bool:
    return os.environ.get("HALO_INKLING2_FP8_ATTN", "1").strip().lower() not in ("", "0", "false", "off", "no")


def _get_rev_rel_proj(rel_proj: torch.Tensor) -> torch.Tensor:
    key = rel_proj.data_ptr()
    hit = _REL_PROJ_REV_CACHE.get(key)
    if hit is not None and hit[0] is rel_proj:
        return hit[1]
    rev = rel_proj.flip(-1).contiguous()
    if len(_REL_PROJ_REV_CACHE) > 128:
        _REL_PROJ_REV_CACHE.clear()
    _REL_PROJ_REV_CACHE[key] = (rel_proj, rev)
    return rev


@triton.jit
def _quant_bhsd_fast2d_kernel(
    x_ptr, inv_s_ptr, q_ptr,
    seq_len,
    HEAD_DIM: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    pid_s = tl.program_id(0).to(tl.int64)
    pid_bh = tl.program_id(1).to(tl.int64)
    offs_s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
    offs_d = tl.arange(0, HEAD_DIM)
    mask = offs_s < seq_len
    base = pid_bh * seq_len * HEAD_DIM
    inv_sc = tl.load(inv_s_ptr + pid_bh)
    v = tl.load(x_ptr + base + offs_s[:, None] * HEAD_DIM + offs_d[None, :], mask=mask[:, None], other=0.0).to(tl.float32)
    tl.store(q_ptr + base + offs_s[:, None] * HEAD_DIM + offs_d[None, :], (v * inv_sc).to(tl.float8e4nv), mask=mask[:, None])


def quantize_bhsd_fp8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if x.is_cuda and x.dtype == torch.bfloat16 and x.ndim == 4 and x.shape[3] == 128 and x.stride(3) == 1:
        from halo.kernels.inkling2_gates import _get_sm120_inkling2_gates_ext
        _ext = _get_sm120_inkling2_gates_ext()
        if _ext is not None:
            q, sc = _ext.quant_bhsd_fp8_strided(x)
            return q, sc
    xc = x.contiguous()
    B, H, S, D = xc.shape
    amax = xc.abs().amax(dim=(-2, -1)).float()
    sc = (amax / 448.0).clamp_min(1e-12).contiguous()
    inv_sc = (1.0 / sc).contiguous()
    q = torch.empty_like(xc, dtype=torch.float8_e4m3fn)
    _quant_bhsd_fast2d_kernel[(triton.cdiv(S, 64), B * H)](xc, inv_sc, q, S, HEAD_DIM=D, BLOCK_S=64, num_warps=4)
    return q, sc


@triton.jit
def _inkling2_rel_attn_fwd_fp8_kernel(
    q_ptr, k_ptr, v_ptr, qs_ptr, ks_ptr, vs_ptr,
    pb_ptr, sink_ptr, first_ptr, valid_ptr, out_ptr, lse2_ptr,
    stride_qb, stride_qh, stride_qm,
    stride_kb, stride_kh, stride_kn,
    stride_vb, stride_vh, stride_vn,
    stride_pbb, stride_pbh, stride_pbq, stride_pbe,
    stride_sb, stride_sh, stride_sq,
    stride_fb, stride_validb,
    stride_ob, stride_oh, stride_om,
    stride_lb, stride_lh,
    seq_len, rel_extent, qk_scale, num_m,
    num_heads, num_kv_heads,
    GQA_GROUP: tl.constexpr,
    HAS_VALID: tl.constexpr,
    PB_REVERSED: tl.constexpr,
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

    q_sc = tl.load(qs_ptr + pid_b * num_heads + pid_h)
    k_sc = tl.load(ks_ptr + pid_b * num_kv_heads + pid_kv)
    v_sc = tl.load(vs_ptr + pid_b * num_kv_heads + pid_kv)
    qk_sc_eff = q_sc * k_sc * qk_scale

    q_base = q_ptr + pid_b * stride_qb + pid_h * stride_qh
    k_base = k_ptr + pid_b * stride_kb + pid_kv * stride_kh
    v_base = v_ptr + pid_b * stride_vb + pid_kv * stride_vh
    pb_base = pb_ptr + pid_b * stride_pbb + pid_h * stride_pbh

    q_tile = tl.load(q_base + offs_m[:, None] * stride_qm + offs_d[None, :], mask=valid_m[:, None], other=0.0)
    first_q = tl.load(first_ptr + pid_b * stride_fb + offs_m, mask=valid_m, other=seq_len)
    sink_i = tl.load(sink_ptr + pid_b * stride_sb + pid_h * stride_sh + offs_m * stride_sq, mask=valid_m, other=0.0).to(tl.float32)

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

    for k0 in range(k_start, int_start, BLOCK_N):
        offs_n = k0 + tl.arange(0, BLOCK_N)
        valid_n = offs_n < seq_len
        k_tile = tl.load(k_base + offs_n[:, None] * stride_kn + offs_d[None, :], mask=valid_n[:, None], other=0.0)
        v_tile = tl.load(v_base + offs_n[:, None] * stride_vn + offs_d[None, :], mask=valid_n[:, None], other=0.0)
        qk = tl.dot(q_tile, tl.trans(k_tile), out_dtype=tl.float32) * qk_sc_eff
        mask = valid_m[:, None] & valid_n[None, :] & (offs_n[None, :] <= offs_m[:, None]) & (offs_n[None, :] >= first_q[:, None])
        if HAS_VALID:
            v_k = tl.load(valid_ptr + pid_b * stride_validb + offs_n, mask=valid_n, other=0)
            mask = mask & (v_k[None, :] > 0)
        if (q_start - (k0 + BLOCK_N - 1)) < rel_extent:
            dist = offs_m[:, None] - offs_n[None, :]
            in_rel = mask & (dist >= 0) & (dist < rel_extent)
            col_idx = ((rel_extent - 1 - offs_m[:, None]) + offs_n[None, :]) if PB_REVERSED else dist
            safe_idx = tl.where(in_rel, col_idx, 0)
            pb_val = tl.load(pb_base + offs_m[:, None] * stride_pbq + safe_idx * stride_pbe, mask=in_rel, other=0.0).to(tl.float32)
            qk = qk + pb_val * _RCP_LN2_TL
        qk = tl.where(mask, qk, float("-inf"))
        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.math.exp2(qk - m_ij[:, None])
        alpha = tl.math.exp2(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        p_fp8 = (p * 448.0).to(tl.float8e4nv)
        acc = acc * alpha[:, None] + tl.dot(p_fp8, v_tile, out_dtype=tl.float32)
        m_i = m_ij

    for k0 in range(int_start, int_end, BLOCK_N):
        offs_n = k0 + tl.arange(0, BLOCK_N)
        k_tile = tl.load(k_base + offs_n[:, None] * stride_kn + offs_d[None, :])
        v_tile = tl.load(v_base + offs_n[:, None] * stride_vn + offs_d[None, :])
        qk = tl.dot(q_tile, tl.trans(k_tile), out_dtype=tl.float32) * qk_sc_eff
        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.math.exp2(qk - m_ij[:, None])
        alpha = tl.math.exp2(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        p_fp8 = (p * 448.0).to(tl.float8e4nv)
        acc = acc * alpha[:, None] + tl.dot(p_fp8, v_tile, out_dtype=tl.float32)
        m_i = m_ij

    for k0 in range(int_end, q_end, BLOCK_N):
        offs_n = k0 + tl.arange(0, BLOCK_N)
        valid_n = offs_n < seq_len
        k_tile = tl.load(k_base + offs_n[:, None] * stride_kn + offs_d[None, :], mask=valid_n[:, None], other=0.0)
        v_tile = tl.load(v_base + offs_n[:, None] * stride_vn + offs_d[None, :], mask=valid_n[:, None], other=0.0)
        qk = tl.dot(q_tile, tl.trans(k_tile), out_dtype=tl.float32) * qk_sc_eff
        mask = valid_m[:, None] & valid_n[None, :] & (offs_n[None, :] <= offs_m[:, None]) & (offs_n[None, :] >= first_q[:, None])
        if (q_start - (k0 + BLOCK_N - 1)) < rel_extent:
            dist = offs_m[:, None] - offs_n[None, :]
            in_rel = mask & (dist >= 0) & (dist < rel_extent)
            col_idx = ((rel_extent - 1 - offs_m[:, None]) + offs_n[None, :]) if PB_REVERSED else dist
            safe_idx = tl.where(in_rel, col_idx, 0)
            pb_val = tl.load(pb_base + offs_m[:, None] * stride_pbq + safe_idx * stride_pbe, mask=in_rel, other=0.0).to(tl.float32)
            qk = qk + pb_val * _RCP_LN2_TL
        qk = tl.where(mask, qk, float("-inf"))
        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.math.exp2(qk - m_ij[:, None])
        alpha = tl.math.exp2(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        p_fp8 = (p * 448.0).to(tl.float8e4nv)
        acc = acc * alpha[:, None] + tl.dot(p_fp8, v_tile, out_dtype=tl.float32)
        m_i = m_ij

    out_base = out_ptr + pid_b * stride_ob + pid_h * stride_oh
    out_tile = (acc * (v_sc / (l_i * 448.0))[:, None]).to(out_ptr.dtype.element_ty)
    tl.store(out_base + offs_m[:, None] * stride_om + offs_d[None, :], out_tile, mask=valid_m[:, None])
    lse2 = m_i + tl.math.log2(l_i)
    tl.store(lse2_ptr + pid_b * stride_lb + pid_h * stride_lh + offs_m, lse2, mask=valid_m)


@triton.jit
def _inkling2_bwd_dq_dpb_fp8_kernel(
    q_ptr, k_ptr, v_ptr, do_ptr, qs_ptr, ks_ptr, vs_ptr, dos_ptr,
    pb_ptr, lse2_ptr, delta_ptr, first_ptr, valid_ptr, dq_ptr, dpb_ptr,
    stride_qb, stride_qh, stride_qm,
    stride_kb, stride_kh, stride_kn,
    stride_vb, stride_vh, stride_vn,
    stride_pbb, stride_pbh, stride_pbq, stride_pbe,
    stride_dob, stride_doh, stride_dom,
    stride_lb, stride_lh, stride_fb, stride_validb,
    stride_dqb, stride_dqh, stride_dqm,
    stride_dpbb, stride_dpbh, stride_dpbq, stride_dpbe,
    seq_len, rel_extent, scaling, qk_scale, num_m,
    num_heads, num_kv_heads,
    GQA_GROUP: tl.constexpr, HAS_VALID: tl.constexpr,
    PB_REVERSED: tl.constexpr,
    NEEDS_Q_GRAD: tl.constexpr, NEEDS_PB_GRAD: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, HEAD_DIM: tl.constexpr,
):
    pid_m = (num_m - 1) - tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_b = tl.program_id(2)
    pid_kv = pid_h // GQA_GROUP

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    valid_m = offs_m < seq_len

    q_sc = tl.load(qs_ptr + pid_b * num_heads + pid_h)
    k_sc = tl.load(ks_ptr + pid_b * num_kv_heads + pid_kv)
    v_sc = tl.load(vs_ptr + pid_b * num_kv_heads + pid_kv)
    do_sc = tl.load(dos_ptr + pid_b * num_heads + pid_h)
    qk_sc_eff = q_sc * k_sc * qk_scale
    dp_sc_eff = do_sc * v_sc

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

    for k0 in range(k_start, int_start, BLOCK_N):
        offs_n = k0 + tl.arange(0, BLOCK_N)
        valid_n = offs_n < seq_len
        k_tile = tl.load(k_base + offs_n[:, None] * stride_kn + offs_d[None, :], mask=valid_n[:, None], other=0.0)
        v_tile = tl.load(v_base + offs_n[:, None] * stride_vn + offs_d[None, :], mask=valid_n[:, None], other=0.0)
        qk = tl.dot(q_tile, tl.trans(k_tile), out_dtype=tl.float32) * qk_sc_eff
        mask = valid_m[:, None] & valid_n[None, :] & (offs_n[None, :] <= offs_m[:, None]) & (offs_n[None, :] >= first_q[:, None])
        if HAS_VALID:
            v_k = tl.load(valid_ptr + pid_b * stride_validb + offs_n, mask=valid_n, other=0)
            mask = mask & (v_k[None, :] > 0)
        in_band = (q_start - (k0 + BLOCK_N - 1)) < rel_extent
        if in_band:
            dist = offs_m[:, None] - offs_n[None, :]
            in_rel = mask & (dist >= 0) & (dist < rel_extent)
            col_idx = ((rel_extent - 1 - offs_m[:, None]) + offs_n[None, :]) if PB_REVERSED else dist
            safe_idx = tl.where(in_rel, col_idx, 0)
            pb_val = tl.load(pb_base + offs_m[:, None] * stride_pbq + safe_idx * stride_pbe, mask=in_rel, other=0.0).to(tl.float32)
            qk = qk + pb_val * _RCP_LN2_TL
        p = tl.where(mask, tl.math.exp2(qk - lse2[:, None]), 0.0)
        dp = tl.dot(do_tile, tl.trans(v_tile), out_dtype=tl.float32) * dp_sc_eff
        ds = p * (dp - delta[:, None])
        if NEEDS_PB_GRAD:
            if in_band:
                dist_b = offs_m[:, None] - offs_n[None, :]
                in_rel_b = mask & (dist_b >= 0) & (dist_b < rel_extent)
                col_idx_b = ((rel_extent - 1 - offs_m[:, None]) + offs_n[None, :]) if PB_REVERSED else dist_b
                safe_idx_b = tl.where(in_rel_b, col_idx_b, 0)
                tl.store(dpb_base + offs_m[:, None] * stride_dpbq + safe_idx_b * stride_dpbe, ds.to(dpb_ptr.dtype.element_ty), mask=in_rel_b)
        if NEEDS_Q_GRAD:
            ds_sc = tl.maximum(tl.max(tl.abs(ds)) / 448.0, 1e-12)
            ds_fp8 = (ds * (1.0 / ds_sc)).to(tl.float8e4nv)
            dq_acc += tl.dot(ds_fp8, k_tile, out_dtype=tl.float32) * ds_sc

    if NEEDS_Q_GRAD:
        for k0 in range(int_start, int_end, BLOCK_N):
            offs_n = k0 + tl.arange(0, BLOCK_N)
            k_tile = tl.load(k_base + offs_n[:, None] * stride_kn + offs_d[None, :])
            v_tile = tl.load(v_base + offs_n[:, None] * stride_vn + offs_d[None, :])
            qk = tl.dot(q_tile, tl.trans(k_tile), out_dtype=tl.float32) * qk_sc_eff
            p = tl.math.exp2(qk - lse2[:, None])
            dp = tl.dot(do_tile, tl.trans(v_tile), out_dtype=tl.float32) * dp_sc_eff
            ds = p * (dp - delta[:, None])
            ds_sc = tl.maximum(tl.max(tl.abs(ds)) / 448.0, 1e-12)
            ds_fp8 = (ds * (1.0 / ds_sc)).to(tl.float8e4nv)
            dq_acc += tl.dot(ds_fp8, k_tile, out_dtype=tl.float32) * ds_sc

    for k0 in range(int_end, q_end, BLOCK_N):
        offs_n = k0 + tl.arange(0, BLOCK_N)
        valid_n = offs_n < seq_len
        k_tile = tl.load(k_base + offs_n[:, None] * stride_kn + offs_d[None, :], mask=valid_n[:, None], other=0.0)
        v_tile = tl.load(v_base + offs_n[:, None] * stride_vn + offs_d[None, :], mask=valid_n[:, None], other=0.0)
        qk = tl.dot(q_tile, tl.trans(k_tile), out_dtype=tl.float32) * qk_sc_eff
        mask = valid_m[:, None] & valid_n[None, :] & (offs_n[None, :] <= offs_m[:, None]) & (offs_n[None, :] >= first_q[:, None])
        in_band = (q_start - (k0 + BLOCK_N - 1)) < rel_extent
        if in_band:
            dist = offs_m[:, None] - offs_n[None, :]
            in_rel = mask & (dist >= 0) & (dist < rel_extent)
            col_idx = ((rel_extent - 1 - offs_m[:, None]) + offs_n[None, :]) if PB_REVERSED else dist
            safe_idx = tl.where(in_rel, col_idx, 0)
            pb_val = tl.load(pb_base + offs_m[:, None] * stride_pbq + safe_idx * stride_pbe, mask=in_rel, other=0.0).to(tl.float32)
            qk = qk + pb_val * _RCP_LN2_TL
        p = tl.where(mask, tl.math.exp2(qk - lse2[:, None]), 0.0)
        dp = tl.dot(do_tile, tl.trans(v_tile), out_dtype=tl.float32) * dp_sc_eff
        ds = p * (dp - delta[:, None])
        if NEEDS_PB_GRAD:
            if in_band:
                dist_b = offs_m[:, None] - offs_n[None, :]
                in_rel_b = mask & (dist_b >= 0) & (dist_b < rel_extent)
                col_idx_b = ((rel_extent - 1 - offs_m[:, None]) + offs_n[None, :]) if PB_REVERSED else dist_b
                safe_idx_b = tl.where(in_rel_b, col_idx_b, 0)
                tl.store(dpb_base + offs_m[:, None] * stride_dpbq + safe_idx_b * stride_dpbe, ds.to(dpb_ptr.dtype.element_ty), mask=in_rel_b)
        if NEEDS_Q_GRAD:
            ds_sc = tl.maximum(tl.max(tl.abs(ds)) / 448.0, 1e-12)
            ds_fp8 = (ds * (1.0 / ds_sc)).to(tl.float8e4nv)
            dq_acc += tl.dot(ds_fp8, k_tile, out_dtype=tl.float32) * ds_sc

    if NEEDS_Q_GRAD:
        dq_base = dq_ptr + pid_b * stride_dqb + pid_h * stride_dqh
        tl.store(dq_base + offs_m[:, None] * stride_dqm + offs_d[None, :], (dq_acc * (k_sc * scaling)).to(dq_ptr.dtype.element_ty), mask=valid_m[:, None])


@triton.jit
def _inkling2_bwd_dkdv_fp8_kernel(
    q_ptr, k_ptr, v_ptr, do_ptr, qs_ptr, ks_ptr, vs_ptr, dos_ptr,
    pb_ptr, lse2_ptr, delta_ptr, first_ptr, last_q_ptr, valid_ptr, dk_ptr, dv_ptr,
    stride_qb, stride_qh, stride_qm,
    stride_kb, stride_kh, stride_kn,
    stride_vb, stride_vh, stride_vn,
    stride_pbb, stride_pbh, stride_pbq, stride_pbe,
    stride_dob, stride_doh, stride_dom,
    stride_lb, stride_lh, stride_fb, stride_validb,
    stride_dkb, stride_dkh, stride_dkn,
    stride_dvb, stride_dvh, stride_dvn,
    seq_len, rel_extent, scaling, qk_scale,
    num_heads, num_kv_heads,
    GQA_GROUP: tl.constexpr, HAS_VALID: tl.constexpr,
    PB_REVERSED: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, HEAD_DIM: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_b = tl.program_id(2)
    pid_kv = pid_h // GQA_GROUP

    k0 = pid_n * BLOCK_N
    offs_n = k0 + tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)
    valid_n = offs_n < seq_len

    q_sc = tl.load(qs_ptr + pid_b * num_heads + pid_h)
    k_sc = tl.load(ks_ptr + pid_b * num_kv_heads + pid_kv)
    v_sc = tl.load(vs_ptr + pid_b * num_kv_heads + pid_kv)
    do_sc = tl.load(dos_ptr + pid_b * num_heads + pid_h)
    qk_sc_eff = q_sc * k_sc * qk_scale
    dp_sc_eff = do_sc * v_sc

    q_base = q_ptr + pid_b * stride_qb + pid_h * stride_qh
    k_base = k_ptr + pid_b * stride_kb + pid_kv * stride_kh
    v_base = v_ptr + pid_b * stride_vb + pid_kv * stride_vh
    pb_base = pb_ptr + pid_b * stride_pbb + pid_h * stride_pbh
    do_base = do_ptr + pid_b * stride_dob + pid_h * stride_doh

    k_tile = tl.load(k_base + offs_n[:, None] * stride_kn + offs_d[None, :], mask=valid_n[:, None], other=0.0)
    v_tile = tl.load(v_base + offs_n[:, None] * stride_vn + offs_d[None, :], mask=valid_n[:, None], other=0.0)
    last_k = tl.load(last_q_ptr + pid_b * stride_fb + offs_n, mask=valid_n, other=k0)
    q_end_max = tl.minimum(tl.max(last_k, axis=0), seq_len)

    if HAS_VALID:
        v_k = tl.load(valid_ptr + pid_b * stride_validb + offs_n, mask=valid_n, other=0)
        valid_n = valid_n & (v_k > 0)

    dk_acc = tl.zeros([BLOCK_N, HEAD_DIM], dtype=tl.float32)
    dv_acc = tl.zeros([BLOCK_N, HEAD_DIM], dtype=tl.float32)

    q_start = (k0 // BLOCK_M) * BLOCK_M
    for q0 in range(q_start, q_end_max, BLOCK_M):
        offs_m = q0 + tl.arange(0, BLOCK_M)
        valid_m = offs_m < seq_len
        q_tile = tl.load(q_base + offs_m[:, None] * stride_qm + offs_d[None, :], mask=valid_m[:, None], other=0.0)
        do_tile = tl.load(do_base + offs_m[:, None] * stride_dom + offs_d[None, :], mask=valid_m[:, None], other=0.0)
        lse2 = tl.load(lse2_ptr + pid_b * stride_lb + pid_h * stride_lh + offs_m, mask=valid_m, other=0.0)
        delta = tl.load(delta_ptr + pid_b * stride_lb + pid_h * stride_lh + offs_m, mask=valid_m, other=0.0)
        first_q = tl.load(first_ptr + pid_b * stride_fb + offs_m, mask=valid_m, other=seq_len)

        qk = tl.dot(q_tile, tl.trans(k_tile), out_dtype=tl.float32) * qk_sc_eff
        mask = valid_m[:, None] & valid_n[None, :] & (offs_n[None, :] <= offs_m[:, None]) & (offs_n[None, :] >= first_q[:, None])
        in_band = (q0 - (k0 + BLOCK_N - 1)) < rel_extent
        if in_band:
            dist = offs_m[:, None] - offs_n[None, :]
            in_rel = mask & (dist >= 0) & (dist < rel_extent)
            col_idx = ((rel_extent - 1 - offs_m[:, None]) + offs_n[None, :]) if PB_REVERSED else dist
            safe_idx = tl.where(in_rel, col_idx, 0)
            pb_val = tl.load(pb_base + offs_m[:, None] * stride_pbq + safe_idx * stride_pbe, mask=in_rel, other=0.0).to(tl.float32)
            qk = qk + pb_val * _RCP_LN2_TL
        p = tl.where(mask, tl.math.exp2(qk - lse2[:, None]), 0.0)
        p_fp8 = (p * 448.0).to(tl.float8e4nv)
        dv_acc += tl.dot(tl.trans(p_fp8), do_tile, out_dtype=tl.float32)

        dp = tl.dot(do_tile, tl.trans(v_tile), out_dtype=tl.float32) * dp_sc_eff
        ds = p * (dp - delta[:, None])
        ds_sc = tl.maximum(tl.max(tl.abs(ds)) / 448.0, 1e-12)
        ds_fp8 = (ds * (1.0 / ds_sc)).to(tl.float8e4nv)
        dk_acc += tl.dot(tl.trans(ds_fp8), q_tile, out_dtype=tl.float32) * ds_sc

    dk_base = dk_ptr + pid_b * stride_dkb + pid_h * stride_dkh
    dv_base = dv_ptr + pid_b * stride_dvb + pid_h * stride_dvh
    tl.store(dk_base + offs_n[:, None] * stride_dkn + offs_d[None, :], (dk_acc * (q_sc * scaling)).to(dk_ptr.dtype.element_ty), mask=valid_n[:, None])
    tl.store(dv_base + offs_n[:, None] * stride_dvn + offs_d[None, :], (dv_acc * (do_sc / 448.0)).to(dv_ptr.dtype.element_ty), mask=valid_n[:, None])



_SM120_FLASH_REL_EXT = None
_SM120_FLASH_REL_TRIED = False
_REL_T_CACHE: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}


def _get_rel_T(rel_proj: torch.Tensor) -> torch.Tensor:
    key = id(rel_proj)
    entry = _REL_T_CACHE.get(key)
    if entry is not None and entry[0] is rel_proj:
        return entry[1]
    rel_t = rel_proj.t().contiguous()
    _REL_T_CACHE[key] = (rel_proj, rel_t)
    return rel_t


def _get_sm120_flash_rel_attn_ext():
    global _SM120_FLASH_REL_EXT, _SM120_FLASH_REL_TRIED
    if _SM120_FLASH_REL_TRIED:
        return _SM120_FLASH_REL_EXT
    _SM120_FLASH_REL_TRIED = True
    if os.environ.get("HALO_INKLING2_CUDA_REL_ATTN", "1") in ("0", "false", "False"):
        return None
    try:
        from pathlib import Path as _P
        from torch.utils.cpp_extension import load as _load_ext
        cu_path = _P(__file__).resolve().parent / "csrc" / "sm120_flash_rel_attn.cu"
        if not cu_path.exists():
            return None
        os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "12.0")
        _SM120_FLASH_REL_EXT = _load_ext(
            name="sm120_flash_rel_attn_v4",
            sources=[str(cu_path)],
            extra_cuda_cflags=["-O3", "--use_fast_math", "-lineinfo", "-arch=sm_120"],
            verbose=False,
        )
    except Exception:
        _SM120_FLASH_REL_EXT = None
    return _SM120_FLASH_REL_EXT


class _Inkling2RelativeAttentionCUDAFP8(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, pb, sinks, first, valid, scaling):
        ext = _get_sm120_flash_rel_attn_ext()
        rel_proj = getattr(pb, "_halo_rel_proj", None)
        rel_t = _get_rel_T(rel_proj)
        q_fp8, q_sc = quantize_bhsd_fp8(q)
        k_fp8, k_sc = quantize_bhsd_fp8(k)
        v_fp8, v_sc = quantize_bhsd_fp8(v)
        batch, heads, seq_len, _ = q_fp8.shape
        pb_c = pb.contiguous()
        sinks_c = (sinks.squeeze(-1) if sinks.ndim == 4 else sinks).expand(batch, heads, seq_len).contiguous()
        first_c = first if (first.dtype == torch.int32 and first.is_contiguous()) else first.to(torch.int32).contiguous()
        if getattr(first_c, "_halo_last_q", None) is None:
            _ki = torch.arange(seq_len, device=q_fp8.device, dtype=first_c.dtype).unsqueeze(0).expand(batch, -1).contiguous()
            setattr(first_c, "_halo_last_q", torch.searchsorted(first_c, _ki, right=True).to(torch.int32).contiguous())
        valid_opt = valid.to(torch.uint8).contiguous() if valid is not None else None
        out, lse2 = ext.fwd(q_fp8, k_fp8, v_fp8, q_sc, k_sc, v_sc, pb_c, rel_t, sinks_c, first_c, valid_opt, scaling)
        ctx.save_for_backward(q_fp8, k_fp8, v_fp8, q_sc, k_sc, v_sc, pb_c, rel_t, sinks_c, first_c, valid_opt, out, lse2)
        ctx.scaling = scaling
        ctx.sinks_shape = sinks.shape
        ctx.orig_dtype = q.dtype
        return out

    @staticmethod
    def backward(ctx, grad_out):
        from halo.kernels.inkling2_relative_attention import _inkling2_bwd_prep_kernel
        ext = _get_sm120_flash_rel_attn_ext()
        q_fp8, k_fp8, v_fp8, q_sc, k_sc, v_sc, pb_c, rel_t, sinks_c, first_c, valid_opt, out, lse2 = ctx.saved_tensors
        do_c = grad_out if (grad_out.stride(-1) == 1) else grad_out.contiguous()
        batch, heads, seq_len, head_dim = q_fp8.shape
        kv_heads = k_fp8.shape[1]
        gqa_group = heads // kv_heads
        needs_q, needs_k, needs_v, needs_pb, needs_sink = ctx.needs_input_grad[:5]

        delta = torch.empty((batch, heads, seq_len), device=q_fp8.device, dtype=torch.float32)
        dsink_c = torch.empty_like(sinks_c) if needs_sink else sinks_c
        _inkling2_bwd_prep_kernel[(triton.cdiv(seq_len, 64), heads, batch)](
            out, do_c, sinks_c, lse2, delta, dsink_c,
            out.stride(0), out.stride(1), out.stride(2),
            do_c.stride(0), do_c.stride(1), do_c.stride(2),
            sinks_c.stride(0), sinks_c.stride(1), sinks_c.stride(2),
            lse2.stride(0), lse2.stride(1),
            seq_len, NEEDS_SINK_GRAD=needs_sink, BLOCK_M=64, HEAD_DIM=head_dim, num_warps=4,
        )
        do_fp8, do_sc = quantize_bhsd_fp8(do_c)
        last_q = getattr(first_c, "_halo_last_q", None)
        if last_q is None:
            k_indices = torch.arange(seq_len, device=q_fp8.device, dtype=first_c.dtype).unsqueeze(0).expand(batch, -1).contiguous()
            last_q = torch.searchsorted(first_c, k_indices, right=True).to(torch.int32).contiguous()
            setattr(first_c, "_halo_last_q", last_q)
        dq, dpb, dk, dv = ext.bwd(
            q_fp8, k_fp8, v_fp8, do_fp8, q_sc, k_sc, v_sc, do_sc,
            pb_c, rel_t, lse2, delta, first_c, last_q, valid_opt, ctx.scaling,
        )
        if ctx.orig_dtype != torch.bfloat16:
            dq = dq.to(ctx.orig_dtype)
            dpb = dpb.to(ctx.orig_dtype)
            dk = dk.to(ctx.orig_dtype)
            dv = dv.to(ctx.orig_dtype)
        dk = dk if needs_k else None
        dv = dv if needs_v else None
        dsink = dsink_c.view(ctx.sinks_shape) if needs_sink else None
        return (dq if needs_q else None), dk, dv, (dpb if needs_pb else None), dsink, None, None, None


class _Inkling2RelativeAttentionFP8(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, pb, sinks, first, valid, scaling):
        q_fp8, q_sc = quantize_bhsd_fp8(q)
        k_fp8, k_sc = quantize_bhsd_fp8(k)
        v_fp8, v_sc = quantize_bhsd_fp8(v)
        sinks_c = sinks.squeeze(-1).contiguous()
        first_c = first.contiguous()
        has_valid = valid is not None
        valid_c = valid.contiguous() if has_valid else first_c

        batch, heads, seq_len, head_dim = q_fp8.shape
        kv_heads = k_fp8.shape[1]
        gqa_group = heads // kv_heads
        rel_proj = getattr(pb, "_halo_rel_proj", None)
        if rel_proj is not None:
            rel_proj_rev = _get_rev_rel_proj(rel_proj)
            pb_mat = torch.matmul(pb, rel_proj_rev)
            rel_extent = pb_mat.shape[-1]
            pb_reversed = True
        else:
            rel_proj_rev = None
            pb_mat = pb
            rel_extent = pb.shape[-1]
            pb_reversed = False

        block_m, block_n, num_warps, num_stages = 64, 128, 4, 2
        out = torch.empty_like(q)
        lse2 = torch.empty((batch, heads, seq_len), device=q.device, dtype=torch.float32)
        num_m = triton.cdiv(seq_len, block_m)
        _inkling2_rel_attn_fwd_fp8_kernel[(num_m, heads, batch)](
            q_fp8, k_fp8, v_fp8, q_sc, k_sc, v_sc,
            pb_mat, sinks_c, first_c, valid_c, out, lse2,
            q_fp8.stride(0), q_fp8.stride(1), q_fp8.stride(2),
            k_fp8.stride(0), k_fp8.stride(1), k_fp8.stride(2),
            v_fp8.stride(0), v_fp8.stride(1), v_fp8.stride(2),
            pb_mat.stride(0), pb_mat.stride(1), pb_mat.stride(2), pb_mat.stride(3),
            sinks_c.stride(0), sinks_c.stride(1), sinks_c.stride(2),
            first_c.stride(0), valid_c.stride(0),
            out.stride(0), out.stride(1), out.stride(2),
            lse2.stride(0), lse2.stride(1),
            seq_len, rel_extent, scaling * _RCP_LN2, num_m,
            heads, kv_heads,
            GQA_GROUP=gqa_group, HAS_VALID=has_valid, PB_REVERSED=pb_reversed,
            BLOCK_M=block_m, BLOCK_N=block_n, HEAD_DIM=head_dim,
            num_warps=num_warps, num_stages=num_stages,
        )
        if rel_proj_rev is not None:
            del pb_mat
        ctx.save_for_backward(q_fp8, k_fp8, v_fp8, q_sc, k_sc, v_sc, pb, sinks_c, first_c, valid_c, out, lse2)
        ctx.rel_proj_rev = rel_proj_rev
        ctx.pb_reversed = pb_reversed
        ctx.has_valid = has_valid
        ctx.scaling = scaling
        ctx.sinks_shape = sinks.shape
        ctx.orig_dtype = q.dtype
        return out

    @staticmethod
    def backward(ctx, grad_out):
        from halo.kernels.inkling2_relative_attention import _inkling2_bwd_prep_kernel
        q_fp8, k_fp8, v_fp8, q_sc, k_sc, v_sc, pb, sinks_c, first_c, valid_c, out, lse2 = ctx.saved_tensors
        do_c = grad_out.contiguous()
        batch, heads, seq_len, head_dim = q_fp8.shape
        kv_heads = k_fp8.shape[1]
        gqa_group = heads // kv_heads
        rel_proj_rev = ctx.rel_proj_rev
        pb_reversed = ctx.pb_reversed
        pb_mat = torch.matmul(pb, rel_proj_rev) if rel_proj_rev is not None else pb
        rel_extent = pb_mat.shape[-1]
        has_valid = ctx.has_valid
        scaling = ctx.scaling
        needs_q, needs_k, needs_v, needs_pb, needs_sink = ctx.needs_input_grad[:5]

        delta = torch.empty((batch, heads, seq_len), device=q_fp8.device, dtype=torch.float32)
        dsink_c = torch.empty_like(sinks_c) if needs_sink else sinks_c
        prep_bm = 64
        _inkling2_bwd_prep_kernel[(triton.cdiv(seq_len, prep_bm), heads, batch)](
            out, do_c, sinks_c, lse2, delta, dsink_c,
            out.stride(0), out.stride(1), out.stride(2),
            do_c.stride(0), do_c.stride(1), do_c.stride(2),
            sinks_c.stride(0), sinks_c.stride(1), sinks_c.stride(2),
            lse2.stride(0), lse2.stride(1),
            seq_len, NEEDS_SINK_GRAD=needs_sink, BLOCK_M=prep_bm, HEAD_DIM=head_dim, num_warps=4,
        )

        do_fp8, do_sc = quantize_bhsd_fp8(do_c)
        bm_dq, bn_dq, nw_dq, ns_dq = 64, 64, 8, 2
        bm_dk, bn_dk, nw_dk, ns_dk = 32, 64, 4, 2

        dq = None
        dpb = None
        if needs_q or needs_pb:
            dq = torch.empty((batch, heads, seq_len, head_dim), device=q_fp8.device, dtype=ctx.orig_dtype) if needs_q else None
            if needs_pb:
                if not has_valid and seq_len > rel_extent:
                    dpb_mat = torch.empty_like(pb_mat)
                    dpb_mat[:, :, :rel_extent, :].zero_()
                else:
                    dpb_mat = torch.zeros_like(pb_mat)
            else:
                dpb_mat = None
            dq_arg = dq if needs_q else out
            dpb_arg = dpb_mat if needs_pb else pb_mat
            num_m = triton.cdiv(seq_len, bm_dq)
            _inkling2_bwd_dq_dpb_fp8_kernel[(num_m, heads, batch)](
                q_fp8, k_fp8, v_fp8, do_fp8, q_sc, k_sc, v_sc, do_sc,
                pb_mat, lse2, delta, first_c, valid_c, dq_arg, dpb_arg,
                q_fp8.stride(0), q_fp8.stride(1), q_fp8.stride(2),
                k_fp8.stride(0), k_fp8.stride(1), k_fp8.stride(2),
                v_fp8.stride(0), v_fp8.stride(1), v_fp8.stride(2),
                pb_mat.stride(0), pb_mat.stride(1), pb_mat.stride(2), pb_mat.stride(3),
                do_fp8.stride(0), do_fp8.stride(1), do_fp8.stride(2),
                lse2.stride(0), lse2.stride(1), first_c.stride(0), valid_c.stride(0),
                dq_arg.stride(0), dq_arg.stride(1), dq_arg.stride(2),
                dpb_arg.stride(0), dpb_arg.stride(1), dpb_arg.stride(2), dpb_arg.stride(3),
                seq_len, rel_extent, scaling, scaling * _RCP_LN2, num_m,
                heads, kv_heads,
                GQA_GROUP=gqa_group, HAS_VALID=has_valid, PB_REVERSED=pb_reversed,
                NEEDS_Q_GRAD=needs_q, NEEDS_PB_GRAD=needs_pb,
                BLOCK_M=bm_dq, BLOCK_N=bn_dq, HEAD_DIM=head_dim,
                num_warps=nw_dq, num_stages=ns_dq,
            )
            if needs_pb:
                if rel_proj_rev is not None:
                    dpb = torch.matmul(dpb_mat, rel_proj_rev.t())
                    del dpb_mat
                else:
                    dpb = dpb_mat

        dk = None
        dv = None
        if needs_k or needs_v:
            k_indices = torch.arange(seq_len, device=q_fp8.device, dtype=first_c.dtype).unsqueeze(0).expand(batch, -1).contiguous()
            last_q = torch.searchsorted(first_c, k_indices, right=True).to(torch.int32).contiguous()
            if gqa_group == 1:
                dk_buf = torch.empty((batch, kv_heads, seq_len, head_dim), device=q_fp8.device, dtype=ctx.orig_dtype)
                dv_buf = torch.empty((batch, kv_heads, seq_len, head_dim), device=q_fp8.device, dtype=ctx.orig_dtype)
            else:
                dk_buf = torch.empty((batch, heads, seq_len, head_dim), device=q_fp8.device, dtype=torch.float32)
                dv_buf = torch.empty((batch, heads, seq_len, head_dim), device=q_fp8.device, dtype=torch.float32)
            _inkling2_bwd_dkdv_fp8_kernel[(triton.cdiv(seq_len, bn_dk), heads, batch)](
                q_fp8, k_fp8, v_fp8, do_fp8, q_sc, k_sc, v_sc, do_sc,
                pb_mat, lse2, delta, first_c, last_q, valid_c, dk_buf, dv_buf,
                q_fp8.stride(0), q_fp8.stride(1), q_fp8.stride(2),
                k_fp8.stride(0), k_fp8.stride(1), k_fp8.stride(2),
                v_fp8.stride(0), v_fp8.stride(1), v_fp8.stride(2),
                pb_mat.stride(0), pb_mat.stride(1), pb_mat.stride(2), pb_mat.stride(3),
                do_fp8.stride(0), do_fp8.stride(1), do_fp8.stride(2),
                lse2.stride(0), lse2.stride(1), first_c.stride(0), valid_c.stride(0),
                dk_buf.stride(0), dk_buf.stride(1), dk_buf.stride(2),
                dv_buf.stride(0), dv_buf.stride(1), dv_buf.stride(2),
                seq_len, rel_extent, scaling, scaling * _RCP_LN2,
                heads, kv_heads,
                GQA_GROUP=gqa_group, HAS_VALID=has_valid, PB_REVERSED=pb_reversed,
                BLOCK_M=bm_dk, BLOCK_N=bn_dk, HEAD_DIM=head_dim,
                num_warps=nw_dk, num_stages=ns_dk,
            )
            if gqa_group == 1:
                dk = dk_buf if needs_k else None
                dv = dv_buf if needs_v else None
            else:
                if needs_k:
                    dk = dk_buf.view(batch, kv_heads, gqa_group, seq_len, head_dim).sum(dim=2).to(ctx.orig_dtype)
                if needs_v:
                    dv = dv_buf.view(batch, kv_heads, gqa_group, seq_len, head_dim).sum(dim=2).to(ctx.orig_dtype)

        dsink = dsink_c.view(ctx.sinks_shape) if needs_sink else None
        return dq, dk, dv, dpb, dsink, None, None, None
