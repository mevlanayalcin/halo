"""Folded-GQA block-tiled cuBLAS FlashAttention with fused Triton online-softmax and backward dS kernels for wide
head dims (head_dim=512 on Gemma 4 global layers) where FlashAttention and cuDNN SDPA cannot run."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.env import env_flag
from halo.kernels.fp32_matmul import bmm_fp32, to_autocast_dtype

_warmed_wide_attn_dtypes: set[tuple[torch.device, torch.dtype]] = set()


def wide_attention_kernel_enabled() -> bool:
    return env_flag("HALO_WIDE_ATTN_KERNEL", True)


def _tile_sizes(device: torch.device) -> tuple[int, int]:
    total_mem = torch.cuda.get_device_properties(device).total_memory
    return (2048, 2048) if total_mem >= 30 * 2**30 else (1024, 1024)


@triton.jit(do_not_specialize=["R", "q_start", "k_start", "sm_scale"])
def _online_softmax_update_kernel(
    scores_ptr,
    m_ptr,
    l_ptr,
    alpha_ptr,
    p_out_ptr,
    R,
    q_start,
    k_start,
    sm_scale,
    BQ: tl.constexpr,
    BK: tl.constexpr,
    IS_DIAG: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Fused causal mask, row-max update, exp, and online rescale factor in one coalesced pass."""
    row = tl.program_id(0).to(tl.int64)
    if row >= R:
        return
    q_idx = q_start + (row % BQ)
    offs_k = tl.arange(0, BLOCK_K)
    k_mask = offs_k < BK
    s = tl.load(scores_ptr + row * BK + offs_k, mask=k_mask, other=-1.0e30).to(tl.float32) * sm_scale
    if IS_DIAG:
        k_idx = k_start + offs_k
        s = tl.where((q_idx >= k_idx) & k_mask, s, -1.0e30)
    else:
        s = tl.where(k_mask, s, -1.0e30)

    m_old = tl.load(m_ptr + row)
    l_old = tl.load(l_ptr + row)
    row_max = tl.max(s, axis=0)
    m_new = tl.maximum(m_old, row_max)
    valid_row = m_new > -1.0e20
    alpha = tl.where(valid_row, tl.exp(m_old - m_new), 1.0)
    p = tl.where(valid_row & (s > -1.0e20), tl.exp(s - m_new), 0.0)
    l_new = l_old * alpha + tl.sum(p, axis=0)

    tl.store(m_ptr + row, m_new)
    tl.store(l_ptr + row, l_new)
    tl.store(alpha_ptr + row, alpha)
    tl.store(p_out_ptr + row * BK + offs_k, p.to(p_out_ptr.dtype.element_ty), mask=k_mask)


@triton.jit(do_not_specialize=["R", "q_start", "k_start", "sm_scale"])
def _bwd_p_ds_kernel(
    scores_ptr,
    dp_ptr,
    lse_ptr,
    delta_ptr,
    p_out_ptr,
    ds_out_ptr,
    R,
    q_start,
    k_start,
    sm_scale,
    BQ: tl.constexpr,
    BK: tl.constexpr,
    IS_DIAG: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Fused recompute of P and dS = P * (dP - delta) * sm_scale in one pass."""
    row = tl.program_id(0).to(tl.int64)
    if row >= R:
        return
    q_idx = q_start + (row % BQ)
    offs_k = tl.arange(0, BLOCK_K)
    k_mask = offs_k < BK
    s = tl.load(scores_ptr + row * BK + offs_k, mask=k_mask, other=-1.0e30).to(tl.float32) * sm_scale
    dp = tl.load(dp_ptr + row * BK + offs_k, mask=k_mask, other=0.0).to(tl.float32)
    lse = tl.load(lse_ptr + row)
    di = tl.load(delta_ptr + row)
    if IS_DIAG:
        k_idx = k_start + offs_k
        valid = (q_idx >= k_idx) & k_mask
    else:
        valid = k_mask
    p = tl.where(valid, tl.exp(s - lse), 0.0)
    ds = tl.where(valid, p * (dp - di) * sm_scale, 0.0)
    tl.store(p_out_ptr + row * BK + offs_k, p.to(p_out_ptr.dtype.element_ty), mask=k_mask)
    tl.store(ds_out_ptr + row * BK + offs_k, ds.to(ds_out_ptr.dtype.element_ty), mask=k_mask)


class _FoldedGQACuBLASFlashAttention(torch.autograd.Function):
    """Causal attention with GQA folded into M so K/V are never repeated and peak memory is O(BQ * BK)."""

    @staticmethod
    def forward(ctx, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, sm_scale: float, bq: int, bk: int):
        batch, heads, seq, dim = q.shape
        kv_heads = k.shape[1]
        group = heads // kv_heads
        bhkv = batch * kv_heads

        qf = q.contiguous().view(bhkv, group, seq, dim)
        kf = k.contiguous().view(bhkv, seq, dim)
        vf = v.contiguous().view(bhkv, seq, dim)
        out = torch.empty((bhkv, group, seq, dim), device=q.device, dtype=q.dtype)
        records_grad = any(ctx.needs_input_grad[:3])
        lse = torch.empty((bhkv, group, seq), device=q.device, dtype=torch.float32) if records_grad else None

        for q0 in range(0, seq, bq):
            q1 = min(q0 + bq, seq)
            cur_bq = q1 - q0
            qb = qf[:, :, q0:q1, :].reshape(bhkv, group * cur_bq, dim)
            rows = bhkv * group * cur_bq
            m = torch.full((rows,), -1.0e30, device=q.device, dtype=torch.float32)
            l_vec = torch.zeros((rows,), device=q.device, dtype=torch.float32)
            alpha = torch.empty((rows,), device=q.device, dtype=torch.float32)
            acc = torch.zeros((bhkv, group * cur_bq, dim), device=q.device, dtype=torch.float32)

            for k0 in range(0, q1, bk):
                k1 = min(k0 + bk, seq)
                cur_bk = k1 - k0
                kb = kf[:, k0:k1, :]
                vb = vf[:, k0:k1, :]
                scores = bmm_fp32(qb, kb.transpose(1, 2))
                p_mat = torch.empty(scores.shape, device=q.device, dtype=q.dtype)
                block_k = max(16, triton.next_power_of_2(cur_bk))
                _online_softmax_update_kernel[(rows,)](
                    scores,
                    m,
                    l_vec,
                    alpha,
                    p_mat,
                    rows,
                    q0,
                    k0,
                    sm_scale,
                    BQ=cur_bq,
                    BK=cur_bk,
                    IS_DIAG=(k1 > q0),
                    BLOCK_K=block_k,
                    num_warps=4,
                )
                acc.mul_(alpha.view(bhkv, group * cur_bq, 1))
                bmm_fp32(p_mat, vb, out=acc)

            acc.div_(l_vec.view(bhkv, group * cur_bq, 1))
            out[:, :, q0:q1, :] = acc.to(q.dtype).view(bhkv, group, cur_bq, dim)
            if lse is not None:
                lse[:, :, q0:q1] = (m + torch.log(l_vec)).view(bhkv, group, cur_bq)

        out_bhsd = out.view(batch, heads, seq, dim)
        if records_grad:
            ctx.save_for_backward(q, k, v, out_bhsd, lse)
            ctx.meta = (sm_scale, bq, bk)
        return out_bhsd

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        q, k, v, out, lse = ctx.saved_tensors
        sm_scale, bq, bk = ctx.meta
        batch, heads, seq, dim = q.shape
        kv_heads = k.shape[1]
        group = heads // kv_heads
        bhkv = batch * kv_heads

        qf = q.contiguous().view(bhkv, group, seq, dim)
        kf = k.contiguous().view(bhkv, seq, dim)
        vf = v.contiguous().view(bhkv, seq, dim)
        dof = dout.contiguous().view(bhkv, group, seq, dim)
        outf = out.contiguous().view(bhkv, group, seq, dim)

        need_q, need_k, need_v = ctx.needs_input_grad[:3]
        dq = torch.empty_like(qf) if need_q else None
        dk = torch.zeros((bhkv, seq, dim), device=q.device, dtype=torch.float32) if need_k else None
        dv = torch.zeros((bhkv, seq, dim), device=q.device, dtype=torch.float32) if need_v else None

        for q0 in range(0, seq, bq):
            q1 = min(q0 + bq, seq)
            cur_bq = q1 - q0
            qb = qf[:, :, q0:q1, :].reshape(bhkv, group * cur_bq, dim)
            dob = dof[:, :, q0:q1, :].reshape(bhkv, group * cur_bq, dim)
            lse_b = lse[:, :, q0:q1].contiguous()
            del_b = (outf[:, :, q0:q1, :].float() * dof[:, :, q0:q1, :].float()).sum(dim=-1).contiguous()
            rows = bhkv * group * cur_bq
            dq_acc = torch.zeros((bhkv, group * cur_bq, dim), device=q.device, dtype=torch.float32) if need_q else None

            for k0 in range(0, q1, bk):
                k1 = min(k0 + bk, seq)
                cur_bk = k1 - k0
                kb = kf[:, k0:k1, :]
                vb = vf[:, k0:k1, :]
                scores = bmm_fp32(qb, kb.transpose(1, 2))
                dp = bmm_fp32(dob, vb.transpose(1, 2))
                p_mat = torch.empty(scores.shape, device=q.device, dtype=q.dtype)
                ds_mat = torch.empty(scores.shape, device=q.device, dtype=q.dtype)
                block_k = max(16, triton.next_power_of_2(cur_bk))
                _bwd_p_ds_kernel[(rows,)](
                    scores,
                    dp,
                    lse_b,
                    del_b,
                    p_mat,
                    ds_mat,
                    rows,
                    q0,
                    k0,
                    sm_scale,
                    BQ=cur_bq,
                    BK=cur_bk,
                    IS_DIAG=(k1 > q0),
                    BLOCK_K=block_k,
                    num_warps=4,
                )
                if dv is not None:
                    bmm_fp32(p_mat.transpose(1, 2), dob, out=dv[:, k0:k1, :])
                if dk is not None:
                    bmm_fp32(ds_mat.transpose(1, 2), qb, out=dk[:, k0:k1, :])
                if dq_acc is not None:
                    bmm_fp32(ds_mat, kb, out=dq_acc)

            if dq is not None and dq_acc is not None:
                dq[:, :, q0:q1, :] = dq_acc.to(q.dtype).view(bhkv, group, cur_bq, dim)

        return (
            dq.view(batch, heads, seq, dim) if dq is not None else None,
            dk.to(k.dtype).view(batch, kv_heads, seq, dim) if dk is not None else None,
            dv.to(v.dtype).view(batch, kv_heads, seq, dim) if dv is not None else None,
            None,
            None,
            None,
        )


def folded_gqa_causal_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    scaling: float,
) -> torch.Tensor:
    """Causal attention returning ``[B, S, H, D]`` matching ``sdpa_flex_sliding``'s output convention."""
    query, key, value = to_autocast_dtype(query, key, value)
    bq, bk = _tile_sizes(query.device)
    with torch.autocast(query.device.type, enabled=False):
        out = _FoldedGQACuBLASFlashAttention.apply(query, key, value, float(scaling), bq, bk)
    return out.transpose(1, 2).contiguous()


def folded_gqa_varlen_causal_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    documents: tuple[torch.Tensor, int],
    scaling: float,
) -> torch.Tensor:
    """Per-document packed causal attention returning ``[B, S, H, D]`` without repeating KV heads."""
    cu_seqlens, _ = documents
    batch, heads, seq, dim = query.shape
    kv_heads = key.shape[1]
    query, key, value = to_autocast_dtype(query, key, value)
    bq, bk = _tile_sizes(query.device)

    q_flat = query.transpose(1, 2).reshape(batch * seq, heads, dim).transpose(0, 1).unsqueeze(0).contiguous()
    k_flat = key.transpose(1, 2).reshape(batch * seq, kv_heads, dim).transpose(0, 1).unsqueeze(0).contiguous()
    v_flat = value.transpose(1, 2).reshape(batch * seq, kv_heads, dim).transpose(0, 1).unsqueeze(0).contiguous()

    offsets = cu_seqlens.tolist()
    pieces = []
    with torch.autocast(query.device.type, enabled=False):
        for start, end in zip(offsets[:-1], offsets[1:], strict=True):
            if end <= start:
                continue
            pieces.append(
                _FoldedGQACuBLASFlashAttention.apply(
                    q_flat[:, :, start:end, :],
                    k_flat[:, :, start:end, :],
                    v_flat[:, :, start:end, :],
                    float(scaling),
                    bq,
                    bk,
                )
            )
    merged = torch.cat(pieces, dim=2)
    return merged.squeeze(0).transpose(0, 1).reshape(batch, seq, heads, dim).contiguous()


def warm_wide_attention(device: torch.device, dtype: torch.dtype) -> None:
    """Pre-compiles tiled and diagonal Triton kernels once at load so no compilation fires mid-step."""
    key_id = (device, dtype)
    if key_id in _warmed_wide_attn_dtypes or not wide_attention_kernel_enabled():
        return
    bq, bk = _tile_sizes(device)
    q = torch.zeros((1, 2, min(bk, 64), 64), device=device, dtype=dtype, requires_grad=True)
    k = torch.zeros((1, 1, min(bk, 64), 64), device=device, dtype=dtype, requires_grad=True)
    v = torch.zeros((1, 1, min(bk, 64), 64), device=device, dtype=dtype, requires_grad=True)
    out = _FoldedGQACuBLASFlashAttention.apply(q, k, v, 0.125, bq, bk)
    out.sum().backward()
    _warmed_wide_attn_dtypes.add(key_id)
