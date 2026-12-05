"""Atomic-free fused Triton kernels for Mistral 4's Multi-headed Latent Attention (MLA).

Replaces eager PyTorch query split + interleaved/standard YaRN RoPE + cat + Llama-4 logarithmic query scaling +
transpose with a single fused kernel (``fused_mistral4_query_prep``), and replaces eager ``kv_b_proj`` transpose +
split + ``k_rot`` RoPE + expand + ``new_empty``/``copy_`` assembly with a single atomic-free kernel
(``fused_mistral4_kv_prep``). Disable with ``HALO_MISTRAL4_MLA_KERNEL=0``.
"""

from __future__ import annotations

import os

import torch
import triton
import triton.language as tl


def mistral4_mla_kernel_enabled() -> bool:
    return os.environ.get("HALO_MISTRAL4_MLA_KERNEL", "1").strip().lower() not in ("0", "false", "no", "off")


@triton.jit
def _mistral4_q_prep_fwd_kernel(
    q_in_ptr,
    cos_ptr,
    sin_ptr,
    pos_ptr,
    q_out_ptr,
    stride_qib,
    stride_qis,
    stride_qih,
    stride_cb,
    stride_cs,
    stride_pb,
    stride_ps,
    stride_qob,
    stride_qoh,
    stride_qos,
    beta,
    inv_max_pos,
    HAS_SCALE: tl.constexpr,
    ROPE_INTERLEAVE: tl.constexpr,
    D_NOPE: tl.constexpr,
    HALF_ROPE: tl.constexpr,
    BLOCK_NOPE: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
):
    pid_s = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1).to(tl.int64)
    pid_b = tl.program_id(2).to(tl.int64)

    q_in_base = q_in_ptr + pid_b * stride_qib + pid_s * stride_qis + pid_h * stride_qih
    q_out_base = q_out_ptr + pid_b * stride_qob + pid_h * stride_qoh + pid_s * stride_qos
    c_base = cos_ptr + pid_b * stride_cb + pid_s * stride_cs
    s_base = sin_ptr + pid_b * stride_cb + pid_s * stride_cs

    if HAS_SCALE:
        pos = tl.load(pos_ptr + pid_b * stride_pb + pid_s * stride_ps).to(tl.float32)
        scale_f32 = 1.0 + beta * tl.log(1.0 + tl.floor(pos * inv_max_pos))
        scale = scale_f32.to(q_out_ptr.dtype.element_ty).to(tl.float32)
    else:
        scale = 1.0

    offs_n = tl.arange(0, BLOCK_NOPE)
    mask_n = offs_n < D_NOPE
    q_nope = tl.load(q_in_base + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    tl.store(q_out_base + offs_n, (q_nope * scale).to(q_out_ptr.dtype.element_ty), mask=mask_n)

    offs_r = tl.arange(0, BLOCK_HALF)
    mask_r = offs_r < HALF_ROPE
    c1 = tl.load(c_base + offs_r, mask=mask_r, other=0.0).to(tl.float32)
    s1 = tl.load(s_base + offs_r, mask=mask_r, other=0.0).to(tl.float32)

    if ROPE_INTERLEAVE:
        q1 = tl.load(q_in_base + D_NOPE + 2 * offs_r, mask=mask_r, other=0.0).to(tl.float32)
        q2 = tl.load(q_in_base + D_NOPE + 2 * offs_r + 1, mask=mask_r, other=0.0).to(tl.float32)
        r1 = (q1 * c1 - q2 * s1).to(q_out_ptr.dtype.element_ty).to(tl.float32) * scale
        r2 = (q2 * c1 + q1 * s1).to(q_out_ptr.dtype.element_ty).to(tl.float32) * scale
    else:
        c2 = tl.load(c_base + HALF_ROPE + offs_r, mask=mask_r, other=0.0).to(tl.float32)
        s2 = tl.load(s_base + HALF_ROPE + offs_r, mask=mask_r, other=0.0).to(tl.float32)
        q1 = tl.load(q_in_base + D_NOPE + offs_r, mask=mask_r, other=0.0).to(tl.float32)
        q2 = tl.load(q_in_base + D_NOPE + HALF_ROPE + offs_r, mask=mask_r, other=0.0).to(tl.float32)
        r1 = (q1 * c1 - q2 * s1).to(q_out_ptr.dtype.element_ty).to(tl.float32) * scale
        r2 = (q2 * c2 + q1 * s2).to(q_out_ptr.dtype.element_ty).to(tl.float32) * scale

    tl.store(q_out_base + D_NOPE + offs_r, r1.to(q_out_ptr.dtype.element_ty), mask=mask_r)
    tl.store(q_out_base + D_NOPE + HALF_ROPE + offs_r, r2.to(q_out_ptr.dtype.element_ty), mask=mask_r)


@triton.jit
def _mistral4_q_prep_bwd_kernel(
    dq_out_ptr,
    cos_ptr,
    sin_ptr,
    pos_ptr,
    dq_in_ptr,
    stride_dqob,
    stride_dqoh,
    stride_dqos,
    stride_cb,
    stride_cs,
    stride_pb,
    stride_ps,
    stride_dqib,
    stride_dqis,
    stride_dqih,
    beta,
    inv_max_pos,
    HAS_SCALE: tl.constexpr,
    ROPE_INTERLEAVE: tl.constexpr,
    D_NOPE: tl.constexpr,
    HALF_ROPE: tl.constexpr,
    BLOCK_NOPE: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
):
    pid_s = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1).to(tl.int64)
    pid_b = tl.program_id(2).to(tl.int64)

    dqo_base = dq_out_ptr + pid_b * stride_dqob + pid_h * stride_dqoh + pid_s * stride_dqos
    dqi_base = dq_in_ptr + pid_b * stride_dqib + pid_s * stride_dqis + pid_h * stride_dqih
    c_base = cos_ptr + pid_b * stride_cb + pid_s * stride_cs
    s_base = sin_ptr + pid_b * stride_cb + pid_s * stride_cs

    if HAS_SCALE:
        pos = tl.load(pos_ptr + pid_b * stride_pb + pid_s * stride_ps).to(tl.float32)
        scale_f32 = 1.0 + beta * tl.log(1.0 + tl.floor(pos * inv_max_pos))
        scale = scale_f32.to(dq_in_ptr.dtype.element_ty).to(tl.float32)
    else:
        scale = 1.0

    offs_n = tl.arange(0, BLOCK_NOPE)
    mask_n = offs_n < D_NOPE
    do_nope = tl.load(dqo_base + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    tl.store(dqi_base + offs_n, (do_nope * scale).to(dq_in_ptr.dtype.element_ty), mask=mask_n)

    offs_r = tl.arange(0, BLOCK_HALF)
    mask_r = offs_r < HALF_ROPE
    c1 = tl.load(c_base + offs_r, mask=mask_r, other=0.0).to(tl.float32)
    s1 = tl.load(s_base + offs_r, mask=mask_r, other=0.0).to(tl.float32)
    g1 = tl.load(dqo_base + D_NOPE + offs_r, mask=mask_r, other=0.0).to(tl.float32) * scale
    g2 = tl.load(dqo_base + D_NOPE + HALF_ROPE + offs_r, mask=mask_r, other=0.0).to(tl.float32) * scale

    if ROPE_INTERLEAVE:
        dq1 = g1 * c1 + g2 * s1
        dq2 = -g1 * s1 + g2 * c1
        tl.store(dqi_base + D_NOPE + 2 * offs_r, dq1.to(dq_in_ptr.dtype.element_ty), mask=mask_r)
        tl.store(dqi_base + D_NOPE + 2 * offs_r + 1, dq2.to(dq_in_ptr.dtype.element_ty), mask=mask_r)
    else:
        c2 = tl.load(c_base + HALF_ROPE + offs_r, mask=mask_r, other=0.0).to(tl.float32)
        s2 = tl.load(s_base + HALF_ROPE + offs_r, mask=mask_r, other=0.0).to(tl.float32)
        dq1 = g1 * c1 + g2 * s2
        dq2 = -g1 * s1 + g2 * c2
        tl.store(dqi_base + D_NOPE + offs_r, dq1.to(dq_in_ptr.dtype.element_ty), mask=mask_r)
        tl.store(dqi_base + D_NOPE + HALF_ROPE + offs_r, dq2.to(dq_in_ptr.dtype.element_ty), mask=mask_r)


@triton.jit
def _mistral4_kv_prep_fwd_kernel(
    kv_b_ptr,
    k_rot_ptr,
    cos_ptr,
    sin_ptr,
    k_out_ptr,
    v_out_ptr,
    stride_kvb,
    stride_kvs,
    stride_kvh,
    stride_krb,
    stride_krs,
    stride_cb,
    stride_cs,
    stride_kob,
    stride_koh,
    stride_kos,
    stride_vob,
    stride_voh,
    stride_vos,
    ROPE_INTERLEAVE: tl.constexpr,
    D_NOPE: tl.constexpr,
    D_V: tl.constexpr,
    HALF_ROPE: tl.constexpr,
    BLOCK_NOPE: tl.constexpr,
    BLOCK_V: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
):
    pid_s = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1).to(tl.int64)
    pid_b = tl.program_id(2).to(tl.int64)

    kv_base = kv_b_ptr + pid_b * stride_kvb + pid_s * stride_kvs + pid_h * stride_kvh
    kr_base = k_rot_ptr + pid_b * stride_krb + pid_s * stride_krs
    c_base = cos_ptr + pid_b * stride_cb + pid_s * stride_cs
    s_base = sin_ptr + pid_b * stride_cb + pid_s * stride_cs
    ko_base = k_out_ptr + pid_b * stride_kob + pid_h * stride_koh + pid_s * stride_kos
    vo_base = v_out_ptr + pid_b * stride_vob + pid_h * stride_voh + pid_s * stride_vos

    offs_n = tl.arange(0, BLOCK_NOPE)
    mask_n = offs_n < D_NOPE
    k_nope = tl.load(kv_base + offs_n, mask=mask_n, other=0.0)
    tl.store(ko_base + offs_n, k_nope, mask=mask_n)

    offs_v = tl.arange(0, BLOCK_V)
    mask_v = offs_v < D_V
    v_val = tl.load(kv_base + D_NOPE + offs_v, mask=mask_v, other=0.0)
    tl.store(vo_base + offs_v, v_val, mask=mask_v)

    offs_r = tl.arange(0, BLOCK_HALF)
    mask_r = offs_r < HALF_ROPE
    c1 = tl.load(c_base + offs_r, mask=mask_r, other=0.0).to(tl.float32)
    s1 = tl.load(s_base + offs_r, mask=mask_r, other=0.0).to(tl.float32)

    if ROPE_INTERLEAVE:
        k1 = tl.load(kr_base + 2 * offs_r, mask=mask_r, other=0.0).to(tl.float32)
        k2 = tl.load(kr_base + 2 * offs_r + 1, mask=mask_r, other=0.0).to(tl.float32)
        r1 = k1 * c1 - k2 * s1
        r2 = k2 * c1 + k1 * s1
    else:
        c2 = tl.load(c_base + HALF_ROPE + offs_r, mask=mask_r, other=0.0).to(tl.float32)
        s2 = tl.load(s_base + HALF_ROPE + offs_r, mask=mask_r, other=0.0).to(tl.float32)
        k1 = tl.load(kr_base + offs_r, mask=mask_r, other=0.0).to(tl.float32)
        k2 = tl.load(kr_base + HALF_ROPE + offs_r, mask=mask_r, other=0.0).to(tl.float32)
        r1 = k1 * c1 - k2 * s1
        r2 = k2 * c2 + k1 * s2

    tl.store(ko_base + D_NOPE + offs_r, r1.to(k_out_ptr.dtype.element_ty), mask=mask_r)
    tl.store(ko_base + D_NOPE + HALF_ROPE + offs_r, r2.to(k_out_ptr.dtype.element_ty), mask=mask_r)


@triton.jit
def _mistral4_kv_bwd_kvb_kernel(
    dk_out_ptr,
    dv_out_ptr,
    dkv_b_ptr,
    stride_dkob,
    stride_dkoh,
    stride_dkos,
    stride_dvob,
    stride_dvoh,
    stride_dvos,
    stride_dkvb,
    stride_dkvs,
    stride_dkvh,
    D_NOPE: tl.constexpr,
    D_V: tl.constexpr,
    BLOCK_NOPE: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    pid_s = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1).to(tl.int64)
    pid_b = tl.program_id(2).to(tl.int64)

    dko_base = dk_out_ptr + pid_b * stride_dkob + pid_h * stride_dkoh + pid_s * stride_dkos
    dvo_base = dv_out_ptr + pid_b * stride_dvob + pid_h * stride_dvoh + pid_s * stride_dvos
    dkv_base = dkv_b_ptr + pid_b * stride_dkvb + pid_s * stride_dkvs + pid_h * stride_dkvh

    offs_n = tl.arange(0, BLOCK_NOPE)
    mask_n = offs_n < D_NOPE
    tl.store(dkv_base + offs_n, tl.load(dko_base + offs_n, mask=mask_n, other=0.0), mask=mask_n)

    offs_v = tl.arange(0, BLOCK_V)
    mask_v = offs_v < D_V
    tl.store(dkv_base + D_NOPE + offs_v, tl.load(dvo_base + offs_v, mask=mask_v, other=0.0), mask=mask_v)


@triton.jit
def _mistral4_kv_bwd_krot_kernel(
    dk_out_ptr,
    cos_ptr,
    sin_ptr,
    dk_rot_ptr,
    stride_dkob,
    stride_dkoh,
    stride_dkos,
    stride_cb,
    stride_cs,
    stride_dkrb,
    stride_dkrs,
    NUM_HEADS: tl.constexpr,
    ROPE_INTERLEAVE: tl.constexpr,
    D_NOPE: tl.constexpr,
    HALF_ROPE: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
):
    """Atomic-free reduction of ``dk_rot`` across all attention heads, fused with inverse RoPE."""
    pid_s = tl.program_id(0).to(tl.int64)
    pid_b = tl.program_id(1).to(tl.int64)

    offs_r = tl.arange(0, BLOCK_HALF)
    mask_r = offs_r < HALF_ROPE

    acc1 = tl.zeros([BLOCK_HALF], dtype=tl.float32)
    acc2 = tl.zeros([BLOCK_HALF], dtype=tl.float32)
    base_bs = dk_out_ptr + pid_b * stride_dkob + pid_s * stride_dkos + D_NOPE
    for h in range(NUM_HEADS):
        ptr_h = base_bs + h * stride_dkoh
        acc1 += tl.load(ptr_h + offs_r, mask=mask_r, other=0.0).to(tl.float32)
        acc2 += tl.load(ptr_h + HALF_ROPE + offs_r, mask=mask_r, other=0.0).to(tl.float32)

    c_base = cos_ptr + pid_b * stride_cb + pid_s * stride_cs
    s_base = sin_ptr + pid_b * stride_cb + pid_s * stride_cs
    c1 = tl.load(c_base + offs_r, mask=mask_r, other=0.0).to(tl.float32)
    s1 = tl.load(s_base + offs_r, mask=mask_r, other=0.0).to(tl.float32)

    dkr_base = dk_rot_ptr + pid_b * stride_dkrb + pid_s * stride_dkrs
    if ROPE_INTERLEAVE:
        dk1 = acc1 * c1 + acc2 * s1
        dk2 = -acc1 * s1 + acc2 * c1
        tl.store(dkr_base + 2 * offs_r, dk1.to(dk_rot_ptr.dtype.element_ty), mask=mask_r)
        tl.store(dkr_base + 2 * offs_r + 1, dk2.to(dk_rot_ptr.dtype.element_ty), mask=mask_r)
    else:
        c2 = tl.load(c_base + HALF_ROPE + offs_r, mask=mask_r, other=0.0).to(tl.float32)
        s2 = tl.load(s_base + HALF_ROPE + offs_r, mask=mask_r, other=0.0).to(tl.float32)
        dk1 = acc1 * c1 + acc2 * s2
        dk2 = -acc1 * s1 + acc2 * c2
        tl.store(dkr_base + offs_r, dk1.to(dk_rot_ptr.dtype.element_ty), mask=mask_r)
        tl.store(dkr_base + HALF_ROPE + offs_r, dk2.to(dk_rot_ptr.dtype.element_ty), mask=mask_r)


class _FusedMistral4QueryPrep(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q_in: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        position_ids: torch.Tensor | None,
        d_nope: int,
        d_rope: int,
        rope_interleave: bool,
        beta: float | None,
        max_pos: int | None,
    ) -> torch.Tensor:
        q_c = q_in.contiguous()
        cos_c = cos.contiguous()
        assert cos.shape == sin.shape and not cos.requires_grad and not sin.requires_grad
        sin_c = sin.contiguous()
        batch, seq_len, heads, qk_dim = q_c.shape
        has_scale = beta is not None and max_pos is not None and position_ids is not None
        pos_c = position_ids.contiguous() if has_scale else cos_c
        half_rope = d_rope // 2

        q_out = torch.empty((batch, heads, seq_len, qk_dim), device=q_c.device, dtype=q_c.dtype)
        _mistral4_q_prep_fwd_kernel[(seq_len, heads, batch)](
            q_c,
            cos_c,
            sin_c,
            pos_c,
            q_out,
            q_c.stride(0),
            q_c.stride(1),
            q_c.stride(2),
            0 if (cos_c.ndim < 3 or cos_c.shape[0] == 1) else cos_c.stride(0),
            cos_c.stride(-2),
            0 if (not has_scale or pos_c.ndim < 2 or pos_c.shape[0] == 1) else pos_c.stride(0),
            pos_c.stride(-1) if has_scale else 0,
            q_out.stride(0),
            q_out.stride(1),
            q_out.stride(2),
            float(beta) if has_scale else 0.0,
            1.0 / float(max_pos) if has_scale else 0.0,
            HAS_SCALE=has_scale,
            ROPE_INTERLEAVE=rope_interleave,
            D_NOPE=d_nope,
            HALF_ROPE=half_rope,
            BLOCK_NOPE=triton.next_power_of_2(d_nope),
            BLOCK_HALF=triton.next_power_of_2(half_rope),
            num_warps=2,
        )
        if has_scale:
            ctx.save_for_backward(cos_c, sin_c, pos_c)
        else:
            ctx.save_for_backward(cos_c, sin_c)
        ctx.has_scale = has_scale
        ctx.rope_interleave = rope_interleave
        ctx.d_nope = d_nope
        ctx.half_rope = half_rope
        ctx.beta = float(beta) if has_scale else 0.0
        ctx.inv_max_pos = 1.0 / float(max_pos) if has_scale else 0.0
        ctx.q_shape = q_c.shape
        ctx.q_dtype = q_c.dtype
        return q_out

    @staticmethod
    def backward(ctx, dq_out: torch.Tensor):
        if not ctx.needs_input_grad[0]:
            return (None,) * 9
        if ctx.has_scale:
            cos_c, sin_c, pos_c = ctx.saved_tensors
        else:
            cos_c, sin_c = ctx.saved_tensors
            pos_c = cos_c
        dqo_c = dq_out.contiguous()
        batch, seq_len, heads, qk_dim = ctx.q_shape
        dq_in = torch.empty((batch, seq_len, heads, qk_dim), device=dqo_c.device, dtype=ctx.q_dtype)
        _mistral4_q_prep_bwd_kernel[(seq_len, heads, batch)](
            dqo_c,
            cos_c,
            sin_c,
            pos_c,
            dq_in,
            dqo_c.stride(0),
            dqo_c.stride(1),
            dqo_c.stride(2),
            0 if (cos_c.ndim < 3 or cos_c.shape[0] == 1) else cos_c.stride(0),
            cos_c.stride(-2),
            0 if (not ctx.has_scale or pos_c.ndim < 2 or pos_c.shape[0] == 1) else pos_c.stride(0),
            pos_c.stride(-1) if ctx.has_scale else 0,
            dq_in.stride(0),
            dq_in.stride(1),
            dq_in.stride(2),
            ctx.beta,
            ctx.inv_max_pos,
            HAS_SCALE=ctx.has_scale,
            ROPE_INTERLEAVE=ctx.rope_interleave,
            D_NOPE=ctx.d_nope,
            HALF_ROPE=ctx.half_rope,
            BLOCK_NOPE=triton.next_power_of_2(ctx.d_nope),
            BLOCK_HALF=triton.next_power_of_2(ctx.half_rope),
            num_warps=2,
        )
        return dq_in, None, None, None, None, None, None, None, None


class _FusedMistral4KVPrep(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        kv_b_out: torch.Tensor,
        k_rot: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        d_nope: int,
        d_rope: int,
        d_v: int,
        rope_interleave: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        kv_c = kv_b_out.contiguous()
        kr_c = k_rot.contiguous()
        cos_c = cos.contiguous()
        assert cos.shape == sin.shape and not cos.requires_grad and not sin.requires_grad
        sin_c = sin.contiguous()
        batch, seq_len, heads, _ = kv_c.shape
        half_rope = d_rope // 2

        k_out = torch.empty((batch, heads, seq_len, d_nope + d_rope), device=kv_c.device, dtype=kv_c.dtype)
        v_out = torch.empty((batch, heads, seq_len, d_v), device=kv_c.device, dtype=kv_c.dtype)

        _mistral4_kv_prep_fwd_kernel[(seq_len, heads, batch)](
            kv_c,
            kr_c,
            cos_c,
            sin_c,
            k_out,
            v_out,
            kv_c.stride(0),
            kv_c.stride(1),
            kv_c.stride(2),
            kr_c.stride(0),
            kr_c.stride(1),
            0 if (cos_c.ndim < 3 or cos_c.shape[0] == 1) else cos_c.stride(0),
            cos_c.stride(-2),
            k_out.stride(0),
            k_out.stride(1),
            k_out.stride(2),
            v_out.stride(0),
            v_out.stride(1),
            v_out.stride(2),
            ROPE_INTERLEAVE=rope_interleave,
            D_NOPE=d_nope,
            D_V=d_v,
            HALF_ROPE=half_rope,
            BLOCK_NOPE=triton.next_power_of_2(d_nope),
            BLOCK_V=triton.next_power_of_2(d_v),
            BLOCK_HALF=triton.next_power_of_2(half_rope),
            num_warps=2,
        )
        ctx.save_for_backward(cos_c, sin_c)
        ctx.kv_shape = kv_c.shape
        ctx.kr_shape = kr_c.shape
        ctx.dtype = kv_c.dtype
        ctx.d_nope = d_nope
        ctx.d_v = d_v
        ctx.half_rope = half_rope
        ctx.rope_interleave = rope_interleave
        return k_out, v_out

    @staticmethod
    def backward(ctx, dk_out: torch.Tensor, dv_out: torch.Tensor):
        cos_c, sin_c = ctx.saved_tensors
        batch, seq_len, heads, kv_dim = ctx.kv_shape
        needs_kv, needs_kr = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        dko_c = dk_out.contiguous()

        dkv_b = None
        if needs_kv:
            dvo_c = dv_out.contiguous()
            dkv_b = torch.empty((batch, seq_len, heads, kv_dim), device=dko_c.device, dtype=ctx.dtype)
            _mistral4_kv_bwd_kvb_kernel[(seq_len, heads, batch)](
                dko_c,
                dvo_c,
                dkv_b,
                dko_c.stride(0),
                dko_c.stride(1),
                dko_c.stride(2),
                dvo_c.stride(0),
                dvo_c.stride(1),
                dvo_c.stride(2),
                dkv_b.stride(0),
                dkv_b.stride(1),
                dkv_b.stride(2),
                D_NOPE=ctx.d_nope,
                D_V=ctx.d_v,
                BLOCK_NOPE=triton.next_power_of_2(ctx.d_nope),
                BLOCK_V=triton.next_power_of_2(ctx.d_v),
                num_warps=2,
            )

        dk_rot = None
        if needs_kr:
            dk_rot = torch.empty(ctx.kr_shape, device=dko_c.device, dtype=ctx.dtype)
            _mistral4_kv_bwd_krot_kernel[(seq_len, batch)](
                dko_c,
                cos_c,
                sin_c,
                dk_rot,
                dko_c.stride(0),
                dko_c.stride(1),
                dko_c.stride(2),
                0 if (cos_c.ndim < 3 or cos_c.shape[0] == 1) else cos_c.stride(0),
                cos_c.stride(-2),
                dk_rot.stride(0),
                dk_rot.stride(1),
                NUM_HEADS=heads,
                ROPE_INTERLEAVE=ctx.rope_interleave,
                D_NOPE=ctx.d_nope,
                HALF_ROPE=ctx.half_rope,
                BLOCK_HALF=triton.next_power_of_2(ctx.half_rope),
                num_warps=2,
            )

        return dkv_b, dk_rot, None, None, None, None, None, None


def fused_mistral4_query_prep(
    q_in: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    position_ids: torch.Tensor | None,
    *,
    d_nope: int,
    d_rope: int,
    rope_interleave: bool,
    beta: float | None,
    max_pos: int | None,
) -> torch.Tensor:
    return _FusedMistral4QueryPrep.apply(q_in, cos, sin, position_ids, d_nope, d_rope, rope_interleave, beta, max_pos)


def fused_mistral4_kv_prep(
    kv_b_out: torch.Tensor,
    k_rot: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    d_nope: int,
    d_rope: int,
    d_v: int,
    rope_interleave: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _FusedMistral4KVPrep.apply(kv_b_out, k_rot, cos, sin, d_nope, d_rope, d_v, rope_interleave)


@triton.jit
def _mistral4_res_add_rmsnorm_fwd_kernel(
    x_ptr,
    res_ptr,
    w_ptr,
    mid_ptr,
    out_ptr,
    r_ptr,
    stride_x,
    stride_res,
    stride_mid,
    stride_out,
    H,
    eps,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_H)
    mask = offs < H
    x = tl.load(x_ptr + row * stride_x + offs, mask=mask, other=0.0).to(tl.float32)
    res = tl.load(res_ptr + row * stride_res + offs, mask=mask, other=0.0).to(tl.float32)
    mid_out = (res + x).to(mid_ptr.dtype.element_ty)
    tl.store(mid_ptr + row * stride_mid + offs, mid_out, mask=mask)

    mid_f = mid_out.to(tl.float32)
    r = tl.math.rsqrt(tl.sum(mid_f * mid_f, axis=0) / H + eps)
    tl.store(r_ptr + row, r)
    normed = (mid_f * r).to(out_ptr.dtype.element_ty).to(tl.float32)
    w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(out_ptr + row * stride_out + offs, normed * w, mask=mask)

@triton.jit
def _mistral4_res_add_rmsnorm_bwd_kernel(
    dmid_ptr,
    dout_ptr,
    mid_ptr,
    w_ptr,
    r_ptr,
    dx_ptr,
    dw_part_ptr,
    stride_dmid,
    stride_dout,
    stride_mid,
    stride_dx,
    N,
    H,
    COMPUTE_DW: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    num_progs = tl.num_programs(0)
    offs = tl.arange(0, BLOCK_H)
    mask = offs < H
    w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    if COMPUTE_DW:
        dw_acc = tl.zeros((BLOCK_H,), dtype=tl.float32)

    for row in range(pid, N, num_progs):
        dmid = tl.load(dmid_ptr + row * stride_dmid + offs, mask=mask, other=0.0).to(tl.float32)
        dout = tl.load(dout_ptr + row * stride_dout + offs, mask=mask, other=0.0).to(tl.float32)
        mid = tl.load(mid_ptr + row * stride_mid + offs, mask=mask, other=0.0).to(tl.float32)
        r = tl.load(r_ptr + row).to(tl.float32)
        if COMPUTE_DW:
            dw_acc += dout * ((mid * r).to(mid_ptr.dtype.element_ty).to(tl.float32))
        m = dout * w
        dot = tl.sum(m * mid, axis=0) / H
        d_total = dmid + r * (m - mid * (r * r * dot))
        tl.store(dx_ptr + row * stride_dx + offs, d_total, mask=mask)

    if COMPUTE_DW:
        tl.store(dw_part_ptr + pid * H + offs, dw_acc, mask=mask)

class _FusedMistral4ResAddRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float):
        orig_shape = x.shape
        H = orig_shape[-1]
        x2d = x.reshape(-1, H).contiguous()
        res2d = residual.reshape(-1, H).contiguous()
        N = x2d.shape[0]
        block_h = triton.next_power_of_2(H)
        num_warps = 8 if block_h >= 4096 else 4
        mid2d = torch.empty_like(x2d)
        out2d = torch.empty_like(x2d)
        r = torch.empty((N,), device=x2d.device, dtype=torch.float32)
        _mistral4_res_add_rmsnorm_fwd_kernel[(N,)](
            x2d,
            res2d,
            weight,
            mid2d,
            out2d,
            r,
            x2d.stride(0),
            res2d.stride(0),
            mid2d.stride(0),
            out2d.stride(0),
            H,
            eps,
            BLOCK_H=block_h,
            num_warps=num_warps,
        )
        ctx.orig_shape = orig_shape
        ctx.block_h = block_h
        ctx.num_warps = num_warps
        ctx.save_for_backward(mid2d, weight, r)
        return mid2d.view(orig_shape), out2d.view(orig_shape)

    @staticmethod
    def backward(ctx, dmid: torch.Tensor, dout: torch.Tensor):
        mid2d, weight, r = ctx.saved_tensors
        orig_shape = ctx.orig_shape
        H = orig_shape[-1]
        dmid2d = dmid.reshape(-1, H).contiguous()
        dout2d = dout.reshape(-1, H).contiguous()
        N = mid2d.shape[0]
        compute_dw = bool(ctx.needs_input_grad[2])
        sm_count = torch.cuda.get_device_properties(mid2d.device).multi_processor_count
        num_progs = min(N, max(sm_count * 2, 64))
        dx2d = torch.empty_like(mid2d)
        dw_part = torch.empty((num_progs, H), device=mid2d.device, dtype=torch.float32) if compute_dw else r
        _mistral4_res_add_rmsnorm_bwd_kernel[(num_progs,)](
            dmid2d,
            dout2d,
            mid2d,
            weight,
            r,
            dx2d,
            dw_part,
            dmid2d.stride(0),
            dout2d.stride(0),
            mid2d.stride(0),
            dx2d.stride(0),
            N,
            H,
            COMPUTE_DW=compute_dw,
            BLOCK_H=ctx.block_h,
            num_warps=ctx.num_warps,
        )
        dw = dw_part.sum(dim=0).to(weight.dtype) if compute_dw else None
        dx = dx2d.view(orig_shape)
        return dx, dx, dw, None


def fused_mistral4_res_add_rmsnorm(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Computes ``mid = residual + x`` and ``out = weight * (mid_f32 * rsqrt(mean(mid_f32^2) + eps)).to(x.dtype)``."""
    res_norm_on = os.environ.get("HALO_MISTRAL4_RES_NORM", "0").strip().lower() not in ("0", "false", "no", "off")
    if res_norm_on and x.is_cuda and x.shape[-1] <= 16384:
        return _FusedMistral4ResAddRMSNormFn.apply(x, residual, weight, float(eps))
    mid = residual + x
    mf = mid.float()
    out = weight * (mf * torch.rsqrt(mf.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype)
    return mid, out
