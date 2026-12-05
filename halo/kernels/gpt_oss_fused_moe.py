"""Fused Triton kernels for GptOss grouped-GEMM MoE:

1. :class:`FusedGptOssInterleavedBiasGLU`: consumes the interleaved ``[M, 2*I]`` output of a single fused
   ``gate_up_proj`` grouped GEMM directly (no de-interleave copy, no stride-2 autograd slice, no materialized
   ``[M, I]`` bias-gather or intermediate ``gate``/``up`` buffers), adds per-expert interleaved bias in registers,
   applies GptOss clamped SwiGLU, and in backward computes contiguous interleaved ``d_gate_up`` plus exact
   atomic-free per-expert segment-reduced ``d_bias`` in a single pass (eliminating the ``[E, M] @ [M, I]`` one-hot
   dense GEMMs).
2. :class:`FusedMoEExpertBiasAdd`: adds per-expert bias (e.g. ``down_proj_bias``) in a single coalesced pass
   (optionally in-place on temporary grouped-GEMM outputs) and computes exact atomic-free contiguous expert-segment
   ``d_bias`` in backward without materializing a one-hot matrix.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.env import env_flag

_FWD_BLOCK_I = 512
_FWD_ROWS = 4
_BWD_BLOCK_I = 256
_BIAS_BLOCK_H = 512
_BIAS_ROWS = 4
_TARGET_BWD_CTAS = 2048
_MAX_SPLIT_R = 64


def gptoss_fused_moe_enabled() -> bool:
    """Whether GptOss grouped-GEMM MoE runs the single fused ``gate_up_proj`` GEMM + fused bias/GLU kernels."""
    return env_flag("HALO_GPTOSS_FUSED_MOE", True)


@triton.jit(do_not_specialize=["n_rows"])
def _gptoss_interleaved_bias_glu_fwd_kernel(
    gate_up_ptr,
    bias_ptr,
    eids_ptr,
    out_ptr,
    n_rows,
    inter_dim,
    stride_gu_row,
    stride_b_exp,
    stride_out_row,
    alpha,
    limit,
    HAS_BIAS: tl.constexpr,
    BLOCK_I: tl.constexpr,
    ROWS: tl.constexpr,
):
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    col_base = tl.program_id(1) * BLOCK_I
    cols = col_base + tl.arange(0, BLOCK_I)
    cols2 = col_base * 2 + tl.arange(0, 2 * BLOCK_I)
    col_mask = cols < inter_dim
    col2_mask = cols2 < (2 * inter_dim)

    for r in tl.static_range(ROWS):
        row = row0 + r
        row_ok = row < n_rows
        mask2 = row_ok & col2_mask
        gu = tl.load(gate_up_ptr + row * stride_gu_row + cols2, mask=mask2, other=0.0).to(tl.float32)
        if HAS_BIAS:
            eid = tl.load(eids_ptr + row, mask=row_ok, other=0).to(tl.int64)
            b = tl.load(bias_ptr + eid * stride_b_exp + cols2, mask=mask2, other=0.0).to(tl.float32)
            gu = (gu + b).to(gate_up_ptr.dtype.element_ty).to(tl.float32)
        g, u = tl.split(tl.reshape(gu, [BLOCK_I, 2]))
        g_c = tl.minimum(g, limit)
        u_c = tl.minimum(tl.maximum(u, -limit), limit)
        out = (u_c + 1.0) * (g_c * tl.sigmoid(g_c * alpha))
        tl.store(out_ptr + row * stride_out_row + cols, out.to(out_ptr.dtype.element_ty), mask=row_ok & col_mask)


@triton.jit(do_not_specialize=["split_r"])
def _gptoss_interleaved_bias_glu_bwd_kernel(
    gate_up_ptr,
    bias_ptr,
    dout_ptr,
    offs_ptr,
    dgate_up_ptr,
    partial_dbias_ptr,
    num_experts,
    inter_dim,
    stride_gu_row,
    stride_b_exp,
    stride_dout_row,
    stride_dgu_row,
    stride_pdb_row,
    alpha,
    limit,
    split_r,
    HAS_BIAS: tl.constexpr,
    NEEDS_BIAS_GRAD: tl.constexpr,
    BLOCK_I: tl.constexpr,
):
    pid_e = tl.program_id(0).to(tl.int64)
    pid_i = tl.program_id(1)
    pid_s = tl.program_id(2).to(tl.int64)

    prev_idx = tl.maximum(pid_e - 1, 0)
    prev_off = tl.load(offs_ptr + prev_idx).to(tl.int64)
    e_start = tl.where(pid_e > 0, prev_off, 0)
    e_end = tl.load(offs_ptr + pid_e).to(tl.int64)
    n_e = e_end - e_start

    chunk = (n_e + split_r - 1) // split_r
    r_start = e_start + pid_s * chunk
    r_end = tl.minimum(r_start + chunk, e_end)

    col_base = pid_i * BLOCK_I
    cols = col_base + tl.arange(0, BLOCK_I)
    cols2 = col_base * 2 + tl.arange(0, 2 * BLOCK_I)
    col_mask = cols < inter_dim
    col2_mask = cols2 < (2 * inter_dim)

    if HAS_BIAS:
        b_vec = tl.load(bias_ptr + pid_e * stride_b_exp + cols2, mask=col2_mask, other=0.0).to(tl.float32)
        b_g, b_u = tl.split(tl.reshape(b_vec, [BLOCK_I, 2]))

    acc_dg = tl.zeros([BLOCK_I], dtype=tl.float32)
    acc_du = tl.zeros([BLOCK_I], dtype=tl.float32)

    for row in range(r_start, r_end):
        gu = tl.load(gate_up_ptr + row * stride_gu_row + cols2, mask=col2_mask, other=0.0).to(tl.float32)
        g, u = tl.split(tl.reshape(gu, [BLOCK_I, 2]))
        if HAS_BIAS:
            g = (g + b_g).to(gate_up_ptr.dtype.element_ty).to(tl.float32)
            u = (u + b_u).to(gate_up_ptr.dtype.element_ty).to(tl.float32)
        dout = tl.load(dout_ptr + row * stride_dout_row + cols, mask=col_mask, other=0.0).to(tl.float32)

        g_c = tl.minimum(g, limit)
        u_c = tl.minimum(tl.maximum(u, -limit), limit)
        s = tl.sigmoid(g_c * alpha)
        activated = g_c * s
        dglu = s + g_c * alpha * s * (1.0 - s)
        gate_in = tl.where(g <= limit, 1.0, 0.0)
        up_in = tl.where((u >= -limit) & (u <= limit), 1.0, 0.0)

        dg = dout * (u_c + 1.0) * dglu * gate_in
        du = dout * activated * up_in

        dgu = tl.reshape(tl.join(dg, du), [2 * BLOCK_I])
        tl.store(
            dgate_up_ptr + row * stride_dgu_row + cols2,
            dgu.to(dgate_up_ptr.dtype.element_ty),
            mask=col2_mask,
        )
        if NEEDS_BIAS_GRAD:
            acc_dg += dg
            acc_du += du

    if NEEDS_BIAS_GRAD:
        acc_b = tl.reshape(tl.join(acc_dg, acc_du), [2 * BLOCK_I])
        out_row = pid_s * num_experts + pid_e
        tl.store(partial_dbias_ptr + out_row * stride_pdb_row + cols2, acc_b, mask=col2_mask)


@triton.jit(do_not_specialize=["n_rows"])
def _moe_expert_bias_add_fwd_kernel(
    x_ptr,
    bias_ptr,
    eids_ptr,
    out_ptr,
    n_rows,
    width,
    stride_x_row,
    stride_b_exp,
    stride_out_row,
    BLOCK_H: tl.constexpr,
    ROWS: tl.constexpr,
):
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    cols = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    col_mask = cols < width

    for r in tl.static_range(ROWS):
        row = row0 + r
        row_ok = row < n_rows
        mask = row_ok & col_mask
        eid = tl.load(eids_ptr + row, mask=row_ok, other=0).to(tl.int64)
        x = tl.load(x_ptr + row * stride_x_row + cols, mask=mask, other=0.0).to(tl.float32)
        b = tl.load(bias_ptr + eid * stride_b_exp + cols, mask=mask, other=0.0).to(tl.float32)
        tl.store(out_ptr + row * stride_out_row + cols, (x + b).to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["split_r"])
def _moe_expert_bias_bwd_kernel(
    grad_out_ptr,
    offs_ptr,
    partial_dbias_ptr,
    num_experts,
    width,
    stride_go_row,
    stride_pdb_row,
    split_r,
    BLOCK_H: tl.constexpr,
):
    pid_e = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1)
    pid_s = tl.program_id(2).to(tl.int64)

    prev_idx = tl.maximum(pid_e - 1, 0)
    prev_off = tl.load(offs_ptr + prev_idx).to(tl.int64)
    e_start = tl.where(pid_e > 0, prev_off, 0)
    e_end = tl.load(offs_ptr + pid_e).to(tl.int64)
    n_e = e_end - e_start

    chunk = (n_e + split_r - 1) // split_r
    r_start = e_start + pid_s * chunk
    r_end = tl.minimum(r_start + chunk, e_end)

    cols = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    col_mask = cols < width
    acc = tl.zeros([BLOCK_H], dtype=tl.float32)

    for row in range(r_start, r_end):
        acc += tl.load(grad_out_ptr + row * stride_go_row + cols, mask=col_mask, other=0.0).to(tl.float32)

    out_row = pid_s * num_experts + pid_e
    tl.store(partial_dbias_ptr + out_row * stride_pdb_row + cols, acc, mask=col_mask)


@triton.jit(do_not_specialize=["n_src"])
def _gather_bias_reduce_kernel(
    src_ptr,
    bias_ptr,
    eids_ptr,
    weight_ptr,
    inv_map_ptr,
    out_ptr,
    n_src,
    hidden,
    stride_bias,
    TOP_K: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    col_mask = cols < hidden
    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for k in tl.static_range(TOP_K):
        src_row = tl.load(inv_map_ptr + row * TOP_K + k).to(tl.int64)
        valid = (src_row >= 0) & (src_row < n_src)
        vals = tl.load(src_ptr + src_row * hidden + cols, mask=col_mask & valid, other=0.0).to(tl.float32)
        eid = tl.load(eids_ptr + src_row, mask=valid, other=0).to(tl.int64)
        b = tl.load(bias_ptr + eid * stride_bias + cols, mask=col_mask & valid, other=0.0).to(tl.float32)
        w = tl.load(weight_ptr + src_row, mask=valid, other=0.0).to(tl.float32)
        yb = (vals + b).to(src_ptr.dtype.element_ty).to(tl.float32)
        acc += yb * w
    tl.store(out_ptr + row * hidden + cols, acc, mask=col_mask)


@triton.jit(do_not_specialize=["grad_out_stride", "weight_grad"])
def _weighted_bias_unpermute_bwd_kernel(
    grad_out_ptr,
    expert_out_ptr,
    bias_ptr,
    eids_ptr,
    weight_ptr,
    token_idx_ptr,
    grad_expert_ptr,
    grad_weight_ptr,
    hidden,
    grad_out_stride,
    stride_bias,
    weight_grad,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    token = tl.load(token_idx_ptr + row).to(tl.int64)
    weight = tl.load(weight_ptr + row).to(tl.float32)
    eid = tl.load(eids_ptr + row).to(tl.int64)
    dot = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for start in range(0, hidden, BLOCK_H):
        cols = start + tl.arange(0, BLOCK_H)
        mask = cols < hidden
        grad = tl.load(grad_out_ptr + token * grad_out_stride + cols, mask=mask, other=0.0).to(tl.float32)
        tl.store(grad_expert_ptr + row * hidden + cols, grad * weight, mask=mask)
        if weight_grad:
            y = tl.load(expert_out_ptr + row * hidden + cols, mask=mask, other=0.0).to(tl.float32)
            b = tl.load(bias_ptr + eid * stride_bias + cols, mask=mask, other=0.0).to(tl.float32)
            yb = (y + b).to(expert_out_ptr.dtype.element_ty).to(tl.float32)
            dot += grad * yb
    if weight_grad:
        tl.store(grad_weight_ptr + row, tl.sum(dot, axis=0))

def _choose_split_r(num_experts: int, num_col_blocks: int, n_rows: int) -> int:
    base = max(1, num_experts * num_col_blocks)
    if n_rows < num_experts * 4:
        return 1
    max_by_rows = max(1, n_rows // max(1, num_experts * 64))
    return max(1, min(_MAX_SPLIT_R, max_by_rows, triton.cdiv(_TARGET_BWD_CTAS, base)))


def _cpu_segment_sum(x: torch.Tensor, offs: torch.Tensor, num_experts: int) -> torch.Tensor:
    out = torch.zeros((num_experts, x.shape[-1]), device=x.device, dtype=torch.float32)
    offs_list = offs.tolist()
    start = 0
    for e, end in enumerate(offs_list):
        if end > start:
            out[e] = x[start:end].float().sum(dim=0)
        start = end
    return out


class FusedGptOssInterleavedBiasGLU(torch.autograd.Function):
    """Fused interleaved bias add + GptOss clamped SwiGLU on a single ``gate_up_proj`` grouped-GEMM output."""

    @staticmethod
    def forward(
        ctx,
        gate_up: torch.Tensor,
        bias: torch.Tensor | None,
        offs: torch.Tensor,
        eids: torch.Tensor,
        alpha: float,
        limit: float,
    ) -> torch.Tensor:
        gate_up_c = gate_up.contiguous()
        n_rows, two_i = gate_up_c.shape
        inter_dim = two_i // 2
        has_bias = bias is not None
        bias_c = bias.contiguous() if has_bias else gate_up_c.new_empty((0, two_i))
        offs_i32 = offs.to(torch.int32).contiguous()
        eids_i32 = eids.to(torch.int32).contiguous()
        num_experts = int(offs_i32.shape[0])

        ctx.save_for_backward(gate_up_c, bias_c, offs_i32, eids_i32)
        ctx.has_bias = has_bias
        ctx.num_experts = num_experts
        ctx.alpha = float(alpha)
        ctx.limit = float(limit)

        if n_rows == 0:
            return gate_up_c.new_empty((0, inter_dim))

        if gate_up_c.is_cuda:
            out = torch.empty((n_rows, inter_dim), device=gate_up_c.device, dtype=gate_up_c.dtype)
            grid = (triton.cdiv(n_rows, _FWD_ROWS), triton.cdiv(inter_dim, _FWD_BLOCK_I))
            _gptoss_interleaved_bias_glu_fwd_kernel[grid](
                gate_up_c,
                bias_c,
                eids_i32,
                out,
                n_rows,
                inter_dim,
                gate_up_c.stride(0),
                bias_c.stride(0) if has_bias else 0,
                out.stride(0),
                ctx.alpha,
                ctx.limit,
                HAS_BIAS=has_bias,
                BLOCK_I=_FWD_BLOCK_I,
                ROWS=_FWD_ROWS,
                num_warps=8,
            )
            return out

        gu_f = gate_up_c.float()
        if has_bias:
            gu_f = gu_f + bias_c.index_select(0, eids_i32.long()).float()
        g = gu_f[:, ::2].clamp(max=ctx.limit)
        u = gu_f[:, 1::2].clamp(min=-ctx.limit, max=ctx.limit)
        return ((u + 1.0) * (g * torch.sigmoid(g * ctx.alpha))).to(gate_up_c.dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        gate_up_c, bias_c, offs_i32, eids_i32 = ctx.saved_tensors
        has_bias = ctx.has_bias
        needs_gu = ctx.needs_input_grad[0]
        needs_bias = has_bias and ctx.needs_input_grad[1]
        n_rows, two_i = gate_up_c.shape
        inter_dim = two_i // 2
        num_experts = ctx.num_experts

        if n_rows == 0:
            d_gu = gate_up_c.new_empty((0, two_i)) if needs_gu else None
            d_bias = torch.zeros_like(bias_c) if needs_bias else None
            return d_gu, d_bias, None, None, None, None

        grad_out_c = grad_out.contiguous()
        if gate_up_c.is_cuda:
            d_gu = torch.empty_like(gate_up_c)
            num_i_blocks = triton.cdiv(inter_dim, _BWD_BLOCK_I)
            split_r = _choose_split_r(num_experts, num_i_blocks, n_rows)
            partial_dbias = (
                torch.empty((split_r, num_experts, two_i), device=gate_up_c.device, dtype=torch.float32)
                if needs_bias
                else gate_up_c.new_empty((1, 1), dtype=torch.float32)
            )
            grid = (num_experts, num_i_blocks, split_r)
            _gptoss_interleaved_bias_glu_bwd_kernel[grid](
                gate_up_c,
                bias_c,
                grad_out_c,
                offs_i32,
                d_gu,
                partial_dbias,
                num_experts,
                inter_dim,
                gate_up_c.stride(0),
                bias_c.stride(0) if has_bias else 0,
                grad_out_c.stride(0),
                d_gu.stride(0),
                two_i,
                ctx.alpha,
                ctx.limit,
                split_r,
                HAS_BIAS=has_bias,
                NEEDS_BIAS_GRAD=needs_bias,
                BLOCK_I=_BWD_BLOCK_I,
                num_warps=8,
            )
            d_bias = (
                (partial_dbias.sum(dim=0) if split_r > 1 else partial_dbias[0]).to(bias_c.dtype)
                if needs_bias
                else None
            )
            return (d_gu if needs_gu else None), d_bias, None, None, None, None

        gu_f = gate_up_c.float()
        if has_bias:
            gu_f = gu_f + bias_c.index_select(0, eids_i32.long()).float()
        g = gu_f[:, ::2]
        u = gu_f[:, 1::2]
        dout = grad_out_c.float()
        g_c = g.clamp(max=ctx.limit)
        u_c = u.clamp(min=-ctx.limit, max=ctx.limit)
        s = torch.sigmoid(g_c * ctx.alpha)
        activated = g_c * s
        dglu = s + g_c * ctx.alpha * s * (1.0 - s)
        dg = dout * (u_c + 1.0) * dglu * (g <= ctx.limit).to(torch.float32)
        du = dout * activated * ((u >= -ctx.limit) & (u <= ctx.limit)).to(torch.float32)
        d_gu_f = torch.empty_like(gu_f)
        d_gu_f[:, ::2] = dg
        d_gu_f[:, 1::2] = du
        d_gu = d_gu_f.to(gate_up_c.dtype) if needs_gu else None
        d_bias = _cpu_segment_sum(d_gu_f, offs_i32, num_experts).to(bias_c.dtype) if needs_bias else None
        return d_gu, d_bias, None, None, None, None


class FusedMoEExpertBiasAdd(torch.autograd.Function):
    """Per-expert bias add on expert-sorted tokens with single-pass atomic-free segment reduction in backward."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        bias: torch.Tensor,
        offs: torch.Tensor,
        eids: torch.Tensor,
        inplace: bool = False,
    ) -> torch.Tensor:
        x_c = x if x.is_contiguous() else x.contiguous()
        bias_c = bias.contiguous()
        offs_i32 = offs.to(torch.int32).contiguous()
        eids_i32 = eids.to(torch.int32).contiguous()
        n_rows, width = x_c.shape
        num_experts = int(offs_i32.shape[0])

        ctx.save_for_backward(offs_i32)
        ctx.num_experts = num_experts
        ctx.bias_dtype = bias_c.dtype
        ctx.bias_shape = bias_c.shape

        if n_rows == 0:
            return x_c if inplace else x_c.clone()

        do_inplace = bool(inplace and x_c is x and x_c.is_cuda and not (x_c.is_leaf and x_c.requires_grad))
        if x_c.is_cuda:
            out = x_c if do_inplace else torch.empty_like(x_c)
            grid = (triton.cdiv(n_rows, _BIAS_ROWS), triton.cdiv(width, _BIAS_BLOCK_H))
            _moe_expert_bias_add_fwd_kernel[grid](
                x_c,
                bias_c,
                eids_i32,
                out,
                n_rows,
                width,
                x_c.stride(0),
                bias_c.stride(0),
                out.stride(0),
                BLOCK_H=_BIAS_BLOCK_H,
                ROWS=_BIAS_ROWS,
                num_warps=8,
            )
            if do_inplace:
                ctx.mark_dirty(x)
            return out

        return (x_c.float() + bias_c.index_select(0, eids_i32.long()).float()).to(x_c.dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (offs_i32,) = ctx.saved_tensors
        needs_x = ctx.needs_input_grad[0]
        needs_bias = ctx.needs_input_grad[1]
        grad_x = grad_out if needs_x else None

        if not needs_bias:
            return grad_x, None, None, None, None

        n_rows, width = grad_out.shape
        if n_rows == 0:
            return grad_x, torch.zeros(ctx.bias_shape, device=grad_out.device, dtype=ctx.bias_dtype), None, None, None

        grad_out_c = grad_out.contiguous()
        if grad_out_c.is_cuda:
            num_h_blocks = triton.cdiv(width, _BIAS_BLOCK_H)
            split_r = _choose_split_r(ctx.num_experts, num_h_blocks, n_rows)
            partial_dbias = torch.empty(
                (split_r, ctx.num_experts, width), device=grad_out_c.device, dtype=torch.float32
            )
            grid = (ctx.num_experts, num_h_blocks, split_r)
            _moe_expert_bias_bwd_kernel[grid](
                grad_out_c,
                offs_i32,
                partial_dbias,
                ctx.num_experts,
                width,
                grad_out_c.stride(0),
                width,
                split_r,
                BLOCK_H=_BIAS_BLOCK_H,
                num_warps=8,
            )
            d_bias = (partial_dbias.sum(dim=0) if split_r > 1 else partial_dbias[0]).to(ctx.bias_dtype)
            return grad_x, d_bias, None, None, None

        d_bias = _cpu_segment_sum(grad_out_c, offs_i32, ctx.num_experts).to(ctx.bias_dtype)
        return grad_x, d_bias, None, None, None


def fused_gptoss_interleaved_bias_glu(
    gate_up: torch.Tensor,
    bias: torch.Tensor | None,
    offs: torch.Tensor,
    eids: torch.Tensor,
    alpha: float,
    limit: float,
) -> torch.Tensor:
    return FusedGptOssInterleavedBiasGLU.apply(gate_up, bias, offs, eids, alpha, limit)


def fused_moe_expert_bias_add(
    x: torch.Tensor,
    bias: torch.Tensor,
    offs: torch.Tensor,
    eids: torch.Tensor,
    *,
    inplace: bool = False,
) -> torch.Tensor:
    return FusedMoEExpertBiasAdd.apply(x, bias, offs, eids, inplace)


class FusedMoEBiasWeightedUnpermute(torch.autograd.Function):
    """Fuses ``down_proj_bias`` addition directly into ``MoEWeightedUnpermute``, eliminating one full
    ``[n_sorted, hidden]`` HBM read+write pass in both forward and backward."""

    @staticmethod
    def forward(
        ctx,
        expert_out: torch.Tensor,
        bias: torch.Tensor,
        offs: torch.Tensor,
        eids: torch.Tensor,
        weights: torch.Tensor,
        sorted_token_idx: torch.Tensor,
        inv_map: torch.Tensor,
    ) -> torch.Tensor:
        expert_out_c = expert_out if expert_out.is_contiguous() else expert_out.contiguous()
        bias_c = bias.contiguous()
        offs_i32 = offs.to(torch.int32).contiguous()
        eids_i32 = eids.to(torch.int32).contiguous()
        weights_c = weights.contiguous()
        tok_idx_c = sorted_token_idx.contiguous()
        inv_map_c = inv_map.contiguous()

        weight_grad = ctx.needs_input_grad[4]
        ctx.weight_grad = weight_grad
        ctx.num_experts = int(offs_i32.shape[0])
        ctx.bias_dtype = bias_c.dtype
        ctx.bias_shape = bias_c.shape
        ctx.weights_dtype = weights_c.dtype
        ctx.save_for_backward(
            expert_out_c if weight_grad else None,
            bias_c if weight_grad else None,
            offs_i32,
            eids_i32,
            weights_c,
            tok_idx_c,
        )

        n_out, top_k = inv_map_c.shape
        n_src, hidden = expert_out_c.shape
        if n_out == 0:
            return torch.empty((0, hidden), device=expert_out_c.device, dtype=expert_out_c.dtype)

        if expert_out_c.is_cuda:
            out = torch.empty((n_out, hidden), device=expert_out_c.device, dtype=expert_out_c.dtype)
            block_h = 1024
            grid = (n_out, triton.cdiv(hidden, block_h))
            _gather_bias_reduce_kernel[grid](
                expert_out_c,
                bias_c,
                eids_i32,
                weights_c,
                inv_map_c,
                out,
                n_src,
                hidden,
                bias_c.stride(0),
                TOP_K=top_k,
                BLOCK_H=block_h,
                num_warps=8,
            )
            return out

        biased = expert_out_c.float() + bias_c.index_select(0, eids_i32.long()).float()
        weighted = biased * weights_c.unsqueeze(-1).float()
        pad = weighted.new_zeros(1, hidden)
        return torch.cat([weighted, pad], 0)[inv_map_c].sum(dim=1).to(expert_out_c.dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        expert_out_c, bias_c, offs_i32, eids_i32, weights_c, tok_idx_c = ctx.saved_tensors
        needs_x = ctx.needs_input_grad[0]
        needs_bias = ctx.needs_input_grad[1]
        weight_grad = ctx.weight_grad
        n_sorted = tok_idx_c.shape[0]
        hidden = grad_out.shape[-1]

        if not grad_out.is_cuda:
            gathered = grad_out.index_select(0, tok_idx_c)
            grad_expert = (gathered.float() * weights_c.unsqueeze(-1).float()).to(grad_out.dtype)
            d_bias = (
                _cpu_segment_sum(grad_expert, offs_i32, ctx.num_experts).to(ctx.bias_dtype) if needs_bias else None
            )
            if weight_grad:
                y = expert_out_c.float() + bias_c.index_select(0, eids_i32.long()).float()
                d_weights = (gathered.float() * y).sum(-1).to(ctx.weights_dtype)
            else:
                d_weights = None
            return grad_expert if needs_x else None, d_bias, None, None, d_weights, None, None

        if grad_out.stride(-1) != 1:
            grad_out = grad_out.contiguous()
        grad_expert = torch.empty((n_sorted, hidden), device=grad_out.device, dtype=grad_out.dtype)
        grad_weights = torch.empty(n_sorted if weight_grad else 0, device=grad_out.device, dtype=torch.float32)

        if n_sorted:
            _weighted_bias_unpermute_bwd_kernel[(n_sorted,)](
                grad_out,
                expert_out_c if weight_grad else grad_expert,
                bias_c if weight_grad else grad_expert,
                eids_i32,
                weights_c,
                tok_idx_c,
                grad_expert,
                grad_weights,
                hidden,
                grad_out.stride(0),
                bias_c.stride(0) if weight_grad else 0,
                int(weight_grad),
                BLOCK_H=1024,
                num_warps=8,
            )

        if needs_bias:
            if n_sorted == 0:
                d_bias = torch.zeros(ctx.bias_shape, device=grad_out.device, dtype=ctx.bias_dtype)
            else:
                num_h_blocks = triton.cdiv(hidden, _BIAS_BLOCK_H)
                split_r = _choose_split_r(ctx.num_experts, num_h_blocks, n_sorted)
                partial_dbias = torch.empty(
                    (split_r, ctx.num_experts, hidden), device=grad_out.device, dtype=torch.float32
                )
                _moe_expert_bias_bwd_kernel[(ctx.num_experts, num_h_blocks, split_r)](
                    grad_expert,
                    offs_i32,
                    partial_dbias,
                    ctx.num_experts,
                    hidden,
                    grad_expert.stride(0),
                    hidden,
                    split_r,
                    BLOCK_H=_BIAS_BLOCK_H,
                    num_warps=8,
                )
                d_bias = (partial_dbias.sum(dim=0) if split_r > 1 else partial_dbias[0]).to(ctx.bias_dtype)
        else:
            d_bias = None

        return (
            grad_expert if needs_x else None,
            d_bias,
            None,
            None,
            grad_weights.to(ctx.weights_dtype) if weight_grad else None,
            None,
            None,
        )


def fused_moe_bias_weighted_unpermute(
    expert_out: torch.Tensor,
    bias: torch.Tensor,
    offs: torch.Tensor,
    eids: torch.Tensor,
    weights: torch.Tensor,
    sorted_token_idx: torch.Tensor,
    inv_map: torch.Tensor,
) -> torch.Tensor:
    return FusedMoEBiasWeightedUnpermute.apply(expert_out, bias, offs, eids, weights, sorted_token_idx, inv_map)


@triton.jit
def _gpt_oss_res_add_rmsnorm_fwd_kernel(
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
    w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    # GptOssRMSNorm multiplies weight in fp32 before casting back to input_dtype.
    tl.store(out_ptr + row * stride_out + offs, mid_f * r * w, mask=mask)

@triton.jit
def _gpt_oss_res_add_rmsnorm_bwd_kernel(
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
            dw_acc += dout * (mid * r)
        m = dout * w
        dot = tl.sum(m * mid, axis=0) / H
        d_total = dmid + r * (m - mid * (r * r * dot))
        tl.store(dx_ptr + row * stride_dx + offs, d_total, mask=mask)

    if COMPUTE_DW:
        tl.store(dw_part_ptr + pid * H + offs, dw_acc, mask=mask)


class _FusedGptOssResAddRMSNormFn(torch.autograd.Function):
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
        _gpt_oss_res_add_rmsnorm_fwd_kernel[(N,)](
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
        _gpt_oss_res_add_rmsnorm_bwd_kernel[(num_progs,)](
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


def fused_gpt_oss_res_add_rmsnorm(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Computes ``mid = residual + x`` and ``out = (weight * mid_f32 * rsqrt(mean(mid_f32^2) + eps)).to(x.dtype)``."""
    if gptoss_fused_moe_enabled() and x.is_cuda and x.shape[-1] <= 16384:
        return _FusedGptOssResAddRMSNormFn.apply(x, residual, weight, float(eps))
    mid = residual + x
    mf = mid.float()
    out = (weight.float() * mf * torch.rsqrt(mf.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype)
    return mid, out
