"""SM120+ FP8 rowwise-scaled GEMM linear & fused FP8+LoRA for frozen base weights."""

from __future__ import annotations

import os
import weakref
import torch
import triton
import triton.language as tl


def sm120_fp8_linear_enabled() -> bool:
    return os.environ.get("HALO_SM120_FP8_LINEAR", "1").strip().lower() not in ("", "0", "false", "off", "no")


@triton.jit
def _quant_rowwise_fp8_1pass_kernel(x_ptr, q_ptr, s_ptr, M, K: tl.constexpr, BLOCK_K: tl.constexpr):
    """Single HBM read into registers for K <= 4096 (2x faster than 2-pass!)."""
    row = tl.program_id(0).to(tl.int64)
    if row >= M:
        return
    rk = tl.arange(0, BLOCK_K)
    mask = rk < K
    base = row * K
    v = tl.load(x_ptr + base + rk, mask=mask, other=0.0).to(tl.float32)
    amax = tl.max(tl.abs(v))
    scale = tl.maximum(amax / 448.0, 1e-12)
    tl.store(s_ptr + row, scale)
    tl.store(q_ptr + base + rk, (v * (1.0 / scale)).to(tl.float8e4nv), mask=mask)


@triton.jit
def _quant_rowwise_fp8_2pass_kernel(x_ptr, q_ptr, s_ptr, M, K: tl.constexpr, BLOCK_K: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    if row >= M:
        return
    base = row * K
    amax = tl.zeros((), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        rk = k0 + tl.arange(0, BLOCK_K)
        mask = rk < K
        v = tl.load(x_ptr + base + rk, mask=mask, other=0.0).to(tl.float32)
        amax = tl.maximum(amax, tl.max(tl.abs(v)))
    scale = tl.maximum(amax / 448.0, 1e-12)
    inv_scale = 1.0 / scale
    tl.store(s_ptr + row, scale)
    for k0 in range(0, K, BLOCK_K):
        rk = k0 + tl.arange(0, BLOCK_K)
        mask = rk < K
        v = tl.load(x_ptr + base + rk, mask=mask, other=0.0).to(tl.float32)
        tl.store(q_ptr + base + rk, (v * inv_scale).to(tl.float8e4nv), mask=mask)


def quantize_rowwise_fp8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    x2 = x.contiguous()
    M, K = x2.shape
    if x2.is_cuda and x2.dtype in (torch.bfloat16, torch.float32) and K % 8 == 0 and M > 0:
        from halo.kernels.inkling2_gates import _get_sm120_inkling2_gates_ext
        _ext = _get_sm120_inkling2_gates_ext()
        if _ext is not None:
            return _ext.quant_rowwise_fp8(x2)
    q = torch.empty((M, K), dtype=torch.float8_e4m3fn, device=x2.device)
    s = torch.empty((M, 1), dtype=torch.float32, device=x2.device)
    if K <= 4096:
        BK = max(256, triton.next_power_of_2(K))
        nw = 8 if BK >= 4096 else 4
        _quant_rowwise_fp8_1pass_kernel[(M,)](x2, q, s, M, K=K, BLOCK_K=BK, num_warps=nw)
    else:
        _quant_rowwise_fp8_2pass_kernel[(M,)](x2, q, s, M, K=K, BLOCK_K=4096, num_warps=8)
    return q, s


def _get_or_pack_weight(weight: torch.Tensor, free_bf16: bool = False) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    cached = getattr(weight, "_halo_sm120_fp8_pack", None)
    if cached is not None:
        return cached
    with torch.no_grad():
        wf_q, wf_s = quantize_rowwise_fp8(weight)
        wb_q, wb_s = quantize_rowwise_fp8(weight.t().contiguous())
        cached = (wf_q.t(), wf_s.t().contiguous(), wb_q.t(), wb_s.t().contiguous())
        if free_bf16 and not weight.requires_grad and weight._base is None:
            weight.untyped_storage().resize_(0)
    setattr(weight, "_halo_sm120_fp8_pack", cached)
    return cached


_LAST_ACT_REF = None
_LAST_ACT_VER = -1
_LAST_ACT_Q: tuple[torch.Tensor, torch.Tensor] | None = None


def _quantize_act_cached(x: torch.Tensor, x2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    global _LAST_ACT_REF, _LAST_ACT_VER, _LAST_ACT_Q
    if _LAST_ACT_REF is not None and _LAST_ACT_REF() is x and _LAST_ACT_VER == x._version and _LAST_ACT_Q is not None:
        return _LAST_ACT_Q
    q, sc = quantize_rowwise_fp8(x2)
    _LAST_ACT_REF = weakref.ref(x)
    _LAST_ACT_VER = x._version
    _LAST_ACT_Q = (q, sc)
    return q, sc


class _SM120FP8FrozenLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, free_bf16: bool):
        orig_shape = x.shape
        x2 = x.reshape(-1, orig_shape[-1])
        wf_qt, wf_st, wb_qt, wb_st = _get_or_pack_weight(weight, free_bf16=free_bf16)
        ctx.wb_qt = wb_qt
        ctx.wb_st = wb_st
        ctx.orig_shape = orig_shape
        xq, xs = _quantize_act_cached(x, x2)
        out = torch._scaled_mm(xq, wf_qt, scale_a=xs, scale_b=wf_st, out_dtype=x.dtype)
        return out.reshape(*orig_shape[:-1], wf_qt.shape[1])

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        if not ctx.needs_input_grad[0]:
            return None, None, None
        g2 = grad_out.reshape(-1, grad_out.shape[-1])
        gq, gs = quantize_rowwise_fp8(g2)
        dx = torch._scaled_mm(gq, ctx.wb_qt, scale_a=gs, scale_b=ctx.wb_st, out_dtype=grad_out.dtype)
        return dx.reshape(ctx.orig_shape), None, None



@triton.jit
def _fp8_lora_dwa_kernel(
    g_ptr, xq_ptr, xs_ptr, out_ptr,
    M, R: tl.constexpr, K,
    sg_m, sg_r, sx_m, sx_k, so_r, so_k,
    scale, m_chunk,
    BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid_k = tl.program_id(0)
    pid_s = tl.program_id(1)
    m_start = pid_s * m_chunk
    if m_start >= M:
        return
    m_end = tl.minimum(m_start + m_chunk, M)
    k_offs = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    k_mask = k_offs < K
    r_offs = tl.arange(0, R)
    acc = tl.zeros((R, BLOCK_K), dtype=tl.float32)
    m0 = m_start
    while m0 < m_end:
        m_offs = m0 + tl.arange(0, BLOCK_M)
        m_mask = m_offs < m_end
        xs = tl.load(xs_ptr + m_offs, mask=m_mask, other=0.0).to(tl.float32)
        g = tl.load(g_ptr + m_offs[:, None] * sg_m + r_offs[None, :] * sg_r, mask=m_mask[:, None], other=0.0).to(tl.float32)
        gs = (g * xs[:, None]).to(tl.bfloat16)
        xq = tl.load(xq_ptr + m_offs[:, None] * sx_m + k_offs[None, :] * sx_k, mask=m_mask[:, None] & k_mask[None, :], other=0.0).to(tl.bfloat16)
        acc = tl.dot(tl.trans(gs), xq, acc)
        m0 += BLOCK_M
    tl.atomic_add(out_ptr + r_offs[:, None] * so_r + k_offs[None, :] * so_k, acc * scale, mask=k_mask[None, :])

class _SM120FP8FrozenLoRA(torch.autograd.Function):
    """Fused FP8 frozen base + BF16-cast LoRA A/B: eliminates separate mul(scale) and dx_base+dx_lora add kernels!"""

    @staticmethod
    def forward(ctx, x: torch.Tensor, base_weight: torch.Tensor, w_a: torch.Tensor, w_b: torch.Tensor, scale: float, free_bf16: bool):
        orig_shape = x.shape
        x2 = x.reshape(-1, orig_shape[-1])
        wf_qt, wf_st, wb_qt, wb_st = _get_or_pack_weight(base_weight, free_bf16=free_bf16)
        xq, xs = _quantize_act_cached(x, x2)
        base_out = torch._scaled_mm(xq, wf_qt, scale_a=xs, scale_b=wf_st, out_dtype=x.dtype)
        wa_bf = w_a if w_a.dtype == x.dtype else w_a.to(x.dtype)
        wb_bf = w_b if w_b.dtype == x.dtype else w_b.to(x.dtype)
        ha = torch.mm(x2, wa_bf.t())
        out = torch.addmm(base_out, ha, wb_bf.t(), beta=1.0, alpha=scale)
        ctx.save_for_backward(xq, xs, ha, w_a, w_b)
        ctx.wb_qt = wb_qt
        ctx.wb_st = wb_st
        ctx.scale = scale
        ctx.orig_shape = orig_shape
        return out.reshape(*orig_shape[:-1], wf_qt.shape[1])

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        xq, xs, ha, w_a, w_b = ctx.saved_tensors
        g2 = grad_out.reshape(-1, grad_out.shape[-1])
        sc = ctx.scale
        wa_bf = w_a if w_a.dtype == g2.dtype else w_a.to(g2.dtype)
        wb_bf = w_b if w_b.dtype == g2.dtype else w_b.to(g2.dtype)
        d_ha = torch.mm(g2, wb_bf)
        dx = None
        if ctx.needs_input_grad[0]:
            gq, gs = quantize_rowwise_fp8(g2)
            dx_base = torch._scaled_mm(gq, ctx.wb_qt, scale_a=gs, scale_b=ctx.wb_st, out_dtype=g2.dtype)
            dx = torch.addmm(dx_base, d_ha, wa_bf, beta=1.0, alpha=sc).reshape(ctx.orig_shape)
        d_wb = (torch.mm(g2.t(), ha) * sc).to(w_b.dtype) if ctx.needs_input_grad[3] else None
        d_wa = None
        if ctx.needs_input_grad[2]:
            M, K = xq.shape
            R = w_a.shape[0]
            if R in (16, 32, 64) and K % 64 == 0:
                split_m = 16 if M >= 8192 else (8 if M >= 1024 else 4)
                m_chunk = ((M + split_m - 1) // split_m)
                m_chunk = ((m_chunk + 127) // 128) * 128
                n_splits = (M + m_chunk - 1) // m_chunk
                d_wa_f32 = torch.zeros((R, K), dtype=torch.float32, device=xq.device)
                xs_1d = xs.view(-1)
                _fp8_lora_dwa_kernel[(triton.cdiv(K, 64), n_splits)](
                    d_ha, xq, xs_1d, d_wa_f32,
                    M, R, K,
                    d_ha.stride(0), d_ha.stride(1), xq.stride(0), xq.stride(1), d_wa_f32.stride(0), d_wa_f32.stride(1),
                    float(sc), m_chunk, BLOCK_M=128, BLOCK_K=64, num_warps=4, num_stages=3,
                )
                d_wa = d_wa_f32 if w_a.dtype == torch.float32 else d_wa_f32.to(w_a.dtype)
            else:
                d_wa = (torch.mm((d_ha.float() * xs).to(g2.dtype).t(), xq.to(g2.dtype)) * sc).to(w_a.dtype)
        return dx, None, d_wa, d_wb, None, None


def sm120_fp8_frozen_linear(x: torch.Tensor, weight: torch.Tensor, *, free_bf16: bool = False) -> torch.Tensor:
    if (
        sm120_fp8_linear_enabled()
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and not weight.requires_grad
        and weight.shape[0] % 16 == 0
        and weight.shape[1] % 16 == 0
        and x.numel() // x.shape[-1] >= 64
        and torch.cuda.get_device_capability(x.device)[0] >= 12
    ):
        return _SM120FP8FrozenLinear.apply(x, weight, free_bf16)
    return torch.nn.functional.linear(x, weight)


def sm120_fp8_frozen_lora(
    x: torch.Tensor, base_weight: torch.Tensor, w_a: torch.Tensor, w_b: torch.Tensor, scale: float, *, free_bf16: bool = False
) -> torch.Tensor:
    if (
        sm120_fp8_linear_enabled()
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and not base_weight.requires_grad
        and base_weight.shape[0] % 16 == 0
        and base_weight.shape[1] % 16 == 0
        and x.numel() // x.shape[-1] >= 64
        and torch.cuda.get_device_capability(x.device)[0] >= 12
    ):
        return _SM120FP8FrozenLoRA.apply(x, base_weight, w_a, w_b, float(scale), free_bf16)
    base_out = torch.nn.functional.linear(x, base_weight)
    wa = w_a if w_a.dtype == x.dtype else w_a.to(x.dtype)
    wb = w_b if w_b.dtype == base_out.dtype else w_b.to(base_out.dtype)
    return base_out + torch.nn.functional.linear(torch.nn.functional.linear(x, wa) * scale, wb).to(base_out.dtype)


def pack_paired_fp8_weights(w_gate: torch.Tensor, w_up: torch.Tensor, *, free_bf16: bool = True):
    cached = getattr(w_gate, "_halo_sm120_fp8_paired_pack", None)
    if cached is not None:
        return cached
    with torch.no_grad():
        w_cat = torch.cat((w_gate, w_up), dim=0)
        wf_q, wf_s = quantize_rowwise_fp8(w_cat)
        wb_q, wb_s = quantize_rowwise_fp8(w_cat.t().contiguous())
        del w_cat
        cached = (wf_q.t(), wf_s.t().contiguous(), wb_q.t(), wb_s.t().contiguous())
        if free_bf16:
            for w in (w_gate, w_up):
                if not w.requires_grad and w._base is None:
                    w.untyped_storage().resize_(0)
    setattr(w_gate, "_halo_sm120_fp8_paired_pack", cached)
    return cached


class _SM120FP8PackedGateUpLoRA(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w_gate, w_up, a_g, b_g, s_g, a_u, b_u, s_u, free_bf16):
        orig_shape = x.shape
        x2 = x.reshape(-1, orig_shape[-1])
        wf_qt, wf_st, wb_qt, wb_st = pack_paired_fp8_weights(w_gate, w_up, free_bf16=free_bf16)
        inter = wf_qt.shape[1] // 2
        xq, xs = _quantize_act_cached(x, x2)
        out = torch._scaled_mm(xq, wf_qt, scale_a=xs, scale_b=wf_st, out_dtype=x2.dtype)
        ag_bf = a_g if a_g.dtype == x2.dtype else a_g.to(x2.dtype)
        au_bf = a_u if a_u.dtype == x2.dtype else a_u.to(x2.dtype)
        bg_bf = b_g if b_g.dtype == x2.dtype else b_g.to(x2.dtype)
        bu_bf = b_u if b_u.dtype == x2.dtype else b_u.to(x2.dtype)
        rg = ag_bf.shape[0]
        ha_gu = torch.mm(x2, torch.cat((ag_bf, au_bf), dim=0).t())
        ha_g, ha_u = ha_gu[:, :rg], ha_gu[:, rg:]
        out[:, :inter].addmm_(ha_g, bg_bf.t(), beta=1.0, alpha=s_g)
        out[:, inter:].addmm_(ha_u, bu_bf.t(), beta=1.0, alpha=s_u)
        ctx.wb_qt, ctx.wb_st = wb_qt, wb_st
        ctx.s_g, ctx.s_u, ctx.inter = s_g, s_u, inter
        ctx.orig_shape = orig_shape
        ctx.dtypes = (a_g.dtype, b_g.dtype, a_u.dtype, b_u.dtype)
        ctx.save_for_backward(x2, ha_gu, a_g, b_g, a_u, b_u)
        return out.reshape(*orig_shape[:-1], 2 * inter)

    @staticmethod
    def backward(ctx, grad_out):
        x2, ha_gu, a_g, b_g, a_u, b_u = ctx.saved_tensors
        g2 = grad_out.reshape(-1, grad_out.shape[-1])
        inter = ctx.inter
        gg, gu = g2[:, :inter], g2[:, inter:]
        rg = a_g.shape[0]
        ha_g, ha_u = ha_gu[:, :rg], ha_gu[:, rg:]
        s_g, s_u = ctx.s_g, ctx.s_u
        ag_bf = a_g if a_g.dtype == g2.dtype else a_g.to(g2.dtype)
        au_bf = a_u if a_u.dtype == g2.dtype else a_u.to(g2.dtype)
        bg_bf = b_g if b_g.dtype == g2.dtype else b_g.to(g2.dtype)
        bu_bf = b_u if b_u.dtype == g2.dtype else b_u.to(g2.dtype)
        dh_g = torch.mm(gg, bg_bf)
        dh_u = torch.mm(gu, bu_bf)
        dx = None
        if ctx.needs_input_grad[0]:
            gq, gs = quantize_rowwise_fp8(g2)
            dx_base = torch._scaled_mm(gq, ctx.wb_qt, scale_a=gs, scale_b=ctx.wb_st, out_dtype=g2.dtype)
            dh_cat = torch.cat((dh_g * s_g, dh_u * s_u), dim=-1)
            a_cat = torch.cat((ag_bf, au_bf), dim=0)
            dx = torch.addmm(dx_base, dh_cat, a_cat, beta=1.0, alpha=1.0).reshape(ctx.orig_shape)
        dt_ag, dt_bg, dt_au, dt_bu = ctx.dtypes
        d_bg = (torch.mm(gg.t(), ha_g) * s_g).to(dt_bg) if ctx.needs_input_grad[4] else None
        d_bu = (torch.mm(gu.t(), ha_u) * s_u).to(dt_bu) if ctx.needs_input_grad[7] else None
        d_ag = (torch.mm(dh_g.t(), x2) * s_g).to(dt_ag) if ctx.needs_input_grad[3] else None
        d_au = (torch.mm(dh_u.t(), x2) * s_u).to(dt_au) if ctx.needs_input_grad[6] else None
        return dx, None, None, d_ag, d_bg, None, d_au, d_bu, None, None


def sm120_fp8_packed_gate_up_lora(x, w_gate, w_up, a_g, b_g, s_g, a_u, b_u, s_u, free_bf16=True):
    return _SM120FP8PackedGateUpLoRA.apply(x, w_gate, w_up, a_g, b_g, float(s_g), a_u, b_u, float(s_u), free_bf16)


class _SM120FP8FrozenLoRADropout(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, base_weight, w_a, w_b, scale, free_bf16, dropout_p):
        orig_shape = x.shape
        x2 = x.reshape(-1, orig_shape[-1])
        wf_qt, wf_st, wb_qt, wb_st = _get_or_pack_weight(base_weight, free_bf16=free_bf16)
        xq, xs = _quantize_act_cached(x, x2)
        base_out = torch._scaled_mm(xq, wf_qt, scale_a=xs, scale_b=wf_st, out_dtype=x2.dtype)
        wa_bf = w_a if w_a.dtype == x2.dtype else w_a.to(x2.dtype)
        wb_bf = w_b if w_b.dtype == x2.dtype else w_b.to(x2.dtype)
        x_dp = torch.nn.functional.dropout(x2, p=dropout_p, training=True) if dropout_p > 0.0 else x2
        ha = torch.mm(x_dp, wa_bf.t())
        out = torch.addmm(base_out, ha, wb_bf.t(), beta=1.0, alpha=scale)
        ctx.wb_qt, ctx.wb_st = wb_qt, wb_st
        ctx.scale, ctx.dropout_p, ctx.orig_shape = scale, dropout_p, orig_shape
        ctx.dtypes = (w_a.dtype, w_b.dtype)
        ctx.save_for_backward(x_dp, ha, w_a, w_b)
        return out.reshape(*orig_shape[:-1], wf_qt.shape[1])

    @staticmethod
    def backward(ctx, grad_out):
        x_dp, ha, w_a, w_b = ctx.saved_tensors
        g2 = grad_out.reshape(-1, grad_out.shape[-1])
        scale = ctx.scale
        wb_bf = w_b if w_b.dtype == g2.dtype else w_b.to(g2.dtype)
        wa_bf = w_a if w_a.dtype == g2.dtype else w_a.to(g2.dtype)
        dh = torch.mm(g2, wb_bf)
        dx = None
        if ctx.needs_input_grad[0]:
            gq, gs = quantize_rowwise_fp8(g2)
            dx_base = torch._scaled_mm(gq, ctx.wb_qt, scale_a=gs, scale_b=ctx.wb_st, out_dtype=g2.dtype)
            if ctx.dropout_p > 0.0:
                dx_lora = torch.mm(dh, wa_bf) * (scale / (1.0 - ctx.dropout_p))
                dx = (dx_base + torch.where(x_dp != 0, dx_lora, 0)).reshape(ctx.orig_shape)
            else:
                dx = torch.addmm(dx_base, dh, wa_bf, beta=1.0, alpha=scale).reshape(ctx.orig_shape)
        dt_a, dt_b = ctx.dtypes
        d_wb = (torch.mm(g2.t(), ha) * scale).to(dt_b) if ctx.needs_input_grad[3] else None
        d_wa = (torch.mm(dh.t(), x_dp) * scale).to(dt_a) if ctx.needs_input_grad[2] else None
        return dx, None, d_wa, d_wb, None, None, None


def sm120_fp8_frozen_lora_dp(x, base_weight, w_a, w_b, scale, free_bf16=True, dropout_p=0.0):
    if dropout_p <= 0.0:
        return sm120_fp8_frozen_lora(x, base_weight, w_a, w_b, scale, free_bf16=free_bf16)
    return _SM120FP8FrozenLoRADropout.apply(x, base_weight, w_a, w_b, float(scale), free_bf16, float(dropout_p))


class _SM120FP8PackedGateUpLoRADP(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w_gate, w_up, a_g, b_g, s_g, dp_g, a_u, b_u, s_u, dp_u, free_bf16):
        orig_shape = x.shape
        x2 = x.reshape(-1, orig_shape[-1])
        wf_qt, wf_st, wb_qt, wb_st = pack_paired_fp8_weights(w_gate, w_up, free_bf16=free_bf16)
        inter = wf_qt.shape[1] // 2
        xq, xs = _quantize_act_cached(x, x2)
        out = torch._scaled_mm(xq, wf_qt, scale_a=xs, scale_b=wf_st, out_dtype=x2.dtype)
        ag_bf = a_g if a_g.dtype == x2.dtype else a_g.to(x2.dtype)
        au_bf = a_u if a_u.dtype == x2.dtype else a_u.to(x2.dtype)
        bg_bf = b_g if b_g.dtype == x2.dtype else b_g.to(x2.dtype)
        bu_bf = b_u if b_u.dtype == x2.dtype else b_u.to(x2.dtype)
        xg = torch.nn.functional.dropout(x2, p=dp_g, training=True) if dp_g > 0.0 else x2
        rg = ag_bf.shape[0]
        ha_gu = torch.mm(xg, torch.cat((ag_bf, au_bf), dim=0).t())
        ha_g, ha_u = ha_gu[:, :rg], ha_gu[:, rg:]
        out[:, :inter].addmm_(ha_g, bg_bf.t(), beta=1.0, alpha=s_g)
        out[:, inter:].addmm_(ha_u, bu_bf.t(), beta=1.0, alpha=s_u)
        ctx.wb_qt, ctx.wb_st = wb_qt, wb_st
        ctx.s_g, ctx.s_u, ctx.dp_g, ctx.inter = s_g, s_u, dp_g, inter
        ctx.orig_shape = orig_shape
        ctx.dtypes = (a_g.dtype, b_g.dtype, a_u.dtype, b_u.dtype)
        ctx.save_for_backward(xg, ha_gu, a_g, b_g, a_u, b_u)
        return out.reshape(*orig_shape[:-1], 2 * inter)

    @staticmethod
    def backward(ctx, grad_out):
        xg, ha_gu, a_g, b_g, a_u, b_u = ctx.saved_tensors
        g2 = grad_out.reshape(-1, grad_out.shape[-1])
        inter = ctx.inter
        gg, gu = g2[:, :inter], g2[:, inter:]
        rg = a_g.shape[0]
        ha_g, ha_u = ha_gu[:, :rg], ha_gu[:, rg:]
        s_g, s_u = ctx.s_g, ctx.s_u
        ag_bf = a_g if a_g.dtype == g2.dtype else a_g.to(g2.dtype)
        au_bf = a_u if a_u.dtype == g2.dtype else a_u.to(g2.dtype)
        bg_bf = b_g if b_g.dtype == g2.dtype else b_g.to(g2.dtype)
        bu_bf = b_u if b_u.dtype == g2.dtype else b_u.to(g2.dtype)
        dh_g = torch.mm(gg, bg_bf)
        dh_u = torch.mm(gu, bu_bf)
        dx = None
        if ctx.needs_input_grad[0]:
            gq, gs = quantize_rowwise_fp8(g2)
            dx_base = torch._scaled_mm(gq, ctx.wb_qt, scale_a=gs, scale_b=ctx.wb_st, out_dtype=g2.dtype)
            dh_cat = torch.cat((dh_g * s_g, dh_u * s_u), dim=-1)
            a_cat = torch.cat((ag_bf, au_bf), dim=0)
            if ctx.dp_g > 0.0:
                dx_lora = torch.mm(dh_cat, a_cat) * (1.0 / (1.0 - ctx.dp_g))
                dx = (dx_base + torch.where(xg != 0, dx_lora, 0)).reshape(ctx.orig_shape)
            else:
                dx = torch.addmm(dx_base, dh_cat, a_cat, beta=1.0, alpha=1.0).reshape(ctx.orig_shape)
        dt_ag, dt_bg, dt_au, dt_bu = ctx.dtypes
        d_bg = (torch.mm(gg.t(), ha_g) * s_g).to(dt_bg) if ctx.needs_input_grad[4] else None
        d_bu = (torch.mm(gu.t(), ha_u) * s_u).to(dt_bu) if ctx.needs_input_grad[8] else None
        d_ag = (torch.mm(dh_g.t(), xg) * s_g).to(dt_ag) if ctx.needs_input_grad[3] else None
        d_au = (torch.mm(dh_u.t(), xg) * s_u).to(dt_au) if ctx.needs_input_grad[7] else None
        return dx, None, None, d_ag, d_bg, None, None, d_au, d_bu, None, None, None


def sm120_fp8_packed_gate_up_lora_dp(x, w_gate, w_up, a_g, b_g, s_g, a_u, b_u, s_u, free_bf16=True, dp_g=0.0, dp_u=0.0):
    return _SM120FP8PackedGateUpLoRADP.apply(x, w_gate, w_up, a_g, b_g, float(s_g), float(dp_g), a_u, b_u, float(s_u), float(dp_u), free_bf16)
