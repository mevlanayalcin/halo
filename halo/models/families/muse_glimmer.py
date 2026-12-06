"""Toolkit patches for Meta Muse Glimmer (``meta-models/Muse-Glimmer-30B``).

Fixes and optimizations applied idempotently via :func:`apply_muse_glimmer_patches`:
1. Safe ``image_hidden_states`` property on ``MuseGlimmerModelOutputWithPast`` (returns ``None`` when
   ``image_outputs is None`` instead of raising ``AttributeError`` inside Liger ``lce_forward`` on text-only runs).
2. Stream-sync-free multimodal token masking in ``MuseGlimmerModel.forward`` (``torch.where`` replaces
   ``input_ids.clone(); llm_input_ids[mask] = 0``), plus text-only frozen vision-tower CPU offload and
   VRAM-budgeted dynamic selective gradient checkpointing (uncheckpointing the tail K layers that fit safely
   in unused GPU VRAM with zero per-step CUDA syncs).
3. In-place zero-extra-VRAM packed frozen ``[W_q; W_k; W_v; W_gate]`` GEMM + differentiable fused LoRA ``A_qkv``
   GEMM, fused Triton QK-Norm + ``qk_scale_factor`` + optional RoPE, and fused attention output sigmoid gating in
   ``MuseGlimmerTextAttention.forward``.
4. In-place zero-extra-VRAM packed frozen ``[W_gate; W_up]`` MLP GEMM + zero-copy Triton ``fused_packed_silu_mul``
   in ``MuseGlimmerTextMLP.forward``.
5. Fused Triton CenteredRMSNorm + residual add + CenteredRMSNorm in ``MuseGlimmerTextDecoderLayer.forward``
   (gradient-checkpointing safe via :func:`patch_layer_forward`).
"""

from __future__ import annotations

import functools
import logging
import os
from collections.abc import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint
import transformers.models.muse_glimmer.modeling_muse_glimmer as muse_modeling
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.kernels.muse_glimmer_fused import (
    fused_attn_gate_mul_sigmoid,
    fused_centered_rmsnorm,
    fused_centered_rmsnorm_res_add,
    fused_centered_rmsnorm_res_add_centered_rmsnorm,
    fused_muse_qk_norm_rope,
    fused_frozen_packed_mlp_replay,
    fused_packed_silu_mul,
    fused_silu_mul,
    muse_glimmer_fused_enabled,
)
from halo.model_loading.liger.cross_entropy import fused_head_ce_sum
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.head_transform import resolve_head_transform_spec
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters

logger = logging.getLogger(__name__)

_PATCHED = False

UPSTREAM_MUSE_ATTN_FORWARD = muse_modeling.MuseGlimmerTextAttention.forward
UPSTREAM_MUSE_LAYER_FORWARD = muse_modeling.MuseGlimmerTextDecoderLayer.forward
UPSTREAM_MUSE_MODEL_FORWARD = muse_modeling.MuseGlimmerModel.forward
UPSTREAM_MUSE_RMSNORM_FORWARD = muse_modeling.MuseGlimmerRMSNorm.forward
UPSTREAM_MUSE_CENTERED_RMSNORM_FORWARD = muse_modeling.MuseGlimmerTextCenteredRMSNorm.forward
UPSTREAM_MUSE_MLP_FORWARD = muse_modeling.MuseGlimmerTextMLP.forward
UPSTREAM_MUSE_CAUSAL_FORWARD = muse_modeling.MuseGlimmerForConditionalGeneration.forward


def _env_flag(name: str, default: bool = True) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off")


def _is_plain_frozen_linear(mod: nn.Module) -> bool:
    return (
        type(mod) is nn.Linear
        and mod.bias is None
        and not mod.weight.requires_grad
        and mod.weight.is_cuda
    )


def _extract_vanilla_lora(mod: nn.Module) -> tuple[nn.Linear, nn.Linear, nn.Linear, float] | None:
    """Return ``(base_linear, lora_A, lora_B, scaling)`` iff ``mod`` is a single-adapter vanilla PEFT LoRA
    wrapping a plain frozen ``nn.Linear`` with zero dropout, no bias, not merged, and no DoRA magnitude."""
    base = getattr(mod, "base_layer", None)
    if not isinstance(base, nn.Linear) or type(base) is not nn.Linear:
        return None
    if base.bias is not None or base.weight.requires_grad or not base.weight.is_cuda:
        return None
    if getattr(mod, "merged", False) or getattr(mod, "disable_adapters", False):
        return None
    if getattr(mod, "lora_magnitude_vector", None):
        return None
    active = getattr(mod, "active_adapters", None)
    if not active or len(active) != 1:
        return None
    act = active[0]
    lora_a_map = getattr(mod, "lora_A", None)
    lora_b_map = getattr(mod, "lora_B", None)
    scaling_map = getattr(mod, "scaling", None)
    dropout_map = getattr(mod, "lora_dropout", None)
    if not (lora_a_map and lora_b_map and scaling_map and act in lora_a_map and act in lora_b_map and act in scaling_map):
        return None
    la = lora_a_map[act]
    lb = lora_b_map[act]
    if type(la) is not nn.Linear or type(lb) is not nn.Linear or la.bias is not None or lb.bias is not None:
        return None
    if dropout_map is not None and act in dropout_map:
        dp = dropout_map[act]
        if not isinstance(dp, nn.Identity) and not (isinstance(dp, nn.Dropout) and getattr(dp, "p", 1.0) == 0.0):
            return None
    return base, la, lb, float(scaling_map[act])


def _get_or_pack_mlp_weight(mlp: nn.Module) -> torch.Tensor | None:
    """Pack frozen ``[gate_proj.weight; up_proj.weight]`` in-place (zero extra VRAM) and alias views back."""
    if not _env_flag("HALO_MUSE_PACK_MLP", True):
        return None
    gp, up = mlp.gate_proj, mlp.up_proj
    if not (_is_plain_frozen_linear(gp) and _is_plain_frozen_linear(up)):
        return None
    if gp.weight.shape != up.weight.shape or gp.weight.dtype != up.weight.dtype or gp.weight.device != up.weight.device:
        return None
    out_dim = gp.weight.shape[0]
    cached = getattr(mlp, "_halo_packed_gu", None)
    if (
        cached is not None
        and cached.shape == (2 * out_dim, gp.weight.shape[1])
        and cached.data_ptr() == gp.weight.data_ptr()
        and cached.dtype == gp.weight.dtype
        and cached.device == gp.weight.device
    ):
        return cached
    # Ensure storages are distinct before in-place rebinding.
    if gp.weight.data_ptr() == up.weight.data_ptr():
        return None
    with torch.no_grad():
        packed = torch.cat((gp.weight.data, up.weight.data), dim=0).contiguous()
        gp.weight.data = packed[:out_dim]
        up.weight.data = packed[out_dim:]
        mlp._halo_packed_gu = packed
    return packed


def _get_or_pack_qkvg_weight(
    attn: nn.Module,
) -> tuple[torch.Tensor, tuple[int, int, int, int], tuple[nn.Linear, nn.Linear, float, nn.Linear, nn.Linear, float, nn.Linear, nn.Linear, float] | None] | None:
    """Pack frozen ``[W_q; W_k; W_v; W_gate]`` in-place (zero extra VRAM). Supports both plain frozen
    attention projections and vanilla single-adapter LoRA on ``q/k/v`` with frozen ``gate_proj``."""
    if not _env_flag("HALO_MUSE_PACK_QKV", True):
        return None
    gp = getattr(attn, "gate_proj", None)
    if gp is None or not _is_plain_frozen_linear(gp):
        return None

    lora_q = _extract_vanilla_lora(attn.q_proj)
    lora_k = _extract_vanilla_lora(attn.k_proj)
    lora_v = _extract_vanilla_lora(attn.v_proj)

    if lora_q is not None and lora_k is not None and lora_v is not None:
        bq, a_q, b_q, s_q = lora_q
        bk, a_k, b_k, s_k = lora_k
        bv, a_v, b_v, s_v = lora_v
        lora_info = (a_q, b_q, s_q, a_k, b_k, s_k, a_v, b_v, s_v)
    elif _is_plain_frozen_linear(attn.q_proj) and _is_plain_frozen_linear(attn.k_proj) and _is_plain_frozen_linear(attn.v_proj):
        bq, bk, bv = attn.q_proj, attn.k_proj, attn.v_proj
        lora_info = None
    else:
        return None

    bases = (bq, bk, bv, gp)
    in_dim = bq.weight.shape[1]
    dtype = bq.weight.dtype
    device = bq.weight.device
    if any(b.weight.shape[1] != in_dim or b.weight.dtype != dtype or b.weight.device != device for b in bases):
        return None
    widths = (bq.weight.shape[0], bk.weight.shape[0], bv.weight.shape[0], gp.weight.shape[0])
    total_out = sum(widths)

    cached = getattr(attn, "_halo_packed_qkvg", None)
    if (
        cached is not None
        and cached.shape == (total_out, in_dim)
        and cached.data_ptr() == bq.weight.data_ptr()
        and cached.dtype == dtype
        and cached.device == device
    ):
        return cached, widths, lora_info

    ptrs = {b.weight.data_ptr() for b in bases}
    if len(ptrs) != 4:
        return None

    with torch.no_grad():
        packed = torch.cat([b.weight.data for b in bases], dim=0).contiguous()
        off = 0
        for b, w in zip(bases, widths):
            b.weight.data = packed[off : off + w]
            off += w
        attn._halo_packed_qkvg = packed
    return packed, widths, lora_info


def _maybe_offload_frozen_vision_towers(model: nn.Module, is_text_only: bool) -> None:
    """Keep completely frozen, unshared vision/multimodal encoder weights on CPU during text-only SFT,
    reclaiming GPU VRAM for uncheckpointed text decoder layers. Automatically restores on multimodal inputs."""
    if not _env_flag("HALO_MUSE_OFFLOAD_VISION", True):
        return
    lm = getattr(model, "language_model", None)
    if lm is None:
        return
    sub_names = ("vision_tower", "vision_model", "multi_modal_projector", "visual")
    if not is_text_only:
        offloaded = getattr(model, "_halo_offloaded_vision", None)
        if offloaded:
            target_dev = next(lm.parameters()).device
            for name in list(offloaded):
                sub = getattr(model, name, None)
                if sub is not None:
                    sub.to(target_dev)
            model._halo_offloaded_vision = set()
        return

    if getattr(model, "_halo_vision_checked", False):
        return
    model._halo_vision_checked = True
    lm_ptrs = {p.data_ptr() for p in lm.parameters()}
    offloaded: set[str] = set()
    reclaimed = 0
    for name in sub_names:
        sub = getattr(model, name, None)
        if not isinstance(sub, nn.Module):
            continue
        params = list(sub.parameters())
        if not params or not any(p.is_cuda for p in params):
            continue
        if any(p.requires_grad for p in params):
            continue
        if any(p.data_ptr() in lm_ptrs for p in params):
            continue
        reclaimed += sum(p.numel() * p.element_size() for p in params if p.is_cuda)
        sub.to("cpu")
        offloaded.add(name)
    if offloaded:
        model._halo_offloaded_vision = offloaded
        torch.cuda.empty_cache()
        logger.info(
            "opt-meta: offloaded frozen text-unused modules %s to CPU (reclaimed %.2f GiB VRAM)",
            sorted(offloaded),
            reclaimed / (1024**3),
        )



class _BF16SavedQKVLoRAFn(torch.autograd.Function):
    """Exact fp32 Q/K/V LoRA without pinning fp32 copies of hidden_states across layers."""

    @staticmethod
    def forward(ctx, x, wa_q, wa_k, wa_v, wb_q, wb_k, wb_v, s_q, s_k, s_v):
        w_a = torch.cat((wa_q, wa_k, wa_v), dim=0)
        x_w = x if x.dtype == w_a.dtype else x.to(w_a.dtype)
        rq, rk, rv = wa_q.shape[0], wa_k.shape[0], wa_v.shape[0]
        ha_q, ha_k, ha_v = F.linear(x_w, w_a).split((rq, rk, rv), dim=-1)
        dq = F.linear(ha_q * s_q, wb_q)
        dk = F.linear(ha_k * s_k, wb_k)
        dv = F.linear(ha_v * s_v, wb_v)
        if dq.dtype != x.dtype:
            dq = dq.to(x.dtype)
            dk = dk.to(x.dtype)
            dv = dv.to(x.dtype)
        ctx.scales = (s_q, s_k, s_v)
        ctx.ranks = (rq, rk, rv)
        ctx.save_for_backward(x, ha_q, ha_k, ha_v, w_a, wb_q, wb_k, wb_v)
        return dq, dk, dv

    @staticmethod
    def backward(ctx, gdq, gdk, gdv):
        x, ha_q, ha_k, ha_v, w_a, wb_q, wb_k, wb_v = ctx.saved_tensors
        s_q, s_k, s_v = ctx.scales
        w_dt = w_a.dtype
        gdq2 = gdq.reshape(-1, gdq.shape[-1])
        gdk2 = gdk.reshape(-1, gdk.shape[-1])
        gdv2 = gdv.reshape(-1, gdv.shape[-1])
        if gdq2.dtype != w_dt:
            gdq2 = gdq2.to(w_dt)
            gdk2 = gdk2.to(w_dt)
            gdv2 = gdv2.to(w_dt)
        ha_q2 = ha_q.reshape(-1, ha_q.shape[-1])
        ha_k2 = ha_k.reshape(-1, ha_k.shape[-1])
        ha_v2 = ha_v.reshape(-1, ha_v.shape[-1])
        dwb_q = (gdq2.T @ ha_q2) * s_q
        dwb_k = (gdk2.T @ ha_k2) * s_k
        dwb_v = (gdv2.T @ ha_v2) * s_v
        dha = torch.cat(((gdq2 @ wb_q) * s_q, (gdk2 @ wb_k) * s_k, (gdv2 @ wb_v) * s_v), dim=-1)
        x2 = x.reshape(-1, x.shape[-1])
        x2_w = x2 if x2.dtype == w_dt else x2.to(w_dt)
        dwa = dha.T @ x2_w
        rq, rk, rv = ctx.ranks
        dwa_q, dwa_k, dwa_v = dwa.split((rq, rk, rv), dim=0)
        dx = (dha @ w_a).view_as(x)
        if dx.dtype != x.dtype:
            dx = dx.to(x.dtype)
        return dx, dwa_q, dwa_k, dwa_v, dwb_q, dwb_k, dwb_v, None, None, None


class _BF16SavedOLoRAFn(torch.autograd.Function):
    """Exact fp32 O-proj LoRA without pinning an fp32 copy of attn_output across layers."""

    @staticmethod
    def forward(ctx, x, wa, wb, s):
        x_w = x if x.dtype == wa.dtype else x.to(wa.dtype)
        ha = F.linear(x_w, wa)
        y = F.linear(ha * s, wb)
        if y.dtype != x.dtype:
            y = y.to(x.dtype)
        ctx.scale = s
        ctx.save_for_backward(x, ha, wa, wb)
        return y

    @staticmethod
    def backward(ctx, gy):
        x, ha, wa, wb = ctx.saved_tensors
        s = ctx.scale
        w_dt = wa.dtype
        gy2 = gy.reshape(-1, gy.shape[-1])
        if gy2.dtype != w_dt:
            gy2 = gy2.to(w_dt)
        ha2 = ha.reshape(-1, ha.shape[-1])
        dwb = (gy2.T @ ha2) * s
        dha = (gy2 @ wb) * s
        x2 = x.reshape(-1, x.shape[-1])
        x2_w = x2 if x2.dtype == w_dt else x2.to(w_dt)
        dwa = dha.T @ x2_w
        dx = (dha @ wa).view_as(x)
        if dx.dtype != x.dtype:
            dx = dx.to(x.dtype)
        return dx, dwa, dwb, None



class _BF16WeightCastQKVLoRAFn(torch.autograd.Function):
    """Weight-cast BF16 Tensor-Core Q/K/V LoRA: casts only tiny [r, H] weights to x.dtype (bf16),
    eliminating 4x [N, H] FP32 activation copies & FP32 SGEMMs per layer with zero non-contiguous addmm_
    and zero extra [N, Dpack] backward buffer."""

    @staticmethod
    def forward(ctx, x, wa_q, wa_k, wa_v, wb_q, wb_k, wb_v, s_q, s_k, s_v):
        dt = x.dtype
        x2 = x.reshape(-1, x.shape[-1])
        w_a = torch.cat((wa_q, wa_k, wa_v), dim=0)
        w_a_dt = w_a if w_a.dtype == dt else w_a.to(dt)
        rq, rk, rv = wa_q.shape[0], wa_k.shape[0], wa_v.shape[0]
        ha = torch.mm(x2, w_a_dt.T)
        ha_q, ha_k, ha_v = ha.split((rq, rk, rv), dim=-1)
        wb_q_dt = wb_q if wb_q.dtype == dt else wb_q.to(dt)
        wb_k_dt = wb_k if wb_k.dtype == dt else wb_k.to(dt)
        wb_v_dt = wb_v if wb_v.dtype == dt else wb_v.to(dt)
        dq = torch.mm(ha_q * s_q if s_q != 1.0 else ha_q, wb_q_dt.T)
        dk = torch.mm(ha_k * s_k if s_k != 1.0 else ha_k, wb_k_dt.T)
        dv = torch.mm(ha_v * s_v if s_v != 1.0 else ha_v, wb_v_dt.T)
        lead = x.shape[:-1]
        ctx.scales = (s_q, s_k, s_v)
        ctx.ranks = (rq, rk, rv)
        ctx.w_dt = wa_q.dtype
        ctx.x_shape = x.shape
        ctx.save_for_backward(x2, ha, w_a, wb_q, wb_k, wb_v)
        return dq.view(*lead, wb_q.shape[0]), dk.view(*lead, wb_k.shape[0]), dv.view(*lead, wb_v.shape[0])

    @staticmethod
    def backward(ctx, gdq, gdk, gdv):
        x2, ha, w_a, wb_q, wb_k, wb_v = ctx.saved_tensors
        s_q, s_k, s_v = ctx.scales
        rq, rk, rv = ctx.ranks
        w_dt = ctx.w_dt
        dt = x2.dtype
        N = x2.shape[0]
        ha_q, ha_k, ha_v = ha.split((rq, rk, rv), dim=-1)
        wb_q_dt = wb_q if wb_q.dtype == dt else wb_q.to(dt)
        wb_k_dt = wb_k if wb_k.dtype == dt else wb_k.to(dt)
        wb_v_dt = wb_v if wb_v.dtype == dt else wb_v.to(dt)
        gdq2 = gdq.reshape(N, -1)
        gdk2 = gdk.reshape(N, -1)
        gdv2 = gdv.reshape(N, -1)
        if gdq2.dtype != dt:
            gdq2 = gdq2.to(dt)
        if gdk2.dtype != dt:
            gdk2 = gdk2.to(dt)
        if gdv2.dtype != dt:
            gdv2 = gdv2.to(dt)
        dwb_q = torch.mm(gdq2.T, ha_q).to(w_dt) * s_q
        dwb_k = torch.mm(gdk2.T, ha_k).to(w_dt) * s_k
        dwb_v = torch.mm(gdv2.T, ha_v).to(w_dt) * s_v
        dha = torch.empty((N, rq + rk + rv), device=x2.device, dtype=dt)
        torch.mm(gdq2, wb_q_dt, out=dha[:, :rq])
        if s_q != 1.0:
            dha[:, :rq].mul_(s_q)
        torch.mm(gdk2, wb_k_dt, out=dha[:, rq : rq + rk])
        if s_k != 1.0:
            dha[:, rq : rq + rk].mul_(s_k)
        torch.mm(gdv2, wb_v_dt, out=dha[:, rq + rk :])
        if s_v != 1.0:
            dha[:, rq + rk :].mul_(s_v)
        dwa = torch.mm(dha.T, x2).to(w_dt)
        dwa_q, dwa_k, dwa_v = dwa.split((rq, rk, rv), dim=0)
        w_a_dt = w_a if w_a.dtype == dt else w_a.to(dt)
        dx = torch.mm(dha, w_a_dt).view(ctx.x_shape)
        return dx, dwa_q, dwa_k, dwa_v, dwb_q, dwb_k, dwb_v, None, None, None


class _FusedContigOWithLoRAFn(torch.autograd.Function):
    """Single-autograd BF16 Tensor-Core frozen o_proj + LoRA on 100%-contiguous y/dx via in-place addmm_."""

    @staticmethod
    def forward(ctx, x, w_o, wa, wb, s):
        x2 = x.reshape(-1, x.shape[-1])
        dt = x2.dtype
        wa_dt = wa if wa.dtype == dt else wa.to(dt)
        wb_dt = wb if wb.dtype == dt else wb.to(dt)
        y = torch.mm(x2, w_o.T)
        ha = torch.mm(x2, wa_dt.T)
        y.addmm_(ha, wb_dt.T, beta=1.0, alpha=s)
        ctx.scale = s
        ctx.w_dt = wa.dtype
        ctx.x_shape = x.shape
        ctx.save_for_backward(x2, w_o, ha, wa, wb)
        return y.view(*x.shape[:-1], w_o.shape[0])

    @staticmethod
    def backward(ctx, gy):
        x2, w_o, ha, wa, wb = ctx.saved_tensors
        s = ctx.scale
        w_dt = ctx.w_dt
        dt = x2.dtype
        gy2 = gy.reshape(-1, gy.shape[-1])
        if gy2.dtype != dt:
            gy2 = gy2.to(dt)
        wa_dt = wa if wa.dtype == dt else wa.to(dt)
        wb_dt = wb if wb.dtype == dt else wb.to(dt)
        dwb = torch.mm(gy2.T, ha).to(w_dt) * s
        dha = torch.mm(gy2, wb_dt)
        if s != 1.0:
            dha.mul_(s)
        dwa = torch.mm(dha.T, x2).to(w_dt)
        dx = torch.mm(gy2, w_o)
        dx.addmm_(dha, wa_dt, beta=1.0, alpha=1.0)
        return dx.view(ctx.x_shape), None, dwa, dwb, None


class _ChunkedFrozenHeadCESumFn(torch.autograd.Function):
    """Adaptive large-chunk zero-sync frozen LM-head CE using SM120 cuBLAS + in-place liger_cross_entropy_kernel.

    Replaces LigerFusedLinearCrossEntropy's 8-chunk small-M loop over Muse-Glimmer-30B's 2.69 GB lm_head
    (H=6656, V=202048), saving +46.7ms (3.84x) at 1k, +32.5ms at 2k, and +16-25ms at 8k-32k with rel<=7.8e-8.
    """

    @staticmethod
    def forward(ctx, h_valid, weight, targets_valid, softcap, ignore_index, chunk_size):
        import triton
        from liger_kernel.ops import cross_entropy as _lce

        liger_cross_entropy_kernel = _lce.liger_cross_entropy_kernel
        max_fused_size = getattr(_lce, "MAX_FUSED_SIZE", 65536 // 2)
        infer_device_arch = getattr(
            _lce,
            "infer_device_arch",
            lambda: "blackwell" if torch.cuda.get_device_capability()[0] >= 10 else "hopper",
        )
        is_hip = getattr(_lce, "is_hip", lambda: False)

        M, _H = h_valid.shape
        V = weight.shape[0]
        c_max = min(M, max(1, int(chunk_size)))
        h2 = h_valid.contiguous()
        t2 = targets_valid.contiguous()
        logits_buf = torch.empty((c_max, V), device=h2.device, dtype=h2.dtype)
        loss_1d = torch.zeros((c_max,), device=h2.device, dtype=torch.float32)
        dh = torch.empty_like(h2)
        dummy_acc = torch.empty((1,), device=h2.device, dtype=torch.float32)
        dummy_pred = torch.empty((1,), device=h2.device, dtype=torch.int64)

        block_size = min(max_fused_size, triton.next_power_of_2(V))
        if is_hip():
            ce_num_warps = 16
        else:
            is_bw = infer_device_arch().startswith("blackwell")
            ce_num_warps = 8 if (logits_buf.element_size() == 2 and is_bw) else 32

        has_softcap = softcap is not None
        sc_val = float(softcap) if has_softcap else 0.0
        total_loss = torch.zeros((), device=h2.device, dtype=torch.float32)

        for s in range(0, M, c_max):
            e = min(s + c_max, M)
            c_len = e - s
            lc = logits_buf[:c_len]
            tc = t2[s:e]
            loss_1d[:c_len].zero_()
            torch.mm(h2[s:e], weight.T, out=lc)
            liger_cross_entropy_kernel[(c_len,)](
                X_ptr=lc,
                X_stride=lc.stride(-2),
                Y_ptr=tc,
                Y_stride=tc.stride(-1),
                weight_ptr=None,
                loss_ptr=loss_1d,
                z_loss_ptr=None,
                loss_stride=1,
                token_accuracy_ptr=dummy_acc,
                token_accuracy_stride=0,
                predicted_tokens_ptr=dummy_pred,
                predicted_tokens_stride=0,
                n_cols=V,
                n_non_ignore=c_len,
                sum_non_ignore_weight=c_len,
                ignore_index=ignore_index,
                weight_sum=0.0,
                lse_square_scale=0.0,
                label_smoothing=0.0,
                reduction="sum",
                softcap=sc_val,
                RETURN_Z_LOSS=False,
                RETURN_TOKEN_ACCURACY=False,
                RETURN_PREDICTED_TOKENS=False,
                BLOCK_SIZE=block_size,
                HAS_WEIGHT=False,
                HAS_SOFTCAPPING=has_softcap,
                HAS_GRADIENTS=True,
                num_warps=ce_num_warps,
            )
            total_loss = total_loss + loss_1d[:c_len].sum()
            torch.mm(lc, weight, out=dh[s:e])

        del logits_buf, loss_1d
        ctx.save_for_backward(dh)
        return total_loss

    @staticmethod
    def backward(ctx, grad_loss):
        (dh,) = ctx.saved_tensors
        return dh * grad_loss.to(dh.dtype), None, None, None, None, None


def _fast_muse_frozen_head_ce_sum(head, transform, flat_hidden, flat_targets, frozen_head: bool, return_token_accuracy: bool):
    if not (
        frozen_head
        and not return_token_accuracy
        and flat_hidden.is_cuda
        and getattr(head, "bias", None) is None
        and transform.vocab_size is None
        and _env_flag("HALO_MUSE_FAST_CE", True)
    ):
        return None
    M = int(flat_hidden.shape[0])
    if M == 0:
        return None
    V = int(head.weight.shape[0])
    elem_b = flat_hidden.element_size()
    override = os.environ.get("HALO_MUSE_FAST_CE_CHUNK")
    if override is not None and override.strip() != "":
        chunk = max(1, int(override.strip()))
    else:
        dev = flat_hidden.device
        total_mem = torch.cuda.get_device_properties(dev).total_memory
        free_bytes = max(0, total_mem - torch.cuda.memory_allocated(dev))
        # Adaptive budget: 4096 rows (~1.54 GiB @ V=202k bf16) when >=3.2 GiB free,
        # 2048 rows (~0.77 GiB) when >=1.8 GiB free, else 1024 rows (~0.39 GiB).
        if M >= 4096 and free_bytes >= int(3.2 * (1024**3)) and 4096 * V * elem_b <= free_bytes // 2:
            chunk = 4096
        elif M >= 2048 and free_bytes >= int(1.8 * (1024**3)) and 2048 * V * elem_b <= free_bytes // 2:
            chunk = 2048
        else:
            chunk = 1024
    valid_mask = flat_targets != LABEL_IGNORE_INDEX
    valid_idx = valid_mask.nonzero(as_tuple=True)[0]
    m_valid = int(valid_idx.numel())
    if m_valid == 0:
        return flat_hidden.sum().float() * 0.0, None
    if m_valid == M:
        h_use = flat_hidden
        t_use = flat_targets
    else:
        h_use = flat_hidden.index_select(0, valid_idx)
        t_use = flat_targets.index_select(0, valid_idx)
    fused_hidden = transform.scale_hidden(h_use)
    if transform.logit_scale is not None:
        fused_hidden = fused_hidden * transform.logit_scale
    loss_sum = _ChunkedFrozenHeadCESumFn.apply(
        fused_hidden, head.weight.detach(), t_use, transform.softcap, LABEL_IGNORE_INDEX, min(m_valid, chunk)
    )
    return loss_sum, None


def _autocast_matches(x: torch.Tensor) -> bool:
    return x.is_cuda and torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") == x.dtype


def _packed_gu_swiglu_ckpt_fn(x: torch.Tensor, packed_gu: torch.Tensor) -> torch.Tensor:
    return fused_packed_silu_mul(F.linear(x, packed_gu))


def _apply_dynamic_selective_gc(model: nn.Module, batch_size: int, seq_len: int, device: torch.device) -> None:
    """Three-band intra-layer selective gradient checkpointing on text decoder layers:
      - Band 0 ``[0, n_full_gc)``: full-layer checkpointing (minimum VRAM)
      - Band 1 ``[n_full_gc, L - n_nogc)``: Attention + Norms + down_proj UNCHECKPOINTED,
        only plain-frozen ``packed_gu_swiglu`` checkpointed (~42% less VRAM, ~65% less replay)
      - Band 2 ``[L - n_nogc, L)``: fully uncheckpointed (zero replay, freed first in backward)
    Cached once per ``n_tokens`` with zero per-step CUDA syncs and zero redundant flag rewrites."""
    if not (_env_flag("HALO_MUSE_SELECTIVE_GC", True) and device.type == "cuda"):
        return
    lm = getattr(model, "language_model", None)
    layers = getattr(lm, "layers", None) if lm is not None else None
    if not layers:
        return

    orig_gc = getattr(model, "_halo_orig_layer_gc", None)
    if orig_gc is None:
        cur = [bool(getattr(l, "gradient_checkpointing", False)) for l in layers]
        if not any(cur):
            return
        orig_gc = cur
        model._halo_orig_layer_gc = orig_gc

    n_tokens = int(batch_size * seq_len)
    shape_key = (int(batch_size), int(seq_len))
    is_train = bool(model.training and torch.is_grad_enabled())
    state_key = (shape_key, is_train)
    if getattr(model, "_halo_sel_gc_last_applied", None) == state_key:
        return

    if not is_train:
        for l, flag in zip(layers, orig_gc):
            l.gradient_checkpointing = flag
            l._halo_attn_only_gc = False
            mlp = getattr(l, "mlp", None)
            if mlp is not None:
                mlp._halo_mlp_gu_ckpt = False
        model._halo_sel_gc_last_applied = state_key
        return

    cache: dict[tuple[int, int], tuple[int, int, int, int]] = getattr(model, "_halo_sel_gc_cache_v6", None)
    if cache is None:
        cache = {}
        model._halo_sel_gc_cache_v6 = cache

    plan = cache.get(shape_key)
    if plan is None:
        L = len(layers)
        override = os.environ.get("HALO_MUSE_UNCKPT_LAYERS")
        if override is not None and override.strip() != "":
            n_nogc = max(0, min(L, int(override.strip())))
            plan = (L - n_nogc, 0, 0, n_nogc)
        else:
            total_bytes = torch.cuda.get_device_properties(device).total_memory
            base_alloc = torch.cuda.memory_allocated(device)
            safety_gib = float(os.environ.get("HALO_MUSE_GC_SAFETY_GIB", "3.6"))
            safety_bytes = int(safety_gib * (1024**3))
            cfg = lm.config
            H = int(getattr(cfg, "hidden_size", 6656))
            I = int(getattr(cfg, "intermediate_size", 19968))
            head_dim = int(getattr(cfg, "head_dim", H // max(1, int(getattr(cfg, "num_attention_heads", 32)))))
            Dq = int(getattr(cfg, "num_attention_heads", 32)) * head_dim
            Dkv = int(getattr(cfg, "num_key_value_heads", 2)) * head_dim

            # Exact SM120 52-layer saved_tensors_hooks inventory:
            #   baseline_act = (L + 7)*H bf16 + long_ctx SDPA workspace
            #   ATTN_GC + GU_REPLAY (_FrozenPackedMLPReplayFn): 2.0*H bf16 (~208 MiB @ 8k, ~33 ms/GiB)
            #   ATTN_GC + MLP_LIVE (packed gate_up saved):      1.0*H + 2.0*I bf16 (exact 728.0 MiB @ 8k, ~23 ms/GiB)
            #   NO_GC extra over ATTN_GC+MLP_LIVE:              2.5*H + 4.0*Dq + 2.2*Dkv bf16 (calibrated to 4k b1 peak)
            long_ctx_extra = int(max(0, seq_len - 8192) * batch_size * 2 * 64)
            baseline_act_bytes = int(n_tokens * 2 * (L + 7) * H) + long_ctx_extra
            avail = max(0, total_bytes - base_alloc - baseline_act_bytes - safety_bytes)

            first_mlp = getattr(layers[0], "mlp", None)
            mlp_frozen = (
                first_mlp is not None
                and _is_plain_frozen_linear(getattr(first_mlp, "gate_proj", None))
                and _is_plain_frozen_linear(getattr(first_mlp, "up_proj", None))
                and _is_plain_frozen_linear(getattr(first_mlp, "down_proj", None))
            )
            use_attn_gc = _env_flag("HALO_MUSE_ATTN_GC", True) and mlp_frozen
            use_gu_replay = _env_flag("HALO_MUSE_GU_REPLAY", True) and use_attn_gc
            use_mid_gc = _env_flag("HALO_MUSE_MID_GC", False) and mlp_frozen and not use_attn_gc
            if use_attn_gc:
                gu_scale = float(os.environ.get("HALO_MUSE_GUREPLAY_SCALE", "1.06"))
                attngc_scale = float(os.environ.get("HALO_MUSE_ATTNGC_SCALE", "1.06"))
                nogc_scale = float(os.environ.get("HALO_MUSE_NOGC_SCALE", "1.15"))
                per_gu_bytes = int(gu_scale * n_tokens * 2 * (2.0 * H))
                per_attngc_bytes = int(attngc_scale * n_tokens * 2 * (1.0 * H + 2.0 * I))
                per_nogc_extra = int(nogc_scale * n_tokens * 2 * (2.5 * H + 4.0 * Dq + 2.2 * Dkv))
                if use_gu_replay:
                    # Reserve excess transient replay peak (recomputed gate_up + d_gate_up = 4*I bf16) above safety_bytes:
                    # 0 GiB for N<=8192 (zero slowdown on 1k-8k), 0.44 GiB @ 16k, 2.88 GiB @ 32k (eliminates 32k OOM!).
                    gu_ws = max(0, int(n_tokens * 2 * (4.0 * I)) - int(2.0 * (1024**3)))
                    avail_gu = max(0, avail - gu_ws)
                    if avail_gu >= per_gu_bytes:
                        n_active = min(L, avail_gu // max(1, per_gu_bytes))
                        rem1 = max(0, avail_gu - n_active * per_gu_bytes)
                        delta_mlp_live = max(1, per_attngc_bytes - per_gu_bytes)
                        n_mlp_live = min(n_active, rem1 // delta_mlp_live)
                        rem2 = max(0, rem1 - n_mlp_live * delta_mlp_live)
                        n_nogc = min(n_mlp_live, rem2 // max(1, per_nogc_extra))
                        n_attn_gc = n_mlp_live - n_nogc
                        n_gu_band = n_active - n_mlp_live
                        n_full_gc = L - n_active
                        if n_gu_band == 0:
                            # No layer needs GU_REPLAY -> reclaim gu_ws for MLP_LIVE/NO_GC!
                            n_active = min(L, avail // max(1, per_attngc_bytes))
                            rem = max(0, avail - n_active * per_attngc_bytes)
                            n_nogc = min(n_active, rem // max(1, per_nogc_extra))
                            n_attn_gc = n_active - n_nogc
                            n_full_gc = L - n_active
                        plan = (n_full_gc, n_gu_band, n_attn_gc, n_nogc)
                    else:
                        # Tight ultra-long context: fall back cleanly to 3-band ATTN_GC+MLP_LIVE / FULL_GC
                        n_active = min(L, avail // max(1, per_attngc_bytes))
                        rem = max(0, avail - n_active * per_attngc_bytes)
                        n_nogc = min(n_active, rem // max(1, per_nogc_extra))
                        n_attn_gc = n_active - n_nogc
                        n_full_gc = L - n_active
                        plan = (n_full_gc, 0, n_attn_gc, n_nogc)
                else:
                    n_active = min(L, avail // max(1, per_attngc_bytes))
                    rem = max(0, avail - n_active * per_attngc_bytes)
                    n_nogc = min(n_active, rem // max(1, per_nogc_extra))
                    n_attn_gc = n_active - n_nogc
                    n_full_gc = L - n_active
                    plan = (n_full_gc, 0, n_attn_gc, n_nogc)
            elif use_mid_gc:
                per_mid_bytes = int(1.05 * n_tokens * 2 * (4.0 * H + 3.8 * Dq + 2.0 * Dkv + 0.5 * I))
                per_nogc_extra = int(1.05 * n_tokens * 2 * (2.0 * I))
                n_mid_plus_nogc = min(L, avail // max(1, per_mid_bytes))
                rem = max(0, avail - n_mid_plus_nogc * per_mid_bytes)
                n_nogc = min(n_mid_plus_nogc, rem // max(1, per_nogc_extra))
                n_mid = n_mid_plus_nogc - n_nogc
                n_full_gc = L - n_mid_plus_nogc
                plan = (n_full_gc, n_mid, 0, n_nogc)
            else:
                # Without FP32 x_lora & o_x pinning, per-layer nogc drops by ~2*H + 2*Dq bf16-equiv!
                per_full_bytes = int(1.04 * n_tokens * 2 * (4.0 * H + 3.6 * Dq + 2.0 * Dkv + 2.2 * I))
                n_nogc = min(L, avail // max(1, per_full_bytes))
                plan = (L - n_nogc, 0, 0, n_nogc)

        cache[shape_key] = plan
        logger.info(
            "opt-meta v6 selective GC: shape=(%d,%d) n_tokens=%d -> full_gc=%d mid_gu=%d attn_gc=%d nogc=%d / %d (avail=%.2f GiB)",
            batch_size,
            seq_len,
            n_tokens,
            plan[0],
            plan[1],
            plan[2],
            plan[3],
            L,
            avail / (1024**3) if "avail" in locals() else 0.0,
        )

    n_full_gc, n_mid, n_attn_gc, n_nogc = plan
    mid_end = n_full_gc + n_mid
    attn_end = mid_end + n_attn_gc
    for idx, (l, flag) in enumerate(zip(layers, orig_gc)):
        mlp = getattr(l, "mlp", None)
        if idx < n_full_gc:
            l.gradient_checkpointing = flag
            l._halo_attn_only_gc = False
            if mlp is not None:
                mlp._halo_mlp_gu_ckpt = False
        elif idx < mid_end:
            l.gradient_checkpointing = False
            l._halo_attn_only_gc = True
            if mlp is not None:
                mlp._halo_mlp_gu_ckpt = True
        elif idx < attn_end:
            l.gradient_checkpointing = False
            l._halo_attn_only_gc = True
            if mlp is not None:
                mlp._halo_mlp_gu_ckpt = False
        else:
            l.gradient_checkpointing = False
            l._halo_attn_only_gc = False
            if mlp is not None:
                mlp._halo_mlp_gu_ckpt = False
        attn = getattr(l, "self_attn", None)
        if attn is not None:
            attn._halo_skip_gate_clone = bool(l.gradient_checkpointing or l._halo_attn_only_gc)
    model._halo_sel_gc_last_applied = state_key


def _muse_rmsnorm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    if not muse_glimmer_fused_enabled() or not hidden_states.is_cuda:
        return UPSTREAM_MUSE_RMSNORM_FORWARD(self, hidden_states)
    weight = self.weight.float() if getattr(self, "with_scale", False) and getattr(self, "weight", None) is not None else None
    normed = torch.nn.functional.rms_norm(hidden_states.float(), (hidden_states.shape[-1],), weight, self.eps)
    return normed.to(hidden_states.dtype)


def _muse_centered_rmsnorm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    if not muse_glimmer_fused_enabled() or not hidden_states.is_cuda:
        return UPSTREAM_MUSE_CENTERED_RMSNORM_FORWARD(self, hidden_states)
    eps = float(getattr(self, "eps", getattr(self, "variance_epsilon", 1e-6)))
    return fused_centered_rmsnorm(hidden_states, self.weight, eps)


def _is_silu_mlp_eligible(mlp: nn.Module) -> bool:
    if type(mlp).__name__ == "LigerSwiGLUMLP":
        return True
    cfg = getattr(mlp, "config", None)
    return getattr(cfg, "hidden_activation", None) == "silu"


def _muse_text_mlp_forward(self, x: torch.Tensor) -> torch.Tensor:
    if (
        not muse_glimmer_fused_enabled()
        or not x.is_cuda
        or not _is_silu_mlp_eligible(self)
    ):
        return UPSTREAM_MUSE_MLP_FORWARD(self, x) if type(self).__name__ != "LigerSwiGLUMLP" else self(x)
    packed_gu = _get_or_pack_mlp_weight(self)
    if packed_gu is not None:
        if (
            getattr(self, "_halo_mlp_gu_ckpt", False)
            and self.training
            and torch.is_grad_enabled()
            and _is_plain_frozen_linear(getattr(self, "down_proj", None))
        ):
            return fused_frozen_packed_mlp_replay(x, packed_gu, self.down_proj.weight)
        return self.down_proj(fused_packed_silu_mul(F.linear(x, packed_gu)))
    return self.down_proj(fused_silu_mul(self.gate_proj(x), self.up_proj(x)))


def _safe_image_hidden_states(self):
    if self.image_outputs is None:
        return None
    return self.image_outputs.pooler_output


def _extract_centered_norm_params(norm_module) -> tuple[torch.Tensor, float] | None:
    weight = getattr(norm_module, "weight", None)
    if weight is None:
        return None
    eps = getattr(norm_module, "eps", getattr(norm_module, "variance_epsilon", None))
    if eps is None:
        return None
    return weight, float(eps)


@takes_legacy_cache_names
def _muse_text_attention_forward(
    self,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
    attention_mask: torch.Tensor | None = None,
    cache=None,
    **kwargs,
):
    if not muse_glimmer_fused_enabled():
        return UPSTREAM_MUSE_ATTN_FORWARD(
            self,
            hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            cache=cache,
            **kwargs,
        )

    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)

    packed = _get_or_pack_qkvg_weight(self) if hidden_states.is_cuda else None
    if packed is not None:
        w_qkvg, (dq, dk, dv, dg), lora_info = packed
        qkvg = F.linear(hidden_states, w_qkvg)
        q_b, k_b, v_b, gate = qkvg.split((dq, dk, dv, dg), dim=-1)
        if lora_info is not None:
            if not getattr(self, "_halo_skip_gate_clone", False):
                gate = gate.clone(memory_format=torch.contiguous_format)
            a_q, b_q, s_q, a_k, b_k, s_k, a_v, b_v, s_v = lora_info
            if hidden_states.dtype == a_q.weight.dtype or _autocast_matches(hidden_states):
                w_a = torch.cat((a_q.weight, a_k.weight, a_v.weight), dim=0)
                rq, rk, rv = a_q.weight.shape[0], a_k.weight.shape[0], a_v.weight.shape[0]
                ha_q, ha_k, ha_v = F.linear(hidden_states, w_a).split((rq, rk, rv), dim=-1)
                dq_l = F.linear(ha_q * s_q, b_q.weight)
                dk_l = F.linear(ha_k * s_k, b_k.weight)
                dv_l = F.linear(ha_v * s_v, b_v.weight)
                if dq_l.dtype != q_b.dtype:
                    dq_l = dq_l.to(q_b.dtype)
                    dk_l = dk_l.to(k_b.dtype)
                    dv_l = dv_l.to(v_b.dtype)
            elif _env_flag("HALO_MUSE_BF16_LORA", False):
                dq_l, dk_l, dv_l = _BF16WeightCastQKVLoRAFn.apply(
                    hidden_states, a_q.weight, a_k.weight, a_v.weight, b_q.weight, b_k.weight, b_v.weight, s_q, s_k, s_v
                )
            else:
                dq_l, dk_l, dv_l = _BF16SavedQKVLoRAFn.apply(
                    hidden_states, a_q.weight, a_k.weight, a_v.weight, b_q.weight, b_k.weight, b_v.weight, s_q, s_k, s_v
                )
            q_in = (q_b + dq_l).view(hidden_shape)
            k_in = (k_b + dk_l).view(hidden_shape)
            value_states = (v_b + dv_l).view(hidden_shape).transpose(1, 2)
        else:
            q_in = q_b.view(hidden_shape)
            k_in = k_b.view(hidden_shape)
            value_states = v_b.view(hidden_shape).transpose(1, 2)
    else:
        q_in = self.q_proj(hidden_states).view(hidden_shape)
        k_in = self.k_proj(hidden_states).view(hidden_shape)
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        gate = None

    cos, sin = position_embeddings if position_embeddings is not None else (None, None)
    eps = float(getattr(self.qk_norm, "eps", getattr(self.qk_norm, "variance_epsilon", self.config.rms_norm_eps)))
    query_states, key_states = fused_muse_qk_norm_rope(q_in, k_in, cos, sin, self.qk_scale_factor, eps)

    if cache is not None:
        key_states, value_states = cache.update(key_states, value_states, self.layer_idx, kwargs=kwargs)

    attention_interface: Callable = ALL_ATTENTION_FUNCTIONS.get_interface(
        self.config._attn_implementation, muse_modeling.eager_attention_forward
    )
    attn_output, attn_weights = attention_interface(
        self,
        query_states,
        key_states,
        value_states,
        attention_mask,
        dropout=self.attention_dropout if self.training else 0.0,
        scaling=self.scaling,
        sliding_window=self.sliding_window,
        **kwargs,
    )

    if gate is None:
        gate = self.gate_proj(hidden_states)
    attn_output = fused_attn_gate_mul_sigmoid(attn_output, gate)
    o_lora = _extract_vanilla_lora(self.o_proj) if attn_output.is_cuda else None
    if o_lora is not None:
        o_base, o_a, o_b, o_s = o_lora
        if _env_flag("HALO_MUSE_BF16_LORA", False):
            attn_output = _FusedContigOWithLoRAFn.apply(attn_output, o_base.weight, o_a.weight, o_b.weight, o_s)
        else:
            if attn_output.dtype == o_a.weight.dtype or _autocast_matches(attn_output):
                do_l = F.linear(F.linear(attn_output, o_a.weight) * o_s, o_b.weight)
            else:
                do_l = _BF16SavedOLoRAFn.apply(attn_output, o_a.weight, o_b.weight, o_s)
            o_out = F.linear(attn_output, o_base.weight)
            if do_l.dtype != o_out.dtype:
                do_l = do_l.to(o_out.dtype)
            attn_output = o_out + do_l
    else:
        attn_output = self.o_proj(attn_output)
    return attn_output, attn_weights


@takes_legacy_cache_names
def _muse_decoder_layer_forward(
    self,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.LongTensor | None = None,
    cache=None,
    **kwargs,
) -> torch.Tensor:
    if not muse_glimmer_fused_enabled():
        return UPSTREAM_MUSE_LAYER_FORWARD(
            self,
            hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            **kwargs,
        )

    p_attn = _extract_centered_norm_params(self.post_attention_layernorm)
    p_pre_ff = _extract_centered_norm_params(self.pre_feedforward_layernorm)
    if getattr(self, "_halo_attn_only_gc", False) and self.training and torch.is_grad_enabled() and cache is None:
        def _attn_ckpt_fn(h_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            h_norm = self.input_layernorm(h_in)
            h_out, _ = self.self_attn(
                hidden_states=h_norm,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=None,
                **kwargs,
            )
            if p_attn is not None and p_pre_ff is not None:
                return fused_centered_rmsnorm_res_add_centered_rmsnorm(
                    h_out, h_in, p_attn[0], p_attn[1], p_pre_ff[0], p_pre_ff[1]
                )
            res = h_in + self.post_attention_layernorm(h_out)
            return res, self.pre_feedforward_layernorm(res)

        residual, hidden_states = torch.utils.checkpoint.checkpoint(
            _attn_ckpt_fn, hidden_states, use_reentrant=False, preserve_rng_state=False
        )
    else:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states, _ = self.self_attn(
            hidden_states=hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            **kwargs,
        )
        if p_attn is not None and p_pre_ff is not None:
            residual, hidden_states = fused_centered_rmsnorm_res_add_centered_rmsnorm(
                hidden_states, residual, p_attn[0], p_attn[1], p_pre_ff[0], p_pre_ff[1]
            )
        else:
            hidden_states = residual + self.post_attention_layernorm(hidden_states)
            residual = hidden_states
            hidden_states = self.pre_feedforward_layernorm(hidden_states)

    mlp = self.mlp
    if (
        hidden_states.is_cuda
        and _is_silu_mlp_eligible(mlp)
        and not getattr(mlp, "_forward_hooks", None)
        and not getattr(mlp, "_forward_pre_hooks", None)
        and not getattr(mlp, "_backward_hooks", None)
        and not getattr(mlp, "_backward_pre_hooks", None)
    ):
        hidden_states = _muse_text_mlp_forward(mlp, hidden_states)
    else:
        hidden_states = mlp(hidden_states)

    p_post_ff = _extract_centered_norm_params(self.post_feedforward_layernorm)
    if p_post_ff is not None:
        hidden_states = fused_centered_rmsnorm_res_add(hidden_states, residual, p_post_ff[0], p_post_ff[1])
    else:
        hidden_states = residual + self.post_feedforward_layernorm(hidden_states)
    return hidden_states


@functools.wraps(UPSTREAM_MUSE_MODEL_FORWARD)
def _muse_model_forward(
    self,
    input_ids: torch.LongTensor | None = None,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.LongTensor | None = None,
    cache=None,
    inputs_embeds: torch.Tensor | None = None,
    use_cache: bool | None = None,
    pixel_values: torch.Tensor | None = None,
    image_grid_thw: torch.LongTensor | None = None,
    pixel_values_videos: torch.Tensor | None = None,
    video_grid_thw: torch.LongTensor | None = None,
    mm_encoder_outputs=None,
    **kwargs,
):
    is_text_only = pixel_values is None and pixel_values_videos is None and mm_encoder_outputs is None
    if muse_glimmer_fused_enabled() and self.training:
        _maybe_offload_frozen_vision_towers(self, is_text_only=is_text_only)

    # Replace upstream input_ids.clone() + boolean-mask in-place write (which triggers a CUDA nonzero sync)
    # with sync-free torch.where before delegating the rest of the multimodal forward.
    if inputs_embeds is None and input_ids is not None and is_text_only:
        if muse_glimmer_fused_enabled():
            _apply_dynamic_selective_gc(self, int(input_ids.shape[0]), int(input_ids.shape[1]), input_ids.device)
        multimodal_mask = (input_ids == self.config.image_token_id) | (input_ids == self.config.video_token_id)
        safe_ids = torch.where(multimodal_mask, 0, input_ids)
        inputs_embeds = self.get_input_embeddings()(safe_ids)
        outputs = self.language_model(
            input_ids=None,
            position_ids=position_ids,
            attention_mask=attention_mask,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **kwargs,
        )
        return muse_modeling.MuseGlimmerModelOutputWithPast(**outputs, image_outputs=None, video_outputs=None)

    if muse_glimmer_fused_enabled() and inputs_embeds is not None:
        _apply_dynamic_selective_gc(self, int(inputs_embeds.shape[0]), int(inputs_embeds.shape[1]), inputs_embeds.device)

    return UPSTREAM_MUSE_MODEL_FORWARD(
        self,
        input_ids=input_ids,
        attention_mask=attention_mask,
        position_ids=position_ids,
        cache=cache,
        inputs_embeds=inputs_embeds,
        use_cache=use_cache,
        pixel_values=pixel_values,
        image_grid_thw=image_grid_thw,
        pixel_values_videos=pixel_values_videos,
        video_grid_thw=video_grid_thw,
        mm_encoder_outputs=mm_encoder_outputs,
        **kwargs,
    )


def _can_use_fused_muse_head(
    model: nn.Module,
    labels: torch.Tensor | None,
    shift_labels: torch.Tensor | None,
    logits_to_keep: int | torch.Tensor,
) -> bool:
    if not (muse_glimmer_fused_enabled() and model.training):
        return False
    if labels is None and shift_labels is None:
        return False
    if not (isinstance(logits_to_keep, int) and logits_to_keep == 0):
        return False
    head = getattr(model, "lm_head", None)
    if not isinstance(head, nn.Linear) or type(head).forward is not nn.Linear.forward or not head.weight.is_cuda:
        return False
    cached = getattr(model, "_halo_head_unwrapped_cache", None)
    hid = id(head)
    if cached is not None and cached[0] == hid:
        return cached[1]
    ok = not any(getattr(m, "base_layer", None) is head for m in model.modules())
    model._halo_head_unwrapped_cache = (hid, ok)
    return ok


@functools.wraps(UPSTREAM_MUSE_CAUSAL_FORWARD)
def _muse_causal_forward(
    self,
    input_ids=None,
    pixel_values=None,
    image_grid_thw=None,
    pixel_values_videos=None,
    video_grid_thw=None,
    attention_mask=None,
    position_ids=None,
    cache=None,
    inputs_embeds=None,
    labels=None,
    use_cache=None,
    logits_to_keep=0,
    mm_encoder_outputs=None,
    **kwargs,
):
    shift_labels = kwargs.get("shift_labels")
    if not _can_use_fused_muse_head(self, labels, shift_labels, logits_to_keep):
        return UPSTREAM_MUSE_CAUSAL_FORWARD(
            self,
            input_ids=input_ids,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            pixel_values_videos=pixel_values_videos,
            video_grid_thw=video_grid_thw,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            labels=labels,
            use_cache=use_cache,
            logits_to_keep=logits_to_keep,
            mm_encoder_outputs=mm_encoder_outputs,
            **kwargs,
        )

    num_items_in_batch = kwargs.pop("num_items_in_batch", None)
    return_token_accuracy = kwargs.pop("return_token_accuracy", False)
    kwargs.pop("shift_labels", None)

    outputs = self.model(
        input_ids=input_ids,
        pixel_values=pixel_values,
        image_grid_thw=image_grid_thw,
        pixel_values_videos=pixel_values_videos,
        video_grid_thw=video_grid_thw,
        attention_mask=attention_mask,
        position_ids=position_ids,
        cache=cache,
        inputs_embeds=inputs_embeds,
        use_cache=use_cache,
        mm_encoder_outputs=mm_encoder_outputs,
        **kwargs,
    )

    hidden_states = outputs.last_hidden_state
    if shift_labels is None:
        flat_hidden = hidden_states[:, :-1, :].reshape(-1, hidden_states.shape[-1])
        flat_targets = labels[:, 1:].reshape(-1)
    else:
        flat_hidden = hidden_states.reshape(-1, hidden_states.shape[-1])
        flat_targets = shift_labels.reshape(-1)

    transform = resolve_head_transform_spec(type(self)).transform(self.config)
    frozen_head = not self.lm_head.weight.requires_grad and (
        self.lm_head.bias is None or not self.lm_head.bias.requires_grad
    )
    fast_res = _fast_muse_frozen_head_ce_sum(
        self.lm_head,
        transform,
        flat_hidden,
        flat_targets,
        frozen_head=frozen_head,
        return_token_accuracy=bool(return_token_accuracy),
    )
    if fast_res is not None:
        loss_sum, predicted_tokens = fast_res
    else:
        loss_sum, predicted_tokens = fused_head_ce_sum(
            self.lm_head,
            transform,
            flat_hidden,
            flat_targets,
            frozen_head=frozen_head,
            return_predicted_tokens=bool(return_token_accuracy),
        )
    if num_items_in_batch is not None:
        denom = (
            num_items_in_batch.to(loss_sum.device) if isinstance(num_items_in_batch, torch.Tensor) else num_items_in_batch
        )
        loss = loss_sum / denom
    else:
        valid = (flat_targets != LABEL_IGNORE_INDEX).sum().clamp(min=1)
        loss = loss_sum / valid

    out = muse_modeling.MuseGlimmerCausalLMOutputWithPast(
        loss=loss,
        logits=None,
        cache=outputs.cache,
        hidden_states=outputs.hidden_states,
        attentions=outputs.attentions,
        image_outputs=outputs.image_outputs,
        video_outputs=outputs.video_outputs,
    )
    if return_token_accuracy:
        valid_mask = flat_targets != LABEL_IGNORE_INDEX
        valid_count = valid_mask.sum().clamp(min=1)
        out.token_accuracy = ((predicted_tokens == flat_targets) & valid_mask).sum().float() / valid_count
    return out


def apply_muse_glimmer_patches() -> None:
    """Install Halo Muse Glimmer compatibility fixes and fused Triton kernels (idempotent)."""
    global _PATCHED
    if _PATCHED:
        return

    verify_upstream_parameters(
        UPSTREAM_MUSE_ATTN_FORWARD,
        ("self", "hidden_states", "position_embeddings", "attention_mask", "cache", "kwargs"),
        "halo.models.families.muse_glimmer._muse_text_attention_forward",
    )
    verify_upstream_parameters(
        UPSTREAM_MUSE_LAYER_FORWARD,
        ("self", "hidden_states", "position_embeddings", "attention_mask", "position_ids", "cache", "kwargs"),
        "halo.models.families.muse_glimmer._muse_decoder_layer_forward",
    )

    muse_modeling.MuseGlimmerModelOutputWithPast.image_hidden_states = property(_safe_image_hidden_states)
    muse_modeling.MuseGlimmerCausalLMOutputWithPast.image_hidden_states = property(_safe_image_hidden_states)
    muse_modeling.MuseGlimmerRMSNorm.forward = _muse_rmsnorm_forward
    muse_modeling.MuseGlimmerTextCenteredRMSNorm.forward = _muse_centered_rmsnorm_forward
    muse_modeling.MuseGlimmerTextMLP.forward = _muse_text_mlp_forward
    muse_modeling.MuseGlimmerModel.forward = _muse_model_forward
    muse_modeling.MuseGlimmerForConditionalGeneration.forward = _muse_causal_forward
    muse_modeling.MuseGlimmerTextAttention.forward = _muse_text_attention_forward
    patch_layer_forward(muse_modeling.MuseGlimmerTextDecoderLayer, _muse_decoder_layer_forward)
    _PATCHED = True
