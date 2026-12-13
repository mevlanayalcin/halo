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
import triton
from liger_kernel.ops import cross_entropy as _liger_ce
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from halo.env import env_flag, env_float, env_int
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.kernels.muse_glimmer_fused import (
    fused_attn_gate_mul_sigmoid,
    fused_centered_rmsnorm,
    fused_centered_rmsnorm_res_add,
    fused_centered_rmsnorm_res_add_centered_rmsnorm,
    fused_frozen_packed_mlp_replay,
    fused_muse_qk_norm_rope,
    fused_packed_silu_mul,
    fused_silu_mul,
    muse_glimmer_fused_enabled,
)
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.head_transform import resolve_head_transform_spec as resolve_head_transform_spec
from halo.model_loading.liger.cross_entropy import fused_head_ce_sum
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
    return env_flag(name, default=default)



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
    dp_p = 0.0
    if dropout_map is not None and act in dropout_map:
        dp = dropout_map[act]
        if isinstance(dp, nn.Dropout):
            dp_p = float(getattr(dp, "p", 0.0))
        elif not isinstance(dp, nn.Identity):
            return None
    la._halo_dp_p = dp_p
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
        and (cached.data_ptr() == bq.weight.data_ptr() or getattr(cached, "_halo_sm120_fp8_pack", None) is not None)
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
        for b, w in zip(bases, widths, strict=True):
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
    sub_names = ("vision_tower", "vision_model", "multi_modal_projector", "visual", "vision_adapter", "vision_projection")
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




class _ChunkedFrozenHeadCESumFn(torch.autograd.Function):
    """SM120 FP8 chunked frozen LM-head CE with zero-alloc tail reuse & free_bf16=True."""

    @staticmethod
    def forward(ctx, h_valid, weight, targets_valid, softcap, ignore_index, chunk_size):
        liger_cross_entropy_kernel = _liger_ce.liger_cross_entropy_kernel
        MAX_FUSED_SIZE = getattr(_liger_ce, "MAX_FUSED_SIZE", 65536 // 2)
        infer_device_arch = getattr(
            _liger_ce,
            "infer_device_arch",
            lambda: "blackwell" if torch.cuda.get_device_capability()[0] >= 10 else "hopper",
        )
        is_hip = getattr(_liger_ce, "is_hip", lambda: False)

        M, H = h_valid.shape
        _pre_pack = getattr(weight, "_halo_sm120_fp8_head_pack", None) or (
            getattr(weight._base, "_halo_sm120_fp8_head_pack", None) if weight._base is not None else None
        )
        V = int(_pre_pack[4]) if (_pre_pack is not None and len(_pre_pack) >= 5) else weight.shape[0]
        c_max = min(M, max(16, ((int(chunk_size) + 15) // 16) * 16)) if M >= 16 else max(1, M)
        h2 = h_valid.contiguous()
        t2 = targets_valid.contiguous()
        w2 = weight
        loss_1d = torch.empty((c_max,), device=h2.device, dtype=torch.float32)
        dh = torch.empty_like(h2)
        dummy_acc = torch.empty((1,), device=h2.device, dtype=torch.float32)
        dummy_pred = torch.empty((1,), device=h2.device, dtype=torch.int64)

        BLOCK_SIZE = min(MAX_FUSED_SIZE, triton.next_power_of_2(V))
        if is_hip():
            ce_num_warps = 16
        else:
            is_bw = infer_device_arch().startswith("blackwell")
            ce_num_warps = 8 if (h2.element_size() == 2 and is_bw) else 32

        has_softcap = softcap is not None
        sc_val = float(softcap) if has_softcap else 0.0
        total_loss = torch.zeros((), device=h2.device, dtype=torch.float32)

        use_fp8_head = (
            _env_flag("HALO_SM120_FP8_LM_HEAD", True)
            and h2.is_cuda
            and h2.dtype == torch.bfloat16
            and H % 16 == 0
            and torch.cuda.get_device_capability(h2.device)[0] >= 12
        )
        V_pad = ((V + 15) // 16) * 16
        if use_fp8_head:
            from halo.kernels.sm120_fp8_linear import quantize_rowwise_fp8
            cached_h = _pre_pack
            if cached_h is None:
                with torch.no_grad():
                    w_src = w2 if V_pad == V else F.pad(w2, (0, 0, 0, V_pad - V))
                    wf_q, wf_s = quantize_rowwise_fp8(w_src)
                    wb_q, wb_s = quantize_rowwise_fp8(w_src.t().contiguous())
                    cached_h = (wf_q.t(), wf_s.t().contiguous(), wb_q.t(), wb_s.t().contiguous(), V)
                    del w_src
                    if not w2.requires_grad and w2._base is None:
                        w2.untyped_storage().resize_(0)
                setattr(w2, "_halo_sm120_fp8_head_pack", cached_h)
            wf_qt, wf_st, wb_qt, wb_st = cached_h[:4]
            logits_buf = torch.empty((((c_max + 15) // 16) * 16, V_pad), device=h2.device, dtype=h2.dtype)
        else:
            logits_buf = torch.empty((c_max, V), device=h2.device, dtype=h2.dtype)

        for s in range(0, M, c_max):
            e = min(s + c_max, M)
            c_len = e - s
            lc_full = logits_buf[:c_len]
            lc = lc_full[:, :V]
            tc = t2[s:e]
            if use_fp8_head and c_len % 16 == 0:
                hq, hs = quantize_rowwise_fp8(h2[s:e])
                torch._scaled_mm(hq, wf_qt, scale_a=hs, scale_b=wf_st, out_dtype=h2.dtype, out=lc_full)
                if V_pad != V:
                    lc_full[:, V:].zero_()
            elif use_fp8_head:
                pad = (16 - (c_len % 16)) % 16
                hp = F.pad(h2[s:e], (0, 0, 0, pad))
                hq, hs = quantize_rowwise_fp8(hp)
                c_pad = c_len + pad
                if c_pad <= logits_buf.shape[0]:
                    torch._scaled_mm(hq, wf_qt, scale_a=hs, scale_b=wf_st, out_dtype=h2.dtype, out=logits_buf[:c_pad])
                else:
                    lc_full.copy_(torch._scaled_mm(hq, wf_qt, scale_a=hs, scale_b=wf_st, out_dtype=h2.dtype)[:c_len])
                if V_pad != V:
                    lc_full[:, V:].zero_()
            else:
                torch.mm(h2[s:e], w2.t(), out=lc)
            loss_1d[:c_len].zero_()
            liger_cross_entropy_kernel[(c_len,)](
                X_ptr=lc,
                X_stride=lc.stride(-2),
                Y_ptr=tc,
                Y_stride=tc.stride(-1),
                weight_ptr=lc,
                loss_ptr=loss_1d,
                z_loss_ptr=loss_1d,
                loss_stride=loss_1d.stride(-1),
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
                BLOCK_SIZE=BLOCK_SIZE,
                HAS_WEIGHT=False,
                HAS_SOFTCAPPING=has_softcap,
                HAS_GRADIENTS=True,
                num_warps=ce_num_warps,
            )
            total_loss = total_loss + loss_1d[:c_len].sum()
            if use_fp8_head and c_len % 16 == 0:
                if V_pad != V:
                    lc_full[:, V:].zero_()
                dlq, dls = quantize_rowwise_fp8(lc_full)
                torch._scaled_mm(dlq, wb_qt, scale_a=dls, scale_b=wb_st, out_dtype=h2.dtype, out=dh[s:e])
            elif use_fp8_head:
                if V_pad != V:
                    lc_full[:, V:].zero_()
                pad = (16 - (c_len % 16)) % 16
                lp = F.pad(lc_full, (0, 0, 0, pad))
                dlq, dls = quantize_rowwise_fp8(lp)
                dh[s:e].copy_(torch._scaled_mm(dlq, wb_qt, scale_a=dls, scale_b=wb_st, out_dtype=h2.dtype)[:c_len])
            else:
                torch.mm(lc, w2, out=dh[s:e])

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
    override = env_int("HALO_MUSE_FAST_CE_CHUNK", None)
    if override is not None:
        chunk = max(1, override)
    else:
        chunk = 1024
    if torch.cuda.is_current_stream_capturing() or _env_flag("HALO_MUSE_CE_NOSYNC", False):
        h_use = flat_hidden
        t_use = flat_targets
        m_valid = M
    else:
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
        fused_hidden, head.weight, t_use, transform.softcap, LABEL_IGNORE_INDEX, min(m_valid, chunk)
    )
    return loss_sum, None


def _autocast_matches(x: torch.Tensor) -> bool:
    return x.is_cuda and torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") == x.dtype


def _packed_gu_swiglu_ckpt_fn(x: torch.Tensor, packed_gu: torch.Tensor) -> torch.Tensor:
    return fused_packed_silu_mul(F.linear(x, packed_gu))



def _sm120_muse_enabled(device: torch.device) -> bool:
    return (
        device.type == "cuda"
        and torch.cuda.get_device_capability(device)[0] >= 12
        and _env_flag("HALO_MUSE_SM120_LOWP", True)
    )


def _muse_mlp_quant_mode(mlp: nn.Module) -> str:
    mode = os.environ.get("HALO_MUSE_MLP_QUANT", "hybrid").strip().lower()
    if mode not in ("hybrid", "nvfp4", "auto"):
        return "fp8"
    from halo.kernels.sm120_nvfp4_linear import sm120_nvfp4_linear_enabled
    if not sm120_nvfp4_linear_enabled():
        return "fp8"
    bnd = env_int("HALO_MUSE_NVFP4_BOUNDARY_FP8", 0)
    lidx = getattr(mlp, "_halo_layer_idx", None)
    n_layers = getattr(mlp, "_halo_num_layers", None)
    if lidx is not None and n_layers is not None and bnd > 0:
        if lidx < bnd or lidx >= (n_layers - bnd):
            return "fp8"
    return "hybrid" if mode == "auto" else mode


def _muse_gu_use_nvfp4_fwd(mlp: nn.Module) -> bool:
    n_mid = env_int("HALO_MUSE_GU_NVFP4_MID", 0)
    if n_mid <= 0:
        return False
    lidx = getattr(mlp, "_halo_layer_idx", None)
    n_layers = getattr(mlp, "_halo_num_layers", 52)
    if lidx is None:
        return False
    lo = (n_layers - n_mid) // 2
    hi = lo + n_mid
    return lo <= lidx < hi


def _muse_mlp_use_nvfp4(mlp: nn.Module) -> bool:
    return _muse_mlp_quant_mode(mlp) == "nvfp4"


def _muse_attn_use_hybrid(attn: nn.Module) -> bool:
    mode = os.environ.get("HALO_MUSE_ATTN_QUANT", "hybrid").strip().lower()
    if mode != "hybrid":
        return False
    from halo.kernels.sm120_nvfp4_linear import sm120_nvfp4_linear_enabled
    if not sm120_nvfp4_linear_enabled():
        return False
    bnd = env_int("HALO_MUSE_ATTN_BOUNDARY_FP8", 0)
    lidx = getattr(attn, "layer_idx", None)
    n_layers = getattr(attn, "_halo_num_layers", 52)
    if lidx is not None and bnd > 0 and (lidx < bnd or lidx >= n_layers - bnd):
        return False
    return True


def _prepack_muse_sm120_weights(model: nn.Module, lm: nn.Module, layers: list[nn.Module], device: torch.device) -> bool:
    """Pre-pack ALL frozen LM weights into SM120 NVFP4 (MLP) / FP8 (Attn + boundary MLP + lm_head)
    BEFORE Step 1 forward and free BF16 storages -> cuts weights 56 GiB -> ~34 GiB with zero fragmentation!"""
    if not _sm120_muse_enabled(device):
        return False
    if getattr(model, "_halo_sm120_prepacked", False):
        return False
    model._halo_sm120_prepacked = True
    from halo.kernels.sm120_fp8_linear import (
        _get_or_pack_weight,
        pack_paired_fp8_weights,
        quantize_rowwise_fp8,
    )
    from halo.kernels.sm120_nvfp4_linear import (
        get_or_pack_nvfp4_weight,
        pack_paired_nvfp4_weights,
    )
    n_layers = len(layers)
    n_nv4 = 0
    n_fp8 = 0
    with torch.no_grad():
        for lidx, layer in enumerate(layers):
            # 1. Attention: pack [q; k; v; gate] -> FP8 and o_proj -> FP8
            attn = getattr(layer, "self_attn", None)
            if attn is not None:
                packed_qkvg = _get_or_pack_qkvg_weight(attn)
                attn._halo_num_layers = n_layers
                _ahyb = _muse_attn_use_hybrid(attn)
                if packed_qkvg is not None:
                    w_qkvg = packed_qkvg[0]
                    if w_qkvg.dtype == torch.bfloat16 and w_qkvg.shape[0] % 16 == 0 and w_qkvg.shape[1] % 16 == 0:
                        if _ahyb and w_qkvg.shape[0] % 128 == 0 and w_qkvg.shape[1] % 128 == 0:
                            from halo.kernels.sm120_nvfp4_linear import get_or_pack_hybrid_weight
                            get_or_pack_hybrid_weight(w_qkvg, free_bf16=True)
                        else:
                            _get_or_pack_weight(w_qkvg, free_bf16=True)
                        n_fp8 += 1
                o_lora = _extract_vanilla_lora(getattr(attn, "o_proj", None))
                if o_lora is not None:
                    ow = o_lora[0].weight
                    if ow.dtype == torch.bfloat16 and ow.shape[0] % 16 == 0 and ow.shape[1] % 16 == 0:
                        if _ahyb and ow.shape[0] % 128 == 0 and ow.shape[1] % 128 == 0:
                            from halo.kernels.sm120_nvfp4_linear import get_or_pack_hybrid_weight
                            get_or_pack_hybrid_weight(ow, free_bf16=True)
                        else:
                            _get_or_pack_weight(ow, free_bf16=True)
                        n_fp8 += 1
            # 2. MLP: pack [gate; up] + down -> NVFP4 (or FP8 on boundary layers)
            mlp = getattr(layer, "mlp", None)
            if mlp is not None:
                mlp._halo_layer_idx = lidx
                mlp._halo_num_layers = n_layers
                lg = _extract_vanilla_lora(getattr(mlp, "gate_proj", None))
                lu = _extract_vanilla_lora(getattr(mlp, "up_proj", None))
                ld = _extract_vanilla_lora(getattr(mlp, "down_proj", None))
                if lg is not None and lu is not None and ld is not None:
                    wg, wu, wd = lg[0].weight, lu[0].weight, ld[0].weight
                    if (
                        wg.dtype == torch.bfloat16
                        and wg.shape == wu.shape
                        and wg.shape[1] % 128 == 0
                        and wg.shape[0] % 128 == 0
                        and wd.shape[1] % 128 == 0
                        and wd.shape[0] % 128 == 0
                    ):
                        _qm = _muse_mlp_quant_mode(mlp)
                        if _qm == "hybrid":
                            from halo.kernels.sm120_nvfp4_linear import get_or_pack_hybrid_weight, pack_paired_hybrid_weights
                            if _muse_gu_use_nvfp4_fwd(mlp):
                                pack_paired_nvfp4_weights(wg, wu, free_bf16=True)
                            else:
                                pack_paired_hybrid_weights(wg, wu, free_bf16=True)
                            get_or_pack_hybrid_weight(wd, free_bf16=True)
                            n_nv4 += 1
                        elif _qm == "nvfp4":
                            pack_paired_nvfp4_weights(wg, wu, free_bf16=True)
                            get_or_pack_nvfp4_weight(wd, free_bf16=True)
                            n_nv4 += 1
                        else:
                            pack_paired_fp8_weights(wg, wu, free_bf16=True)
                            _get_or_pack_weight(wd, free_bf16=True)
                            n_fp8 += 1
        # 3. Frozen lm_head -> FP8
        head = getattr(model, "lm_head", None) or getattr(lm, "lm_head", None)
        if head is None and hasattr(model, "get_output_embeddings"):
            head = model.get_output_embeddings()
        if head is not None and hasattr(head, "weight") and not head.weight.requires_grad and head.weight.is_cuda:
            hw = head.weight
            if getattr(hw, "_halo_sm120_fp8_head_pack", None) is None and hw.dtype == torch.bfloat16 and hw.shape[1] % 16 == 0:
                V = hw.shape[0]
                Vp = ((V + 15) // 16) * 16
                w_src = hw if Vp == V else F.pad(hw, (0, 0, 0, Vp - V))
                wfq, wfs = quantize_rowwise_fp8(w_src)
                wbq, wbs = quantize_rowwise_fp8(w_src.t().contiguous())
                pack = (wfq.t(), wfs.t().contiguous(), wbq.t(), wbs.t().contiguous(), V)
                del w_src
                if hw._base is None:
                    hw.untyped_storage().resize_(0)
                setattr(hw, "_halo_sm120_fp8_head_pack", pack)
                n_fp8 += 1
    torch.cuda.empty_cache()
    logger.info(
        "opt-meta SM120 pre-pack: %d MLP layers NVFP4, %d modules FP8 | allocated=%.2f GiB",
        n_nv4, n_fp8, torch.cuda.memory_allocated(device) / (1024**3),
    )
    return True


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
        cur = [bool(getattr(layer, "gradient_checkpointing", False)) for layer in layers]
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
        for layer, flag in zip(layers, orig_gc, strict=False):
            layer.gradient_checkpointing = flag
            layer._halo_attn_only_gc = False
            mlp = getattr(layer, "mlp", None)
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
        override = env_int("HALO_MUSE_UNCKPT_LAYERS", None)
        if override is not None:
            n_nogc = max(0, min(L, override))
            plan = (L - n_nogc, 0, 0, n_nogc)
        else:
            total_bytes = torch.cuda.get_device_properties(device).total_memory
            _prepack_muse_sm120_weights(model, lm, layers, device)
            base_alloc = torch.cuda.memory_allocated(device)
            safety_gib = env_float("HALO_MUSE_GC_SAFETY_GIB", 6.2)
            safety_bytes = int(safety_gib * (1024**3))
            cfg = lm.config
            H = int(getattr(cfg, "hidden_size", 6656))
            inter_dim = int(getattr(cfg, "intermediate_size", 19968))
            head_dim = int(getattr(cfg, "head_dim", H // max(1, int(getattr(cfg, "num_attention_heads", 32)))))
            Dq = int(getattr(cfg, "num_attention_heads", 32)) * head_dim
            Dkv = int(getattr(cfg, "num_key_value_heads", 2)) * head_dim

            # Exact SM120 52-layer saved_tensors_hooks inventory:
            #   baseline_act = (L + 7)*H bf16 + long_ctx SDPA workspace
            #   ATTN_GC + GU_REPLAY (_FrozenPackedMLPReplayFn): 2.0*H bf16 (~208 MiB @ 8k, ~33 ms/GiB)
            #   ATTN_GC + MLP_LIVE (packed gate_up saved):      1.0*H + 2.0*I bf16 (exact 728.0 MiB @ 8k, ~23 ms/GiB)
            #   NO_GC extra over ATTN_GC+MLP_LIVE:              2.5*H + 4.0*Dq + 2.2*Dkv bf16 (calibrated to 4k b1 peak)
            # Account for grad + AdamW fp32 states (exp_avg + exp_avg_sq = 10 B/param) created on step 1!
            trainable_numel = sum(p.numel() for p in model.parameters() if p.requires_grad)
            opt_reserve_bytes = int(7 * trainable_numel)
            long_ctx_extra = int(max(0, seq_len - 8192) * batch_size * 2 * 64)
            baseline_act_bytes = int(n_tokens * 2 * (L + 7) * H) + long_ctx_extra
            avail = max(0, total_bytes - base_alloc - opt_reserve_bytes - baseline_act_bytes - safety_bytes)

            first_mlp = getattr(layers[0], "mlp", None)
            mlp_frozen = (
                first_mlp is not None
                and _is_plain_frozen_linear(getattr(first_mlp, "gate_proj", None))
                and _is_plain_frozen_linear(getattr(first_mlp, "up_proj", None))
                and _is_plain_frozen_linear(getattr(first_mlp, "down_proj", None))
            )
            use_attn_gc = _env_flag("HALO_MUSE_ATTN_GC", True)
            use_gu_replay = _env_flag("HALO_MUSE_GU_REPLAY", True) and mlp_frozen and use_attn_gc
            use_mid_gc = _env_flag("HALO_MUSE_MID_GC", False) and mlp_frozen and not use_attn_gc
            if use_attn_gc:
                gu_scale = env_float("HALO_MUSE_GUREPLAY_SCALE", 1.06)
                attngc_scale = env_float("HALO_MUSE_ATTNGC_SCALE", 1.10)
                nogc_scale = env_float("HALO_MUSE_NOGC_SCALE", 1.18)
                per_gu_bytes = int(gu_scale * n_tokens * 2 * (2.0 * H))
                if mlp_frozen:
                    per_attngc_bytes = int(attngc_scale * n_tokens * 2 * (1.0 * H + 2.0 * inter_dim))
                    per_nogc_extra = int(nogc_scale * n_tokens * 2 * (2.5 * H + 4.0 * Dq + 2.2 * Dkv))
                else:
                    # LoRA MLP saves xg (H), gu (2*I), down x_dp (I), ha_gu/ha_d (negligible)
                    per_attngc_bytes = int(attngc_scale * n_tokens * 2 * (1.8 * H + 2.15 * inter_dim))
                    # LoRA Attn saves _h_qkv (H), q/k/v/gate/o_x_dp/sdpa (~5.5*Dq + 2.5*Dkv + 2*H)
                    per_nogc_extra = int(nogc_scale * n_tokens * 2 * (2.8 * H + 4.8 * Dq + 2.2 * Dkv))
                if use_gu_replay:
                    # Reserve excess transient replay peak (recomputed gate_up + d_gate_up = 4*I bf16) above safety_bytes:
                    # 0 GiB for N<=8192 (zero slowdown on 1k-8k), 0.44 GiB @ 16k, 2.88 GiB @ 32k (eliminates 32k OOM!).
                    gu_ws = max(0, int(n_tokens * 2 * (4.0 * inter_dim)) - int(2.0 * (1024**3)))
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
                per_mid_bytes = int(1.05 * n_tokens * 2 * (4.0 * H + 3.8 * Dq + 2.0 * Dkv + 0.5 * inter_dim))
                per_nogc_extra = int(1.05 * n_tokens * 2 * (2.0 * inter_dim))
                n_mid_plus_nogc = min(L, avail // max(1, per_mid_bytes))
                rem = max(0, avail - n_mid_plus_nogc * per_mid_bytes)
                n_nogc = min(n_mid_plus_nogc, rem // max(1, per_nogc_extra))
                n_mid = n_mid_plus_nogc - n_nogc
                n_full_gc = L - n_mid_plus_nogc
                plan = (n_full_gc, n_mid, 0, n_nogc)
            else:
                # Without FP32 x_lora & o_x pinning, per-layer nogc drops by ~2*H + 2*Dq bf16-equiv!
                per_full_bytes = int(1.04 * n_tokens * 2 * (4.0 * H + 3.6 * Dq + 2.0 * Dkv + 2.2 * inter_dim))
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
    for idx, (layer, flag) in enumerate(zip(layers, orig_gc, strict=False)):
        mlp = getattr(layer, "mlp", None)
        if idx < n_full_gc:
            layer.gradient_checkpointing = flag
            layer._halo_attn_only_gc = False
            if mlp is not None:
                mlp._halo_mlp_gu_ckpt = False
        elif idx < mid_end:
            layer.gradient_checkpointing = False
            layer._halo_attn_only_gc = True
            if mlp is not None:
                mlp._halo_mlp_gu_ckpt = True
        elif idx < attn_end:
            layer.gradient_checkpointing = False
            layer._halo_attn_only_gc = True
            if mlp is not None:
                mlp._halo_mlp_gu_ckpt = False
        else:
            layer.gradient_checkpointing = False
            layer._halo_attn_only_gc = False
            if mlp is not None:
                mlp._halo_mlp_gu_ckpt = False
        attn = getattr(layer, "self_attn", None)
        if attn is not None:
            attn._halo_skip_gate_clone = bool(layer.gradient_checkpointing or layer._halo_attn_only_gc)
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
    # SM120 NVFP4 / FP8 LoRA fast path (Muse-Glimmer-30B LoRA r=64!)
    if _sm120_muse_enabled(x.device) and x.dtype == torch.bfloat16:
        lg = _extract_vanilla_lora(getattr(self, "gate_proj", None))
        lu = _extract_vanilla_lora(getattr(self, "up_proj", None))
        ld = _extract_vanilla_lora(getattr(self, "down_proj", None))
        if lg is not None and lu is not None and ld is not None:
            bg, ag, b_g, sg = lg
            bu, au, b_u, su = lu
            bd, ad, b_d, sd = ld
            if (
                bg.weight.shape == bu.weight.shape
                and bg.weight.shape[1] % 128 == 0
                and bg.weight.shape[0] % 128 == 0
                and bd.weight.shape[1] % 128 == 0
                and bd.weight.shape[0] % 128 == 0
            ):
                _dp_g = float(getattr(ag, "_halo_dp_p", 0.0)) if self.training else 0.0
                _dp_u = float(getattr(au, "_halo_dp_p", 0.0)) if self.training else 0.0
                _dp_d = float(getattr(ad, "_halo_dp_p", 0.0)) if self.training else 0.0
                _qm = _muse_mlp_quant_mode(self)
                _sb = getattr(self, "_halo_seed_buf", None)
                if _sb is None or _sb.device != x.device:
                    _lidx = int(getattr(self, "_halo_layer_idx", 0) or 0)
                    _sb = torch.tensor([1337 + _lidx * 100003], dtype=torch.int32, device=x.device)
                    self._halo_seed_buf = _sb
                if _qm == "hybrid":
                    from halo.kernels.sm120_nvfp4_linear import (
                        sm120_fused_silu_down_lora,
                        sm120_hybrid_packed_gate_up_lora,
                        sm120_nvfp4_packed_gate_up_lora,
                    )
                    if _muse_gu_use_nvfp4_fwd(self):
                        gu = sm120_nvfp4_packed_gate_up_lora(
                            x, bg.weight, bu.weight, ag.weight, b_g.weight, sg, au.weight, b_u.weight, su,
                            free_bf16=True, dp_g=_dp_g, dp_u=_dp_u,
                        )
                    else:
                        gu = sm120_hybrid_packed_gate_up_lora(
                            x, bg.weight, bu.weight, ag.weight, b_g.weight, sg, au.weight, b_u.weight, su,
                            free_bf16=True, dp_g=_dp_g, dp_u=_dp_u,
                        )
                    return sm120_fused_silu_down_lora(
                        gu, bd.weight, ad.weight, b_d.weight, sd, _sb, free_bf16=True, dropout_p=_dp_d, use_hybrid=True
                    )
                if _qm == "nvfp4":
                    from halo.kernels.sm120_nvfp4_linear import sm120_nvfp4_frozen_lora, sm120_nvfp4_packed_gate_up_lora
                    gu = sm120_nvfp4_packed_gate_up_lora(
                        x, bg.weight, bu.weight, ag.weight, b_g.weight, sg, au.weight, b_u.weight, su,
                        free_bf16=True, dp_g=_dp_g, dp_u=_dp_u,
                    )
                    act = fused_packed_silu_mul(gu)
                    return sm120_nvfp4_frozen_lora(act, bd.weight, ad.weight, b_d.weight, sd, free_bf16=True, dropout_p=_dp_d)
                from halo.kernels.sm120_fp8_linear import sm120_fp8_packed_gate_up_lora_dp
                from halo.kernels.sm120_nvfp4_linear import sm120_fused_silu_down_lora
                gu = sm120_fp8_packed_gate_up_lora_dp(
                    x, bg.weight, bu.weight, ag.weight, b_g.weight, sg, au.weight, b_u.weight, su,
                    free_bf16=True, dp_g=_dp_g, dp_u=_dp_u,
                )
                return sm120_fused_silu_down_lora(
                    gu, bd.weight, ad.weight, b_d.weight, sd, _sb, free_bf16=True, dropout_p=_dp_d, use_hybrid=False
                )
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
        if (
            lora_info is not None
            and _sm120_muse_enabled(hidden_states.device)
            and hidden_states.dtype == torch.bfloat16
            and w_qkvg.shape[0] % 16 == 0
            and w_qkvg.shape[1] % 16 == 0
        ):
            from halo.kernels.sm120_nvfp4_linear import sm120_qkvg_with_lora
            a_q, b_q, s_q, a_k, b_k, s_k, a_v, b_v, s_v = lora_info
            _dp_q = float(getattr(a_q, "_halo_dp_p", 0.0)) if self.training else 0.0
            _ahyb = _muse_attn_use_hybrid(self) and w_qkvg.shape[0] % 128 == 0 and w_qkvg.shape[1] % 128 == 0
            qkvg = sm120_qkvg_with_lora(
                hidden_states, w_qkvg, (dq, dk, dv, dg),
                a_q.weight, b_q.weight, s_q, a_k.weight, b_k.weight, s_k, a_v.weight, b_v.weight, s_v,
                dropout_p=_dp_q, free_bf16=True, use_hybrid=_ahyb,
            )
            q_b, k_b, v_b, gate = qkvg.split((dq, dk, dv, dg), dim=-1)
            if not getattr(self, "_halo_skip_gate_clone", False):
                gate = gate.clone(memory_format=torch.contiguous_format)
            q_in = q_b.view(hidden_shape)
            k_in = k_b.view(hidden_shape)
            value_states = v_b.view(hidden_shape).transpose(1, 2)
        elif lora_info is not None:
            qkvg = F.linear(hidden_states, w_qkvg)
            q_b, k_b, v_b, gate = qkvg.split((dq, dk, dv, dg), dim=-1)
            if not getattr(self, "_halo_skip_gate_clone", False):
                gate = gate.clone(memory_format=torch.contiguous_format)
            a_q, b_q, s_q, a_k, b_k, s_k, a_v, b_v, s_v = lora_info
            dq_l, dk_l, dv_l = _BF16SavedQKVLoRAFn.apply(
                hidden_states, a_q.weight, a_k.weight, a_v.weight, b_q.weight, b_k.weight, b_v.weight, s_q, s_k, s_v
            )
            q_in = (q_b + dq_l).view(hidden_shape)
            k_in = (k_b + dk_l).view(hidden_shape)
            value_states = (v_b + dv_l).view(hidden_shape).transpose(1, 2)
        else:
            if _sm120_muse_enabled(hidden_states.device) and hidden_states.dtype == torch.bfloat16 and w_qkvg.shape[0] % 16 == 0 and w_qkvg.shape[1] % 16 == 0:
                from halo.kernels.sm120_fp8_linear import sm120_fp8_frozen_linear
                qkvg = sm120_fp8_frozen_linear(hidden_states, w_qkvg, free_bf16=True)
            else:
                qkvg = F.linear(hidden_states, w_qkvg)
            q_b, k_b, v_b, gate = qkvg.split((dq, dk, dv, dg), dim=-1)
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
        if _sm120_muse_enabled(attn_output.device) and attn_output.dtype == torch.bfloat16 and o_base.weight.shape[0] % 16 == 0 and o_base.weight.shape[1] % 16 == 0:
            _dp_o = float(getattr(o_a, '_halo_dp_p', 0.0)) if self.training else 0.0
            if _muse_attn_use_hybrid(self) and o_base.weight.shape[0] % 128 == 0 and o_base.weight.shape[1] % 128 == 0:
                from halo.kernels.sm120_nvfp4_linear import sm120_hybrid_frozen_lora
                attn_output = sm120_hybrid_frozen_lora(attn_output, o_base.weight, o_a.weight, o_b.weight, o_s, free_bf16=True, dropout_p=_dp_o)
            else:
                from halo.kernels.sm120_fp8_linear import sm120_fp8_frozen_lora_dp
                attn_output = sm120_fp8_frozen_lora_dp(attn_output, o_base.weight, o_a.weight, o_b.weight, o_s, free_bf16=True, dropout_p=_dp_o)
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
            _attn_ckpt_fn, hidden_states, use_reentrant=False, preserve_rng_state=True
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
    if _sm120_muse_enabled(self.lm_head.weight.device) and getattr(self.lm_head.weight, "_halo_sm120_fp8_head_pack", None) is None and not self.lm_head.weight.requires_grad and self.lm_head.weight.dtype == torch.bfloat16:
        from halo.kernels.sm120_fp8_linear import quantize_rowwise_fp8
        with torch.no_grad():
            _hw = self.lm_head.weight
            _V = _hw.shape[0]
            _Vp = ((_V + 15) // 16) * 16
            _ws = _hw if _Vp == _V else F.pad(_hw, (0, 0, 0, _Vp - _V))
            _wfq, _wfs = quantize_rowwise_fp8(_ws)
            _wbq, _wbs = quantize_rowwise_fp8(_ws.t().contiguous())
            _pack = (_wfq.t(), _wfs.t().contiguous(), _wbq.t(), _wbs.t().contiguous(), _V)
            del _ws
            if _hw._base is None:
                _hw.untyped_storage().resize_(0)
            setattr(_hw, "_halo_sm120_fp8_head_pack", _pack)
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
    patch_layer_forward(muse_modeling.MuseGlimmerRMSNorm, _muse_rmsnorm_forward)
    patch_layer_forward(muse_modeling.MuseGlimmerTextCenteredRMSNorm, _muse_centered_rmsnorm_forward)
    patch_layer_forward(muse_modeling.MuseGlimmerTextMLP, _muse_text_mlp_forward)
    patch_layer_forward(muse_modeling.MuseGlimmerModel, _muse_model_forward)
    patch_layer_forward(muse_modeling.MuseGlimmerForConditionalGeneration, _muse_causal_forward)
    patch_layer_forward(muse_modeling.MuseGlimmerTextAttention, _muse_text_attention_forward)
    patch_layer_forward(muse_modeling.MuseGlimmerTextDecoderLayer, _muse_decoder_layer_forward)
    _PATCHED = True
