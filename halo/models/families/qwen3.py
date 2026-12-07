"""Toolkit optimizations for dense Qwen3 (``Qwen/Qwen3-4B-Instruct-2507`` and dense ``qwen3`` family).

Applied idempotently after Liger dispatch via :func:`apply_qwen3_patches`:
1. Ignored-row compacted adaptive LM head on ``Qwen3ForCausalLM.forward``: skips ``-100`` prompt rows
   before the 151,936-vocab projection (~50% fewer LM-head rows on completion-only SFT), choosing
   dense cuBLAS + Liger fp32-summed CE when ``<=1.2 GiB`` or chunked ``fused_head_ce_sum`` otherwise.
2. Per-op fused Triton RMSNorm (exact llama casting), fused Triton RoPE, and fused Triton SwiGLU
   even when a recipe omits ``use_liger_kernel: true`` (e.g., LoRA SFT and Offline GRPO), with
   in-place zero-extra-VRAM packed frozen ``[W_gate; W_up]`` + differentiable fused LoRA ``A_gu``
   when vanilla zero-dropout LoRA wraps ``gate_proj``/``up_proj``.
3. Dynamic VRAM-budgeted selective gradient checkpointing on ``Qwen3Model.forward``: uncheckpoints
   the tail K layers that fit safely inside unused GPU VRAM (cached once per ``n_tokens`` -> zero
   per-step CUDA syncs), eliminating redundant recomputation on LoRA SFT and Offline GRPO.
"""

from __future__ import annotations

import functools
import logging

import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers.models.qwen3.modeling_qwen3 as qwen3_modeling
from liger_kernel.transformers.cross_entropy import LigerCrossEntropyLoss
from transformers.modeling_outputs import CausalLMOutputWithPast

from halo.env import env_flag, env_float, env_int
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.head_transform import IDENTITY_HEAD_TRANSFORM, fused_head_ce_sum

logger = logging.getLogger(__name__)

_PATCHED = False
_DENSE_CE_LIMIT_BYTES = int(1.2 * 1024**3)
_liger_ce_cache: object | None = None


def _env_flag(name: str, default: bool = True) -> bool:
    return env_flag(name, default=default)



def qwen3_opt_enabled() -> bool:
    return _env_flag("HALO_QWEN3_OPT", True)


def _get_liger_ce():
    global _liger_ce_cache
    if _liger_ce_cache is None:
        _liger_ce_cache = LigerCrossEntropyLoss(ignore_index=LABEL_IGNORE_INDEX, reduction="none")
    return _liger_ce_cache


def _extract_vanilla_lora(mod: nn.Module) -> tuple[nn.Linear, nn.Linear, nn.Linear, float] | None:
    base = getattr(mod, "base_layer", None)
    if type(base) is not nn.Linear or base.bias is not None or base.weight.requires_grad or not base.weight.is_cuda:
        return None
    if getattr(mod, "merged", False) or getattr(mod, "disable_adapters", False):
        return None
    if getattr(mod, "lora_magnitude_vector", None):
        return None
    active = getattr(mod, "active_adapters", None)
    if not active or len(active) != 1:
        return None
    act = active[0]
    la_m, lb_m, sc_m = getattr(mod, "lora_A", None), getattr(mod, "lora_B", None), getattr(mod, "scaling", None)
    if not (la_m and lb_m and sc_m and act in la_m and act in lb_m and act in sc_m):
        return None
    la, lb = la_m[act], lb_m[act]
    if type(la) is not nn.Linear or type(lb) is not nn.Linear or la.bias is not None or lb.bias is not None:
        return None
    dp_m = getattr(mod, "lora_dropout", None)
    if dp_m is not None and act in dp_m:
        dp = dp_m[act]
        if not isinstance(dp, nn.Identity) and not (isinstance(dp, nn.Dropout) and getattr(dp, "p", 1.0) == 0.0):
            return None
    return base, la, lb, float(sc_m[act])


def _is_plain_trainable_bf16_linear(mod: nn.Module | None) -> bool:
    if type(mod) is not nn.Linear or mod.bias is not None:
        return False
    w = mod.weight
    if not (w.is_cuda and w.dtype == torch.bfloat16 and w.requires_grad):
        return False
    # Exclude DTensor / FSDP2 / TP sharded weights so distributed sharding is never disturbed.
    return type(w) is nn.Parameter and type(w.data) is torch.Tensor


def _get_or_pack_fullft_gu(mlp: nn.Module) -> torch.Tensor | None:
    gp = getattr(mlp, "gate_proj", None)
    up = getattr(mlp, "up_proj", None)
    if not (_is_plain_trainable_bf16_linear(gp) and _is_plain_trainable_bf16_linear(up)):
        return None
    if gp.weight.shape != up.weight.shape or gp.weight.device != up.weight.device:
        return None
    inter_dim, H = gp.weight.shape
    cached = getattr(mlp, "_halo_packed_fullft_gu", None)
    if (
        cached is not None
        and cached.device == gp.weight.device
        and cached.dtype == gp.weight.dtype
        and cached.data_ptr() == gp.weight.data_ptr()
        and up.weight.data_ptr() == cached.data_ptr() + inter_dim * H * cached.element_size()
    ):
        return cached
    with torch.no_grad():
        w_gu = torch.cat((gp.weight.data, up.weight.data), dim=0).contiguous()
        gp.weight.data = w_gu[:inter_dim]
        up.weight.data = w_gu[inter_dim:]
        mlp._halo_packed_fullft_gu = w_gu
        return w_gu


def _get_or_pack_fullft_qkv(attn: nn.Module) -> torch.Tensor | None:
    qp = getattr(attn, "q_proj", None)
    kp = getattr(attn, "k_proj", None)
    vp = getattr(attn, "v_proj", None)
    if not (
        _is_plain_trainable_bf16_linear(qp)
        and _is_plain_trainable_bf16_linear(kp)
        and _is_plain_trainable_bf16_linear(vp)
    ):
        return None
    if qp.weight.shape[1] != kp.weight.shape[1] or qp.weight.shape[1] != vp.weight.shape[1]:
        return None
    dq, H = qp.weight.shape
    dk = kp.weight.shape[0]
    cached = getattr(attn, "_halo_packed_fullft_qkv", None)
    es = qp.weight.element_size()
    if (
        cached is not None
        and cached.device == qp.weight.device
        and cached.dtype == qp.weight.dtype
        and cached.data_ptr() == qp.weight.data_ptr()
        and kp.weight.data_ptr() == cached.data_ptr() + dq * H * es
        and vp.weight.data_ptr() == cached.data_ptr() + (dq + dk) * H * es
    ):
        return cached
    with torch.no_grad():
        w_qkv = torch.cat((qp.weight.data, kp.weight.data, vp.weight.data), dim=0).contiguous()
        qp.weight.data = w_qkv[:dq]
        kp.weight.data = w_qkv[dq : dq + dk]
        vp.weight.data = w_qkv[dq + dk :]
        attn._halo_packed_fullft_qkv = w_qkv
        return w_qkv


def _get_or_pack_lora_gu(mlp: nn.Module):
    if not _env_flag("HALO_QWEN3_PACK_LORA_MLP", True):
        return None
    lg = _extract_vanilla_lora(mlp.gate_proj)
    lu = _extract_vanilla_lora(mlp.up_proj)
    if lg is None or lu is None:
        return None
    bg, ag, bg_b, sg = lg
    bu, au, bu_b, su = lu
    if bg.weight.shape != bu.weight.shape or bg.weight.dtype != bu.weight.dtype or bg.weight.device != bu.weight.device:
        return None
    out_dim = bg.weight.shape[0]
    cached = getattr(mlp, "_halo_packed_gu", None)
    if (
        cached is not None
        and cached.shape == (2 * out_dim, bg.weight.shape[1])
        and cached.data_ptr() == bg.weight.data_ptr()
        and cached.dtype == bg.weight.dtype
        and cached.device == bg.weight.device
    ):
        return cached, out_dim, (ag, bg_b, sg, au, bu_b, su)
    if bg.weight.data_ptr() == bu.weight.data_ptr():
        return None
    with torch.no_grad():
        packed = torch.cat((bg.weight.data, bu.weight.data), dim=0).contiguous()
        bg.weight.data = packed[:out_dim]
        bu.weight.data = packed[out_dim:]
        mlp._halo_packed_gu = packed
    return packed, out_dim, (ag, bg_b, sg, au, bu_b, su)


def _apply_dynamic_selective_gc(model: nn.Module, n_tokens: int, device: torch.device) -> None:
    if not (_env_flag("HALO_QWEN3_SELECTIVE_GC", True) and device.type == "cuda"):
        return
    layers = getattr(model, "layers", None)
    if not layers:
        return

    orig_gc = getattr(model, "_halo_orig_layer_gc", None)
    if orig_gc is None:
        cur = [bool(getattr(layer, "gradient_checkpointing", False)) for layer in layers]
        if not any(cur):
            return
        orig_gc = cur
        model._halo_orig_layer_gc = orig_gc

    if not (model.training and torch.is_grad_enabled()):
        for layer, flag in zip(layers, orig_gc, strict=False):
            layer.gradient_checkpointing = flag
        return

    cache: dict[int, int] = getattr(model, "_halo_sel_gc_cache", None)
    if cache is None:
        cache = {}
        model._halo_sel_gc_cache = cache

    calls = getattr(model, "_halo_qwen3_gc_calls", 0) + 1
    model._halo_qwen3_gc_calls = calls
    if calls == 2 and getattr(model, "_halo_qwen3_measured_static", None) is None:
        # Step 1 optimizer.step() has now allocated the true persistent grad+optimizer buffers.
        cur_alloc = torch.cuda.memory_allocated(device)
        base_b = getattr(model, "_halo_qwen3_base_bytes", 0)
        meta = getattr(model, "_halo_qwen3_gc_meta", None)
        est = base_b + (meta[6] if meta is not None else 0)
        if cur_alloc > est + int(2.0 * (1024**3)):
            model._halo_qwen3_measured_static = cur_alloc
            cache.clear()
            model._halo_qwen3_last_k = None

    bucket = ((n_tokens + 511) // 512) * 512
    k_unckpt = cache.get(bucket)
    if k_unckpt is None:
        override = env_int("HALO_QWEN3_UNCKPT_LAYERS", None)
        if override is not None:
            k_unckpt = max(0, min(len(layers), override))
        else:
            meta = getattr(model, "_halo_qwen3_gc_meta", None)
            if meta is None:
                total_bytes = torch.cuda.get_device_properties(device).total_memory
                trainable_n = sum(p.numel() for p in model.parameters() if p.requires_grad)
                is_full_ft = trainable_n > 500_000_000
                cfg = model.config
                H = int(getattr(cfg, "hidden_size", 2560))
                inter_dim = int(getattr(cfg, "intermediate_size", 9728))
                head_dim = int(getattr(cfg, "head_dim", H // max(1, int(getattr(cfg, "num_attention_heads", 32)))))
                Dq = int(getattr(cfg, "num_attention_heads", 32)) * head_dim
                Dkv = int(getattr(cfg, "num_key_value_heads", 8)) * head_dim
                # BF16 full FT with adamw_torch_fused uses ~2B weights + 2B grads + 4B (m,v) = 8B/param
                # (weights are already in base_model_bytes, so +6B/param for grads + optimizer states).
                # Step-2 dynamic re-calibration below tightens automatically if FP32 optimizer states exist.
                static_extra = int(trainable_n * 6) if is_full_ft else int(4.0 * (1024**3))
                meta = (total_bytes, is_full_ft, H, inter_dim, Dq, Dkv, static_extra)
                model._halo_qwen3_gc_meta = meta
            total_bytes, is_full_ft, H, inter_dim, Dq, Dkv, static_extra = meta
            base_model_bytes = getattr(model, "_halo_qwen3_base_bytes", None)
            if base_model_bytes is None:
                base_model_bytes = torch.cuda.memory_allocated(device)
                model._halo_qwen3_base_bytes = base_model_bytes
            safety_gib = env_float("HALO_QWEN3_GC_SAFETY_GIB", 10.0)
            measured_static = getattr(model, "_halo_qwen3_measured_static", None)
            if measured_static is not None:
                needed_static = measured_static + int(safety_gib * (1024**3))
            else:
                needed_static = base_model_bytes + static_extra + int(safety_gib * (1024**3))
            avail = max(0, total_bytes - needed_static)
            per_layer_scale = env_float("HALO_QWEN3_GC_LAYER_SCALE", 1.0)
            per_layer_bytes = int(per_layer_scale * bucket * 2 * (6 * H + 4 * Dq + 2 * Dkv + 3 * inter_dim))
            k_unckpt = min(len(layers), avail // max(1, per_layer_bytes))
        cache[bucket] = k_unckpt
        logger.info(
            "opt-hf v2 Qwen3 selective GC: tokens=%d (bucket=%d) -> uncheckpointing tail %d/%d layers",
            n_tokens,
            bucket,
            k_unckpt,
            len(layers),
        )

    if getattr(model, "_halo_qwen3_last_k", None) != k_unckpt:
        cutoff = len(layers) - k_unckpt
        for idx, (layer, orig_flag) in enumerate(zip(layers, orig_gc, strict=False)):
            if orig_flag:
                layer.gradient_checkpointing = idx < cutoff
        model._halo_qwen3_last_k = k_unckpt


def _compact_adaptive_head_ce_sum(
    head: nn.Linear,
    flat_hidden: torch.Tensor,
    flat_targets: torch.Tensor,
    *,
    return_predictions: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    valid_mask = flat_targets != LABEL_IGNORE_INDEX
    valid_idx = valid_mask.nonzero(as_tuple=True)[0]
    m_valid = int(valid_idx.numel())
    if m_valid == 0:
        zero_loss = flat_hidden.sum().float() * 0.0
        preds = torch.zeros_like(flat_targets) if return_predictions else None
        return zero_loss, preds

    if m_valid == flat_targets.numel():
        h_valid = flat_hidden
        t_valid = flat_targets
    else:
        h_valid = flat_hidden.index_select(0, valid_idx)
        t_valid = flat_targets.index_select(0, valid_idx)

    vocab_size = int(head.weight.shape[0])
    dense_bytes = m_valid * vocab_size * h_valid.element_size()
    if dense_bytes <= _DENSE_CE_LIMIT_BYTES:
        logits = F.linear(h_valid, head.weight, head.bias)
        ce_fn = _get_liger_ce()
        loss_sum = ce_fn(logits, t_valid).float().sum()
        if return_predictions:
            pred_valid = logits.detach().argmax(dim=-1)
            if m_valid == flat_targets.numel():
                preds = pred_valid
            else:
                preds = torch.zeros_like(flat_targets)
                preds.index_copy_(0, valid_idx, pred_valid)
        else:
            preds = None
        return loss_sum, preds

    frozen_head = not head.weight.requires_grad and (head.bias is None or not head.bias.requires_grad)
    loss_sum, pred_valid = fused_head_ce_sum(
        head,
        IDENTITY_HEAD_TRANSFORM,
        h_valid,
        t_valid,
        frozen_head=frozen_head,
    )
    if return_predictions:
        if m_valid == flat_targets.numel():
            preds = pred_valid
        else:
            preds = torch.zeros_like(flat_targets)
            preds.index_copy_(0, valid_idx, pred_valid)
    else:
        preds = None
    return loss_sum, preds


def apply_qwen3_patches() -> None:
    """Install Qwen3 compacted adaptive LM head, fused per-op Triton kernels, and dynamic selective GC."""
    global _PATCHED
    if _PATCHED or not qwen3_opt_enabled():
        return

    from liger_kernel.ops.rms_norm import LigerRMSNormFunction  # noqa: PLC0415
    from liger_kernel.ops.swiglu import LigerSiLUMulFunction  # noqa: PLC0415
    from liger_kernel.transformers.rope import liger_rotary_pos_emb  # noqa: PLC0415

    # 1. Per-op fused RMSNorm (only if not already replaced by Liger)
    if qwen3_modeling.Qwen3RMSNorm.__module__ == qwen3_modeling.__name__:
        orig_rms_fwd = qwen3_modeling.Qwen3RMSNorm.forward

        @functools.wraps(orig_rms_fwd)
        def _qwen3_rms_norm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
            if not (qwen3_opt_enabled() and hidden_states.is_cuda):
                return orig_rms_fwd(self, hidden_states)
            return LigerRMSNormFunction.apply(
                hidden_states, self.weight, self.variance_epsilon, 0.0, "llama", True
            )

        patch_layer_forward(qwen3_modeling.Qwen3RMSNorm, _qwen3_rms_norm_forward)

    # 2. Per-op fused RoPE (only if not already replaced by Liger)
    if getattr(qwen3_modeling.apply_rotary_pos_emb, "__module__", "") == qwen3_modeling.__name__:
        qwen3_modeling.apply_rotary_pos_emb = liger_rotary_pos_emb

    # 3. Per-op fused SwiGLU (+ in-place packed frozen LoRA gate+up GEMM)
    if qwen3_modeling.Qwen3MLP.__module__ == qwen3_modeling.__name__:
        orig_mlp_fwd = qwen3_modeling.Qwen3MLP.forward

        @functools.wraps(orig_mlp_fwd)
        def _qwen3_mlp_forward(self, x: torch.Tensor) -> torch.Tensor:
            if not (qwen3_opt_enabled() and x.is_cuda and getattr(self.config, "hidden_act", "silu") == "silu"):
                return orig_mlp_fwd(self, x)
            packed = _get_or_pack_lora_gu(self)
            if packed is not None:
                w_gu, out_dim, (ag, bg_b, sg, au, bu_b, su) = packed
                gu_b = F.linear(x, w_gu)
                g_b, u_b = gu_b.split((out_dim, out_dim), dim=-1)
                x_l = x if x.dtype == ag.weight.dtype else x.to(ag.weight.dtype)
                ha = F.linear(x_l, torch.cat((ag.weight, au.weight), dim=0))
                ha_g, ha_u = ha.split((ag.weight.shape[0], au.weight.shape[0]), dim=-1)
                dg_l = F.linear(ha_g, bg_b.weight) * sg
                du_l = F.linear(ha_u, bu_b.weight) * su
                if dg_l.dtype != g_b.dtype:
                    dg_l = dg_l.to(g_b.dtype)
                    du_l = du_l.to(u_b.dtype)
                return self.down_proj(LigerSiLUMulFunction.apply(g_b + dg_l, u_b + du_l))
            return self.down_proj(LigerSiLUMulFunction.apply(self.gate_proj(x), self.up_proj(x)))

        patch_layer_forward(qwen3_modeling.Qwen3MLP, _qwen3_mlp_forward)

    # 3b. Fused Qwen3 QK-Norm + RoPE + zero-copy [B, S, H, D] -> [B, H, S, D] layout
    from halo.kernels.qwen3_fused import (  # noqa: PLC0415
        fused_packed_fullft_gate_up_swiglu,
        fused_packed_fullft_qkv,
        fused_qwen3_qk_norm_rope,
        fused_qwen3_res_add_rmsnorm,
        qwen3_fused_qk_rope_enabled,
        qwen3_fused_res_norm_enabled,
        qwen3_packed_fullft_gu_enabled,
        qwen3_packed_fullft_qkv_enabled,
    )

    if qwen3_modeling.Qwen3Attention.__module__ == qwen3_modeling.__name__:
        orig_attn_fwd = qwen3_modeling.Qwen3Attention.forward

        @functools.wraps(orig_attn_fwd)
        def _qwen3_attn_forward(
            self,
            hidden_states: torch.Tensor,
            position_embeddings: tuple[torch.Tensor, torch.Tensor],
            attention_mask: torch.Tensor | None,
            cache=None,
            **kwargs,
        ):
            if not (
                qwen3_opt_enabled()
                and qwen3_fused_qk_rope_enabled()
                and hidden_states.is_cuda
                and hidden_states.ndim == 3
                and self.head_dim <= 256
                and (self.head_dim % 2 == 0)
                and hasattr(self, "q_norm")
                and hasattr(self, "k_norm")
                and hasattr(self.q_norm, "weight")
                and hasattr(self.k_norm, "weight")
                and self.q_norm.variance_epsilon == self.k_norm.variance_epsilon
            ):
                return orig_attn_fwd(
                    self,
                    hidden_states=hidden_states,
                    position_embeddings=position_embeddings,
                    attention_mask=attention_mask,
                    cache=cache,
                    **kwargs,
                )

            input_shape = hidden_states.shape[:-1]
            hidden_shape = (*input_shape, -1, self.head_dim)
            w_qkv = _get_or_pack_fullft_qkv(self) if qwen3_packed_fullft_qkv_enabled() else None
            if w_qkv is not None:
                q_lin, k_lin, v_lin = fused_packed_fullft_qkv(
                    hidden_states, self.q_proj.weight, self.k_proj.weight, self.v_proj.weight, w_qkv
                )
                q_raw = q_lin.view(hidden_shape)
                k_raw = k_lin.view(hidden_shape)
                value_states = v_lin.view(hidden_shape).transpose(1, 2)
            else:
                q_raw = self.q_proj(hidden_states).view(hidden_shape)
                k_raw = self.k_proj(hidden_states).view(hidden_shape)
                value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

            cos, sin = position_embeddings
            query_states, key_states = fused_qwen3_qk_norm_rope(
                q_raw, k_raw, self.q_norm.weight, self.k_norm.weight, cos, sin, self.q_norm.variance_epsilon
            )

            if cache is not None:
                key_states, value_states = cache.update(key_states, value_states, self.layer_idx, kwargs=kwargs)

            attention_interface = qwen3_modeling.ALL_ATTENTION_FUNCTIONS.get_interface(
                self.config._attn_implementation, qwen3_modeling.eager_attention_forward
            )
            attn_output, attn_weights = attention_interface(
                self,
                query_states,
                key_states,
                value_states,
                attention_mask,
                dropout=0.0 if not self.training else self.attention_dropout,
                scaling=self.scaling,
                sliding_window=self.sliding_window,
                **kwargs,
            )
            attn_output = attn_output.reshape(*input_shape, -1).contiguous()
            attn_output = self.o_proj(attn_output)
            return attn_output, attn_weights

        patch_layer_forward(qwen3_modeling.Qwen3Attention, _qwen3_attn_forward)

    # 3c. Fused Residual-Add + Post-Attention RMSNorm in Qwen3DecoderLayer.forward
    if qwen3_modeling.Qwen3DecoderLayer.__module__ == qwen3_modeling.__name__:
        orig_layer_fwd = qwen3_modeling.Qwen3DecoderLayer.forward

        @functools.wraps(orig_layer_fwd)
        def _qwen3_decoder_layer_forward(
            self,
            hidden_states: torch.Tensor,
            attention_mask: torch.Tensor | None = None,
            position_ids: torch.LongTensor | None = None,
            cache=None,
            use_cache: bool | None = False,
            position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
            **kwargs,
        ) -> torch.Tensor:
            _hs0 = hidden_states[0] if isinstance(hidden_states, tuple) else hidden_states
            if not (
                qwen3_opt_enabled()
                and qwen3_fused_res_norm_enabled()
                and _hs0.is_cuda
                and _hs0.shape[-1] <= 16384
                and hasattr(self.post_attention_layernorm, "weight")
            ):
                return orig_layer_fwd(
                    self,
                    hidden_states=hidden_states,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    cache=cache,
                    use_cache=use_cache,
                    position_embeddings=position_embeddings,
                    **kwargs,
                )
            if isinstance(hidden_states, tuple):
                residual, hidden_states = hidden_states
            else:
                residual = hidden_states
                hidden_states = self.input_layernorm(hidden_states)
            hidden_states, _ = self.self_attn(
                hidden_states=hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                use_cache=use_cache,
                position_embeddings=position_embeddings,
                **kwargs,
            )
            residual, hidden_states = fused_qwen3_res_add_rmsnorm(
                residual,
                hidden_states,
                self.post_attention_layernorm.weight,
                self.post_attention_layernorm.variance_epsilon,
            )
            w_gu = (
                _get_or_pack_fullft_gu(self.mlp)
                if (
                    qwen3_packed_fullft_gu_enabled()
                    and (
                        type(self.mlp).__name__ == "LigerSwiGLUMLP"
                        or getattr(getattr(self.mlp, "config", None), "hidden_act", "silu") == "silu"
                    )
                )
                else None
            )
            if w_gu is not None:
                hidden_states = self.mlp.down_proj(
                    fused_packed_fullft_gate_up_swiglu(
                        hidden_states, self.mlp.gate_proj.weight, self.mlp.up_proj.weight, w_gu
                    )
                )
            else:
                hidden_states = self.mlp(hidden_states)
            next_norm = getattr(self, "_halo_next_norm", None)
            if next_norm is not None:
                mid, normed = fused_qwen3_res_add_rmsnorm(
                    residual,
                    hidden_states,
                    next_norm.weight,
                    next_norm.variance_epsilon,
                )
                if getattr(self, "_halo_next_norm_is_final", False):
                    return normed
                return (mid, normed)
            hidden_states = residual + hidden_states
            return hidden_states

        patch_layer_forward(qwen3_modeling.Qwen3DecoderLayer, _qwen3_decoder_layer_forward)

    # 4. Dynamic VRAM-budgeted selective GC on Qwen3Model.forward
    orig_model_fwd = qwen3_modeling.Qwen3Model.forward

    @functools.wraps(orig_model_fwd)
    def _qwen3_model_forward(self, *args, **kwargs):
        cross_armed = False
        layers = getattr(self, "layers", None)
        final_norm = getattr(self, "norm", None)
        orig_norm_fwd = None
        if qwen3_opt_enabled():
            inp = args[0] if args else kwargs.get("input_ids")
            emb = kwargs.get("inputs_embeds")
            if isinstance(inp, torch.Tensor):
                _apply_dynamic_selective_gc(self, int(inp.numel()), inp.device)
            elif isinstance(emb, torch.Tensor):
                _apply_dynamic_selective_gc(self, int(emb.shape[0] * emb.shape[1]), emb.device)
            if (
                _env_flag("HALO_QWEN3_CROSS_LAYER_FUSE", True)
                and qwen3_fused_res_norm_enabled()
                and layers
                and len(layers) >= 2
                and final_norm is not None
                and hasattr(final_norm, "weight")
                and not kwargs.get("use_cache", False)
                and not kwargs.get("output_hidden_states", False)
                and not kwargs.get("output_attentions", False)
                and not getattr(self, "_forward_hooks", None)
                and all(
                    not getattr(layer, "gradient_checkpointing", False)
                    and not getattr(layer, "_forward_hooks", None)
                    and hasattr(layer.input_layernorm, "weight")
                    and hasattr(layer.post_attention_layernorm, "weight")
                    for layer in layers
                )
            ):
                dev = final_norm.weight.device
                if dev.type == "cuda" and final_norm.weight.shape[-1] <= 16384:
                    for i in range(len(layers) - 1):
                        layers[i]._halo_next_norm = layers[i + 1].input_layernorm
                        layers[i]._halo_next_norm_is_final = False
                    layers[-1]._halo_next_norm = final_norm
                    layers[-1]._halo_next_norm_is_final = True
                    orig_norm_fwd = final_norm.forward
                    module = final_norm
                    module.forward = lambda x: x
                    cross_armed = True
        try:
            return orig_model_fwd(self, *args, **kwargs)
        finally:
            if cross_armed and layers is not None:
                for layer in layers:
                    layer._halo_next_norm = None
                    layer._halo_next_norm_is_final = False
                if orig_norm_fwd is not None:
                    module = self.norm
                    module.forward = orig_norm_fwd

    patch_layer_forward(qwen3_modeling.Qwen3Model, _qwen3_model_forward)

    # 5. Ignored-row compacted adaptive LM head on Qwen3ForCausalLM.forward (wraps AFTER Liger!)
    orig_causal_fwd = qwen3_modeling.Qwen3ForCausalLM.forward

    @functools.wraps(orig_causal_fwd)
    def _qwen3_causal_lm_forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        inputs_embeds=None,
        labels=None,
        use_cache=None,
        logits_to_keep=0,
        **kwargs,
    ):
        shift_labels = kwargs.get("shift_labels")
        head = getattr(self, "lm_head", None)
        can_compact = (
            qwen3_opt_enabled()
            and _env_flag("HALO_QWEN3_COMPACT_HEAD", True)
            and self.training
            and (labels is not None or shift_labels is not None)
            and isinstance(logits_to_keep, int)
            and logits_to_keep == 0
            and type(head) is nn.Linear
            and type(head).forward is nn.Linear.forward
            and head.weight.is_cuda
        )
        if not can_compact:
            return orig_causal_fwd(
                self,
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                inputs_embeds=inputs_embeds,
                labels=labels,
                use_cache=use_cache,
                logits_to_keep=logits_to_keep,
                **kwargs,
            )

        num_items_in_batch = kwargs.pop("num_items_in_batch", None)
        return_token_accuracy = kwargs.pop("return_token_accuracy", False)
        kwargs.pop("shift_labels", None)

        fwd_kw = dict(kwargs)
        if past_key_values is not None:
            fwd_kw["past_key_values"] = past_key_values
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **fwd_kw,
        )
        hidden_states = outputs.last_hidden_state
        if shift_labels is None:
            flat_hidden = hidden_states[:, :-1, :].reshape(-1, hidden_states.shape[-1])
            flat_targets = labels[:, 1:].reshape(-1)
        else:
            flat_hidden = hidden_states.reshape(-1, hidden_states.shape[-1])
            flat_targets = shift_labels.reshape(-1)

        loss_sum, preds = _compact_adaptive_head_ce_sum(
            head, flat_hidden, flat_targets, return_predictions=bool(return_token_accuracy)
        )
        if num_items_in_batch is not None:
            denom = num_items_in_batch.to(loss_sum.device) if isinstance(num_items_in_batch, torch.Tensor) else num_items_in_batch
            loss = loss_sum / denom
        else:
            valid = (flat_targets != LABEL_IGNORE_INDEX).sum().clamp(min=1)
            loss = loss_sum / valid

        out = CausalLMOutputWithPast(
            loss=loss,
            logits=None,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )
        if return_token_accuracy and preds is not None:
            vm = flat_targets != LABEL_IGNORE_INDEX
            out.token_accuracy = ((preds == flat_targets) & vm).sum().float() / vm.sum().clamp(min=1)
        return out

    patch_layer_forward(qwen3_modeling.Qwen3ForCausalLM, _qwen3_causal_lm_forward)
    _PATCHED = True
    logger.info("opt-hf: installed Qwen3 compacted adaptive LM head, fused Triton ops, and dynamic selective GC")
