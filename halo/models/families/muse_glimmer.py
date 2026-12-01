"""Toolkit patches for Meta Muse Glimmer (``meta-models/Muse-Glimmer-30B``).

Fixes and optimizations applied idempotently via :func:`apply_muse_glimmer_patches`:
1. Safe ``image_hidden_states`` property on ``MuseGlimmerModelOutputWithPast`` (returns ``None`` when
   ``image_outputs is None`` instead of raising ``AttributeError`` inside Liger ``lce_forward`` on text-only runs).
2. Stream-sync-free multimodal token masking in ``MuseGlimmerModel.forward`` (``torch.where`` replaces
   ``input_ids.clone(); llm_input_ids[mask] = 0``).
3. Fused Triton QK-Norm + ``qk_scale_factor`` + optional RoPE and fused attention output sigmoid gating in
   ``MuseGlimmerTextAttention.forward``.
4. Fused Triton CenteredRMSNorm + residual add + CenteredRMSNorm in ``MuseGlimmerTextDecoderLayer.forward``
   (gradient-checkpointing safe via :func:`patch_layer_forward`).
"""

from __future__ import annotations

import functools
from collections.abc import Callable

import torch
import torch.nn as nn
import transformers.models.muse_glimmer.modeling_muse_glimmer as muse_modeling
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.kernels.muse_glimmer_fused import (
    fused_attn_gate_mul_sigmoid,
    fused_centered_rmsnorm,
    fused_centered_rmsnorm_res_add,
    fused_centered_rmsnorm_res_add_centered_rmsnorm,
    fused_muse_qk_norm_rope,
    fused_silu_mul,
    muse_glimmer_fused_enabled,
)
from halo.model_loading.liger.cross_entropy import fused_head_ce_sum
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.head_transform import resolve_head_transform_spec
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters

_PATCHED = False

UPSTREAM_MUSE_ATTN_FORWARD = muse_modeling.MuseGlimmerTextAttention.forward
UPSTREAM_MUSE_LAYER_FORWARD = muse_modeling.MuseGlimmerTextDecoderLayer.forward
UPSTREAM_MUSE_MODEL_FORWARD = muse_modeling.MuseGlimmerModel.forward
UPSTREAM_MUSE_RMSNORM_FORWARD = muse_modeling.MuseGlimmerRMSNorm.forward
UPSTREAM_MUSE_CENTERED_RMSNORM_FORWARD = muse_modeling.MuseGlimmerTextCenteredRMSNorm.forward
UPSTREAM_MUSE_MLP_FORWARD = muse_modeling.MuseGlimmerTextMLP.forward
UPSTREAM_MUSE_CAUSAL_FORWARD = muse_modeling.MuseGlimmerForConditionalGeneration.forward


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


def _muse_text_mlp_forward(self, x: torch.Tensor) -> torch.Tensor:
    if (
        not muse_glimmer_fused_enabled()
        or not x.is_cuda
        or getattr(self.config, "hidden_activation", None) != "silu"
    ):
        return UPSTREAM_MUSE_MLP_FORWARD(self, x)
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

    q_in = self.q_proj(hidden_states).view(hidden_shape)
    k_in = self.k_proj(hidden_states).view(hidden_shape)
    value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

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

    gate = self.gate_proj(hidden_states)
    attn_output = fused_attn_gate_mul_sigmoid(attn_output, gate)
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

    p_attn = _extract_centered_norm_params(self.post_attention_layernorm)
    p_pre_ff = _extract_centered_norm_params(self.pre_feedforward_layernorm)
    if p_attn is not None and p_pre_ff is not None:
        residual, hidden_states = fused_centered_rmsnorm_res_add_centered_rmsnorm(
            hidden_states, residual, p_attn[0], p_attn[1], p_pre_ff[0], p_pre_ff[1]
        )
    else:
        hidden_states = residual + self.post_attention_layernorm(hidden_states)
        residual = hidden_states
        hidden_states = self.pre_feedforward_layernorm(hidden_states)

    hidden_states = self.mlp(hidden_states)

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
    # Replace upstream input_ids.clone() + boolean-mask in-place write (which triggers a CUDA nonzero sync)
    # with sync-free torch.where before delegating the rest of the multimodal forward.
    if inputs_embeds is None and input_ids is not None and pixel_values is None and pixel_values_videos is None and mm_encoder_outputs is None:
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
    return not any(getattr(m, "base_layer", None) is head for m in model.modules())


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
    loss_sum, predicted_tokens = fused_head_ce_sum(
        self.lm_head,
        transform,
        flat_hidden,
        flat_targets,
        frozen_head=frozen_head,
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
