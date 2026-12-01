"""Toolkit patch for GPT-OSS: fuses ``residual + attn_out`` and ``post_attention_layernorm`` inside
``GptOssDecoderLayer.forward`` via a single Triton kernel (controlled by ``HALO_GPT_OSS_FUSED_MOE``)."""

from __future__ import annotations

import functools
import logging

import torch
import transformers.models.gpt_oss.modeling_gpt_oss as gpt_oss_modeling

from halo.kernels.gpt_oss_fused_moe import fused_gpt_oss_res_add_rmsnorm, gptoss_fused_moe_enabled
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.upstream.upstream_guard import verify_upstream_parameters
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)


def _patch_gpt_oss_decoder_layer() -> None:
    layer_cls = gpt_oss_modeling.GptOssDecoderLayer
    original_forward = layer_cls.forward
    if getattr(original_forward, "_halo_gpt_oss_res_norm", False):
        return

    @functools.wraps(original_forward)
    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache=None,
        use_cache: bool | None = False,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        **kwargs,
    ) -> torch.Tensor:
        if not (gptoss_fused_moe_enabled() and hidden_states.is_cuda):
            return original_forward(
                self,
                hidden_states=hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                use_cache=use_cache,
                position_embeddings=position_embeddings,
                **kwargs,
            )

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

        post_norm = self.post_attention_layernorm
        w = getattr(post_norm, "weight", None)
        eps = getattr(post_norm, "variance_epsilon", getattr(post_norm, "eps", None))
        if w is not None and eps is not None:
            residual, hidden_states = fused_gpt_oss_res_add_rmsnorm(hidden_states, residual, w, float(eps))
        else:
            hidden_states = residual + hidden_states
            residual = hidden_states
            hidden_states = post_norm(hidden_states)

        hidden_states, _ = self.mlp(hidden_states)
        return residual + hidden_states

    forward._halo_gpt_oss_res_norm = True
    patch_layer_forward(layer_cls, forward)


def apply_gpt_oss_patches() -> None:
    if getattr(gpt_oss_modeling.GptOssDecoderLayer.forward, "_halo_gpt_oss_res_norm", False):
        return
    verify_upstream_parameters(
        gpt_oss_modeling.GptOssDecoderLayer.forward,
        ("self", "hidden_states", "attention_mask", "position_ids", "cache", "use_cache", "position_embeddings", "kwargs"),
        "apply_gpt_oss_patches",
    )
    _patch_gpt_oss_decoder_layer()
    if is_global_main_process():
        logger.info("Patched GptOssDecoderLayer with fused Triton residual_add + post_attention_layernorm")
