"""Toolkit patches for Gemma 4: overlap the dense ``Gemma4TextMLP`` branch on a side CUDA stream beside the
DeepEP-backed ``EPGemma4MoELayer`` branch inside ``Gemma4TextDecoderLayer.forward``.

Both branches consume the same pre-FFN ``residual`` tensor independently and sum their post-norm outputs, so
running the dense MLP on a side stream hides DeepEP dispatch/combine latency in both forward and backward with
bit-identical math. Disable with ``HALO_GEMMA4_MLP_MOE_OVERLAP=0``.
"""

from __future__ import annotations

import functools
import logging
import os

import torch
import transformers.models.gemma4.modeling_gemma4 as gemma4_modeling

from halo.distributed.expert_parallel.moe_layer.layer import EPMoELayerBase
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.upstream.upstream_guard import verify_upstream_parameters
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

_mlp_overlap_streams: dict[int, torch.cuda.Stream] = {}


def gemma4_mlp_moe_overlap_enabled() -> bool:
    return os.environ.get("HALO_GEMMA4_MLP_MOE_OVERLAP", "1").strip().lower() not in ("0", "false", "no", "off")


def _patch_gemma4_decoder_layer() -> None:
    layer_cls = gemma4_modeling.Gemma4TextDecoderLayer
    original_forward = layer_cls.forward
    if getattr(original_forward, "_halo_gemma4_overlap", False):
        return

    @functools.wraps(original_forward)
    def forward(
        self,
        hidden_states,
        per_layer_input=None,
        shared_kv_states=None,
        position_embeddings=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        **kwargs,
    ):
        if (
            not self.enable_moe_block
            or not gemma4_mlp_moe_overlap_enabled()
            or not hidden_states.is_cuda
            or not isinstance(self.experts, EPMoELayerBase)
            or self.experts.ep_size <= 1
        ):
            return original_forward(
                self,
                hidden_states=hidden_states,
                per_layer_input=per_layer_input,
                shared_kv_states=shared_kv_states,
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
            shared_kv_states=shared_kv_states,
            position_ids=position_ids,
            cache=cache,
            **kwargs,
        )
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = residual + hidden_states

        residual = hidden_states
        dev_idx = residual.device.index if residual.device.index is not None else torch.cuda.current_device()
        side = _mlp_overlap_streams.get(dev_idx)
        if side is None:
            side = torch.cuda.Stream(device=dev_idx)
            _mlp_overlap_streams[dev_idx] = side

        current = torch.cuda.current_stream(device=dev_idx)
        side.wait_stream(current)
        with torch.cuda.stream(side):
            mlp_in = self.pre_feedforward_layernorm(residual)
            mlp_out = self.mlp(mlp_in)
            hidden_states_1 = self.post_feedforward_layernorm_1(mlp_out)

        hidden_states_flat = residual.reshape(-1, residual.shape[-1])
        _, top_k_weights, top_k_index = self.router(hidden_states_flat)
        hidden_states_2 = self.pre_feedforward_layernorm_2(hidden_states_flat)
        hidden_states_2 = self.experts(hidden_states_2, top_k_index, top_k_weights)
        hidden_states_2 = hidden_states_2.reshape(residual.shape)
        hidden_states_2 = self.post_feedforward_layernorm_2(hidden_states_2)

        current.wait_stream(side)
        hidden_states_1.record_stream(current)
        hidden_states = hidden_states_1 + hidden_states_2

        hidden_states = self.post_feedforward_layernorm(hidden_states)
        hidden_states = residual + hidden_states

        if self.hidden_size_per_layer_input:
            residual = hidden_states
            hidden_states = self.per_layer_input_gate(hidden_states)
            hidden_states = self.act_fn(hidden_states)
            hidden_states = hidden_states * per_layer_input
            hidden_states = self.per_layer_projection(hidden_states)
            hidden_states = self.post_per_layer_input_norm(hidden_states)
            hidden_states = residual + hidden_states

        hidden_states *= self.layer_scalar
        return hidden_states

    forward._halo_gemma4_overlap = True
    patch_layer_forward(layer_cls, forward)


def apply_gemma4_patches() -> None:
    if getattr(gemma4_modeling.Gemma4TextDecoderLayer.forward, "_halo_gemma4_overlap", False):
        return
    patch = "apply_gemma4_patches"
    verify_upstream_parameters(
        gemma4_modeling.Gemma4TextDecoderLayer.forward,
        (
            "self",
            "hidden_states",
            "per_layer_input",
            "shared_kv_states",
            "position_embeddings",
            "attention_mask",
            "position_ids",
            "cache",
            "kwargs",
        ),
        patch,
    )
    _patch_gemma4_decoder_layer()
    if is_global_main_process():
        logger.info("Patched Gemma4TextDecoderLayer to overlap dense MLP with EP MoE on a side CUDA stream")
