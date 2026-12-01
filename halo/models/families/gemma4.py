"""Toolkit patches for Gemma 4:
1. Fused Triton norm+residual kernels (``HALO_GEMMA4_FUSED_NORMS=1``): collapses 8 eager/native RMSNorm + residual +
   scale passes per MoE layer into 2 fused Triton passes with register-only backward recomputation.
2. Side-stream MLP/MoE overlap (``HALO_GEMMA4_MLP_MOE_OVERLAP=1``): overlaps the dense ``Gemma4TextMLP`` branch on a
   side CUDA stream beside the DeepEP-backed ``EPGemma4MoELayer`` branch inside ``Gemma4TextDecoderLayer.forward``.
"""

from __future__ import annotations

import functools
import logging
import os

import torch
import transformers.models.gemma4.modeling_gemma4 as gemma4_modeling

from halo.distributed.expert_parallel.moe_layer.layer import EPMoELayerBase
from halo.kernels.gemma4_fused_norms import (
    fused_gemma4_post_attn_res_pre_ffn,
    fused_gemma4_post_ffn_merge_res_scale,
    gemma4_fused_norms_enabled,
)
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.upstream.upstream_guard import verify_upstream_parameters
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

_mlp_overlap_streams: dict[int, torch.cuda.Stream] = {}


def gemma4_mlp_moe_overlap_enabled() -> bool:
    return os.environ.get("HALO_GEMMA4_MLP_MOE_OVERLAP", "1").strip().lower() not in ("0", "false", "no", "off")


def _norm_weight_eps(norm_module) -> tuple[torch.Tensor, float] | None:
    if not getattr(norm_module, "with_scale", True):
        return None
    w = getattr(norm_module, "weight", None)
    if w is None:
        return None
    eps = getattr(norm_module, "eps", getattr(norm_module, "variance_epsilon", None))
    if eps is None:
        return None
    return w, float(eps)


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
        fuse_norms = gemma4_fused_norms_enabled() and hidden_states.is_cuda
        do_overlap = (
            self.enable_moe_block
            and gemma4_mlp_moe_overlap_enabled()
            and hidden_states.is_cuda
            and isinstance(self.experts, EPMoELayerBase)
            and self.experts.ep_size > 1
        )
        if not (fuse_norms or do_overlap):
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

        p_pa = _norm_weight_eps(self.post_attention_layernorm) if fuse_norms else None
        p_pf1 = _norm_weight_eps(self.pre_feedforward_layernorm) if fuse_norms else None
        p_pf2 = _norm_weight_eps(self.pre_feedforward_layernorm_2) if (fuse_norms and self.enable_moe_block) else None

        if p_pa is not None and p_pf1 is not None and (not self.enable_moe_block or p_pf2 is not None):
            if self.enable_moe_block:
                assert p_pf2 is not None
                residual, mlp_in, moe_in_3d = fused_gemma4_post_attn_res_pre_ffn(
                    hidden_states, residual, p_pa[0], p_pa[1], p_pf1[0], p_pf1[1], p_pf2[0], p_pf2[1]
                )
            else:
                residual, mlp_in = fused_gemma4_post_attn_res_pre_ffn(
                    hidden_states, residual, p_pa[0], p_pa[1], p_pf1[0], p_pf1[1]
                )
                moe_in_3d = None
        else:
            hidden_states = residual + self.post_attention_layernorm(hidden_states)
            residual = hidden_states
            mlp_in = self.pre_feedforward_layernorm(residual)
            moe_in_3d = None

        if self.enable_moe_block:
            if do_overlap:
                dev_idx = residual.device.index if residual.device.index is not None else torch.cuda.current_device()
                side = _mlp_overlap_streams.get(dev_idx)
                if side is None:
                    side = torch.cuda.Stream(device=dev_idx)
                    _mlp_overlap_streams[dev_idx] = side
                current = torch.cuda.current_stream(device=dev_idx)
                side.wait_stream(current)
                with torch.cuda.stream(side):
                    mlp_in.record_stream(side)
                    mlp_out = self.mlp(mlp_in)

                hidden_states_flat = residual.reshape(-1, residual.shape[-1])
                _, top_k_weights, top_k_index = self.router(hidden_states_flat)
                moe_in = (
                    moe_in_3d.reshape(-1, residual.shape[-1])
                    if moe_in_3d is not None
                    else self.pre_feedforward_layernorm_2(hidden_states_flat)
                )
                moe_out = self.experts(moe_in, top_k_index, top_k_weights).reshape(residual.shape)

                current.wait_stream(side)
                mlp_out.record_stream(current)
            else:
                mlp_out = self.mlp(mlp_in)
                hidden_states_flat = residual.reshape(-1, residual.shape[-1])
                _, top_k_weights, top_k_index = self.router(hidden_states_flat)
                moe_in = (
                    moe_in_3d.reshape(-1, residual.shape[-1])
                    if moe_in_3d is not None
                    else self.pre_feedforward_layernorm_2(hidden_states_flat)
                )
                moe_out = self.experts(moe_in, top_k_index, top_k_weights).reshape(residual.shape)

            q1 = _norm_weight_eps(self.post_feedforward_layernorm_1) if fuse_norms else None
            q2 = _norm_weight_eps(self.post_feedforward_layernorm_2) if fuse_norms else None
            qpf = _norm_weight_eps(self.post_feedforward_layernorm) if fuse_norms else None
            if q1 is not None and q2 is not None and qpf is not None:
                fuse_scale = (not self.hidden_size_per_layer_input) and (not self.layer_scalar.requires_grad)
                hidden_states = fused_gemma4_post_ffn_merge_res_scale(
                    mlp_out,
                    moe_out,
                    residual,
                    q1[0],
                    q1[1],
                    q2[0],
                    q2[1],
                    qpf[0],
                    qpf[1],
                    self.layer_scalar if fuse_scale else None,
                )
                if fuse_scale:
                    return hidden_states
            else:
                hidden_states_1 = self.post_feedforward_layernorm_1(mlp_out)
                hidden_states_2 = self.post_feedforward_layernorm_2(moe_out)
                hidden_states = residual + self.post_feedforward_layernorm(hidden_states_1 + hidden_states_2)
        else:
            hidden_states = self.mlp(mlp_in)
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

        hidden_states = hidden_states * self.layer_scalar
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
        logger.info("Patched Gemma4TextDecoderLayer with fused norm+residual kernels and MLP/MoE side-stream overlap")
