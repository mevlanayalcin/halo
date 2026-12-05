"""Toolkit patches for Gemma 4:
1. Fused Triton norm+residual kernels (``HALO_GEMMA4_FUSED_NORMS=1``): collapses 8 eager/native RMSNorm + residual +
   scale passes per MoE layer into 2 fused Triton passes with register-only backward recomputation.
2. Side-stream MLP/MoE overlap (``HALO_GEMMA4_MLP_MOE_OVERLAP=1``): overlaps the dense ``Gemma4TextMLP`` branch on a
   side CUDA stream beside the DeepEP-backed ``EPGemma4MoELayer`` branch inside ``Gemma4TextDecoderLayer.forward``.
"""

from __future__ import annotations

from halo.models.gradient_checkpointing import apply_distributed_selective_gc

import functools
import logging
import os

import torch
import torch.nn.functional as F
import transformers.models.gemma4.modeling_gemma4 as gemma4_modeling

from halo.distributed.expert_parallel.moe_layer.layer import EPMoELayerBase
from halo.kernels.gemma4_fused_norms import (
    fused_gemma4_post_attn_res_pre_ffn,
    fused_gemma4_post_ffn_merge_res_scale,
    gemma4_fused_norms_enabled,
)
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from liger_kernel.transformers import LigerCrossEntropyLoss
from halo.model_loading.liger.cross_entropy import fused_head_ce_sum
from halo.models.head_transform import HeadTransform
from halo.models.upstream.upstream_guard import verify_upstream_parameters
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

_mlp_overlap_streams: dict[int, torch.cuda.Stream] = {}


def gemma4_mlp_moe_overlap_enabled() -> bool:
    return os.environ.get("HALO_GEMMA4_MLP_MOE_OVERLAP", "0").strip().lower() not in ("0", "false", "no", "off")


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
            and (hidden_states.shape[0] * hidden_states.shape[1]) >= 2048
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





_COMPACT_DENSE_CE_CACHE: dict[float | None, LigerCrossEntropyLoss] = {}


def _head_dense_max_bytes() -> int:
    return int(os.environ.get("HALO_HEAD_DENSE_MAX_BYTES", str(1_500_000_000)))


def _get_liger_ce_sum(softcap: float | None) -> LigerCrossEntropyLoss:
    ce = _COMPACT_DENSE_CE_CACHE.get(softcap)
    if ce is None:
        if softcap is not None:
            ce = LigerCrossEntropyLoss(ignore_index=LABEL_IGNORE_INDEX, reduction="none", softcap=softcap)
        else:
            ce = LigerCrossEntropyLoss(ignore_index=LABEL_IGNORE_INDEX, reduction="none")
        _COMPACT_DENSE_CE_CACHE[softcap] = ce
    return ce


def _compact_adaptive_head_ce_sum(
    head: torch.nn.Linear,
    transform: HeadTransform,
    flat_hidden: torch.Tensor,
    flat_targets: torch.Tensor,
    *,
    frozen_head: bool,
    return_token_accuracy: bool,
) -> tuple[torch.Tensor, torch.Tensor | None, int]:
    """Compact ignored (-100) rows before lm_head, then dispatch to dense cuBLAS + LigerCE
    when the compacted logits plane fits within ``HALO_HEAD_DENSE_MAX_BYTES`` (default 1.5 GB)
    or to chunked ``fused_head_ce_sum`` on the compacted rows for long sequences."""
    keep_idx = (flat_targets != LABEL_IGNORE_INDEX).nonzero(as_tuple=False).squeeze(-1)
    valid_count = int(keep_idx.numel())
    if valid_count == 0:
        if flat_hidden.shape[0] > 0:
            zero = (flat_hidden[:1] @ head.weight[:1].T).sum().float() * 0.0
        else:
            zero = (flat_hidden.sum() + head.weight[:1].sum()).float() * 0.0
        if head.bias is not None:
            zero = zero + head.bias[:1].sum().float() * 0.0
        tok_acc = torch.zeros((), device=zero.device, dtype=torch.float32) if return_token_accuracy else None
        return zero, tok_acc, 0

    kept_hidden = flat_hidden.index_select(0, keep_idx)
    kept_targets = flat_targets.index_select(0, keep_idx)
    est_bytes = valid_count * head.out_features * kept_hidden.element_size()

    if est_bytes <= _head_dense_max_bytes():
        w, b = transform.kept_rows(head.weight, head.bias)
        if frozen_head:
            w = w.detach()
            b = None if b is None else b.detach()
        logits = F.linear(transform.scale_hidden(kept_hidden), w, b)
        if transform.logit_scale is not None:
            logits = logits * transform.logit_scale
        tok_acc = None
        if return_token_accuracy:
            # softcap(x) = c * tanh(x / c) is strictly monotonic, so argmax before softcap is exact.
            tok_acc = (logits.detach().argmax(dim=-1) == kept_targets).sum().float() / valid_count
        loss_sum = _get_liger_ce_sum(transform.softcap)(logits, kept_targets).float().sum()
        return loss_sum, tok_acc, valid_count

    loss_sum, predicted = fused_head_ce_sum(
        head,
        transform,
        kept_hidden,
        kept_targets,
        frozen_head=frozen_head,
    )
    tok_acc = None
    if return_token_accuracy:
        tok_acc = (predicted == kept_targets).sum().float() / valid_count
    return loss_sum, tok_acc, valid_count


def gemma4_fused_head_enabled() -> bool:
    return os.environ.get("HALO_GEMMA4_FUSED_HEAD_LOSS", "1").strip().lower() not in ("0", "false", "no", "off")


def _can_use_fused_gemma4_head(model, labels, shift_labels, logits_to_keep) -> bool:
    if not gemma4_fused_head_enabled():
        return False
    if labels is None and shift_labels is None:
        return False
    if not (isinstance(logits_to_keep, int) and logits_to_keep == 0):
        return False
    head = getattr(model, "lm_head", None)
    if type(head) is not torch.nn.Linear or not head.weight.is_cuda:
        return False
    return not hasattr(model, "peft_config")


def _patch_gemma4_fused_head() -> None:
    cls = gemma4_modeling.Gemma4ForConditionalGeneration
    original_forward = cls.forward
    if getattr(original_forward, "_halo_gemma4_fused_head", False):
        return

    @functools.wraps(original_forward)
    def forward(
        self,
        input_ids=None,
        pixel_values=None,
        pixel_values_videos=None,
        input_features=None,
        attention_mask=None,
        input_features_mask=None,
        position_ids=None,
        image_position_ids=None,
        video_position_ids=None,
        num_frames_per_video=None,
        cache=None,
        mm_token_type_ids=None,
        inputs_embeds=None,
        labels=None,
        use_cache=None,
        logits_to_keep=0,
        per_layer_inputs=None,
        mm_encoder_outputs=None,
        **kwargs,
    ):
        shift_labels = kwargs.get("shift_labels")
        if not _can_use_fused_gemma4_head(self, labels, shift_labels, logits_to_keep):
            return original_forward(
                self,
                input_ids=input_ids,
                pixel_values=pixel_values,
                pixel_values_videos=pixel_values_videos,
                input_features=input_features,
                attention_mask=attention_mask,
                input_features_mask=input_features_mask,
                position_ids=position_ids,
                image_position_ids=image_position_ids,
                video_position_ids=video_position_ids,
                num_frames_per_video=num_frames_per_video,
                cache=cache,
                mm_token_type_ids=mm_token_type_ids,
                inputs_embeds=inputs_embeds,
                labels=labels,
                use_cache=use_cache,
                logits_to_keep=logits_to_keep,
                per_layer_inputs=per_layer_inputs,
                mm_encoder_outputs=mm_encoder_outputs,
                **kwargs,
            )

        num_items_in_batch = kwargs.pop("num_items_in_batch", None)
        return_token_accuracy = kwargs.pop("return_token_accuracy", False)
        kwargs.pop("shift_labels", None)

        if input_ids is not None:
            apply_distributed_selective_gc(self, int(input_ids.numel()), input_ids.device)
        elif inputs_embeds is not None:
            apply_distributed_selective_gc(self, int(inputs_embeds.shape[0] * inputs_embeds.shape[1]), inputs_embeds.device)
        outputs = self.model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            pixel_values_videos=pixel_values_videos,
            input_features=input_features,
            attention_mask=attention_mask,
            input_features_mask=input_features_mask,
            position_ids=position_ids,
            cache=cache,
            mm_token_type_ids=mm_token_type_ids,
            inputs_embeds=inputs_embeds,
            per_layer_inputs=per_layer_inputs,
            labels=labels,
            use_cache=use_cache,
            image_position_ids=image_position_ids,
            video_position_ids=video_position_ids,
            num_frames_per_video=num_frames_per_video,
            mm_encoder_outputs=mm_encoder_outputs,
            logits_to_keep=logits_to_keep,
            return_dict=True,
            **kwargs,
        )

        hidden_states = outputs.last_hidden_state
        if shift_labels is None:
            flat_hidden = hidden_states[:, :-1, :].reshape(-1, hidden_states.shape[-1])
            flat_targets = labels[:, 1:].reshape(-1)
        else:
            flat_hidden = hidden_states.reshape(-1, hidden_states.shape[-1])
            flat_targets = shift_labels.reshape(-1)

        softcap = getattr(self.config.get_text_config(), "final_logit_softcapping", None)
        transform = HeadTransform(softcap=float(softcap) if softcap is not None else None)
        frozen_head = not self.lm_head.weight.requires_grad and (
            self.lm_head.bias is None or not self.lm_head.bias.requires_grad
        )
        loss_sum, tok_acc, valid_count = _compact_adaptive_head_ce_sum(
            self.lm_head,
            transform,
            flat_hidden,
            flat_targets,
            frozen_head=frozen_head,
            return_token_accuracy=bool(return_token_accuracy),
        )
        if num_items_in_batch is not None:
            denom = (
                num_items_in_batch.to(loss_sum.device)
                if isinstance(num_items_in_batch, torch.Tensor)
                else num_items_in_batch
            )
            loss = loss_sum / denom
        else:
            loss = loss_sum / max(valid_count, 1)

        out = gemma4_modeling.Gemma4CausalLMOutputWithPast(
            loss=loss,
            logits=None,
            cache=outputs.cache,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            image_outputs=outputs.image_outputs,
            shared_kv_states=outputs.shared_kv_states,
            router_logits=outputs.router_logits,
        )
        if return_token_accuracy:
            out.token_accuracy = tok_acc
        return out

    forward._halo_gemma4_fused_head = True
    cls.forward = forward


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
    _patch_gemma4_fused_head()
    if is_global_main_process():
        logger.info("Patched Gemma4ForConditionalGeneration with ignored-row compacted adaptive head CE (softcap) and decoder layer")
