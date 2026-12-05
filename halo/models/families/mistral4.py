"""Toolkit patches for Mistral 4 (and its ``Mistral3ForConditionalGeneration`` wrapper):

1. Fused linear cross-entropy on ``Mistral3ForConditionalGeneration`` (``HALO_MISTRAL3_FUSED_HEAD_LOSS``, default
   ``1``), avoiding materializing the ``[B*S, 131072]`` fp32 logits plane (17 GiB/GPU at 32k) that Liger skips on the
   multimodal wrapper.
2. Fused Triton MLA query RoPE + transpose + Llama-4 logarithmic query scaling, and fused Triton KV-expand + shared
   ``k_rot`` RoPE (``HALO_MISTRAL4_MLA_KERNEL``, default ``1``) on ``Mistral4Attention`` when ``cache is None``.
"""

from __future__ import annotations

from halo.models.gradient_checkpointing import apply_distributed_selective_gc

import functools
import logging
import os

import torch
import torch.nn.functional as F
import transformers.models.mistral3.modeling_mistral3 as mistral3_modeling
import transformers.models.mistral4.modeling_mistral4 as mistral4_modeling
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.kernels.mistral4_mla import (
    fused_mistral4_kv_prep,
    fused_mistral4_query_prep,
    fused_mistral4_res_add_rmsnorm,
    mistral4_mla_kernel_enabled,
)
from liger_kernel.transformers import LigerCrossEntropyLoss
from halo.model_loading.liger.cross_entropy import fused_head_ce_sum
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.head_transform import IDENTITY_HEAD_TRANSFORM, HeadTransform
from halo.models.upstream.upstream_guard import verify_upstream_parameters
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

_IDENTITY_HEAD = IDENTITY_HEAD_TRANSFORM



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


def mistral3_fused_head_enabled() -> bool:
    return os.environ.get("HALO_MISTRAL3_FUSED_HEAD_LOSS", "1").strip().lower() not in ("0", "false", "no", "off")


def _can_use_fused_mistral3_head(model, labels, shift_labels, logits_to_keep) -> bool:
    if not mistral3_fused_head_enabled():
        return False
    if labels is None and shift_labels is None:
        return False
    if not (isinstance(logits_to_keep, int) and logits_to_keep == 0):
        return False
    head = getattr(model, "lm_head", None)
    if type(head) is not torch.nn.Linear or not head.weight.is_cuda:
        return False
    return not hasattr(model, "peft_config")


def _patch_mistral3_fused_head() -> None:
    cls = mistral3_modeling.Mistral3ForConditionalGeneration
    original_forward = cls.forward
    if getattr(original_forward, "_halo_mistral3_fused_head", False):
        return

    @functools.wraps(original_forward)
    def forward(
        self,
        input_ids=None,
        pixel_values=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        labels=None,
        use_cache=None,
        logits_to_keep=0,
        image_sizes=None,
        mm_encoder_outputs=None,
        **kwargs,
    ):
        shift_labels = kwargs.get("shift_labels")
        if not _can_use_fused_mistral3_head(self, labels, shift_labels, logits_to_keep):
            return original_forward(
                self,
                input_ids=input_ids,
                pixel_values=pixel_values,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                inputs_embeds=inputs_embeds,
                labels=labels,
                use_cache=use_cache,
                logits_to_keep=logits_to_keep,
                image_sizes=image_sizes,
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
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            image_sizes=image_sizes,
            mm_encoder_outputs=mm_encoder_outputs,
            **kwargs,
        )

        hidden_states = outputs[0]
        if shift_labels is None:
            flat_hidden = hidden_states[:, :-1, :].reshape(-1, hidden_states.shape[-1])
            flat_targets = labels[:, 1:].reshape(-1)
        else:
            flat_hidden = hidden_states.reshape(-1, hidden_states.shape[-1])
            flat_targets = shift_labels.reshape(-1)

        frozen_head = not self.lm_head.weight.requires_grad and (
            self.lm_head.bias is None or not self.lm_head.bias.requires_grad
        )
        loss_sum, tok_acc, valid_count = _compact_adaptive_head_ce_sum(
            self.lm_head,
            _IDENTITY_HEAD,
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

        out = mistral3_modeling.Mistral3CausalLMOutputWithPast(
            loss=loss,
            logits=None,
            cache=outputs.cache,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            image_outputs=outputs.image_outputs,
        )
        if return_token_accuracy:
            out.token_accuracy = tok_acc
        return out

    forward._halo_mistral3_fused_head = True
    cls.forward = forward


def _patch_mistral4_attention() -> None:
    attn_cls = mistral4_modeling.Mistral4Attention
    original_forward = attn_cls.forward
    if getattr(original_forward, "_halo_mistral4_mla", False):
        return

    @functools.wraps(original_forward)
    def forward(
        self,
        hidden_states,
        position_embeddings,
        attention_mask,
        position_ids,
        cache=None,
        **kwargs,
    ):
        if (
            cache is not None
            or not mistral4_mla_kernel_enabled()
            or not hidden_states.is_cuda
            or self.qk_rope_head_dim % 2 != 0
        ):
            return original_forward(
                self,
                hidden_states=hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                **kwargs,
            )

        batch_size, seq_length = hidden_states.shape[:-1]
        cos, sin = position_embeddings
        rope_interleave = bool(self.config.rope_interleave)
        rope_params = self.config.rope_parameters or {}
        beta = rope_params.get("llama_4_scaling_beta")
        max_pos = rope_params.get("original_max_position_embeddings")

        if self.q_lora_rank is None:
            q_raw = self.q_proj(hidden_states)
        else:
            q_raw = self.q_b_proj(self.q_a_layernorm(self.q_a_proj(hidden_states)))
        q_4d = q_raw.view(batch_size, seq_length, -1, self.qk_head_dim)
        query_states = fused_mistral4_query_prep(
            q_4d,
            cos,
            sin,
            position_ids,
            d_nope=self.qk_nope_head_dim,
            d_rope=self.qk_rope_head_dim,
            rope_interleave=rope_interleave,
            beta=beta,
            max_pos=max_pos,
        )

        compressed_kv = self.kv_a_proj_with_mqa(hidden_states)
        kv_pass, k_rot = torch.split(compressed_kv, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
        kv_b_out = self.kv_b_proj(self.kv_a_layernorm(kv_pass)).view(
            batch_size, seq_length, -1, self.qk_nope_head_dim + self.v_head_dim
        )
        key_states, value_states = fused_mistral4_kv_prep(
            kv_b_out,
            k_rot,
            cos,
            sin,
            d_nope=self.qk_nope_head_dim,
            d_rope=self.qk_rope_head_dim,
            d_v=self.v_head_dim,
            rope_interleave=rope_interleave,
        )

        attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation, mistral4_modeling.eager_attention_forward
        )
        attn_output, attn_weights = attention_interface(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling,
            position_ids=position_ids,
            **kwargs,
        )
        attn_output = attn_output.reshape(batch_size, seq_length, -1).contiguous()
        attn_output = self.o_proj(attn_output)
        return attn_output, attn_weights

    forward._halo_mistral4_mla = True
    patch_layer_forward(attn_cls, forward)




def mistral4_res_norm_enabled() -> bool:
    return os.environ.get("HALO_MISTRAL4_RES_NORM", "0").strip().lower() not in ("0", "false", "no", "off")


def _patch_mistral4_decoder_layer() -> None:
    layer_cls = mistral4_modeling.Mistral4DecoderLayer
    original_forward = layer_cls.forward
    if getattr(original_forward, "_halo_mistral4_res_norm", False):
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
        if not (mistral4_res_norm_enabled() and hidden_states.is_cuda):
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
            residual, hidden_states = fused_mistral4_res_add_rmsnorm(hidden_states, residual, w, float(eps))
        else:
            hidden_states = residual + hidden_states
            residual = hidden_states
            hidden_states = post_norm(hidden_states)

        hidden_states = self.mlp(hidden_states)
        return residual + hidden_states

    forward._halo_mistral4_res_norm = True
    patch_layer_forward(layer_cls, forward)


def apply_mistral4_patches() -> None:
    if getattr(mistral4_modeling.Mistral4Attention.forward, "_halo_mistral4_mla", False):
        return
    patch = "apply_mistral4_patches"
    verify_upstream_parameters(
        mistral4_modeling.Mistral4Attention.forward,
        ("self", "hidden_states", "position_embeddings", "attention_mask", "position_ids", "cache", "kwargs"),
        patch,
    )
    verify_upstream_parameters(
        mistral3_modeling.Mistral3ForConditionalGeneration.forward,
        (
            "self",
            "input_ids",
            "pixel_values",
            "attention_mask",
            "position_ids",
            "cache",
            "inputs_embeds",
            "labels",
            "use_cache",
            "logits_to_keep",
            "image_sizes",
            "mm_encoder_outputs",
            "kwargs",
        ),
        patch,
    )
    verify_upstream_parameters(
        mistral4_modeling.Mistral4DecoderLayer.forward,
        ("self", "hidden_states", "attention_mask", "position_ids", "cache", "use_cache", "position_embeddings", "kwargs"),
        patch,
    )
    _patch_mistral4_attention()
    _patch_mistral4_decoder_layer()
    _patch_mistral3_fused_head()
    if is_global_main_process():
        logger.info("Patched Mistral 4 with fused Triton MLA RoPE/scale/KV-expand and Mistral3 fused linear CE")
