"""Toolkit patch for GPT-OSS:
Fused linear cross-entropy on ``GptOssForCausalLM`` (``HALO_GPTOSS_FUSED_HEAD_LOSS``, default ``0``; opt-in), eliminating the
``[B*S, 201088]`` logits plane (13.2 GiB/GPU at 16k, 26.4 GiB/GPU at 32k) while preserving exact MoE
``load_balancing_loss_func`` auxiliary loss and ``return_token_accuracy``."""

from __future__ import annotations

import functools
import logging
import os

import torch
import transformers.models.gpt_oss.modeling_gpt_oss as gpt_oss_modeling

from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.model_loading.liger.cross_entropy import fused_head_ce_sum
from halo.models.head_transform import IDENTITY_HEAD_TRANSFORM
from halo.models.upstream.upstream_guard import verify_upstream_parameters
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)
_IDENTITY_HEAD = IDENTITY_HEAD_TRANSFORM


def gptoss_fused_head_enabled() -> bool:
    return os.environ.get("HALO_GPTOSS_FUSED_HEAD_LOSS", "0").strip().lower() not in ("0", "false", "no", "off")


def _can_use_fused_gptoss_head(model, labels, shift_labels, logits_to_keep) -> bool:
    if not gptoss_fused_head_enabled():
        return False
    if labels is None and shift_labels is None:
        return False
    if not (isinstance(logits_to_keep, int) and logits_to_keep == 0):
        return False
    head = getattr(model, "lm_head", None)
    if not isinstance(head, torch.nn.Linear) or not head.weight.is_cuda:
        return False
    return not any(getattr(m, "base_layer", None) is head for m in model.modules())


def _patch_gpt_oss_fused_head() -> None:
    cls = gpt_oss_modeling.GptOssForCausalLM
    original_forward = cls.forward
    if getattr(original_forward, "_halo_gptoss_fused_head", False):
        return

    @functools.wraps(original_forward)
    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        labels=None,
        use_cache=None,
        output_router_logits=None,
        logits_to_keep=0,
        **kwargs,
    ):
        shift_labels = kwargs.get("shift_labels")
        if not _can_use_fused_gptoss_head(self, labels, shift_labels, logits_to_keep):
            return original_forward(
                self,
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                inputs_embeds=inputs_embeds,
                labels=labels,
                use_cache=use_cache,
                output_router_logits=output_router_logits,
                logits_to_keep=logits_to_keep,
                **kwargs,
            )

        num_items_in_batch = kwargs.pop("num_items_in_batch", None)
        return_token_accuracy = kwargs.pop("return_token_accuracy", False)
        kwargs.pop("shift_labels", None)

        output_router_logits = (
            output_router_logits if output_router_logits is not None else self.config.output_router_logits
        )
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_router_logits=output_router_logits,
            **kwargs,
        )

        hidden_states = outputs.last_hidden_state
        if shift_labels is None:
            flat_hidden = hidden_states[:, :-1, :].reshape(-1, hidden_states.shape[-1])
            flat_targets = labels[:, 1:].reshape(-1)
        else:
            flat_hidden = hidden_states.reshape(-1, hidden_states.shape[-1])
            flat_targets = shift_labels.reshape(-1)

        frozen_head = not self.lm_head.weight.requires_grad and (
            self.lm_head.bias is None or not self.lm_head.bias.requires_grad
        )
        loss_sum, predicted_tokens = fused_head_ce_sum(
            self.lm_head,
            _IDENTITY_HEAD,
            flat_hidden,
            flat_targets,
            frozen_head=frozen_head,
        )
        if num_items_in_batch is not None:
            denom = (
                num_items_in_batch.to(loss_sum.device)
                if isinstance(num_items_in_batch, torch.Tensor)
                else num_items_in_batch
            )
            loss = loss_sum / denom
        else:
            valid = (flat_targets != LABEL_IGNORE_INDEX).sum().clamp(min=1)
            loss = loss_sum / valid

        aux_loss = None
        if output_router_logits:
            aux_loss = gpt_oss_modeling.load_balancing_loss_func(
                outputs.router_logits,
                self.num_experts,
                self.num_experts_per_tok,
                attention_mask,
            )
            loss = loss + self.router_aux_loss_coef * aux_loss.to(loss.device)

        out = gpt_oss_modeling.MoeCausalLMOutputWithPast(
            loss=loss,
            aux_loss=aux_loss,
            logits=None,
            cache=outputs.cache,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            router_logits=outputs.router_logits,
        )
        if return_token_accuracy:
            valid_mask = flat_targets != LABEL_IGNORE_INDEX
            valid_count = valid_mask.sum().clamp(min=1)
            out.token_accuracy = ((predicted_tokens == flat_targets) & valid_mask).sum().float() / valid_count
        return out

    forward._halo_gptoss_fused_head = True
    cls.forward = forward


def apply_gpt_oss_patches() -> None:
    if getattr(gpt_oss_modeling.GptOssForCausalLM.forward, "_halo_gptoss_fused_head", False):
        return
    verify_upstream_parameters(
        gpt_oss_modeling.GptOssForCausalLM.forward,
        (
            "self",
            "input_ids",
            "attention_mask",
            "position_ids",
            "cache",
            "inputs_embeds",
            "labels",
            "use_cache",
            "output_router_logits",
            "logits_to_keep",
            "kwargs",
        ),
        "apply_gpt_oss_patches",
    )
    _patch_gpt_oss_fused_head()
    if is_global_main_process():
        logger.info("Patched GptOssForCausalLM with fused linear cross-entropy + exact MoE aux_loss")
