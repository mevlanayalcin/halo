"""Toolkit patches for Mistral 4 (and its ``Mistral3ForConditionalGeneration`` wrapper):

1. Fused linear cross-entropy on ``Mistral3ForConditionalGeneration`` (``HALO_MISTRAL3_FUSED_HEAD_LOSS``, default
   ``1``), avoiding materializing the ``[B*S, 131072]`` fp32 logits plane (17 GiB/GPU at 32k) that Liger skips on the
   multimodal wrapper.
2. Fused Triton MLA query RoPE + transpose + Llama-4 logarithmic query scaling, and fused Triton KV-expand + shared
   ``k_rot`` RoPE (``HALO_MISTRAL4_MLA_KERNEL``, default ``1``) on ``Mistral4Attention`` when ``cache is None``.
3. Fused Ministral-3 dense RMSNorm/ResAdd, zero-copy strided RoPE+Llama4Scale, fused packed QKV/SwiGLU LoRA
   (``_M3FusedPackedLoRAMLPFn`` with 3-tier ``NO_GC`` / ``ATTN_LIVE+GU_REPLAY`` / ``FULL_GC``), direct GQA SDPA,
   and frozen-vision text-only offload.
"""

from __future__ import annotations

import functools
import logging

import torch
import torch.nn.functional as F
import transformers.models.ministral3.modeling_ministral3 as m3_modeling
import transformers.models.mistral3.modeling_mistral3 as mistral3_modeling
import transformers.models.mistral4.modeling_mistral4 as mistral4_modeling
import triton
from liger_kernel.ops import cross_entropy as _liger_ce
from liger_kernel.transformers import LigerCrossEntropyLoss
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from halo.env import env_flag, env_float, env_int
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.kernels.ministral3_fused import (
    fused_ministral3_res_add_rmsnorm,
    fused_ministral3_rmsnorm,
    fused_ministral3_rope_scale,
    fused_packed_silu_mul,
    fused_packed_silu_mul_bwd_with_act,
    fused_packed_silu_mul_bwd_with_act_drop,
    fused_packed_silu_mul_fwd_drop_raw,
    fused_packed_silu_mul_fwd_raw,
    fused_philox_dropout_bwd_add_,
    fused_philox_dropout_raw,
    ministral3_fused_enabled,
)
from halo.kernels.mistral4_mla import (
    fused_mistral4_kv_prep,
    fused_mistral4_query_prep,
    fused_mistral4_res_add_rmsnorm,
    mistral4_mla_kernel_enabled,
)
from halo.models.gradient_checkpointing import apply_distributed_selective_gc, patch_layer_forward
from halo.models.head_transform import IDENTITY_HEAD_TRANSFORM, HeadTransform, fused_head_ce_sum
from halo.models.upstream.upstream_guard import verify_upstream_parameters
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

_IDENTITY_HEAD = IDENTITY_HEAD_TRANSFORM



_compact_dense_ce_cache: dict[float | None, LigerCrossEntropyLoss] = {}


def _head_dense_max_bytes() -> int:
    return env_int("HALO_HEAD_DENSE_MAX_BYTES", 1_500_000_000)


def _get_liger_ce_sum(softcap: float | None) -> LigerCrossEntropyLoss:
    ce = _compact_dense_ce_cache.get(softcap)
    if ce is None:
        if softcap is not None:
            ce = LigerCrossEntropyLoss(ignore_index=LABEL_IGNORE_INDEX, reduction="none", softcap=softcap)
        else:
            ce = LigerCrossEntropyLoss(ignore_index=LABEL_IGNORE_INDEX, reduction="none")
        _compact_dense_ce_cache[softcap] = ce
    return ce



class _ChunkedFrozenHeadCESumFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h_valid, weight, targets_valid, softcap, ignore_index, chunk_size):
        liger_cross_entropy_kernel = _liger_ce.liger_cross_entropy_kernel
        max_fused_size = getattr(_liger_ce, "MAX_FUSED_SIZE", 65536 // 2)
        infer_device_arch = getattr(_liger_ce, "infer_device_arch", lambda: "blackwell" if torch.cuda.get_device_capability()[0] >= 10 else "hopper")
        is_hip = getattr(_liger_ce, "is_hip", lambda: False)
        M, _H = h_valid.shape
        _pre_pack = getattr(weight, "_halo_sm120_fp8_head_pack", None) or (
            getattr(weight._base, "_halo_sm120_fp8_head_pack", None) if weight._base is not None else None
        )
        V = int(_pre_pack[4]) if _pre_pack is not None else int(weight.shape[0])
        c_max = min(M, max(1, int(chunk_size)))
        h2 = h_valid.contiguous()
        t2 = targets_valid.contiguous()
        use_fp8_head = (
            h2.is_cuda
            and h2.dtype == torch.bfloat16
            and h2.shape[1] % 16 == 0
            and torch.cuda.get_device_capability(h2.device)[0] >= 12
            and env_flag("HALO_SM120_FP8_HEAD", default=True)
        )
        V_pad = ((V + 15) // 16) * 16 if use_fp8_head else V
        if use_fp8_head:
            from halo.kernels.sm120_fp8_linear import quantize_rowwise_fp8
            if _pre_pack is None:
                with torch.no_grad():
                    w_src = weight if V_pad == V else F.pad(weight, (0, 0, 0, V_pad - V))
                    wf_q, wf_s = quantize_rowwise_fp8(w_src)
                    wb_q, wb_s = quantize_rowwise_fp8(w_src.t().contiguous())
                    _pre_pack = (wf_q.t(), wf_s.t().contiguous(), wb_q.t(), wb_s.t().contiguous(), V)
                setattr(weight, "_halo_sm120_fp8_head_pack", _pre_pack)
            wf_qt, wf_st, wb_qt, wb_st, _ = _pre_pack
        logits_buf = torch.empty((c_max, V_pad), device=h2.device, dtype=h2.dtype)
        loss_1d = torch.zeros((c_max,), device=h2.device, dtype=torch.float32)
        dh = torch.empty_like(h2)
        dummy_acc = torch.empty((1,), device=h2.device, dtype=torch.float32)
        dummy_pred = torch.empty((1,), device=h2.device, dtype=torch.int64)
        block_size = min(max_fused_size, triton.next_power_of_2(V))
        ce_num_warps = 16 if is_hip() else (8 if (logits_buf.element_size() == 2 and infer_device_arch().startswith("blackwell")) else 32)
        has_softcap = softcap is not None
        sc_val = float(softcap) if has_softcap else 0.0
        total_loss = torch.zeros((), device=h2.device, dtype=torch.float32)
        for s in range(0, M, c_max):
            e = min(s + c_max, M)
            c_len = e - s
            lc_full = logits_buf[:c_len]
            lc = lc_full[:, :V] if V_pad != V else lc_full
            tc = t2[s:e]
            loss_1d[:c_len].zero_()
            if use_fp8_head and c_len % 16 == 0:
                hq, hs = quantize_rowwise_fp8(h2[s:e])
                torch._scaled_mm(hq, wf_qt, scale_a=hs, scale_b=wf_st, out_dtype=h2.dtype, out=lc_full)
            elif use_fp8_head:
                pad = (16 - (c_len % 16)) % 16
                hp = F.pad(h2[s:e], (0, 0, 0, pad))
                hq, hs = quantize_rowwise_fp8(hp)
                lc_full.copy_(torch._scaled_mm(hq, wf_qt, scale_a=hs, scale_b=wf_st, out_dtype=h2.dtype)[:c_len])
            else:
                torch.mm(h2[s:e], weight.T, out=lc)
            liger_cross_entropy_kernel[(c_len,)](
                X_ptr=lc, X_stride=lc.stride(-2), Y_ptr=tc, Y_stride=tc.stride(-1),
                weight_ptr=None, loss_ptr=loss_1d, z_loss_ptr=None, loss_stride=1,
                token_accuracy_ptr=dummy_acc, token_accuracy_stride=0,
                predicted_tokens_ptr=dummy_pred, predicted_tokens_stride=0,
                n_cols=V, n_non_ignore=c_len, sum_non_ignore_weight=c_len,
                ignore_index=ignore_index, weight_sum=0.0, lse_square_scale=0.0,
                label_smoothing=0.0, reduction="sum", softcap=sc_val,
                RETURN_Z_LOSS=False, RETURN_TOKEN_ACCURACY=False, RETURN_PREDICTED_TOKENS=False,
                BLOCK_SIZE=block_size, HAS_WEIGHT=False, HAS_SOFTCAPPING=has_softcap,
                HAS_GRADIENTS=True, num_warps=ce_num_warps,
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
                torch.mm(lc, weight, out=dh[s:e])
        del logits_buf, loss_1d
        ctx.save_for_backward(dh)
        return total_loss

    @staticmethod
    def backward(ctx, grad_loss):
        (dh,) = ctx.saved_tensors
        return dh * grad_loss.to(dh.dtype), None, None, None, None, None


def _fast_chunked_frozen_ce_sum(head, transform, kept_hidden, kept_targets, *, frozen_head: bool, return_token_accuracy: bool):
    if not (
        frozen_head and not return_token_accuracy and kept_hidden.is_cuda
        and getattr(head, "bias", None) is None and transform.vocab_size is None
        and env_flag("HALO_FAST_FROZEN_CE", default=True)
    ):
        return None
    M = int(kept_hidden.shape[0])
    V = int(head.weight.shape[0])
    elem_b = kept_hidden.element_size()
    dev = kept_hidden.device
    free_bytes = max(0, torch.cuda.get_device_properties(dev).total_memory - torch.cuda.memory_allocated(dev))
    if M <= 16384 and M >= 4096 and free_bytes >= int(4.5 * (1024**3)) and 4096 * V * elem_b <= free_bytes // 2:
        chunk = 4096
    elif M <= 16384 and M >= 2048 and free_bytes >= int(2.8 * (1024**3)) and 2048 * V * elem_b <= free_bytes // 2:
        chunk = 2048
    else:
        chunk = 1024
    fused_h = transform.scale_hidden(kept_hidden)
    if transform.logit_scale is not None:
        fused_h = fused_h * transform.logit_scale
    return _ChunkedFrozenHeadCESumFn.apply(
        fused_h, head.weight, kept_targets, transform.softcap, LABEL_IGNORE_INDEX, min(M, chunk)
    )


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
    if torch.cuda.is_current_stream_capturing():
        fast_loss = _fast_chunked_frozen_ce_sum(
            head, transform, flat_hidden, flat_targets, frozen_head=frozen_head, return_token_accuracy=return_token_accuracy
        )
        if fast_loss is not None:
            return fast_loss, None, int(flat_targets.numel())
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
    fast_loss = _fast_chunked_frozen_ce_sum(
        head, transform, kept_hidden, kept_targets, frozen_head=frozen_head, return_token_accuracy=return_token_accuracy
    )
    if fast_loss is not None:
        return fast_loss, None, valid_count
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
    return env_flag("HALO_MISTRAL3_FUSED_HEAD_LOSS", default=True)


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
    return not getattr(head, "active_adapter", None)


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
        kwargs.pop("return_dict", None)

        _maybe_offload_frozen_mistral3_vision(self, pixel_values is None)
        if input_ids is not None:
            _apply_ministral3_selective_gc(self, int(input_ids.numel()), input_ids.device, seq_len=int(input_ids.shape[-1]))
        elif inputs_embeds is not None:
            _apply_ministral3_selective_gc(self, int(inputs_embeds.shape[0] * inputs_embeds.shape[1]), inputs_embeds.device, seq_len=int(inputs_embeds.shape[1]))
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
    patch_layer_forward(cls, forward)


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
    return env_flag("HALO_MISTRAL4_RES_NORM", default=False)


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


def _m3_is_plain_frozen_linear(mod) -> bool:
    return (
        type(mod) is torch.nn.Linear
        and mod.bias is None
        and not mod.weight.requires_grad
        and mod.weight.is_cuda
    )


def _m3_extract_vanilla_lora(mod):
    if not hasattr(mod, "base_layer") or not hasattr(mod, "lora_A") or not hasattr(mod, "lora_B"):
        return None
    if getattr(mod, "merged", False) or getattr(mod, "disable_adapters", False):
        return None
    active = getattr(mod, "active_adapters", None)
    if not active or len(active) != 1:
        return None
    name = active[0]
    if name not in mod.lora_A or name not in mod.lora_B:
        return None
    dora_dict = getattr(mod, "use_dora", None)
    if dora_dict is not None and name in dora_dict and dora_dict[name]:
        return None
    drop_dict = getattr(mod, "lora_dropout", None)
    drop = drop_dict[name] if (drop_dict is not None and name in drop_dict) else None
    if drop is not None and (isinstance(drop, torch.nn.Identity) or float(getattr(drop, "p", 0.0)) == 0.0):
        drop = None
    base = mod.base_layer
    if not _m3_is_plain_frozen_linear(base):
        return None
    a = mod.lora_A[name]
    b = mod.lora_B[name]
    if type(a) is not torch.nn.Linear or type(b) is not torch.nn.Linear or a.bias is not None or b.bias is not None:
        return None
    s = float(mod.scaling[name])
    return base, a, b, s, drop


class _M3Packed2ProjLinearLoRAFn(torch.autograd.Function):
    """Fused frozen packed 2-proj GEMM + BF16 Tensor-Core in-place LoRA addmm (supports optional x_lora dropout)."""

    @staticmethod
    def forward(ctx, x, w_packed, widths, wa1, wa2, wb1, wb2, s1, s2, x_lora=None):
        orig_shape = x.shape
        x2 = x.reshape(-1, orig_shape[-1])
        xl2 = x2 if x_lora is None else x_lora.reshape(-1, orig_shape[-1])
        x_dt = x2.dtype
        wg, wu = widths
        y2 = F.linear(x2, w_packed)
        w_a = torch.cat((wa1, wa2), dim=0)
        w_a_c = w_a if w_a.dtype == x_dt else w_a.to(x_dt)
        r1, r2 = wa1.shape[0], wa2.shape[0]
        h1, h2 = F.linear(xl2, w_a_c).split((r1, r2), dim=-1)
        wb1_c = wb1 if wb1.dtype == x_dt else wb1.to(x_dt)
        wb2_c = wb2 if wb2.dtype == x_dt else wb2.to(x_dt)
        torch.addmm(y2[:, :wg], h1, wb1_c.T, alpha=s1, out=y2[:, :wg])
        torch.addmm(y2[:, wg:], h2, wb2_c.T, alpha=s2, out=y2[:, wg:])
        ctx.has_sep_xl = x_lora is not None
        ctx.scales = (s1, s2)
        ctx.ranks = (r1, r2)
        ctx.widths = (wg, wu)
        ctx.w_dtypes = (wa1.dtype, wa2.dtype, wb1.dtype, wb2.dtype)
        ctx.save_for_backward(xl2, h1, h2, w_packed, w_a_c, wb1_c, wb2_c)
        return y2.view(*orig_shape[:-1], wg + wu)

    @staticmethod
    def backward(ctx, gy):
        xl2, h1, h2, w_packed, w_a_c, wb1_c, wb2_c = ctx.saved_tensors
        s1, s2 = ctx.scales
        r1, r2 = ctx.ranks
        wg, wu = ctx.widths
        dt_a1, dt_a2, dt_b1, dt_b2 = ctx.w_dtypes
        x_dt = xl2.dtype
        gy2 = gy.reshape(-1, wg + wu)
        if gy2.dtype != x_dt:
            gy2 = gy2.to(x_dt)
        g1, g2 = gy2.split((wg, wu), dim=-1)
        dwb1 = (g1.T @ h1) * s1
        dwb2 = (g2.T @ h2) * s2
        if dwb1.dtype != dt_b1:
            dwb1 = dwb1.to(dt_b1)
        if dwb2.dtype != dt_b2:
            dwb2 = dwb2.to(dt_b2)
        dha = torch.cat(((g1 @ wb1_c) * s1, (g2 @ wb2_c) * s2), dim=-1)
        dwa = dha.T @ xl2
        dwa1, dwa2 = dwa.split((r1, r2), dim=0)
        if dwa1.dtype != dt_a1:
            dwa1 = dwa1.to(dt_a1)
        if dwa2.dtype != dt_a2:
            dwa2 = dwa2.to(dt_a2)
        dx = None
        dxl = None
        if ctx.has_sep_xl:
            if ctx.needs_input_grad[0]:
                dx2 = F.linear(gy2, w_packed.T)
                dx = dx2.view(*gy.shape[:-1], xl2.shape[-1])
                if dx.dtype != gy.dtype:
                    dx = dx.to(gy.dtype)
            if ctx.needs_input_grad[9]:
                dxl2 = dha @ w_a_c
                dxl = dxl2.view(*gy.shape[:-1], xl2.shape[-1])
                if dxl.dtype != gy.dtype:
                    dxl = dxl.to(gy.dtype)
        elif ctx.needs_input_grad[0]:
            dx2 = F.linear(gy2, w_packed.T)
            torch.addmm(dx2, dha, w_a_c, out=dx2)
            dx = dx2.view(*gy.shape[:-1], xl2.shape[-1])
            if dx.dtype != gy.dtype:
                dx = dx.to(gy.dtype)
        return dx, None, None, dwa1, dwa2, dwb1, dwb2, None, None, dxl


class _M3Packed3ProjLinearLoRAFn(torch.autograd.Function):
    """Fused frozen packed 3-proj QKV GEMM + BF16 Tensor-Core LoRA addmm with zero-memory Philox dropout."""

    @staticmethod
    def forward(
        ctx,
        x,
        w_packed,
        widths,
        wa1,
        wa2,
        wa3,
        wb1,
        wb2,
        wb3,
        s1,
        s2,
        s3,
        x_lora=None,
        drop_p: float = 0.0,
        drop_seed: int = 0,
    ):
        orig_shape = x.shape
        x2 = x.reshape(-1, orig_shape[-1])
        x_dt = x2.dtype
        wq, wk, wv = widths
        y2 = F.linear(x2, w_packed)
        w_a = torch.cat((wa1, wa2, wa3), dim=0)
        w_a_c = w_a if w_a.dtype == x_dt else w_a.to(x_dt)
        r1, r2, r3 = wa1.shape[0], wa2.shape[0], wa3.shape[0]
        if x_lora is not None:
            xl_in = x_lora.reshape(-1, orig_shape[-1])
        elif drop_p > 0.0:
            xl_in = fused_philox_dropout_raw(x2, drop_seed, drop_p)
        else:
            xl_in = x2
        h1, h2, h3 = F.linear(xl_in, w_a_c).split((r1, r2, r3), dim=-1)
        if x_lora is None and drop_p > 0.0:
            del xl_in
        wb1_c = wb1 if wb1.dtype == x_dt else wb1.to(x_dt)
        wb2_c = wb2 if wb2.dtype == x_dt else wb2.to(x_dt)
        wb3_c = wb3 if wb3.dtype == x_dt else wb3.to(x_dt)
        torch.addmm(y2[:, :wq], h1, wb1_c.T, alpha=s1, out=y2[:, :wq])
        torch.addmm(y2[:, wq : wq + wk], h2, wb2_c.T, alpha=s2, out=y2[:, wq : wq + wk])
        torch.addmm(y2[:, wq + wk :], h3, wb3_c.T, alpha=s3, out=y2[:, wq + wk :])
        ctx.has_sep_xl = x_lora is not None
        ctx.drop_p = 0.0 if x_lora is not None else float(drop_p)
        ctx.drop_seed = int(drop_seed)
        ctx.scales = (s1, s2, s3)
        ctx.ranks = (r1, r2, r3)
        ctx.widths = (wq, wk, wv)
        ctx.w_dtypes = (wa1.dtype, wa2.dtype, wa3.dtype, wb1.dtype, wb2.dtype, wb3.dtype)
        saved_x = x_lora.reshape(-1, orig_shape[-1]) if x_lora is not None else x2
        ctx.save_for_backward(saved_x, h1, h2, h3, w_packed, w_a_c, wb1_c, wb2_c, wb3_c)
        q, k, v = y2.view(*orig_shape[:-1], wq + wk + wv).split((wq, wk, wv), dim=-1)
        return q, k, v

    @staticmethod
    def backward(ctx, gq, gk, gv):
        xl2, h1, h2, h3, w_packed, w_a_c, wb1_c, wb2_c, wb3_c = ctx.saved_tensors
        s1, s2, s3 = ctx.scales
        r1, r2, r3 = ctx.ranks
        wq, wk, wv = ctx.widths
        dt_a1, dt_a2, dt_a3, dt_b1, dt_b2, dt_b3 = ctx.w_dtypes
        x_dt = xl2.dtype
        g1 = gq.reshape(-1, wq)
        g2 = gk.reshape(-1, wk)
        g3 = gv.reshape(-1, wv)
        if g1.dtype != x_dt:
            g1 = g1.to(x_dt)
        if g2.dtype != x_dt:
            g2 = g2.to(x_dt)
        if g3.dtype != x_dt:
            g3 = g3.to(x_dt)
        gy2 = torch.cat((g1, g2, g3), dim=-1)
        dwb1 = (g1.T @ h1) * s1
        dwb2 = (g2.T @ h2) * s2
        dwb3 = (g3.T @ h3) * s3
        if dwb1.dtype != dt_b1:
            dwb1 = dwb1.to(dt_b1)
        if dwb2.dtype != dt_b2:
            dwb2 = dwb2.to(dt_b2)
        if dwb3.dtype != dt_b3:
            dwb3 = dwb3.to(dt_b3)
        dha = torch.cat(((g1 @ wb1_c) * s1, (g2 @ wb2_c) * s2, (g3 @ wb3_c) * s3), dim=-1)
        if ctx.drop_p > 0.0:
            xd = fused_philox_dropout_raw(xl2, ctx.drop_seed, ctx.drop_p)
            dwa = dha.T @ xd
            del xd
        else:
            dwa = dha.T @ xl2
        dwa1, dwa2, dwa3 = dwa.split((r1, r2, r3), dim=0)
        if dwa1.dtype != dt_a1:
            dwa1 = dwa1.to(dt_a1)
        if dwa2.dtype != dt_a2:
            dwa2 = dwa2.to(dt_a2)
        if dwa3.dtype != dt_a3:
            dwa3 = dwa3.to(dt_a3)
        dx = None
        dxl = None
        if ctx.has_sep_xl:
            if ctx.needs_input_grad[0]:
                dx2 = F.linear(gy2, w_packed.T)
                dx = dx2.view(*gq.shape[:-1], xl2.shape[-1])
                if dx.dtype != gq.dtype:
                    dx = dx.to(gq.dtype)
            if ctx.needs_input_grad[12]:
                dxl2 = dha @ w_a_c
                dxl = dxl2.view(*gq.shape[:-1], xl2.shape[-1])
                if dxl.dtype != gq.dtype:
                    dxl = dxl.to(gq.dtype)
        elif ctx.needs_input_grad[0]:
            dx2 = F.linear(gy2, w_packed.T)
            if ctx.drop_p > 0.0:
                dxl2 = dha @ w_a_c
                fused_philox_dropout_bwd_add_(dx2, dxl2, ctx.drop_seed, ctx.drop_p)
                del dxl2
            else:
                torch.addmm(dx2, dha, w_a_c, out=dx2)
            dx = dx2.view(*gq.shape[:-1], xl2.shape[-1])
            if dx.dtype != gq.dtype:
                dx = dx.to(gq.dtype)
        return dx, None, None, dwa1, dwa2, dwa3, dwb1, dwb2, dwb3, None, None, None, dxl, None, None


class _M3Packed1ProjLinearLoRAFn(torch.autograd.Function):
    """Fused frozen 1-proj GEMM + BF16 Tensor-Core LoRA addmm with zero-memory Philox dropout."""

    @staticmethod
    def forward(ctx, x, w_base, wa, wb, scale, x_lora=None, drop_p: float = 0.0, drop_seed: int = 0):
        orig_shape = x.shape
        x2 = x.reshape(-1, orig_shape[-1])
        x_dt = x2.dtype
        y2 = F.linear(x2, w_base)
        wa_c = wa if wa.dtype == x_dt else wa.to(x_dt)
        wb_c = wb if wb.dtype == x_dt else wb.to(x_dt)
        if x_lora is not None:
            xl_in = x_lora.reshape(-1, orig_shape[-1])
        elif drop_p > 0.0:
            xl_in = fused_philox_dropout_raw(x2, drop_seed, drop_p)
        else:
            xl_in = x2
        ha = F.linear(xl_in, wa_c)
        if x_lora is None and drop_p > 0.0:
            del xl_in
        torch.addmm(y2, ha, wb_c.T, alpha=scale, out=y2)
        ctx.has_sep_xl = x_lora is not None
        ctx.drop_p = 0.0 if x_lora is not None else float(drop_p)
        ctx.drop_seed = int(drop_seed)
        ctx.scale = scale
        ctx.w_dtypes = (wa.dtype, wb.dtype)
        saved_x = x_lora.reshape(-1, orig_shape[-1]) if x_lora is not None else x2
        ctx.save_for_backward(saved_x, ha, w_base, wa_c, wb_c)
        return y2.view(*orig_shape[:-1], w_base.shape[0])

    @staticmethod
    def backward(ctx, gy):
        xl2, ha, w_base, wa_c, wb_c = ctx.saved_tensors
        s = ctx.scale
        dt_a, dt_b = ctx.w_dtypes
        x_dt = xl2.dtype
        gy2 = gy.reshape(-1, w_base.shape[0])
        if gy2.dtype != x_dt:
            gy2 = gy2.to(x_dt)
        dwb = (gy2.T @ ha) * s
        if dwb.dtype != dt_b:
            dwb = dwb.to(dt_b)
        dha = (gy2 @ wb_c) * s
        if ctx.drop_p > 0.0:
            xd = fused_philox_dropout_raw(xl2, ctx.drop_seed, ctx.drop_p)
            dwa = dha.T @ xd
            del xd
        else:
            dwa = dha.T @ xl2
        if dwa.dtype != dt_a:
            dwa = dwa.to(dt_a)
        dx = None
        dxl = None
        if ctx.has_sep_xl:
            if ctx.needs_input_grad[0]:
                dx2 = F.linear(gy2, w_base.T)
                dx = dx2.view(*gy.shape[:-1], xl2.shape[-1])
                if dx.dtype != gy.dtype:
                    dx = dx.to(gy.dtype)
            if ctx.needs_input_grad[5]:
                dxl2 = dha @ wa_c
                dxl = dxl2.view(*gy.shape[:-1], xl2.shape[-1])
                if dxl.dtype != gy.dtype:
                    dxl = dxl.to(gy.dtype)
        elif ctx.needs_input_grad[0]:
            dx2 = F.linear(gy2, w_base.T)
            if ctx.drop_p > 0.0:
                dxl2 = dha @ wa_c
                fused_philox_dropout_bwd_add_(dx2, dxl2, ctx.drop_seed, ctx.drop_p)
                del dxl2
            else:
                torch.addmm(dx2, dha, wa_c, out=dx2)
            dx = dx2.view(*gy.shape[:-1], xl2.shape[-1])
            if dx.dtype != gy.dtype:
                dx = dx.to(gy.dtype)
        return dx, None, dwa, dwb, None, dxl, None, None


_m3_drop_counter: int = 0


def _next_m3_drop_seed() -> int:
    global _m3_drop_counter
    _m3_drop_counter = (_m3_drop_counter + 1) & 0x7FFFFFFF
    return ((int(torch.initial_seed()) ^ (_m3_drop_counter * 2654435761)) & 0x7FFFFFFF) or 1


class _M3FusedPackedLoRAMLPFn(torch.autograd.Function):
    """Fused frozen packed gate+up + SwiGLU + down LoRA autograd function (with zero-memory Philox down-dropout).

    - ``save_gu=True`` (NO_GC): drops ``act``, ``act_drop``, and dropout mask (saving up to 2.5 GiB/layer @ 32k)
      and replays them in a single Triton backward pass.
    - ``save_gu=False`` (GU_REPLAY): also drops ``gu`` (saving up to 4.5 GiB/layer @ 32k) and replays only the
      single packed ``gate+up`` GEMM in backward while keeping Attention and ``down_proj`` uncheckpointed.
    """

    @staticmethod
    def forward(
        ctx,
        x,
        w_gu,
        widths_gu,
        w_down,
        wa_g,
        wa_u,
        wb_g,
        wb_u,
        wa_d,
        wb_d,
        sg,
        su,
        sd,
        x_lora=None,
        save_gu: bool = True,
        down_drop_p: float = 0.0,
        down_seed: int = 0,
        gu_drop_p: float = 0.0,
        gu_seed: int = 0,
    ):
        orig_shape = x.shape
        x2 = x.reshape(-1, orig_shape[-1])
        xl2 = x2 if x_lora is None else x_lora.reshape(-1, orig_shape[-1])
        x_dt = x2.dtype
        wg, wu = widths_gu
        gu = F.linear(x2, w_gu)
        w_a_gu = torch.cat((wa_g, wa_u), dim=0)
        w_a_gu_c = w_a_gu if w_a_gu.dtype == x_dt else w_a_gu.to(x_dt)
        rg, ru = wa_g.shape[0], wa_u.shape[0]
        if x_lora is None and gu_drop_p > 0.0:
            xl_gu_in = fused_philox_dropout_raw(x2, gu_seed, gu_drop_p)
            hg, hu = F.linear(xl_gu_in, w_a_gu_c).split((rg, ru), dim=-1)
            del xl_gu_in
        else:
            hg, hu = F.linear(xl2, w_a_gu_c).split((rg, ru), dim=-1)
        wb_g_c = wb_g if wb_g.dtype == x_dt else wb_g.to(x_dt)
        wb_u_c = wb_u if wb_u.dtype == x_dt else wb_u.to(x_dt)
        torch.addmm(gu[:, :wg], hg, wb_g_c.T, alpha=sg, out=gu[:, :wg])
        torch.addmm(gu[:, wg:], hu, wb_u_c.T, alpha=su, out=gu[:, wg:])
        if down_drop_p > 0.0:
            act, act_d = fused_packed_silu_mul_fwd_drop_raw(gu, down_seed, down_drop_p)
        else:
            act = fused_packed_silu_mul_fwd_raw(gu)
            act_d = act
        y2 = F.linear(act, w_down)
        wa_d_c = wa_d if wa_d.dtype == x_dt else wa_d.to(x_dt)
        wb_d_c = wb_d if wb_d.dtype == x_dt else wb_d.to(x_dt)
        hd = F.linear(act_d, wa_d_c)
        del act, act_d
        torch.addmm(y2, hd, wb_d_c.T, alpha=sd, out=y2)

        ctx.has_sep_xl = x_lora is not None
        ctx.save_gu = bool(save_gu)
        ctx.down_drop_p = float(down_drop_p)
        ctx.down_seed = int(down_seed)
        ctx.gu_drop_p = 0.0 if x_lora is not None else float(gu_drop_p)
        ctx.gu_seed = int(gu_seed)
        ctx.scales = (sg, su, sd)
        ctx.ranks = (rg, ru)
        ctx.widths = (wg, wu)
        ctx.w_dtypes = (wa_g.dtype, wa_u.dtype, wb_g.dtype, wb_u.dtype, wa_d.dtype, wb_d.dtype)
        if save_gu:
            ctx.save_for_backward(xl2, gu, hg, hu, hd, w_gu, w_down, w_a_gu_c, wb_g_c, wb_u_c, wa_d_c, wb_d_c)
        elif x_lora is not None:
            ctx.save_for_backward(x2, xl2, hg, hu, hd, w_gu, w_down, w_a_gu_c, wb_g_c, wb_u_c, wa_d_c, wb_d_c)
        else:
            ctx.save_for_backward(xl2, hg, hu, hd, w_gu, w_down, w_a_gu_c, wb_g_c, wb_u_c, wa_d_c, wb_d_c)
        return y2.view(*orig_shape[:-1], w_down.shape[0])

    @staticmethod
    def backward(ctx, gy):
        sg, su, sd = ctx.scales
        rg, ru = ctx.ranks
        wg, wu = ctx.widths
        dt_ag, dt_au, dt_bg, dt_bu, dt_ad, dt_bd = ctx.w_dtypes
        if ctx.save_gu:
            xl2, gu, hg, hu, hd, w_gu, w_down, w_a_gu_c, wb_g_c, wb_u_c, wa_d_c, wb_d_c = ctx.saved_tensors
            x2_for_replay = None
        elif ctx.has_sep_xl:
            x2_for_replay, xl2, hg, hu, hd, w_gu, w_down, w_a_gu_c, wb_g_c, wb_u_c, wa_d_c, wb_d_c = ctx.saved_tensors
            gu = None
        else:
            xl2, hg, hu, hd, w_gu, w_down, w_a_gu_c, wb_g_c, wb_u_c, wa_d_c, wb_d_c = ctx.saved_tensors
            x2_for_replay = xl2
            gu = None

        x_dt = xl2.dtype
        gy2 = gy.reshape(-1, w_down.shape[0])
        if gy2.dtype != x_dt:
            gy2 = gy2.to(x_dt)

        dwb_d = (gy2.T @ hd) * sd
        if dwb_d.dtype != dt_bd:
            dwb_d = dwb_d.to(dt_bd)
        dhd = (gy2 @ wb_d_c) * sd
        d_act_base = F.linear(gy2, w_down.T)

        if gu is None:
            gu = F.linear(x2_for_replay, w_gu)
            torch.addmm(gu[:, :wg], hg, wb_g_c.T, alpha=sg, out=gu[:, :wg])
            torch.addmm(gu[:, wg:], hu, wb_u_c.T, alpha=su, out=gu[:, wg:])

        if ctx.down_drop_p > 0.0:
            d_act_lora = dhd @ wa_d_c
            d_gu, act_d = fused_packed_silu_mul_bwd_with_act_drop(
                d_act_base, d_act_lora, gu, ctx.down_seed, ctx.down_drop_p
            )
            del d_act_base, d_act_lora, gu
        else:
            torch.addmm(d_act_base, dhd, wa_d_c, out=d_act_base)
            d_gu, act_d = fused_packed_silu_mul_bwd_with_act(d_act_base, gu)
            del d_act_base, gu

        dwa_d = dhd.T @ act_d
        del act_d, dhd
        if dwa_d.dtype != dt_ad:
            dwa_d = dwa_d.to(dt_ad)

        dg, du = d_gu.split((wg, wu), dim=-1)
        dwb_g = (dg.T @ hg) * sg
        dwb_u = (du.T @ hu) * su
        if dwb_g.dtype != dt_bg:
            dwb_g = dwb_g.to(dt_bg)
        if dwb_u.dtype != dt_bu:
            dwb_u = dwb_u.to(dt_bu)
        dha_gu = torch.cat(((dg @ wb_g_c) * sg, (du @ wb_u_c) * su), dim=-1)
        if ctx.gu_drop_p > 0.0:
            xd_gu = fused_philox_dropout_raw(xl2, ctx.gu_seed, ctx.gu_drop_p)
            dwa_gu = dha_gu.T @ xd_gu
            del xd_gu
        else:
            dwa_gu = dha_gu.T @ xl2
        dwa_g, dwa_u = dwa_gu.split((rg, ru), dim=0)
        if dwa_g.dtype != dt_ag:
            dwa_g = dwa_g.to(dt_ag)
        if dwa_u.dtype != dt_au:
            dwa_u = dwa_u.to(dt_au)

        dx = None
        dxl = None
        if ctx.has_sep_xl:
            if ctx.needs_input_grad[0]:
                dx2 = F.linear(d_gu, w_gu.T)
                dx = dx2.view(*gy.shape[:-1], xl2.shape[-1])
                if dx.dtype != gy.dtype:
                    dx = dx.to(gy.dtype)
            if ctx.needs_input_grad[13]:
                dxl2 = dha_gu @ w_a_gu_c
                dxl = dxl2.view(*gy.shape[:-1], xl2.shape[-1])
                if dxl.dtype != gy.dtype:
                    dxl = dxl.to(gy.dtype)
        elif ctx.needs_input_grad[0]:
            dx2 = F.linear(d_gu, w_gu.T)
            if ctx.gu_drop_p > 0.0:
                dxl_gu = dha_gu @ w_a_gu_c
                fused_philox_dropout_bwd_add_(dx2, dxl_gu, ctx.gu_seed, ctx.gu_drop_p)
                del dxl_gu
            else:
                torch.addmm(dx2, dha_gu, w_a_gu_c, out=dx2)
            dx = dx2.view(*gy.shape[:-1], xl2.shape[-1])
            if dx.dtype != gy.dtype:
                dx = dx.to(gy.dtype)

        return (
            dx,
            None,
            None,
            None,
            dwa_g,
            dwa_u,
            dwb_g,
            dwb_u,
            dwa_d,
            dwb_d,
            None,
            None,
            None,
            dxl,
            None,
            None,
            None,
            None,
            None,
        )


def _apply_ministral3_selective_gc(model: torch.nn.Module, n_tokens: int, device: torch.device, *, seq_len: int = 0) -> None:
    """3-tier VRAM-calibrated selective GC for Ministral-3 dense layers:
    ``FULL_GC`` -> ``ATTN_LIVE + GU_REPLAY`` -> ``NO_GC`` (drops redundant ``act``).
    """
    if device.type != "cuda" or not env_flag("HALO_SELECTIVE_GC", default=True):
        return
    base = getattr(model, "model", model)
    lm = getattr(base, "language_model", base)
    layers = getattr(lm, "layers", None)
    if not layers:
        return
    cfg = getattr(lm, "config", getattr(model, "config", None))
    text_cfg = getattr(cfg, "text_config", cfg)
    if getattr(text_cfg, "model_type", None) != "ministral3":
        apply_distributed_selective_gc(model, n_tokens, device)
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
            if hasattr(layer, "mlp"):
                layer.mlp._halo_mlp_gu_replay = False
        return

    _prepack_ministral3_sm120_weights(model, layers, device)
    if getattr(model, "_halo_m3_base_avail_bytes", None) is None:
        total_bytes = torch.cuda.get_device_properties(device).total_memory
        base_alloc = torch.cuda.memory_allocated(device)
        p_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
        opt_reserve = (p_train * 10) if (p_train > 200_000_000 and base_alloc < p_train * 8) else 0
        s_gib = env_float("HALO_SELECTIVE_GC_SAFETY_GIB", 8.0)
        avail_bytes = max(0, int(total_bytes - base_alloc - opt_reserve - int(s_gib * (1024**3))))
        if torch.distributed.is_available() and torch.distributed.is_initialized() and torch.distributed.get_world_size() > 1:
            t_avail = torch.tensor([avail_bytes], device=device, dtype=torch.int64)
            torch.distributed.all_reduce(t_avail, op=torch.distributed.ReduceOp.MIN)
            avail_bytes = int(t_avail.item())
        model._halo_m3_base_avail_bytes = avail_bytes

    cache: dict[tuple[int, int], tuple[int, int]] = getattr(model, "_halo_m3_gc_plan", None)
    if cache is None:
        cache = {}
        model._halo_m3_gc_plan = cache

    plan_key = (n_tokens, seq_len)
    plan = cache.get(plan_key)
    if plan is None:
        num_layers = len(layers)
        override = env_int("HALO_SELECTIVE_GC_UNCKPT_LAYERS", None)
        if override is not None:
            n_nogc = max(0, min(num_layers, override))
            n_replay = 0
        else:
            hidden = int(getattr(text_cfg, "hidden_size", 5120))
            inter = int(getattr(text_cfg, "intermediate_size", 16384))
            head_dim = int(getattr(text_cfg, "head_dim", 128))
            dq = int(getattr(text_cfg, "num_attention_heads", 32)) * head_dim
            dkv = int(getattr(text_cfg, "num_key_value_heads", 8)) * head_dim
            # Boundary activations across L layers + chunked CE workspace + single-layer backward transient
            baseline_act = int(n_tokens * 2 * (num_layers + 4) * hidden) + int(1.5 * (1024**3))
            transient_ws = int(n_tokens * 2 * (6 * inter))
            long_ctx_ws = int(max(0, seq_len - 4096) * 0.45 * 1024 * 1024)
            avail = max(0, int(model._halo_m3_base_avail_bytes) - baseline_act - transient_ws - long_ctx_ws)
            # All 4 LoRA dropouts use zero-memory stateless Philox replay: exact SM120 measured delta is 1.61 GiB @ 32k.
            per_replay = int(1.08 * n_tokens * 2 * (3.0 * hidden + 2.5 * dq + 2.0 * dkv))
            per_nogc_extra = int(1.06 * n_tokens * 2 * (2.0 * inter))
            use_gu_replay = env_flag("HALO_MISTRAL3_GU_REPLAY", default=True) and ministral3_fused_enabled()
            if use_gu_replay:
                n_active = min(num_layers, avail // max(1, per_replay))
                rem = max(0, avail - n_active * per_replay)
                n_nogc = min(n_active, rem // max(1, per_nogc_extra))
                n_replay = n_active - n_nogc
            else:
                per_full = per_replay + per_nogc_extra
                n_nogc = min(num_layers, avail // max(1, per_full))
                n_replay = 0
        plan = (n_replay, n_nogc)
        cache[plan_key] = plan
        if is_global_main_process():
            logger.info(
                "Ministral3 selective GC: tokens=%d -> FULL_GC=%d, ATTN_LIVE+GU_REPLAY=%d, NO_GC=%d (of %d)",
                n_tokens,
                len(layers) - n_replay - n_nogc,
                n_replay,
                n_nogc,
                len(layers),
            )

    n_replay, n_nogc = plan
    n_full_gc = len(layers) - n_replay - n_nogc
    replay_end = n_full_gc + n_replay
    for idx, (layer, orig_flag) in enumerate(zip(layers, orig_gc, strict=False)):
        if orig_flag:
            if idx < n_full_gc:
                layer.gradient_checkpointing = True
                if hasattr(layer, "mlp"):
                    layer.mlp._halo_mlp_gu_replay = False
            elif idx < replay_end:
                layer.gradient_checkpointing = False
                if hasattr(layer, "mlp"):
                    layer.mlp._halo_mlp_gu_replay = True
            else:
                layer.gradient_checkpointing = False
                if hasattr(layer, "mlp"):
                    layer.mlp._halo_mlp_gu_replay = False


_m3_attn_scale_cache: tuple | None = None


def _cached_llama4_attn_scale(m3_modeling, position_ids, beta, orig_max_pos):
    global _m3_attn_scale_cache
    if position_ids is not None and isinstance(position_ids, torch.Tensor):
        key = (position_ids.data_ptr(), position_ids._version, tuple(position_ids.shape), position_ids.device, beta, orig_max_pos)
        c = _m3_attn_scale_cache
        if c is not None and c[0] == key:
            return c[1]
        val = m3_modeling.get_llama_4_attn_scale(position_ids, beta, orig_max_pos)
        _m3_attn_scale_cache = (key, val)
        return val
    return m3_modeling.get_llama_4_attn_scale(position_ids, beta, orig_max_pos)


def _sm120_m3_enabled(device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    if torch.cuda.get_device_capability(device)[0] < 12:
        return False
    if not env_flag("HALO_MISTRAL3_SM120", default=True):
        return False
    from halo.kernels.sm120_fp8_linear import sm120_fp8_linear_enabled
    from halo.kernels.sm120_nvfp4_linear import sm120_nvfp4_linear_enabled
    return sm120_fp8_linear_enabled() and sm120_nvfp4_linear_enabled()


def _prepack_ministral3_sm120_weights(model: torch.nn.Module, layers, device: torch.device) -> bool:
    """Pre-pack Ministral-3 frozen base weights into SM120 Hybrid FP8-fwd + NVFP4-bwd & free BF16 copies."""
    if not _sm120_m3_enabled(device):
        return False
    if getattr(model, "_halo_m3_sm120_prepacked", False):
        return True
    model._halo_m3_sm120_prepacked = True
    from halo.kernels.sm120_fp8_linear import quantize_rowwise_fp8
    from halo.kernels.sm120_nvfp4_linear import get_or_pack_hybrid_weight, pack_paired_hybrid_weights

    n_hyb = 0
    with torch.no_grad():
        for layer in layers:
            attn = getattr(layer, "self_attn", None)
            if attn is not None:
                lq = _m3_extract_vanilla_lora(getattr(attn, "q_proj", None))
                lk = _m3_extract_vanilla_lora(getattr(attn, "k_proj", None))
                lv = _m3_extract_vanilla_lora(getattr(attn, "v_proj", None))
                if lq is not None and lk is not None and lv is not None:
                    bq, bk, bv = lq[0], lk[0], lv[0]
                    pk = _m3_pack_frozen_weights(attn, "_halo_packed_qkv", (bq, bk, bv))
                    if pk is not None:
                        w_qkv, _ = pk
                        if w_qkv.dtype == torch.bfloat16 and w_qkv.shape[0] % 16 == 0 and w_qkv.shape[1] % 16 == 0:
                            get_or_pack_hybrid_weight(w_qkv, free_bf16=True)
                            n_hyb += 1
                lo = _m3_extract_vanilla_lora(getattr(attn, "o_proj", None))
                if lo is not None:
                    ow = lo[0].weight
                    if ow.dtype == torch.bfloat16 and ow.shape[0] % 16 == 0 and ow.shape[1] % 16 == 0:
                        get_or_pack_hybrid_weight(ow, free_bf16=True)
                        n_hyb += 1
            mlp = getattr(layer, "mlp", None)
            if mlp is not None:
                lg = _m3_extract_vanilla_lora(getattr(mlp, "gate_proj", None))
                lu = _m3_extract_vanilla_lora(getattr(mlp, "up_proj", None))
                ld = _m3_extract_vanilla_lora(getattr(mlp, "down_proj", None))
                if lg is not None and lu is not None and ld is not None:
                    wg, wu, wd = lg[0].weight, lu[0].weight, ld[0].weight
                    if (
                        wg.dtype == torch.bfloat16 and wu.dtype == torch.bfloat16 and wd.dtype == torch.bfloat16
                        and wg.shape[0] % 16 == 0 and wg.shape[1] % 16 == 0
                        and wd.shape[0] % 16 == 0 and wd.shape[1] % 16 == 0
                    ):
                        pack_paired_hybrid_weights(wg, wu, free_bf16=True)
                        get_or_pack_hybrid_weight(wd, free_bf16=True)
                        n_hyb += 2
        lm_head = getattr(model, "lm_head", None)
        if lm_head is not None and getattr(lm_head, "weight", None) is not None and not lm_head.weight.requires_grad:
            hw = lm_head.weight
            if getattr(hw, "_halo_sm120_fp8_head_pack", None) is None and hw.dtype == torch.bfloat16 and hw.shape[1] % 16 == 0:
                V = int(hw.shape[0])
                Vp = ((V + 15) // 16) * 16
                w_src = hw if Vp == V else F.pad(hw, (0, 0, 0, Vp - V))
                wfq, wfs = quantize_rowwise_fp8(w_src)
                wbq, wbs = quantize_rowwise_fp8(w_src.t().contiguous())
                pack = (wfq.t(), wfs.t().contiguous(), wbq.t(), wbs.t().contiguous(), V)
                del w_src
                _emb_w = None
                try:
                    _emb_m = model.get_input_embeddings() if hasattr(model, "get_input_embeddings") else None
                    _emb_w = getattr(_emb_m, "weight", None)
                except Exception:
                    _emb_w = None
                _is_tied = (_emb_w is not None and _emb_w.untyped_storage().data_ptr() == hw.untyped_storage().data_ptr())
                if hw._base is None and not _is_tied:
                    hw.untyped_storage().resize_(0)
                setattr(hw, "_halo_sm120_fp8_head_pack", pack)
                n_hyb += 1
    torch.cuda.empty_cache()
    if is_global_main_process():
        logger.info(
            "Ministral3 SM120 pre-pack complete: %d hybrid FP8/NVFP4 modules, VRAM=%.2f GiB",
            n_hyb,
            torch.cuda.memory_allocated(device) / (1024**3),
        )
    return True


def _m3_pack_frozen_weights(owner, attr: str, bases: tuple[torch.nn.Linear, ...]):
    in_dim = bases[0].weight.shape[1]
    dtype = bases[0].weight.dtype
    device = bases[0].weight.device
    if any(b.weight.shape[1] != in_dim or b.weight.dtype != dtype or b.weight.device != device for b in bases):
        return None
    widths = tuple(b.weight.shape[0] for b in bases)
    total_out = sum(widths)
    cached = getattr(owner, attr, None)
    if (
        cached is not None
        and cached.shape == (total_out, in_dim)
        and (
            cached.data_ptr() == bases[0].weight.data_ptr()
            or getattr(cached, "_halo_sm120_hybrid_pack", None) is not None
            or getattr(cached, "_halo_sm120_fp8_pack", None) is not None
        )
        and cached.dtype == dtype
        and cached.device == device
    ):
        return cached, widths
    if len({b.weight.data_ptr() for b in bases}) != len(bases):
        return None
    with torch.no_grad():
        packed = torch.cat([b.weight.data for b in bases], dim=0).contiguous()
        off = 0
        for b, w in zip(bases, widths, strict=True):
            b.weight.data = packed[off : off + w]
            off += w
        setattr(owner, attr, packed)
    return packed, widths


def _maybe_offload_frozen_mistral3_vision(model: torch.nn.Module, is_text_only: bool) -> None:
    if not env_flag("HALO_MISTRAL3_OFFLOAD_VISION", default=True):
        return
    base = getattr(model, "model", model)
    lm = getattr(base, "language_model", None)
    if lm is None:
        return
    sub_names = ("vision_tower", "multi_modal_projector")
    if not is_text_only:
        offloaded = getattr(base, "_halo_offloaded_vision", None)
        if offloaded:
            dev = next(lm.parameters()).device
            for name in list(offloaded):
                sub = getattr(base, name, None)
                if sub is not None:
                    sub.to(dev)
            base._halo_offloaded_vision = set()
        return
    if getattr(base, "_halo_vision_checked", False):
        return
    base._halo_vision_checked = True
    lm_ptrs = {p.data_ptr() for p in lm.parameters()}
    offloaded = set()
    for name in sub_names:
        sub = getattr(base, name, None)
        if not isinstance(sub, torch.nn.Module):
            continue
        params = list(sub.parameters())
        if not params or not any(p.is_cuda for p in params):
            continue
        if any(p.requires_grad for p in params) or any(p.data_ptr() in lm_ptrs for p in params):
            continue
        sub.to("cpu")
        offloaded.add(name)
    if offloaded:
        base._halo_offloaded_vision = offloaded
        torch.cuda.empty_cache()


def apply_ministral3_patches() -> None:
    """Apply fused Triton kernels + packed frozen/LoRA projections + compacted frozen-head FastCE for Ministral-3."""
    _patch_mistral3_fused_head()

    if not getattr(m3_modeling.Ministral3RMSNorm.forward, "_halo_m3_fused", False):
        orig_rms = m3_modeling.Ministral3RMSNorm.forward

        @functools.wraps(orig_rms)
        def fast_rms(self, hidden_states):
            if ministral3_fused_enabled() and hidden_states.is_cuda:
                return fused_ministral3_rmsnorm(hidden_states, self.weight, self.variance_epsilon)
            return orig_rms(self, hidden_states)

        fast_rms._halo_m3_fused = True
        patch_layer_forward(m3_modeling.Ministral3RMSNorm, fast_rms)

    if not getattr(m3_modeling.Ministral3MLP.forward, "_halo_m3_fused", False):
        orig_mlp = m3_modeling.Ministral3MLP.forward

        @functools.wraps(orig_mlp)
        def fast_mlp(self, x):
            if ministral3_fused_enabled() and x.is_cuda:
                lg = _m3_extract_vanilla_lora(self.gate_proj)
                lu = _m3_extract_vanilla_lora(self.up_proj)
                ld = _m3_extract_vanilla_lora(self.down_proj)
                if lg is not None and lu is not None:
                    bg, ag, bg_b, sg, dg = lg
                    bu, au, bu_b, su, du = lu
                    if (
                        ld is not None
                        and _sm120_m3_enabled(x.device)
                        and x.dtype == torch.bfloat16
                        and bg.weight.shape[0] % 16 == 0
                        and bg.weight.shape[1] % 16 == 0
                        and ld[0].weight.shape[0] % 16 == 0
                        and ld[0].weight.shape[1] % 16 == 0
                    ):
                        bd, ad, bd_b, sd, dd = ld
                        dp_g = float(getattr(dg, "p", 0.0)) if (dg is not None and self.training) else 0.0
                        dp_u = float(getattr(du, "p", 0.0)) if (du is not None and self.training) else 0.0
                        dp_d = float(getattr(dd, "p", 0.0)) if (dd is not None and self.training) else 0.0
                        from halo.kernels.sm120_nvfp4_linear import (
                            sm120_fused_silu_down_lora,
                            sm120_hybrid_packed_gate_up_lora,
                        )
                        if getattr(self, "_halo_mlp_gu_replay", False) and self.training and torch.is_grad_enabled():
                            def _sm120_mlp_body(_x):
                                _gu = sm120_hybrid_packed_gate_up_lora(
                                    _x, bg.weight, bu.weight, ag.weight, bg_b.weight, sg, au.weight, bu_b.weight, su,
                                    free_bf16=True, dp_g=dp_g, dp_u=dp_u,
                                )
                                return sm120_fused_silu_down_lora(
                                    _gu, bd.weight, ad.weight, bd_b.weight, sd, None,
                                    free_bf16=True, dropout_p=dp_d, use_hybrid=True,
                                )
                            return torch.utils.checkpoint.checkpoint(_sm120_mlp_body, x, use_reentrant=False)
                        gu = sm120_hybrid_packed_gate_up_lora(
                            x, bg.weight, bu.weight, ag.weight, bg_b.weight, sg, au.weight, bu_b.weight, su,
                            free_bf16=True, dp_g=dp_g, dp_u=dp_u,
                        )
                        return sm120_fused_silu_down_lora(
                            gu, bd.weight, ad.weight, bd_b.weight, sd, None,
                            free_bf16=True, dropout_p=dp_d, use_hybrid=True,
                        )
                    pk = _m3_pack_frozen_weights(self, "_halo_packed_gu", (bg, bu))
                    if pk is not None:
                        w_gu, widths_gu = pk
                        if ld is not None:
                            bd, ad, bd_b, sd, dd = ld
                            save_gu = not getattr(self, "_halo_mlp_gu_replay", False)
                            down_drop_p = float(getattr(dd, "p", 0.0)) if (dd is not None and self.training) else 0.0
                            down_seed = _next_m3_drop_seed() if down_drop_p > 0.0 else 0
                            gu_drop_p = float(getattr(dg, "p", 0.0)) if (dg is not None and self.training) else 0.0
                            gu_seed = _next_m3_drop_seed() if gu_drop_p > 0.0 else 0
                            return _M3FusedPackedLoRAMLPFn.apply(
                                x,
                                w_gu,
                                widths_gu,
                                bd.weight,
                                ag.weight,
                                au.weight,
                                bg_b.weight,
                                bu_b.weight,
                                ad.weight,
                                bd_b.weight,
                                sg,
                                su,
                                sd,
                                None,
                                save_gu,
                                down_drop_p,
                                down_seed,
                                gu_drop_p,
                                gu_seed,
                            )
                        xl_gu = dg(x) if (dg is not None and self.training) else None
                        gu = _M3Packed2ProjLinearLoRAFn.apply(
                            x, w_gu, widths_gu, ag.weight, au.weight, bg_b.weight, bu_b.weight, sg, su, xl_gu
                        )
                        return self.down_proj(fused_packed_silu_mul(gu))
                elif _m3_is_plain_frozen_linear(self.gate_proj) and _m3_is_plain_frozen_linear(self.up_proj):
                    pk = _m3_pack_frozen_weights(self, "_halo_packed_gu", (self.gate_proj, self.up_proj))
                    if pk is not None:
                        w_gu, _ = pk
                        return self.down_proj(fused_packed_silu_mul(F.linear(x, w_gu)))
            return orig_mlp(self, x)

        fast_mlp._halo_m3_fused = True
        patch_layer_forward(m3_modeling.Ministral3MLP, fast_mlp)

    if not getattr(m3_modeling.Ministral3Attention.forward, "_halo_m3_fused", False):
        orig_attn = m3_modeling.Ministral3Attention.forward

        @functools.wraps(orig_attn)
        def fast_attn(self, hidden_states, position_embeddings, attention_mask, position_ids, cache=None, **kwargs):
            if not (ministral3_fused_enabled() and hidden_states.is_cuda and cache is None):
                return orig_attn(self, hidden_states, position_embeddings, attention_mask, position_ids, cache=cache, **kwargs)

            input_shape = hidden_states.shape[:-1]
            hidden_shape = (*input_shape, -1, self.head_dim)

            lq = _m3_extract_vanilla_lora(self.q_proj)
            lk = _m3_extract_vanilla_lora(self.k_proj)
            lv = _m3_extract_vanilla_lora(self.v_proj)
            lo = _m3_extract_vanilla_lora(self.o_proj)

            if lq is not None and lk is not None and lv is not None:
                bq, aq, bq_b, sq, dq = lq
                bk, ak, bk_b, sk, dk = lk
                bv, av, bv_b, sv, dv = lv
                pk = _m3_pack_frozen_weights(self, "_halo_packed_qkv", (bq, bk, bv))
                if pk is not None:
                    w_qkv, widths_qkv = pk
                    qkv_dp = float(getattr(dq, "p", 0.0)) if (dq is not None and self.training) else 0.0
                    if (
                        _sm120_m3_enabled(hidden_states.device)
                        and hidden_states.dtype == torch.bfloat16
                        and w_qkv.shape[0] % 16 == 0
                        and w_qkv.shape[1] % 16 == 0
                    ):
                        from halo.kernels.sm120_nvfp4_linear import sm120_qkvg_with_lora
                        dq_w, dk_w, dv_w = widths_qkv
                        qkv_out = sm120_qkvg_with_lora(
                            hidden_states, w_qkv, (dq_w, dk_w, dv_w, 0),
                            aq.weight, bq_b.weight, sq, ak.weight, bk_b.weight, sk, av.weight, bv_b.weight, sv,
                            dropout_p=qkv_dp, free_bf16=True, use_hybrid=True,
                        )
                        q_lin, k_lin, v_lin = qkv_out.split(widths_qkv, dim=-1)
                    else:
                        qkv_seed = _next_m3_drop_seed() if qkv_dp > 0.0 else 0
                        q_lin, k_lin, v_lin = _M3Packed3ProjLinearLoRAFn.apply(
                            hidden_states, w_qkv, widths_qkv, aq.weight, ak.weight, av.weight, bq_b.weight, bk_b.weight, bv_b.weight, sq, sk, sv, None, qkv_dp, qkv_seed
                        )
                    query_states = q_lin.view(hidden_shape).transpose(1, 2)
                    key_states = k_lin.view(hidden_shape).transpose(1, 2)
                    value_states = v_lin.view(hidden_shape).transpose(1, 2)
                else:
                    query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
                    key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
                    value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
            else:
                query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
                key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
                value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

            cos, sin = position_embeddings
            attn_scale = _cached_llama4_attn_scale(
                m3_modeling,
                position_ids,
                self.config.rope_parameters.get("llama_4_scaling_beta"),
                self.config.rope_parameters.get("original_max_position_embeddings"),
            )
            sliding_window = getattr(self.config, "sliding_window", None)
            attn_impl = self.config._attn_implementation
            fa2_direct = (
                attn_impl == "flash_attention_2"
                and attention_mask is None
                and sliding_window is None
                and not kwargs.get("output_attentions", False)
                and kwargs.get("cu_seq_lens_q") is None
            )
            query_states, key_states = fused_ministral3_rope_scale(
                query_states, key_states, cos, sin, attn_scale, out_bshd=fa2_direct
            )

            if fa2_direct:
                from flash_attn import flash_attn_func  # noqa: PLC0415

                # query_states/key_states are already [B, S, H, D] contiguous underneath transpose(1, 2);
                # value_states from packed QKV is also [B, S, Hk, D] contiguous underneath transpose(1, 2)!
                q_bshd = query_states.transpose(1, 2)
                k_bshd = key_states.transpose(1, 2)
                v_bshd = value_states.transpose(1, 2)
                if not v_bshd.is_contiguous():
                    v_bshd = v_bshd.contiguous()
                attn_output = flash_attn_func(
                    q_bshd,
                    k_bshd,
                    v_bshd,
                    dropout_p=0.0 if not self.training else self.attention_dropout,
                    softmax_scale=self.scaling,
                    causal=q_bshd.shape[1] > 1,
                )
                attn_weights = None
            elif (
                attn_impl == "sdpa"
                and attention_mask is None
                and sliding_window is None
                and not kwargs.get("output_attentions", False)
            ):
                attn_output = F.scaled_dot_product_attention(
                    query_states,
                    key_states,
                    value_states,
                    attn_mask=None,
                    dropout_p=0.0 if not self.training else self.attention_dropout,
                    is_causal=query_states.shape[2] > 1,
                    scale=self.scaling,
                    enable_gqa=(query_states.shape[1] != key_states.shape[1]),
                ).transpose(1, 2)
                attn_weights = None
            else:
                attention_interface = m3_modeling.ALL_ATTENTION_FUNCTIONS.get_interface(
                    attn_impl, m3_modeling.eager_attention_forward
                )
                attn_output, attn_weights = attention_interface(
                    self,
                    query_states,
                    key_states,
                    value_states,
                    attention_mask,
                    dropout=0.0 if not self.training else self.attention_dropout,
                    scaling=self.scaling,
                    sliding_window=sliding_window,
                    position_ids=position_ids,
                    **kwargs,
                )
            attn_output = attn_output.reshape(*input_shape, -1)
            if not attn_output.is_contiguous():
                attn_output = attn_output.contiguous()
            if lo is not None:
                bo, ao, bo_b, so, do_drop = lo
                o_dp = float(getattr(do_drop, "p", 0.0)) if (do_drop is not None and self.training) else 0.0
                if (
                    _sm120_m3_enabled(attn_output.device)
                    and attn_output.dtype == torch.bfloat16
                    and bo.weight.shape[0] % 16 == 0
                    and bo.weight.shape[1] % 16 == 0
                ):
                    from halo.kernels.sm120_nvfp4_linear import sm120_hybrid_frozen_lora
                    attn_output = sm120_hybrid_frozen_lora(
                        attn_output, bo.weight, ao.weight, bo_b.weight, so, free_bf16=True, dropout_p=o_dp
                    )
                else:
                    o_seed = _next_m3_drop_seed() if o_dp > 0.0 else 0
                    attn_output = _M3Packed1ProjLinearLoRAFn.apply(attn_output, bo.weight, ao.weight, bo_b.weight, so, None, o_dp, o_seed)
            else:
                attn_output = self.o_proj(attn_output)
            return attn_output, attn_weights

        fast_attn._halo_m3_fused = True
        patch_layer_forward(m3_modeling.Ministral3Attention, fast_attn)

    if not getattr(m3_modeling.Ministral3DecoderLayer.forward, "_halo_m3_fused", False):
        orig_layer = m3_modeling.Ministral3DecoderLayer.forward

        @functools.wraps(orig_layer)
        def fast_layer(self, hidden_states, attention_mask=None, position_ids=None, cache=None, use_cache=False, position_embeddings=None, **kwargs):
            if not (ministral3_fused_enabled() and hidden_states.is_cuda):
                return orig_layer(self, hidden_states, attention_mask=attention_mask, position_ids=position_ids, cache=cache, use_cache=use_cache, position_embeddings=position_embeddings, **kwargs)
            residual = hidden_states
            hidden_states = fused_ministral3_rmsnorm(hidden_states, self.input_layernorm.weight, self.input_layernorm.variance_epsilon)
            hidden_states, _ = self.self_attn(
                hidden_states=hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                use_cache=use_cache,
                position_embeddings=position_embeddings,
                **kwargs,
            )
            residual, hidden_states = fused_ministral3_res_add_rmsnorm(
                hidden_states, residual, self.post_attention_layernorm.weight, self.post_attention_layernorm.variance_epsilon
            )
            hidden_states = self.mlp(hidden_states)
            return residual + hidden_states

        fast_layer._halo_m3_fused = True
        patch_layer_forward(m3_modeling.Ministral3DecoderLayer, fast_layer)

    if is_global_main_process():
        logger.info("Patched Ministral3/Mistral3 with fused RMSNorm/ResAdd, RoPE+Llama4Scale, packed QKV/SwiGLU LoRA, and chunked frozen-head CE")
