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



class _ChunkedFrozenHeadCESumFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h_valid, weight, targets_valid, softcap, ignore_index, chunk_size):
        import triton
        from liger_kernel.ops import cross_entropy as _lce
        liger_cross_entropy_kernel = _lce.liger_cross_entropy_kernel
        max_fused_size = getattr(_lce, "MAX_FUSED_SIZE", 65536 // 2)
        infer_device_arch = getattr(_lce, "infer_device_arch", lambda: "blackwell" if torch.cuda.get_device_capability()[0] >= 10 else "hopper")
        is_hip = getattr(_lce, "is_hip", lambda: False)
        M, _H = h_valid.shape
        V = weight.shape[0]
        c_max = min(M, max(1, int(chunk_size)))
        h2 = h_valid.contiguous()
        t2 = targets_valid.contiguous()
        logits_buf = torch.empty((c_max, V), device=h2.device, dtype=h2.dtype)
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
            lc = logits_buf[:c_len]
            tc = t2[s:e]
            loss_1d[:c_len].zero_()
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
        and os.environ.get("HALO_FAST_FROZEN_CE", "1").strip().lower() not in ("0", "false", "no", "off")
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
        fused_h, head.weight.detach(), kept_targets, transform.softcap, LABEL_IGNORE_INDEX, min(M, chunk)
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
    if drop is not None and isinstance(drop, torch.nn.Identity):
        drop = None
    elif drop is not None and float(getattr(drop, "p", 0.0)) == 0.0:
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
    """Fused frozen packed QKV GEMM + BF16 Tensor-Core in-place LoRA addmm (single buffer, single x save)."""

    @staticmethod
    def forward(ctx, x, w_packed, widths, wa1, wa2, wa3, wb1, wb2, wb3, s1, s2, s3, x_lora=None):
        orig_shape = x.shape
        x2 = x.reshape(-1, orig_shape[-1])
        xl2 = x2 if x_lora is None else x_lora.reshape(-1, orig_shape[-1])
        x_dt = x2.dtype
        w1, w2, w3 = widths
        y2 = F.linear(x2, w_packed)
        w_a = torch.cat((wa1, wa2, wa3), dim=0)
        w_a_c = w_a if w_a.dtype == x_dt else w_a.to(x_dt)
        r1, r2, r3 = wa1.shape[0], wa2.shape[0], wa3.shape[0]
        h1, h2, h3 = F.linear(xl2, w_a_c).split((r1, r2, r3), dim=-1)
        wb1_c = wb1 if wb1.dtype == x_dt else wb1.to(x_dt)
        wb2_c = wb2 if wb2.dtype == x_dt else wb2.to(x_dt)
        wb3_c = wb3 if wb3.dtype == x_dt else wb3.to(x_dt)
        torch.addmm(y2[:, :w1], h1, wb1_c.T, alpha=s1, out=y2[:, :w1])
        torch.addmm(y2[:, w1 : w1 + w2], h2, wb2_c.T, alpha=s2, out=y2[:, w1 : w1 + w2])
        torch.addmm(y2[:, w1 + w2 :], h3, wb3_c.T, alpha=s3, out=y2[:, w1 + w2 :])
        ctx.has_sep_xl = x_lora is not None
        ctx.scales = (s1, s2, s3)
        ctx.ranks = (r1, r2, r3)
        ctx.widths = (w1, w2, w3)
        ctx.w_dtypes = (wa1.dtype, wa2.dtype, wa3.dtype, wb1.dtype, wb2.dtype, wb3.dtype)
        ctx.save_for_backward(xl2, h1, h2, h3, w_packed, w_a_c, wb1_c, wb2_c, wb3_c)
        y = y2.view(*orig_shape[:-1], w1 + w2 + w3)
        return y.split((w1, w2, w3), dim=-1)

    @staticmethod
    def backward(ctx, gd1, gd2, gd3):
        x2, h1, h2, h3, w_packed, w_a_c, wb1_c, wb2_c, wb3_c = ctx.saved_tensors
        s1, s2, s3 = ctx.scales
        r1, r2, r3 = ctx.ranks
        w1, w2, w3 = ctx.widths
        dt_a1, dt_a2, dt_a3, dt_b1, dt_b2, dt_b3 = ctx.w_dtypes
        x_dt = x2.dtype
        g1 = gd1.reshape(-1, w1)
        g2 = gd2.reshape(-1, w2)
        g3 = gd3.reshape(-1, w3)
        if g1.dtype != x_dt:
            g1, g2, g3 = g1.to(x_dt), g2.to(x_dt), g3.to(x_dt)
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
        dwa = dha.T @ x2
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
                gy2 = torch.cat((g1, g2, g3), dim=-1)
                dx2 = F.linear(gy2, w_packed.T)
                dx = dx2.view(*gd1.shape[:-1], x2.shape[-1])
                if dx.dtype != gd1.dtype:
                    dx = dx.to(gd1.dtype)
            if ctx.needs_input_grad[12]:
                dxl2 = dha @ w_a_c
                dxl = dxl2.view(*gd1.shape[:-1], x2.shape[-1])
                if dxl.dtype != gd1.dtype:
                    dxl = dxl.to(gd1.dtype)
        elif ctx.needs_input_grad[0]:
            gy2 = torch.cat((g1, g2, g3), dim=-1)
            dx2 = F.linear(gy2, w_packed.T)
            torch.addmm(dx2, dha, w_a_c, out=dx2)
            dx = dx2.view(*gd1.shape[:-1], x2.shape[-1])
            if dx.dtype != gd1.dtype:
                dx = dx.to(gd1.dtype)
        return dx, None, None, dwa1, dwa2, dwa3, dwb1, dwb2, dwb3, None, None, None, dxl


class _M3Packed1ProjLinearLoRAFn(torch.autograd.Function):
    """Fused frozen single-proj GEMM + BF16 Tensor-Core in-place LoRA addmm (supports optional x_lora dropout)."""

    @staticmethod
    def forward(ctx, x, w_base, wa, wb, scale, x_lora=None):
        orig_shape = x.shape
        x2 = x.reshape(-1, orig_shape[-1])
        xl2 = x2 if x_lora is None else x_lora.reshape(-1, orig_shape[-1])
        x_dt = x2.dtype
        y2 = F.linear(x2, w_base)
        wa_c = wa if wa.dtype == x_dt else wa.to(x_dt)
        wb_c = wb if wb.dtype == x_dt else wb.to(x_dt)
        ha = F.linear(xl2, wa_c)
        torch.addmm(y2, ha, wb_c.T, alpha=scale, out=y2)
        ctx.has_sep_xl = x_lora is not None
        ctx.scale = scale
        ctx.w_dtypes = (wa.dtype, wb.dtype)
        ctx.save_for_backward(xl2, ha, w_base, wa_c, wb_c)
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
            torch.addmm(dx2, dha, wa_c, out=dx2)
            dx = dx2.view(*gy.shape[:-1], xl2.shape[-1])
            if dx.dtype != gy.dtype:
                dx = dx.to(gy.dtype)
        return dx, None, dwa, dwb, None, dxl


_M3_ATTN_SCALE_CACHE: tuple | None = None


def _cached_llama4_attn_scale(m3_modeling, position_ids, beta, orig_max_pos):
    global _M3_ATTN_SCALE_CACHE
    if position_ids is not None and isinstance(position_ids, torch.Tensor):
        key = (position_ids.data_ptr(), position_ids._version, tuple(position_ids.shape), position_ids.device, beta, orig_max_pos)
        c = _M3_ATTN_SCALE_CACHE
        if c is not None and c[0] == key:
            return c[1]
        val = m3_modeling.get_llama_4_attn_scale(position_ids, beta, orig_max_pos)
        _M3_ATTN_SCALE_CACHE = (key, val)
        return val
    return m3_modeling.get_llama_4_attn_scale(position_ids, beta, orig_max_pos)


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
        and cached.data_ptr() == bases[0].weight.data_ptr()
        and cached.dtype == dtype
        and cached.device == device
    ):
        return cached, widths
    if len({b.weight.data_ptr() for b in bases}) != len(bases):
        return None
    with torch.no_grad():
        packed = torch.cat([b.weight.data for b in bases], dim=0).contiguous()
        off = 0
        for b, w in zip(bases, widths):
            b.weight.data = packed[off : off + w]
            off += w
        setattr(owner, attr, packed)
    return packed, widths


def _maybe_offload_frozen_mistral3_vision(model: torch.nn.Module, is_text_only: bool) -> None:
    if os.environ.get("HALO_MISTRAL3_OFFLOAD_VISION", "1").strip().lower() in ("0", "false", "no", "off"):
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
    import transformers.models.ministral3.modeling_ministral3 as m3_modeling
    from halo.kernels.ministral3_fused import (
        fused_ministral3_res_add_rmsnorm,
        fused_ministral3_rmsnorm,
        fused_ministral3_rope_scale,
        fused_packed_silu_mul,
        ministral3_fused_enabled,
    )

    _patch_mistral3_fused_head()

    if not getattr(m3_modeling.Ministral3RMSNorm.forward, "_halo_m3_fused", False):
        orig_rms = m3_modeling.Ministral3RMSNorm.forward

        @functools.wraps(orig_rms)
        def fast_rms(self, hidden_states):
            if ministral3_fused_enabled() and hidden_states.is_cuda:
                return fused_ministral3_rmsnorm(hidden_states, self.weight, self.variance_epsilon)
            return orig_rms(self, hidden_states)

        fast_rms._halo_m3_fused = True
        m3_modeling.Ministral3RMSNorm.forward = fast_rms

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
                    pk = _m3_pack_frozen_weights(self, "_halo_packed_gu", (bg, bu))
                    if pk is not None:
                        w_gu, widths_gu = pk
                        xl_gu = dg(x) if (dg is not None and self.training) else None
                        gu = _M3Packed2ProjLinearLoRAFn.apply(
                            x, w_gu, widths_gu, ag.weight, au.weight, bg_b.weight, bu_b.weight, sg, su, xl_gu
                        )
                        act = fused_packed_silu_mul(gu)
                        if ld is not None:
                            bd, ad, bd_b, sd, dd = ld
                            xl_d = dd(act) if (dd is not None and self.training) else None
                            return _M3Packed1ProjLinearLoRAFn.apply(act, bd.weight, ad.weight, bd_b.weight, sd, xl_d)
                        return self.down_proj(act)
                elif _m3_is_plain_frozen_linear(self.gate_proj) and _m3_is_plain_frozen_linear(self.up_proj):
                    pk = _m3_pack_frozen_weights(self, "_halo_packed_gu", (self.gate_proj, self.up_proj))
                    if pk is not None:
                        w_gu, _ = pk
                        return self.down_proj(fused_packed_silu_mul(F.linear(x, w_gu)))
            return orig_mlp(self, x)

        fast_mlp._halo_m3_fused = True
        m3_modeling.Ministral3MLP.forward = fast_mlp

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
                    xl_qkv = dq(hidden_states) if (dq is not None and self.training) else None
                    q_lin, k_lin, v_lin = _M3Packed3ProjLinearLoRAFn.apply(
                        hidden_states, w_qkv, widths_qkv, aq.weight, ak.weight, av.weight, bq_b.weight, bk_b.weight, bv_b.weight, sq, sk, sv, xl_qkv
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
            query_states, key_states = fused_ministral3_rope_scale(query_states, key_states, cos, sin, attn_scale)

            attention_interface = m3_modeling.ALL_ATTENTION_FUNCTIONS.get_interface(
                self.config._attn_implementation, m3_modeling.eager_attention_forward
            )
            attn_output, attn_weights = attention_interface(
                self,
                query_states,
                key_states,
                value_states,
                attention_mask,
                dropout=0.0 if not self.training else self.attention_dropout,
                scaling=self.scaling,
                sliding_window=getattr(self.config, "sliding_window", None),
                position_ids=position_ids,
                **kwargs,
            )
            attn_output = attn_output.reshape(*input_shape, -1).contiguous()
            if lo is not None:
                bo, ao, bo_b, so, do_drop = lo
                xl_o = do_drop(attn_output) if (do_drop is not None and self.training) else None
                attn_output = _M3Packed1ProjLinearLoRAFn.apply(attn_output, bo.weight, ao.weight, bo_b.weight, so, xl_o)
            else:
                attn_output = self.o_proj(attn_output)
            return attn_output, attn_weights

        fast_attn._halo_m3_fused = True
        m3_modeling.Ministral3Attention.forward = fast_attn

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
