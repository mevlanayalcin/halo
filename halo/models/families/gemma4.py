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




class _ChunkedFrozenHeadCESumFn(torch.autograd.Function):
    """Adaptive zero-sync frozen LM-head CE using cuBLAS + in-place liger_cross_entropy_kernel (supports softcap)."""

    @staticmethod
    def forward(ctx, h_valid, weight, targets_valid, softcap, ignore_index, chunk_size):
        import triton
        from liger_kernel.ops import cross_entropy as _lce

        liger_cross_entropy_kernel = _lce.liger_cross_entropy_kernel
        max_fused_size = getattr(_lce, "MAX_FUSED_SIZE", 65536 // 2)
        infer_device_arch = getattr(
            _lce,
            "infer_device_arch",
            lambda: "blackwell" if torch.cuda.get_device_capability()[0] >= 10 else "hopper",
        )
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
        if is_hip():
            ce_num_warps = 16
        else:
            is_bw = infer_device_arch().startswith("blackwell")
            ce_num_warps = 8 if (logits_buf.element_size() == 2 and is_bw) else 32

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
                X_ptr=lc,
                X_stride=lc.stride(-2),
                Y_ptr=tc,
                Y_stride=tc.stride(-1),
                weight_ptr=None,
                loss_ptr=loss_1d,
                z_loss_ptr=None,
                loss_stride=1,
                token_accuracy_ptr=dummy_acc,
                token_accuracy_stride=0,
                predicted_tokens_ptr=dummy_pred,
                predicted_tokens_stride=0,
                n_cols=V,
                n_non_ignore=c_len,
                sum_non_ignore_weight=c_len,
                ignore_index=ignore_index,
                weight_sum=0.0,
                lse_square_scale=0.0,
                label_smoothing=0.0,
                reduction="sum",
                softcap=sc_val,
                RETURN_Z_LOSS=False,
                RETURN_TOKEN_ACCURACY=False,
                RETURN_PREDICTED_TOKENS=False,
                BLOCK_SIZE=block_size,
                HAS_WEIGHT=False,
                HAS_SOFTCAPPING=has_softcap,
                HAS_GRADIENTS=True,
                num_warps=ce_num_warps,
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
        frozen_head
        and not return_token_accuracy
        and kept_hidden.is_cuda
        and getattr(head, "bias", None) is None
        and transform.vocab_size is None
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
    return not getattr(head, "active_adapter", None)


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
        kwargs.pop("return_dict", None)

        if input_ids is not None:
            apply_distributed_selective_gc(self, int(input_ids.numel()), input_ids.device)
        elif inputs_embeds is not None:
            apply_distributed_selective_gc(self, int(inputs_embeds.shape[0] * inputs_embeds.shape[1]), inputs_embeds.device)
        global _GEMMA4_UNPADDED_CAUSAL
        _prev_unpadded = _GEMMA4_UNPADDED_CAUSAL
        _text_cfg = getattr(self.config, 'text_config', self.config)
        _is_plain_sdpa = getattr(_text_cfg, '_attn_implementation', None) == 'sdpa'
        _pos_ok = position_ids is None or (
            isinstance(position_ids, torch.Tensor)
            and position_ids.ndim == 2
            and position_ids.shape[1] > 1
            and bool((position_ids[:, 1:] == position_ids[:, :-1] + 1).all())
            and bool((position_ids[:, 0] == 0).all())
        )
        _mask_ok = (
            attention_mask is None
            or (isinstance(attention_mask, torch.Tensor) and attention_mask.ndim == 2 and bool((attention_mask == 1).all()))
        )
        _is_unpadded = (
            _is_plain_sdpa
            and _gemma4_sdpa_fast_enabled()
            and _pos_ok
            and _mask_ok
            and pixel_values is None
            and pixel_values_videos is None
            and input_features is None
            and cache is None
        )
        _attn_mask_arg = {'full_attention': None, 'sliding_attention': None} if (_is_unpadded and _gemma4_has_fa2()) else attention_mask
        _GEMMA4_UNPADDED_CAUSAL = _is_unpadded
        try:
            outputs = self.model(
                input_ids=input_ids,
                pixel_values=pixel_values,
                pixel_values_videos=pixel_values_videos,
                input_features=input_features,
                attention_mask=_attn_mask_arg,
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
        finally:
            _GEMMA4_UNPADDED_CAUSAL = _prev_unpadded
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



_GEMMA4_UNPADDED_CAUSAL: bool = False


def _gemma4_sdpa_fast_enabled() -> bool:
    return os.environ.get("HALO_GEMMA4_SDPA_FAST", "1").strip().lower() not in ("0", "false", "no", "off")


def _gemma4_has_fa2() -> bool:
    try:
        from flash_attn import flash_attn_func  # noqa: F401
        return True
    except Exception:
        return False


def _patch_gemma4_sdpa_attention() -> None:
    """When Gemma 4 runs on plain ``sdpa`` (e.g. ``HALO_FLEX_SLIDING=0`` on SM120), route unpadded causal
    global layers (``head_dim=512``) through our O(N) Triton ``folded_gqa_causal_attention`` kernel and
    unpadded causal sliding layers (``head_dim=256``) through FlashAttention-2 with ``window_size``."""
    attn_cls = getattr(gemma4_modeling, "Gemma4TextAttention", None)
    if attn_cls is None:
        return
    orig_attn_fwd = attn_cls.forward
    if getattr(orig_attn_fwd, "_halo_gemma4_sdpa_fast", False):
        return

    try:
        from flash_attn import flash_attn_func as _fa2_func
    except Exception:
        _fa2_func = None

    from halo.kernels.gemma4_wide_attention import folded_gqa_causal_attention, wide_attention_kernel_enabled

    @functools.wraps(orig_attn_fwd)
    def fast_attn_forward(
        self,
        hidden_states,
        position_embeddings,
        attention_mask,
        shared_kv_states,
        cache=None,
        **kwargs,
    ):
        if (
            not _gemma4_sdpa_fast_enabled()
            or getattr(self.config, "_attn_implementation", None) != "sdpa"
            or cache is not None
            or kwargs.get("output_attentions", False)
            or (self.training and float(getattr(self, "attention_dropout", 0.0)) > 0.0)
            or not hidden_states.is_cuda
        ):
            return orig_attn_fwd(
                self, hidden_states, position_embeddings, attention_mask, shared_kv_states, cache=cache, **kwargs
            )

        use_wide = (
            not getattr(self, "is_sliding", False)
            and int(getattr(self, "head_dim", 0)) == 512
            and wide_attention_kernel_enabled()
            and (attention_mask is None or _GEMMA4_UNPADDED_CAUSAL)
        )
        use_fa2_sliding = (
            bool(getattr(self, "is_sliding", False))
            and _fa2_func is not None
            and getattr(self, "sliding_window", None) is not None
            and int(getattr(self, "head_dim", 0)) <= 256
            and _GEMMA4_UNPADDED_CAUSAL
        )
        if not (use_wide or use_fa2_sliding):
            return orig_attn_fwd(
                self, hidden_states, position_embeddings, attention_mask, shared_kv_states, cache=cache, **kwargs
            )

        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)
        cos, sin = position_embeddings
        query_states = self.q_proj(hidden_states).view(hidden_shape)
        query_states = self.q_norm(query_states)
        query_states = gemma4_modeling.apply_rotary_pos_emb(query_states, cos, sin, unsqueeze_dim=2)
        query_states = query_states.transpose(1, 2)

        if self.is_kv_shared_layer:
            key_states, value_states = shared_kv_states[self.layer_type]
        else:
            key_states = self.k_proj(hidden_states).view(hidden_shape)
            value_states = self.v_proj(hidden_states).view(hidden_shape) if self.v_proj is not None else key_states
            key_states = self.k_norm(key_states)
            key_states = gemma4_modeling.apply_rotary_pos_emb(key_states, cos, sin, unsqueeze_dim=2)
            key_states = key_states.transpose(1, 2)
            value_states = self.v_norm(value_states)
            value_states = value_states.transpose(1, 2)

        if self.store_full_length_kv:
            shared_kv_states[self.layer_type] = key_states, value_states

        if use_wide:
            attn_output = folded_gqa_causal_attention(query_states, key_states, value_states, float(self.scaling))
        else:
            q_fa = query_states.transpose(1, 2)
            k_fa = key_states.transpose(1, 2)
            v_fa = value_states.transpose(1, 2)
            if q_fa.dtype not in (torch.bfloat16, torch.float16):
                q_fa = q_fa.to(torch.bfloat16)
                k_fa = k_fa.to(torch.bfloat16)
                v_fa = v_fa.to(torch.bfloat16)
            w = int(self.sliding_window)
            attn_output = _fa2_func(
                q_fa,
                k_fa,
                v_fa,
                dropout_p=0.0,
                softmax_scale=float(self.scaling),
                causal=True,
                window_size=(w - 1, 0),
            )
            if attn_output.dtype != hidden_states.dtype:
                attn_output = attn_output.to(hidden_states.dtype)

        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = self.o_proj(attn_output)
        return attn_output, None

    fast_attn_forward._halo_gemma4_sdpa_fast = True
    attn_cls.forward = fast_attn_forward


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
    _patch_gemma4_sdpa_attention()
    if is_global_main_process():
        logger.info("Patched Gemma4ForConditionalGeneration with ignored-row compacted adaptive head CE (softcap) and decoder layer")
