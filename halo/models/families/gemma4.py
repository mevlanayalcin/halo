"""Toolkit patches for Gemma 4:
1. Fused Triton norm+residual kernels (``HALO_GEMMA4_FUSED_NORMS=1``): collapses 8 eager/native RMSNorm + residual +
   scale passes per MoE layer into 2 fused Triton passes with register-only backward recomputation.
2. Side-stream MLP/MoE overlap (``HALO_GEMMA4_MLP_MOE_OVERLAP=1``): overlaps the dense ``Gemma4TextMLP`` branch on a
   side CUDA stream beside the DeepEP-backed ``EPGemma4MoELayer`` branch inside ``Gemma4TextDecoderLayer.forward``.
"""

from __future__ import annotations

import functools
import logging

import torch
import torch.nn.functional as F
import transformers.models.gemma4.modeling_gemma4 as gemma4_modeling
import triton
from liger_kernel.ops import cross_entropy as _liger_ce
from liger_kernel.transformers import LigerCrossEntropyLoss

from halo.env import env_flag, env_int
from halo.kernels.gemma4_fused_norms import (
    fused_gemma4_post_attn_res_pre_ffn,
    fused_gemma4_post_ffn_merge_res_scale,
    gemma4_fused_norms_enabled,
)
from halo.kernels.gemma4_wide_attention import folded_gqa_causal_attention, wide_attention_kernel_enabled
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.models.attention.selection import flash_attention_deterministic
from halo.models.gradient_checkpointing import apply_distributed_selective_gc, patch_layer_forward
from halo.models.head_transform import HeadTransform, fused_head_ce_sum
from halo.models.upstream.upstream_guard import verify_upstream_parameters
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

_mlp_overlap_streams: dict[int, torch.cuda.Stream] = {}


def gemma4_mlp_moe_overlap_enabled() -> bool:
    return env_flag("HALO_GEMMA4_MLP_MOE_OVERLAP", default=False)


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
            and getattr(self.experts, "ep_size", 1) > 1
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
    """Adaptive zero-sync frozen LM-head CE using cuBLAS + in-place liger_cross_entropy_kernel (supports softcap)."""

    @staticmethod
    def forward(ctx, h_valid, weight, targets_valid, softcap, ignore_index, chunk_size):
        liger_cross_entropy_kernel = _liger_ce.liger_cross_entropy_kernel
        max_fused_size = getattr(_liger_ce, "MAX_FUSED_SIZE", 65536 // 2)
        infer_device_arch = getattr(
            _liger_ce,
            "infer_device_arch",
            lambda: "blackwell" if torch.cuda.get_device_capability()[0] >= 10 else "hopper",
        )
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
            and env_flag("HALO_SM120_FP8_HEAD", default=False)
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
        frozen_head
        and not return_token_accuracy
        and kept_hidden.is_cuda
        and getattr(head, "bias", None) is None
        and transform.vocab_size is None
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

    fast_loss = _fast_chunked_frozen_ce_sum(
        head, transform, kept_hidden, kept_targets, frozen_head=frozen_head, return_token_accuracy=return_token_accuracy
    )
    if fast_loss is not None:
        return fast_loss, None, valid_count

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
    return env_flag("HALO_GEMMA4_FUSED_HEAD_LOSS", default=True)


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
            _prepack_gemma4_sm120_weights(self, input_ids.device)
            apply_distributed_selective_gc(self, int(input_ids.numel()), input_ids.device)
        elif inputs_embeds is not None:
            _prepack_gemma4_sm120_weights(self, inputs_embeds.device)
            apply_distributed_selective_gc(self, int(inputs_embeds.shape[0] * inputs_embeds.shape[1]), inputs_embeds.device)
        _text_cfg = getattr(self.config, "text_config", self.config)
        _is_plain_sdpa = getattr(_text_cfg, "_attn_implementation", None) == "sdpa"
        if torch.cuda.is_current_stream_capturing():
            _pos_ok = bool(getattr(self, "_halo_last_pos_ok", position_ids is None))
            _mask_ok = bool(getattr(self, "_halo_last_mask_ok", attention_mask is None))
        else:
            _pos_ok = position_ids is None or (
                isinstance(position_ids, torch.Tensor)
                and position_ids.ndim == 2
                and (
                    position_ids.shape[1] <= 1
                    or (
                        bool((position_ids[:, 1:] == position_ids[:, :-1] + 1).all())
                        and bool((position_ids[:, 0] == 0).all())
                    )
                )
            )
            _mask_ok = (
                attention_mask is None
                or (isinstance(attention_mask, torch.Tensor) and attention_mask.ndim == 2 and bool((attention_mask == 1).all()))
            )
            self._halo_last_pos_ok = _pos_ok
            self._halo_last_mask_ok = _mask_ok
        _is_unpadded = (
            _is_plain_sdpa
            and _gemma4_sdpa_fast_enabled()
            and _pos_ok
            and _mask_ok
            and pixel_values is None
            and pixel_values_videos is None
            and input_features is None
            and cache is None
            and not use_cache
            and not isinstance(attention_mask, dict)
            and kwargs.get("cu_seq_lens_q") is None
            and kwargs.get("cu_seq_lens_k") is None
        )
        _attn_mask_arg = {"full_attention": None, "sliding_attention": None} if (_is_unpadded and _gemma4_has_fa2()) else attention_mask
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
    patch_layer_forward(cls, forward)



def _gemma4_sdpa_fast_enabled() -> bool:
    return env_flag("HALO_GEMMA4_SDPA_FAST", default=True)


def _gemma4_packed_lora_enabled() -> bool:
    return env_flag("HALO_GEMMA4_PACKED_LORA", default=True)


def _gemma4_has_fa2() -> bool:
    try:
        from flash_attn import flash_attn_func  # noqa: F401, PLC0415
        return True
    except Exception:
        return False


def _gemma4_is_plain_frozen_linear(mod) -> bool:
    return (
        type(mod) is torch.nn.Linear
        and mod.bias is None
        and not mod.weight.requires_grad
        and mod.weight.is_cuda
    )


def _gemma4_extract_vanilla_lora(mod):
    if mod is None or not hasattr(mod, "base_layer") or not hasattr(mod, "lora_A") or not hasattr(mod, "lora_B"):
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
    if drop is not None and not isinstance(drop, torch.nn.Identity) and float(getattr(drop, "p", 0.0)) > 0.0:
        return None
    base = mod.base_layer
    if not _gemma4_is_plain_frozen_linear(base):
        return None
    a = mod.lora_A[name]
    b = mod.lora_B[name]
    if type(a) is not torch.nn.Linear or type(b) is not torch.nn.Linear or a.bias is not None or b.bias is not None:
        return None
    s = float(mod.scaling[name])
    return base, a, b, s


def _sm120_gemma4_enabled(device: torch.device) -> bool:
    if device.type != "cuda" or torch.cuda.get_device_capability(device)[0] < 12:
        return False
    if not env_flag("HALO_GEMMA4_SM120", default=True):
        return False
    if not env_flag("HALO_SM120_GEMMA4_FP8", default=False):
        return False
    from halo.kernels.sm120_fp8_linear import sm120_fp8_linear_enabled
    from halo.kernels.sm120_nvfp4_linear import sm120_nvfp4_linear_enabled
    return sm120_fp8_linear_enabled() and sm120_nvfp4_linear_enabled()


def _prepack_gemma4_sm120_weights(model: torch.nn.Module, device: torch.device) -> bool:
    """Pre-pack frozen Gemma4 MoE experts (NVFP4/MXFP8), QKV/O (Hybrid FP8/NVFP4), & FP8 lm_head; free BF16 copies."""
    if not _sm120_gemma4_enabled(device):
        return False
    if getattr(model, "_halo_gemma4_sm120_prepacked", False):
        return True
    model._halo_gemma4_sm120_prepacked = True
    from halo.kernels.sm120_bf16_frozen_moe import get_or_pack_bf16_experts, sm120_bf16_frozen_moe_enabled
    from halo.kernels.sm120_fp8_linear import quantize_rowwise_fp8
    from halo.kernels.sm120_nvfp4_linear import get_or_pack_hybrid_weight

    with torch.no_grad():
        base = getattr(model, "model", model)
        lm = getattr(base, "language_model", base)
        for layer in getattr(lm, "layers", ()):
            attn = getattr(layer, "self_attn", None)
            if attn is not None:
                lq = _gemma4_extract_vanilla_lora(getattr(attn, "q_proj", None))
                lk = _gemma4_extract_vanilla_lora(getattr(attn, "k_proj", None))
                lv = _gemma4_extract_vanilla_lora(getattr(attn, "v_proj", None)) if getattr(attn, "v_proj", None) is not None else None
                if lq is not None and lk is not None and lv is not None:
                    pk = _gemma4_pack_frozen_weights(attn, "_halo_qkv_packed", (lq[0], lk[0], lv[0]))
                    if pk is not None and pk[0].dtype == torch.bfloat16 and pk[0].shape[0] % 16 == 0 and pk[0].shape[1] % 16 == 0:
                        get_or_pack_hybrid_weight(pk[0], free_bf16=True)
                lo = _gemma4_extract_vanilla_lora(getattr(attn, "o_proj", None))
                if lo is not None and lo[0].weight.dtype == torch.bfloat16 and lo[0].weight.shape[0] % 16 == 0 and lo[0].weight.shape[1] % 16 == 0:
                    get_or_pack_hybrid_weight(lo[0].weight, free_bf16=True)
            mlp = getattr(layer, "mlp", None)
            if mlp is not None and not getattr(mlp, "_halo_sm120_dense_mlp_wrapped", False):
                from halo.kernels.sm120_nvfp4_linear import sm120_hybrid_frozen_linear
                _wrapped_any = False
                for proj_name in ("gate_proj", "up_proj", "down_proj"):
                    proj = getattr(mlp, proj_name, None)
                    if (
                        type(proj) is torch.nn.Linear
                        and proj.bias is None
                        and not proj.weight.requires_grad
                        and proj.weight.dtype == torch.bfloat16
                        and proj.weight.shape[0] % 64 == 0
                        and proj.weight.shape[1] % 64 == 0
                    ):
                        get_or_pack_hybrid_weight(proj.weight, free_bf16=True)
                        def _make_dense_fwd(w_ref):
                            def _f(x):
                                return sm120_hybrid_frozen_linear(x, w_ref, free_bf16=True)
                            return _f
                        proj.forward = _make_dense_fwd(proj.weight)
                        _wrapped_any = True
                if _wrapped_any:
                    mlp._halo_sm120_dense_mlp_wrapped = True
            if sm120_bf16_frozen_moe_enabled():
                for mod in layer.modules():
                    for attr in ("gate_up_proj", "gate_proj", "up_proj", "down_proj"):
                        w = getattr(mod, attr, None)
                        if isinstance(w, torch.Tensor) and not w.requires_grad and w.ndim == 3 and w.dtype == torch.bfloat16:
                            get_or_pack_bf16_experts(w, free_bf16=True)
        lm_head = getattr(model, "lm_head", None)
        if env_flag("HALO_SM120_FP8_HEAD", default=False) and lm_head is not None and getattr(lm_head, "weight", None) is not None and not lm_head.weight.requires_grad:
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
    torch.cuda.empty_cache()
    return True


def _gemma4_pack_frozen_weights(owner, attr: str, bases: tuple[torch.nn.Linear, ...]):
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


class _Gemma4Packed2ProjLinearLoRAFn(torch.autograd.Function):
    """Fused frozen packed QK GEMM + BF16 Tensor-Core in-place LoRA addmm for k_eq_v global layers."""

    @staticmethod
    def forward(ctx, x, w_packed, widths, wa1, wa2, wb1, wb2, s1, s2):
        orig_shape = x.shape
        x2 = x.reshape(-1, orig_shape[-1])
        x_dt = x2.dtype
        w1, w2 = widths
        y2 = F.linear(x2, w_packed)
        w_a = torch.cat((wa1, wa2), dim=0)
        w_a_c = w_a if w_a.dtype == x_dt else w_a.to(x_dt)
        r1, r2 = wa1.shape[0], wa2.shape[0]
        h1, h2 = F.linear(x2, w_a_c).split((r1, r2), dim=-1)
        wb1_c = wb1 if wb1.dtype == x_dt else wb1.to(x_dt)
        wb2_c = wb2 if wb2.dtype == x_dt else wb2.to(x_dt)
        torch.addmm(y2[:, :w1], h1, wb1_c.T, alpha=s1, out=y2[:, :w1])
        torch.addmm(y2[:, w1:], h2, wb2_c.T, alpha=s2, out=y2[:, w1:])
        ctx.orig_shape = orig_shape
        ctx.scales = (s1, s2)
        ctx.ranks = (r1, r2)
        ctx.widths = (w1, w2)
        ctx.w_dtypes = (wa1.dtype, wa2.dtype, wb1.dtype, wb2.dtype)
        ctx.save_for_backward(x2, h1, h2, w_packed, w_a_c, wb1_c, wb2_c)
        y = y2.view(*orig_shape[:-1], w1 + w2)
        return y.split((w1, w2), dim=-1)

    @staticmethod
    def backward(ctx, gd1, gd2):
        x2, h1, h2, w_packed, w_a_c, wb1_c, wb2_c = ctx.saved_tensors
        s1, s2 = ctx.scales
        r1, r2 = ctx.ranks
        w1, w2 = ctx.widths
        dt_a1, dt_a2, dt_b1, dt_b2 = ctx.w_dtypes
        x_dt = x2.dtype
        g1 = gd1.reshape(-1, w1)
        g2 = gd2.reshape(-1, w2)
        if g1.dtype != x_dt:
            g1 = g1.to(x_dt)
        if g2.dtype != x_dt:
            g2 = g2.to(x_dt)
        dwb1 = (g1.T @ h1) * s1
        dwb2 = (g2.T @ h2) * s2
        if dwb1.dtype != dt_b1:
            dwb1 = dwb1.to(dt_b1)
        if dwb2.dtype != dt_b2:
            dwb2 = dwb2.to(dt_b2)
        dha = torch.cat(((g1 @ wb1_c) * s1, (g2 @ wb2_c) * s2), dim=-1)
        dwa = dha.T @ x2
        dwa1, dwa2 = dwa.split((r1, r2), dim=0)
        if dwa1.dtype != dt_a1:
            dwa1 = dwa1.to(dt_a1)
        if dwa2.dtype != dt_a2:
            dwa2 = dwa2.to(dt_a2)
        dx = None
        if ctx.needs_input_grad[0]:
            gy_all = torch.cat((g1, g2), dim=-1)
            dx2 = F.linear(gy_all, w_packed.T)
            torch.addmm(dx2, dha, w_a_c, out=dx2)
            dx = dx2.view(*ctx.orig_shape)
            if dx.dtype != gd1.dtype:
                dx = dx.to(gd1.dtype)
        return dx, None, None, dwa1, dwa2, dwb1, dwb2, None, None


class _Gemma4Packed3ProjLinearLoRAFn(torch.autograd.Function):
    """Fused frozen packed QKV GEMM + BF16 Tensor-Core in-place LoRA addmm for sliding layers."""

    @staticmethod
    def forward(ctx, x, w_packed, widths, wa1, wa2, wa3, wb1, wb2, wb3, s1, s2, s3):
        orig_shape = x.shape
        x2 = x.reshape(-1, orig_shape[-1])
        x_dt = x2.dtype
        w1, w2, w3 = widths
        y2 = F.linear(x2, w_packed)
        w_a = torch.cat((wa1, wa2, wa3), dim=0)
        w_a_c = w_a if w_a.dtype == x_dt else w_a.to(x_dt)
        r1, r2, r3 = wa1.shape[0], wa2.shape[0], wa3.shape[0]
        h1, h2, h3 = F.linear(x2, w_a_c).split((r1, r2, r3), dim=-1)
        wb1_c = wb1 if wb1.dtype == x_dt else wb1.to(x_dt)
        wb2_c = wb2 if wb2.dtype == x_dt else wb2.to(x_dt)
        wb3_c = wb3 if wb3.dtype == x_dt else wb3.to(x_dt)
        torch.addmm(y2[:, :w1], h1, wb1_c.T, alpha=s1, out=y2[:, :w1])
        torch.addmm(y2[:, w1 : w1 + w2], h2, wb2_c.T, alpha=s2, out=y2[:, w1 : w1 + w2])
        torch.addmm(y2[:, w1 + w2 :], h3, wb3_c.T, alpha=s3, out=y2[:, w1 + w2 :])
        ctx.orig_shape = orig_shape
        ctx.scales = (s1, s2, s3)
        ctx.ranks = (r1, r2, r3)
        ctx.widths = (w1, w2, w3)
        ctx.w_dtypes = (wa1.dtype, wa2.dtype, wa3.dtype, wb1.dtype, wb2.dtype, wb3.dtype)
        ctx.save_for_backward(x2, h1, h2, h3, w_packed, w_a_c, wb1_c, wb2_c, wb3_c)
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
            g1 = g1.to(x_dt)
        if g2.dtype != x_dt:
            g2 = g2.to(x_dt)
        if g3.dtype != x_dt:
            g3 = g3.to(x_dt)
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
        if ctx.needs_input_grad[0]:
            gy_all = torch.cat((g1, g2, g3), dim=-1)
            dx2 = F.linear(gy_all, w_packed.T)
            torch.addmm(dx2, dha, w_a_c, out=dx2)
            dx = dx2.view(*ctx.orig_shape)
            if dx.dtype != gd1.dtype:
                dx = dx.to(gd1.dtype)
        return dx, None, None, dwa1, dwa2, dwa3, dwb1, dwb2, dwb3, None, None, None


class _Gemma4Packed1ProjLinearLoRAFn(torch.autograd.Function):
    """Fused frozen O-proj GEMM + BF16 Tensor-Core in-place LoRA addmm."""

    @staticmethod
    def forward(ctx, x, w_base, wa, wb, scale):
        orig_shape = x.shape
        x2 = x.reshape(-1, orig_shape[-1])
        x_dt = x2.dtype
        y2 = F.linear(x2, w_base)
        wa_c = wa if wa.dtype == x_dt else wa.to(x_dt)
        wb_c = wb if wb.dtype == x_dt else wb.to(x_dt)
        ha = F.linear(x2, wa_c)
        torch.addmm(y2, ha, wb_c.T, alpha=scale, out=y2)
        ctx.scale = scale
        ctx.w_dtypes = (wa.dtype, wb.dtype)
        ctx.save_for_backward(x2, ha, w_base, wa_c, wb_c)
        return y2.view(*orig_shape[:-1], w_base.shape[0])

    @staticmethod
    def backward(ctx, gy):
        x2, ha, w_base, wa_c, wb_c = ctx.saved_tensors
        s = ctx.scale
        dt_a, dt_b = ctx.w_dtypes
        x_dt = x2.dtype
        gy2 = gy.reshape(-1, w_base.shape[0])
        if gy2.dtype != x_dt:
            gy2 = gy2.to(x_dt)
        dwb = (gy2.T @ ha) * s
        if dwb.dtype != dt_b:
            dwb = dwb.to(dt_b)
        dha = (gy2 @ wb_c) * s
        dwa = dha.T @ x2
        if dwa.dtype != dt_a:
            dwa = dwa.to(dt_a)
        dx = None
        if ctx.needs_input_grad[0]:
            dx2 = F.linear(gy2, w_base.T)
            torch.addmm(dx2, dha, wa_c, out=dx2)
            dx = dx2.view(*gy.shape[:-1], x2.shape[-1])
            if dx.dtype != gy.dtype:
                dx = dx.to(gy.dtype)
        return dx, None, dwa, dwb, None


def _patch_gemma4_sdpa_attention() -> None:
    """GC-recompute-safe fast attention + packed BF16 QKV/QK/O LoRA for Gemma 4."""
    attn_cls = getattr(gemma4_modeling, "Gemma4TextAttention", None)
    if attn_cls is None:
        return
    orig_attn_fwd = attn_cls.forward
    if getattr(orig_attn_fwd, "_halo_gemma4_sdpa_fast", False):
        return

    try:
        from flash_attn import flash_attn_func as _fa2_func  # noqa: PLC0415
    except Exception:
        _fa2_func = None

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
        if not hidden_states.is_cuda or getattr(self, "is_kv_shared_layer", False):
            return orig_attn_fwd(
                self, hidden_states, position_embeddings, attention_mask, shared_kv_states, cache=cache, **kwargs
            )

        fast_attn_ok = (
            _gemma4_sdpa_fast_enabled()
            and getattr(self.config, "_attn_implementation", None) == "sdpa"
            and cache is None
            and not kwargs.get("output_attentions", False)
            and not (self.training and float(getattr(self, "attention_dropout", 0.0)) > 0.0)
            and attention_mask is None
        )
        b_sz, seq_len = hidden_states.shape[0], hidden_states.shape[1]
        use_wide = (
            fast_attn_ok
            and not getattr(self, "is_sliding", False)
            and int(getattr(self, "head_dim", 0)) == 512
            and wide_attention_kernel_enabled()
            and (b_sz * seq_len * seq_len >= 8_000_000)
        )
        use_fa2_sliding = (
            fast_attn_ok
            and bool(getattr(self, "is_sliding", False))
            and _fa2_func is not None
            and getattr(self, "sliding_window", None) is not None
            and int(getattr(self, "head_dim", 0)) <= 256
        )

        use_packed = _gemma4_packed_lora_enabled()
        lq = _gemma4_extract_vanilla_lora(self.q_proj) if use_packed else None
        lk = _gemma4_extract_vanilla_lora(self.k_proj) if use_packed else None
        lv = _gemma4_extract_vanilla_lora(self.v_proj) if (use_packed and self.v_proj is not None) else None
        lo = _gemma4_extract_vanilla_lora(self.o_proj) if use_packed else None

        if not (use_wide or use_fa2_sliding or lq is not None or lo is not None):
            return orig_attn_fwd(
                self, hidden_states, position_embeddings, attention_mask, shared_kv_states, cache=cache, **kwargs
            )

        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)
        cos, sin = position_embeddings

        if self.v_proj is not None and lq is not None and lk is not None and lv is not None:
            bq, aq, bq_b, sq = lq
            bk, ak, bk_b, sk = lk
            bv, av, bv_b, sv = lv
            packed = _gemma4_pack_frozen_weights(self, "_halo_qkv_packed", (bq, bk, bv))
            if packed is not None:
                w_qkv, widths_qkv = packed
                if _sm120_gemma4_enabled(hidden_states.device) and hidden_states.dtype == torch.bfloat16 and w_qkv.shape[0] % 16 == 0 and w_qkv.shape[1] % 16 == 0:
                    from halo.kernels.sm120_nvfp4_linear import sm120_qkvg_with_lora
                    dq_w, dk_w, dv_w = widths_qkv
                    qkv_out = sm120_qkvg_with_lora(
                        hidden_states, w_qkv, (dq_w, dk_w, dv_w, 0),
                        aq.weight, bq_b.weight, sq, ak.weight, bk_b.weight, sk, av.weight, bv_b.weight, sv,
                        dropout_p=0.0, free_bf16=True, use_hybrid=True,
                    )
                    q_lin, k_lin, v_lin = qkv_out.split(widths_qkv, dim=-1)
                else:
                    q_lin, k_lin, v_lin = _Gemma4Packed3ProjLinearLoRAFn.apply(
                        hidden_states, w_qkv, widths_qkv, aq.weight, ak.weight, av.weight, bq_b.weight, bk_b.weight, bv_b.weight, sq, sk, sv
                    )
            else:
                q_lin = self.q_proj(hidden_states)
                k_lin = self.k_proj(hidden_states)
                v_lin = self.v_proj(hidden_states)
        elif self.v_proj is None and lq is not None and lk is not None:
            bq, aq, bq_b, sq = lq
            bk, ak, bk_b, sk = lk
            packed = _gemma4_pack_frozen_weights(self, "_halo_qk_packed", (bq, bk))
            if packed is not None:
                w_qk, widths_qk = packed
                q_lin, k_lin = _Gemma4Packed2ProjLinearLoRAFn.apply(
                    hidden_states, w_qk, widths_qk, aq.weight, ak.weight, bq_b.weight, bk_b.weight, sq, sk
                )
            else:
                q_lin = self.q_proj(hidden_states)
                k_lin = self.k_proj(hidden_states)
            v_lin = None
        else:
            q_lin = self.q_proj(hidden_states)
            k_lin = self.k_proj(hidden_states)
            v_lin = self.v_proj(hidden_states) if self.v_proj is not None else None

        query_states = self.q_norm(q_lin.view(hidden_shape))
        query_states = gemma4_modeling.apply_rotary_pos_emb(query_states, cos, sin, unsqueeze_dim=2)
        key_raw = k_lin.view(hidden_shape)
        value_raw = v_lin.view(hidden_shape) if v_lin is not None else key_raw
        key_states = self.k_norm(key_raw)
        key_states = gemma4_modeling.apply_rotary_pos_emb(key_states, cos, sin, unsqueeze_dim=2)
        value_states = self.v_norm(value_raw)

        if self.store_full_length_kv or not use_fa2_sliding:
            q_bhsd = query_states.transpose(1, 2)
            k_bhsd = key_states.transpose(1, 2)
            v_bhsd = value_states.transpose(1, 2)
            if cache is not None:
                k_bhsd, v_bhsd = cache.update(k_bhsd, v_bhsd, self.layer_idx, kwargs=kwargs)
            if self.store_full_length_kv:
                shared_kv_states[self.layer_type] = k_bhsd, v_bhsd

        attn_weights = None
        if use_wide:
            attn_output = folded_gqa_causal_attention(q_bhsd, k_bhsd, v_bhsd, float(self.scaling))
        elif use_fa2_sliding:
            q_fa, k_fa, v_fa = query_states, key_states, value_states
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
                deterministic=flash_attention_deterministic(),
            )
            if attn_output.dtype != hidden_states.dtype:
                attn_output = attn_output.to(hidden_states.dtype)
        else:
            attention_interface = gemma4_modeling.ALL_ATTENTION_FUNCTIONS.get_interface(
                self.config._attn_implementation, gemma4_modeling.eager_attention_forward
            )
            attn_output, attn_weights = attention_interface(
                self,
                q_bhsd,
                k_bhsd,
                v_bhsd,
                attention_mask,
                dropout=self.attention_dropout if self.training else 0.0,
                scaling=self.scaling,
                sliding_window=self.sliding_window,
                **kwargs,
            )

        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        if lo is not None:
            bo, ao, bo_b, so = lo
            if _sm120_gemma4_enabled(attn_output.device) and attn_output.dtype == torch.bfloat16 and bo.weight.shape[0] % 16 == 0 and bo.weight.shape[1] % 16 == 0:
                from halo.kernels.sm120_nvfp4_linear import sm120_hybrid_frozen_lora
                attn_output = sm120_hybrid_frozen_lora(attn_output, bo.weight, ao.weight, bo_b.weight, so, free_bf16=True, dropout_p=0.0)
            else:
                attn_output = _Gemma4Packed1ProjLinearLoRAFn.apply(attn_output, bo.weight, ao.weight, bo_b.weight, so)
        else:
            attn_output = self.o_proj(attn_output)
        return attn_output, attn_weights

    fast_attn_forward._halo_gemma4_sdpa_fast = True
    patch_layer_forward(attn_cls, fast_attn_forward)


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
