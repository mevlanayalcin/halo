"""Toolkit patch for GPT-OSS:
Ignored-row compacted adaptive LM head loss on ``GptOssForCausalLM`` (``HALO_GPTOSS_FUSED_HEAD_LOSS``, default ``1``).
Under ``train_on_completions_only: true``, prompt/ignored (-100) rows contribute exact zero loss and zero gradient;
compacting them before ``lm_head`` cuts head GEMM FLOPs and logits memory proportionally while keeping dense cuBLAS
speed on short/mid sequences and switching to chunked FLCE above ``HALO_HEAD_DENSE_MAX_BYTES`` (1.5 GB) so 16k/32k
never materialize the 13-26 GiB logits plane. Preserves exact MoE ``load_balancing_loss_func`` and ``token_accuracy``."""

from __future__ import annotations

import functools
import logging

import torch
import torch.nn.functional as F
import transformers.models.gpt_oss.modeling_gpt_oss as gpt_oss_modeling
import triton
from liger_kernel.ops import cross_entropy as _liger_ce
from liger_kernel.transformers import LigerCrossEntropyLoss

from halo.env import env_flag, env_int
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.models.attention.gpt_oss_sinks import SinksPolicy, stamped_sinks_policy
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


def gptoss_fused_head_enabled() -> bool:
    return env_flag("HALO_GPTOSS_FUSED_HEAD_LOSS", default=True)


def _can_use_fused_gptoss_head(model, labels, shift_labels, logits_to_keep) -> bool:
    if not gptoss_fused_head_enabled():
        return False
    if labels is None and shift_labels is None:
        return False
    if not (isinstance(logits_to_keep, int) and logits_to_keep == 0):
        return False
    head = getattr(model, "lm_head", None)
    if type(head) is not torch.nn.Linear or not head.weight.is_cuda:
        return False
    return not getattr(head, "active_adapter", None)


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
        kwargs.pop("return_dict", None)

        output_router_logits = (
            output_router_logits if output_router_logits is not None else self.config.output_router_logits
        )
        if input_ids is not None:
            _prepack_gptoss_sm120_weights(self, input_ids.device)
            apply_distributed_selective_gc(self, int(input_ids.numel()), input_ids.device)
        elif inputs_embeds is not None:
            _prepack_gptoss_sm120_weights(self, inputs_embeds.device)
            apply_distributed_selective_gc(self, int(inputs_embeds.shape[0] * inputs_embeds.shape[1]), inputs_embeds.device)
        _sinks_neutralized = stamped_sinks_policy(self) is SinksPolicy.NEUTRALIZED
        _layers = getattr(self.model, "layers", ())
        for _layer in _layers:
            _sa = getattr(_layer, "self_attn", None)
            if _sa is not None:
                _sa._halo_sinks_neutralized = _sinks_neutralized

        _attn_mask_arg = attention_mask
        if (
            _sinks_neutralized
            and gptoss_fast_attn_enabled()
            and getattr(self.config, "_attn_implementation", None) == "sdpa"
            and cache is None
            and not use_cache
            and not isinstance(attention_mask, dict)
            and kwargs.get("cu_seq_lens_q") is None
            and kwargs.get("cu_seq_lens_k") is None
            and _gptoss_has_fa2()
        ):
            if torch.cuda.is_current_stream_capturing():
                _pos_ok = bool(getattr(self, "_halo_last_pos_ok", position_ids is None))
            else:
                _pos_ok = position_ids is None or (
                    isinstance(position_ids, torch.Tensor)
                    and position_ids.ndim == 2
                    and (
                        position_ids.shape[1] <= 1
                        or (
                            bool((position_ids[:, 0] == 0).all())
                            and bool((position_ids[:, 1:] == position_ids[:, :-1] + 1).all())
                        )
                    )
                )
                self._halo_last_pos_ok = _pos_ok
            _mask_ok = attention_mask is None or (
                isinstance(attention_mask, torch.Tensor)
                and attention_mask.ndim == 2
                and bool((attention_mask == 1).all())
            )
            if _pos_ok and _mask_ok:
                _attn_mask_arg = {"full_attention": None, "sliding_attention": None}

        outputs = self.model(
            input_ids=input_ids,
            attention_mask=_attn_mask_arg,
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
            out.token_accuracy = tok_acc
        return out

    forward._halo_gptoss_fused_head = True
    patch_layer_forward(cls, forward)


def gptoss_fast_attn_enabled() -> bool:
    return env_flag("HALO_GPTOSS_FAST_ATTN", default=True)


def _gptoss_has_fa2() -> bool:
    try:
        from flash_attn import flash_attn_func  # noqa: F401, PLC0415
        return True
    except Exception:
        return False


def _gptoss_is_plain_frozen_linear(mod) -> bool:
    return (
        type(mod) is torch.nn.Linear
        and not mod.weight.requires_grad
        and (mod.bias is None or not mod.bias.requires_grad)
        and mod.weight.is_cuda
    )


def _gptoss_extract_vanilla_lora(mod):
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
    if drop is not None and not isinstance(drop, torch.nn.Identity) and float(getattr(drop, "p", 0.0)) > 0.0:
        return None
    base = mod.base_layer
    if not _gptoss_is_plain_frozen_linear(base):
        return None
    a = mod.lora_A[name]
    b = mod.lora_B[name]
    if type(a) is not torch.nn.Linear or type(b) is not torch.nn.Linear or a.bias is not None or b.bias is not None:
        return None
    s = float(mod.scaling[name])
    return base, a, b, s


def _sm120_gptoss_enabled(device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    if torch.cuda.get_device_capability(device)[0] < 12:
        return False
    if not env_flag("HALO_GPTOSS_SM120", default=True):
        return False
    if not env_flag("HALO_SM120_GPTOSS_FP8", default=False):
        return False
    from halo.kernels.sm120_fp8_linear import sm120_fp8_linear_enabled
    from halo.kernels.sm120_nvfp4_linear import sm120_nvfp4_linear_enabled
    return sm120_fp8_linear_enabled() and sm120_nvfp4_linear_enabled()


def _prepack_gptoss_sm120_weights(model: torch.nn.Module, device: torch.device) -> bool:
    """Pre-pack frozen GptOss MoE experts (NVFP4/MXFP8), QKV/O (Hybrid FP8/NVFP4), & FP8 lm_head; free BF16 copies."""
    if not _sm120_gptoss_enabled(device):
        return False
    if getattr(model, "_halo_gptoss_sm120_prepacked", False):
        return True
    model._halo_gptoss_sm120_prepacked = True
    from halo.kernels.sm120_bf16_frozen_moe import get_or_pack_bf16_experts, sm120_bf16_frozen_moe_enabled
    from halo.kernels.sm120_fp8_linear import quantize_rowwise_fp8
    from halo.kernels.sm120_nvfp4_linear import get_or_pack_hybrid_weight

    n_moe = 0
    n_lin = 0
    with torch.no_grad():
        layers = getattr(getattr(model, "model", model), "layers", ())
        for layer in layers:
            attn = getattr(layer, "self_attn", None)
            if attn is not None:
                lq = _gptoss_extract_vanilla_lora(getattr(attn, "q_proj", None))
                lk = _gptoss_extract_vanilla_lora(getattr(attn, "k_proj", None))
                lv = _gptoss_extract_vanilla_lora(getattr(attn, "v_proj", None))
                if lq is not None and lk is not None and lv is not None:
                    pk = _gptoss_pack_frozen_weights(attn, "_halo_qkv_packed", (lq[0], lk[0], lv[0]))
                    if pk is not None:
                        w_qkv = pk[0]
                        if w_qkv.dtype == torch.bfloat16 and w_qkv.shape[0] % 16 == 0 and w_qkv.shape[1] % 16 == 0:
                            get_or_pack_hybrid_weight(w_qkv, free_bf16=True)
                            n_lin += 1
                lo = _gptoss_extract_vanilla_lora(getattr(attn, "o_proj", None))
                if lo is not None:
                    ow = lo[0].weight
                    if ow.dtype == torch.bfloat16 and ow.shape[0] % 16 == 0 and ow.shape[1] % 16 == 0:
                        get_or_pack_hybrid_weight(ow, free_bf16=True)
                        n_lin += 1
            if sm120_bf16_frozen_moe_enabled():
                mlp = getattr(layer, "mlp", None)
                if mlp is not None:
                    for attr in ("gate_up_proj", "down_proj"):
                        w = getattr(mlp, attr, None)
                        if isinstance(w, torch.Tensor) and not w.requires_grad and w.ndim == 3 and w.dtype == torch.bfloat16:
                            if get_or_pack_bf16_experts(w, free_bf16=True) is not None:
                                n_moe += 1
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
                n_lin += 1
    torch.cuda.empty_cache()
    return True


def _gptoss_pack_frozen_weights(owner, attr: str, bases: tuple[torch.nn.Linear, ...]):
    in_dim = bases[0].weight.shape[1]
    dtype = bases[0].weight.dtype
    device = bases[0].weight.device
    if any(b.weight.shape[1] != in_dim or b.weight.dtype != dtype or b.weight.device != device for b in bases):
        return None
    has_bias = [b.bias is not None for b in bases]
    if any(has_bias) and not all(has_bias):
        return None
    if all(has_bias) and any(b.bias.dtype != dtype or b.bias.device != device for b in bases):
        return None
    widths = tuple(b.weight.shape[0] for b in bases)
    total_out = sum(widths)
    cached = getattr(owner, attr, None)
    if cached is not None:
        w_cached, b_cached = cached
        w_ok = (
            w_cached.shape == (total_out, in_dim)
            and (
                w_cached.data_ptr() == bases[0].weight.data_ptr()
                or getattr(w_cached, "_halo_sm120_hybrid_pack", None) is not None
                or getattr(w_cached, "_halo_sm120_fp8_pack", None) is not None
            )
            and w_cached.dtype == dtype
            and w_cached.device == device
        )
        b_ok = (
            (b_cached is None and not all(has_bias))
            or (
                b_cached is not None
                and all(has_bias)
                and b_cached.shape == (total_out,)
                and b_cached.data_ptr() == bases[0].bias.data_ptr()
                and b_cached.dtype == dtype
                and b_cached.device == device
            )
        )
        if w_ok and b_ok:
            return w_cached, b_cached, widths
    if len({b.weight.data_ptr() for b in bases}) != len(bases):
        return None
    with torch.no_grad():
        packed_w = torch.cat([b.weight.data for b in bases], dim=0).contiguous()
        off = 0
        for b, w in zip(bases, widths, strict=True):
            b.weight.data = packed_w[off : off + w]
            off += w
        if all(has_bias):
            packed_b = torch.cat([b.bias.data for b in bases], dim=0).contiguous()
            off = 0
            for b, w in zip(bases, widths, strict=True):
                b.bias.data = packed_b[off : off + w]
                off += w
        else:
            packed_b = None
        setattr(owner, attr, (packed_w, packed_b))
    return packed_w, packed_b, widths


class _GptOssPacked3ProjLinearLoRAFn(torch.autograd.Function):
    """Fused frozen packed QKV (+ optional bias) GEMM + BF16 Tensor-Core in-place LoRA addmm (single x save)."""

    @staticmethod
    def forward(ctx, x, w_packed, b_packed, widths, wa1, wa2, wa3, wb1, wb2, wb3, s1, s2, s3):
        orig_shape = x.shape
        x2 = x.reshape(-1, orig_shape[-1])
        x_dt = x2.dtype
        w1, w2, w3 = widths
        y2 = F.linear(x2, w_packed, b_packed)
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
        return dx, None, None, None, dwa1, dwa2, dwa3, dwb1, dwb2, dwb3, None, None, None


class _GptOssPacked1ProjLinearLoRAFn(torch.autograd.Function):
    """Fused frozen O-proj (+ optional bias) GEMM + BF16 Tensor-Core in-place LoRA addmm."""

    @staticmethod
    def forward(ctx, x, w_base, b_base, wa, wb, scale):
        orig_shape = x.shape
        x2 = x.reshape(-1, orig_shape[-1])
        x_dt = x2.dtype
        y2 = F.linear(x2, w_base, b_base)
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
        return dx, None, None, dwa, dwb, None


def _patch_gpt_oss_attention() -> None:
    attn_cls = getattr(gpt_oss_modeling, "GptOssAttention", None)
    if attn_cls is None:
        return
    orig_attn_fwd = attn_cls.forward
    if getattr(orig_attn_fwd, "_halo_gptoss_fast_attn", False):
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
        cache=None,
        **kwargs,
    ):
        if not (gptoss_fast_attn_enabled() and hidden_states.is_cuda):
            return orig_attn_fwd(self, hidden_states, position_embeddings, attention_mask, cache=cache, **kwargs)

        lq = _gptoss_extract_vanilla_lora(self.q_proj)
        lk = _gptoss_extract_vanilla_lora(self.k_proj)
        lv = _gptoss_extract_vanilla_lora(self.v_proj)
        lo = _gptoss_extract_vanilla_lora(self.o_proj)

        use_fa2_direct = (
            _fa2_func is not None
            and attention_mask is None
            and cache is None
            and getattr(self, "_halo_sinks_neutralized", False)
            and getattr(self.config, "_attn_implementation", None) == "sdpa"
            and not kwargs.get("output_attentions", False)
            and hidden_states.dtype in (torch.bfloat16, torch.float16)
        )
        if not use_fa2_direct and lq is None and lo is None:
            return orig_attn_fwd(self, hidden_states, position_embeddings, attention_mask, cache=cache, **kwargs)

        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        if lq is not None and lk is not None and lv is not None:
            bq, aq, bq_b, sq = lq
            bk, ak, bk_b, sk = lk
            bv, av, bv_b, sv = lv
            packed = _gptoss_pack_frozen_weights(self, "_halo_qkv_packed", (bq, bk, bv))
            if packed is not None:
                w_qkv, b_qkv, widths_qkv = packed
                if (
                    _sm120_gptoss_enabled(hidden_states.device)
                    and hidden_states.dtype == torch.bfloat16
                    and w_qkv.shape[0] % 16 == 0
                    and w_qkv.shape[1] % 16 == 0
                    and (b_qkv is None or not b_qkv.requires_grad)
                ):
                    from halo.kernels.sm120_nvfp4_linear import sm120_qkvg_with_lora
                    dq_w, dk_w, dv_w = widths_qkv
                    qkv_out = sm120_qkvg_with_lora(
                        hidden_states, w_qkv, (dq_w, dk_w, dv_w, 0),
                        aq.weight, bq_b.weight, sq, ak.weight, bk_b.weight, sk, av.weight, bv_b.weight, sv,
                        dropout_p=0.0, free_bf16=True, use_hybrid=True,
                    )
                    if b_qkv is not None:
                        qkv_out = qkv_out + b_qkv
                    q_lin, k_lin, v_lin = qkv_out.split(widths_qkv, dim=-1)
                else:
                    q_lin, k_lin, v_lin = _GptOssPacked3ProjLinearLoRAFn.apply(
                        hidden_states,
                        w_qkv,
                        b_qkv,
                        widths_qkv,
                        aq.weight,
                        ak.weight,
                        av.weight,
                        bq_b.weight,
                        bk_b.weight,
                        bv_b.weight,
                        sq,
                        sk,
                        sv,
                    )
            else:
                q_lin = self.q_proj(hidden_states)
                k_lin = self.k_proj(hidden_states)
                v_lin = self.v_proj(hidden_states)
        else:
            q_lin = self.q_proj(hidden_states)
            k_lin = self.k_proj(hidden_states)
            v_lin = self.v_proj(hidden_states)

        cos, sin = position_embeddings

        if use_fa2_direct:
            query_states = q_lin.view(hidden_shape).transpose(1, 2)
            key_states = k_lin.view(hidden_shape).transpose(1, 2)
            query_states, key_states = gpt_oss_modeling.apply_rotary_pos_emb(query_states, key_states, cos, sin)
            q_bshd = query_states.transpose(1, 2)
            k_bshd = key_states.transpose(1, 2)
            v_bshd = v_lin.view(hidden_shape)
            if v_bshd.stride(-1) != 1:
                v_bshd = v_bshd.contiguous()
            w = self.sliding_window
            win = (int(w) - 1, 0) if w is not None else (-1, -1)
            drop_p = 0.0 if not self.training else float(self.attention_dropout)
            attn_output = _fa2_func(
                q_bshd,
                k_bshd,
                v_bshd,
                dropout_p=drop_p,
                softmax_scale=float(self.scaling),
                causal=True,
                window_size=win,
            )
            attn_weights = None
            attn_output = attn_output.reshape(*input_shape, -1)
        else:
            query_states = q_lin.view(hidden_shape).transpose(1, 2)
            key_states = k_lin.view(hidden_shape).transpose(1, 2)
            value_states = v_lin.view(hidden_shape).transpose(1, 2)
            query_states, key_states = gpt_oss_modeling.apply_rotary_pos_emb(query_states, key_states, cos, sin)
            if cache is not None:
                key_states, value_states = cache.update(key_states, value_states, self.layer_idx, kwargs=kwargs)
            attention_interface = gpt_oss_modeling.ALL_ATTENTION_FUNCTIONS.get_interface(
                self.config._attn_implementation, gpt_oss_modeling.eager_attention_forward
            )
            attn_output, attn_weights = attention_interface(
                self,
                query_states,
                key_states,
                value_states,
                attention_mask,
                dropout=0.0 if not self.training else self.attention_dropout,
                scaling=self.scaling,
                sliding_window=self.sliding_window,
                s_aux=self.sinks,
                **kwargs,
            )
            attn_output = attn_output.reshape(*input_shape, -1).contiguous()

        if lo is not None:
            bo, ao, bo_b, so = lo
            if (
                _sm120_gptoss_enabled(attn_output.device)
                and attn_output.dtype == torch.bfloat16
                and bo.weight.shape[0] % 16 == 0
                and bo.weight.shape[1] % 16 == 0
                and (bo.bias is None or not bo.bias.requires_grad)
            ):
                from halo.kernels.sm120_nvfp4_linear import sm120_hybrid_frozen_lora
                attn_output = sm120_hybrid_frozen_lora(
                    attn_output, bo.weight, ao.weight, bo_b.weight, so, free_bf16=True, dropout_p=0.0
                )
                if bo.bias is not None:
                    attn_output = attn_output + bo.bias
            else:
                attn_output = _GptOssPacked1ProjLinearLoRAFn.apply(
                    attn_output, bo.weight, bo.bias, ao.weight, bo_b.weight, so
                )
        else:
            attn_output = self.o_proj(attn_output)
        return attn_output, attn_weights

    fast_attn_forward._halo_gptoss_fast_attn = True
    patch_layer_forward(attn_cls, fast_attn_forward)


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
    _patch_gpt_oss_attention()
    if is_global_main_process():
        logger.info("Patched GptOssForCausalLM with compacted adaptive head CE, packed QKV/O LoRA, and zero-mask FA2 sliding/full attention")
