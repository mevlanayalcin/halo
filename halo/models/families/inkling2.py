"""Inkling 2's patched forwards, on its classes and on Inkling-2-Mini's copies of them: the router and Mini's message
gates at the run dtype, the compact relative logits ``inkling2_relative_flex`` reads, short convolutions whose taps
stop at the start of each packed document, and the block and message attention residuals as plain matmuls."""

from __future__ import annotations

import functools
import logging
import os

logger = logging.getLogger(__name__)
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling

from halo.env import env_flag
from halo.kernels.block_attention_residual import fused_block_attention_residual
from halo.kernels.dynamic_short_conv import fused_dynamic_short_conv, fused_static_short_conv
from halo.kernels.inkling2_gates import (
    fused_dual_unweighted_rmsnorm_cat,
    fused_gated_attn_output,
    fused_l2_clip,
    fused_tanh_message_gate_blend,
    fused_dual_unweighted_rmsnorm_cat_3way,
    fused_tanh_blend_rmsnorm_packed_3way,
    fused_tanh_message_gate_blend_rmsnorm,
    fused_unweighted_rmsnorm,
    fused_weighted_rmsnorm_cast,
    inkling2_fused_gates_enabled,
)
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.model_loading.liger.cross_entropy import fused_head_ce_sum
from halo.models.attention.inkling2_relative_flex import INKLING2_RELATIVE_FLEX
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.head_transform import resolve_head_transform_spec
from halo.models.introspection.param_roles import FP32_INTERLAYER_RESIDUAL_ATTR
from halo.models.segment_markers import positions_restart
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters

# ``Inkling2TopKRouter``'s renormalization floor.
_TOPK_WEIGHT_NORM_EPS = 1e-20
# Kept for the parity tests: this module is the only one that replaces them.
UPSTREAM_GET_RELATIVE_DISTANCE = inkling2_modeling.get_relative_distance
UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD = inkling2_modeling.Inkling2BlockAttentionResidual.forward
UPSTREAM_LOOP_GET_RELATIVE_DISTANCE = inkling2_loop_modeling.get_relative_distance
UPSTREAM_MESSAGE_ATTENTION_RESIDUAL_FORWARD = inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual.forward

# Set on the forward's ``position_ids``: per kernel size, the convolution taps that cross a document start, and
# whether a row restarts.
_CROSSING_TAPS_ATTR = "_inkling2_crossing_taps"
_RESTARTS_ATTR = "_inkling2_restarts"


def _router_forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The upstream router matmuls fp32 hidden states against a weight transformers pins to fp32; the toolkit trains
    that weight at the run dtype (FSDP2 takes one dtype per shard group), so it is upcast at use."""
    flat = hidden_states.float().reshape(-1, self.hidden_dim)
    logits = F.linear(flat, self.weight.float())
    scores = self.score_fn(logits)
    indices = torch.topk(scores + self.e_score_correction_bias, self.top_k, dim=-1, sorted=False).indices
    weights = scores.gather(1, indices)
    weights = weights / (weights.sum(dim=-1, keepdim=True) + _TOPK_WEIGHT_NORM_EPS)
    return logits, weights * self.routed_scaling_factor, indices


def _block_attention_residual_forward(self, block_states, partial_block_states):
    """Each position's queries attend over its block states without materializing the stacked fp32 block tensor on
    CUDA (atomic-free Triton kernels), falling back to the eager matmul form on CPU or when disabled."""
    fused = fused_block_attention_residual(block_states, partial_block_states, self.norm, self.query)
    if fused is not None:
        return fused.unbind(0)
    stacked_states = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2).float()
    stacked_states = self.norm(stacked_states)
    hidden_size = stacked_states.shape[-1]
    queries = self.query.float().view(-1, hidden_size)
    # [..., blocks, queries], normalized over the blocks
    weights = (stacked_states @ queries.T * hidden_size**-0.5).softmax(dim=-2)
    return (weights.transpose(-1, -2) @ stacked_states).unbind(-2)


def _gate_projection(linear: nn.Module, inputs: torch.Tensor) -> torch.Tensor:
    """``linear`` through its own call, which FSDP2's unshard hooks and a PEFT adapter wrap, on input at its weight's
    dtype: fp32 where the run keeps the pin (fp32 masters), the run dtype where it casts it, which upstream's fp32
    input would not meet."""
    return linear(inputs.to(linear.weight.dtype)).float()


def _l2_clip_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    return fused_l2_clip(hidden_states, self.threshold)


def _scaled_l2_clip_forward(self, hidden_states: torch.Tensor, position_ids: torch.Tensor | None = None) -> torch.Tensor:
    return fused_l2_clip(hidden_states, self.threshold, scale=self.scale)


def _log_scaled_l2_clip_forward(self, hidden_states: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
    return fused_l2_clip(
        hidden_states,
        self.l2_clip.threshold,
        scale=self.scale,
        position_ids=position_ids,
        log_alpha=self.log_scale.log_scaling_alpha,
        log_n_floor=self.log_scale.log_scaling_n_floor,
    )


def _unweighted_rmsnorm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    return fused_unweighted_rmsnorm(hidden_states, self.eps)


def _norm_weight_eps(norm_module: nn.Module) -> tuple[torch.Tensor, float] | None:
    w = getattr(norm_module, "weight", None)
    if w is None:
        return None
    eps = getattr(norm_module, "variance_epsilon", getattr(norm_module, "eps", None))
    if eps is None:
        return None
    return w, float(eps)


def _weighted_rmsnorm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    return fused_weighted_rmsnorm_cast(hidden_states, self.weight, self.variance_epsilon, hidden_states.dtype)


def _rmsnorm_cast(norm_module: nn.Module, hidden_states: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    if inkling2_fused_gates_enabled() and hidden_states.is_cuda:
        p = _norm_weight_eps(norm_module)
        if p is not None:
            return fused_weighted_rmsnorm_cast(hidden_states, p[0], p[1], out_dtype)
    return norm_module(hidden_states).to(out_dtype)



def _is_plain_frozen_linear(mod: nn.Module | None) -> bool:
    return (
        type(mod) is nn.Linear
        and mod.bias is None
        and not mod.weight.requires_grad
        and mod.weight.is_cuda
    )


def _get_or_pack_msg_gate_fm(gate_module: nn.Module):
    fp = getattr(gate_module, "forget_gate_proj", None)
    mp = getattr(gate_module, "message_gate_proj", None)
    if not (_is_plain_frozen_linear(fp) and _is_plain_frozen_linear(mp)):
        return None
    if fp.weight.dtype != mp.weight.dtype or fp.weight.device != mp.weight.device or fp.weight.shape[1] != mp.weight.shape[1]:
        return None
    fo, mo = fp.weight.shape[0], mp.weight.shape[0]
    cached = getattr(gate_module, "_halo_packed_fm", None)
    if cached is not None and cached[0].data_ptr() == fp.weight.data_ptr() and cached[0].dtype == fp.weight.dtype and cached[0].device == fp.weight.device:
        return cached
    with torch.no_grad():
        w_cat = torch.cat([fp.weight.data, mp.weight.data], dim=0).contiguous()
        fp.weight.data = w_cat[:fo]
        mp.weight.data = w_cat[fo:]
        res = (w_cat, fo, mo)
        gate_module._halo_packed_fm = res
    return res


def _get_or_pack_qkv_msg_gates(layer: nn.Module):
    if not env_flag("HALO_INKLING2_BATCH_QKV_GATES", True):
        return None
    g_q = getattr(layer, "q_message_gate", None)
    g_k = getattr(layer, "k_message_gate", None)
    g_v = getattr(layer, "v_message_gate", None)
    if g_q is None or g_k is None or g_v is None:
        return None
    gates = (g_q, g_k, g_v)
    for g in gates:
        if not (
            _is_plain_frozen_linear(getattr(g, "down_proj", None))
            and _is_plain_frozen_linear(getattr(g, "forget_gate_proj", None))
            and _is_plain_frozen_linear(getattr(g, "message_gate_proj", None))
        ):
            return None
    d_dt = g_q.down_proj.weight.dtype
    fm_dt = g_q.forget_gate_proj.weight.dtype
    dev = g_q.down_proj.weight.device
    d_sh = g_q.down_proj.weight.shape
    f_sh = g_q.forget_gate_proj.weight.shape
    for g in gates:
        if (
            g.down_proj.weight.dtype != d_dt or g.down_proj.weight.device != dev or g.down_proj.weight.shape != d_sh
            or g.forget_gate_proj.weight.dtype != fm_dt or g.forget_gate_proj.weight.device != dev or g.forget_gate_proj.weight.shape != f_sh
            or g.message_gate_proj.weight.dtype != fm_dt or g.message_gate_proj.weight.device != dev or g.message_gate_proj.weight.shape != f_sh
        ):
            return None
    cached = getattr(layer, "_halo_qkv_msg_bmm", None)
    if cached is not None and cached[2] == (g_q.down_proj.weight.data_ptr(), g_q.forget_gate_proj.weight.data_ptr(), dev, d_dt, fm_dt):
        return cached[0], cached[1]
    with torch.no_grad():
        # [3, 2H, r] for bmm([3, N, 2H], [3, 2H, r]) -> [3, N, r]
        w_down_t = torch.stack([g.down_proj.weight.data.t() for g in gates], dim=0).contiguous()
        # [3, r, 2H] for bmm([3, N, r], [3, r, 2H]) -> [3, N, 2H]
        w_fm_t = torch.stack(
            [torch.cat([g.forget_gate_proj.weight.data, g.message_gate_proj.weight.data], dim=0).t() for g in gates],
            dim=0,
        ).contiguous()
        key = (g_q.down_proj.weight.data_ptr(), g_q.forget_gate_proj.weight.data_ptr(), dev, d_dt, fm_dt)
        layer._halo_qkv_msg_bmm = (w_down_t, w_fm_t, key)
    return w_down_t, w_fm_t


def _qkv_message_gates_and_norms_3way(
    layer: nn.Module,
    q_norm: nn.Module, k_norm: nn.Module, v_norm: nn.Module,
    q_h: torch.Tensor, k_h: torch.Tensor, v_h: torch.Tensor,
    q_msg: torch.Tensor, k_msg: torch.Tensor, v_msg: torch.Tensor,
    out_dtype: torch.dtype,
):
    if inkling2_fused_gates_enabled() and q_h.is_cuda:
        pq = _norm_weight_eps(q_norm)
        pk = _norm_weight_eps(k_norm)
        pv = _norm_weight_eps(v_norm)
        bmm_w = _get_or_pack_qkv_msg_gates(layer)
        if pq is not None and pk is not None and pv is not None and bmm_w is not None:
            w_down_t, w_fm_t = bmm_w
            eg_q = float(getattr(layer.q_message_gate.norm, "eps", 1.0e-6))
            eg_k = float(getattr(layer.k_message_gate.norm, "eps", 1.0e-6))
            eg_v = float(getattr(layer.v_message_gate.norm, "eps", 1.0e-6))
            gate_in_3 = fused_dual_unweighted_rmsnorm_cat_3way(
                q_h, k_h, v_h, q_msg, k_msg, v_msg, eg_q, eg_k, eg_v, w_down_t.dtype
            )
            gate_hidden_3 = torch.bmm(gate_in_3, w_down_t)
            if gate_hidden_3.dtype != w_fm_t.dtype:
                gate_hidden_3 = gate_hidden_3.to(w_fm_t.dtype)
            fm_3 = torch.bmm(gate_hidden_3, w_fm_t)
            return fused_tanh_blend_rmsnorm_packed_3way(
                q_h, k_h, v_h, q_msg, k_msg, v_msg, fm_3,
                pq[0], pk[0], pv[0], pq[1], pk[1], pv[1], out_dtype
            )
    return (
        _message_gate_and_norm(layer.q_message_gate, q_norm, q_h, q_msg, out_dtype),
        _message_gate_and_norm(layer.k_message_gate, k_norm, k_h, k_msg, out_dtype),
        _message_gate_and_norm(layer.v_message_gate, v_norm, v_h, v_msg, out_dtype),
    )


def _message_gate_and_norm(
    gate_module: nn.Module,
    norm_module: nn.Module,
    hidden_states: torch.Tensor,
    message: torch.Tensor,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    if inkling2_fused_gates_enabled() and hidden_states.is_cuda:
        p = _norm_weight_eps(norm_module)
        if p is not None:
            eps_g = float(getattr(gate_module.norm, "eps", 1.0e-6))
            gate_in = fused_dual_unweighted_rmsnorm_cat(
                hidden_states, message, eps_g, gate_module.down_proj.weight.dtype
            )
            gate_hidden = gate_module.down_proj(gate_in)
            pfm = _get_or_pack_msg_gate_fm(gate_module)
            if pfm is not None:
                w_cat, fo, mo = pfm
                gh = gate_hidden if gate_hidden.dtype == w_cat.dtype else gate_hidden.to(w_cat.dtype)
                forget_raw, message_raw = F.linear(gh, w_cat).split((fo, mo), dim=-1)
            else:
                forget_raw = gate_module.forget_gate_proj(gate_hidden.to(gate_module.forget_gate_proj.weight.dtype))
                message_raw = gate_module.message_gate_proj(gate_hidden.to(gate_module.message_gate_proj.weight.dtype))
            return fused_tanh_message_gate_blend_rmsnorm(
                hidden_states, message, forget_raw, message_raw, p[0], p[1], out_dtype
            )
    return norm_module(gate_module(hidden_states, message)).to(out_dtype)


def _gated_output_projection_forward(self, attn_output: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
    """Fused attention output sigmoid gating avoiding fp32 full-tensor intermediates."""
    gate_logits = self.gate_proj(hidden_states)
    return self.linear(fused_gated_attn_output(attn_output, gate_logits))


def _message_gate_forward(self, hidden_states: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
    """Inkling-2-Mini's ``(1 - forget) * hidden + gain * message`` with fused dual unweighted RMSNorm+concat and
    fused tanh blend (preserves exact fp32 output and PEFT/FSDP2 linear hook compatibility)."""
    eps = float(getattr(self.norm, "eps", 1.0e-6))
    gate_in = fused_dual_unweighted_rmsnorm_cat(hidden_states, message, eps, self.down_proj.weight.dtype)
    gate_hidden_states = self.down_proj(gate_in)
    forget_raw = self.forget_gate_proj(gate_hidden_states.to(self.forget_gate_proj.weight.dtype))
    message_raw = self.message_gate_proj(gate_hidden_states.to(self.message_gate_proj.weight.dtype))
    return fused_tanh_message_gate_blend(hidden_states, message, forget_raw, message_raw)


def _message_attention_residual_forward(self, block_states, partial_block_states, loop_layer_idx):
    """Inkling-2-Mini's messages: a looped layer's four queries (query, key, value, MLP) attend over the previous
    pass's block states, as :func:`_block_attention_residual_forward`. Upstream hands them to the attention interface,
    which under ``inkling2_relative_flex`` would run the toolkit kernel on a call that has no heads."""
    fused = fused_block_attention_residual(block_states, partial_block_states, self.norm, self.query[loop_layer_idx])
    if fused is not None:
        return fused.movedim(0, -2)
    stacked_states = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2).float()
    stacked_states = self.norm(stacked_states)
    hidden_size = stacked_states.shape[-1]
    queries = self.query[loop_layer_idx].float()
    # [..., blocks, 4], normalized over the blocks -> [..., 4, hidden]
    weights = (stacked_states @ queries.T * hidden_size**-0.5).softmax(dim=-2)
    return weights.transpose(-1, -2) @ stacked_states


def _relative_distance_forward(upstream):
    """Without a cache, every layer's distance is ``arange(q)[:, None] - arange(q)[None, :]``, which the model builds
    as two dense int64 ``[q_len, q_len]`` matrices held through the decoder loop (16 GiB at 32,768 tokens) while
    ``inkling2_relative_flex`` reads only their shape. Here it is a zero-stride view of that shape, and the eager bias
    rebuilds the values for its own layer."""

    @functools.wraps(upstream)
    def get_relative_distance(inputs_embeds, cache, is_sliding):
        if cache is not None:
            return upstream(inputs_embeds, cache, is_sliding)
        q_len = inputs_embeds.shape[1]
        return torch.zeros((), dtype=torch.long, device=inputs_embeds.device).expand(q_len, q_len)

    return get_relative_distance


def _relative_position_bias_forward(upstream):
    """Under ``inkling2_relative_flex``, the ``[batch, heads, q_len, rel_extent]`` logits in place of the dense
    ``[batch, heads, q_len, kv_len]`` bias the eager path adds."""

    def forward(self, hidden_states, relative_distance, position_ids):
        # A KV-cache decode step has fewer queries than keys and runs the eager attention.
        q_len, kv_len = relative_distance.shape[-2:]
        if not getattr(self, "emits_compact_logits", False) or q_len != kv_len:
            if relative_distance.stride() == (0, 0):  # get_relative_distance's stand-in for an uncached forward
                positions = torch.arange(q_len, device=relative_distance.device)
                relative_distance = positions[:, None] - positions[None, :]
            return upstream(self, hidden_states, relative_distance, position_ids)
        relative_states = self.linear(hidden_states).view(*hidden_states.shape[:-1], self.num_heads, -1)
        relative_states = self.norm(relative_states, position_ids)
        # relative_states: [batch, q_len, num_heads, d_rel] -> [batch, num_heads, q_len, rel_extent]
        return (relative_states @ self.proj).transpose(1, 2)

    return forward


def _fused_decoder_layer_body(
    self,
    hidden_states: torch.Tensor,
    block_states: torch.Tensor,
    messages: torch.Tensor | None,
    attention_mask: torch.Tensor | None,
    relative_distance: torch.Tensor | None,
    conv_mask: torch.Tensor | None,
    cache,
    cache_offset: int | None,
    ckpt_mlp: bool = False,
    **kwargs,
) -> torch.Tensor:
    dtype = hidden_states.dtype
    block_residual = hidden_states
    is_full = hasattr(self, "q_input_layernorm")
    is_loop = cache_offset is not None

    if is_full:
        if getattr(self, "attention_input", None) is None:
            q_h = k_h = v_h = hidden_states
        else:
            q_h, k_h, v_h = self.attention_input(block_states, hidden_states)
        if messages is not None:
            q_msg, k_msg, v_msg, mlp_msg = messages.unbind(-2)
            q_in, k_in, v_in = _qkv_message_gates_and_norms_3way(
                self, self.q_input_layernorm, self.k_input_layernorm, self.v_input_layernorm,
                q_h, k_h, v_h, q_msg, k_msg, v_msg, dtype,
            )
        else:
            mlp_msg = None
            q_in = _rmsnorm_cast(self.q_input_layernorm, q_h, dtype)
            k_in = _rmsnorm_cast(self.k_input_layernorm, k_h, dtype)
            v_in = _rmsnorm_cast(self.v_input_layernorm, v_h, dtype)
        attn_kw = dict(
            hidden_states=q_in,
            key_hidden_states=k_in,
            value_hidden_states=v_in,
            attention_mask=attention_mask,
            relative_distance=relative_distance,
            conv_mask=conv_mask,
            cache=cache,
            **kwargs,
        )
        if is_loop:
            attn_kw["cache_offset"] = cache_offset
        hidden_states, _ = self.self_attn(**attn_kw)
    else:
        if getattr(self, "attention_input", None) is not None:
            hidden_states = self.attention_input(block_states, hidden_states)[0]
        if messages is not None:
            q_msg, k_msg, v_msg, mlp_msg = messages.unbind(-2)
            q_in, k_in, v_in = _qkv_message_gates_and_norms_3way(
                self, self.input_layernorm, self.input_layernorm, self.input_layernorm,
                hidden_states, hidden_states, hidden_states, q_msg, k_msg, v_msg, dtype,
            )
            attn_kw = dict(
                hidden_states=q_in,
                key_hidden_states=k_in,
                value_hidden_states=v_in,
                attention_mask=attention_mask,
                relative_distance=relative_distance,
                conv_mask=conv_mask,
                cache=cache,
                **kwargs,
            )
        else:
            mlp_msg = None
            q_in = _rmsnorm_cast(self.input_layernorm, hidden_states, dtype)
            attn_kw = dict(
                hidden_states=q_in,
                attention_mask=attention_mask,
                relative_distance=relative_distance,
                conv_mask=conv_mask,
                cache=cache,
                **kwargs,
            )
            if is_loop:
                attn_kw["key_hidden_states"] = q_in
                attn_kw["value_hidden_states"] = q_in
        if is_loop:
            attn_kw["cache_offset"] = cache_offset
        hidden_states, _ = self.self_attn(**attn_kw)

    conv_kw = dict(cache=cache, conv_mask=conv_mask, **kwargs)
    if is_loop:
        conv_kw["cache_offset"] = cache_offset
    hidden_states = self.post_attention_convolution(hidden_states, **conv_kw)

    residual = hidden_states = hidden_states.float()
    if self.is_block_boundary:
        block_states = torch.cat([block_states, block_residual.unsqueeze(-2)], dim=-2)
    else:
        residual = hidden_states = block_residual.float() + hidden_states

    hidden_states = self.mlp_input(block_states, hidden_states)[0]
    if mlp_msg is not None:
        mlp_in = _message_gate_and_norm(
            self.mlp_message_gate, self.post_attention_layernorm, hidden_states, mlp_msg, dtype
        )
    else:
        mlp_in = _rmsnorm_cast(self.post_attention_layernorm, hidden_states, dtype)
    if ckpt_mlp and self.training and torch.is_grad_enabled() and mlp_in.requires_grad:
        mlp_mod = self.mlp
        hidden_states = torch.utils.checkpoint.checkpoint(mlp_mod, mlp_in, use_reentrant=False)
    else:
        hidden_states = self.mlp(mlp_in)
    hidden_states = self.post_mlp_convolution(hidden_states, **conv_kw)
    return (residual + hidden_states).to(dtype)


def _decoder_layer_forward(upstream):
    """Sets what the layer's patched modules read for this call: whether the relative logits stay compact, and on each
    short convolution the ``position_ids`` of a full-sequence forward (None under a KV cache). Set per layer call, so
    a gradient-checkpoint recompute, which calls the layer again, sets it too, as does each pass of a looped layer."""

    @takes_legacy_cache_names
    @functools.wraps(upstream)
    def forward(self, *args, **kwargs):
        attention = self.self_attn
        attention.relative_position_bias.emits_compact_logits = (
            attention.config._attn_implementation == INKLING2_RELATIVE_FLEX
        )
        positions = kwargs.get("position_ids") if kwargs.get("cache") is None else None
        convolutions = (
            attention.k_proj.sconv,
            attention.v_proj.sconv,
            self.post_attention_convolution,
            self.post_mlp_convolution,
        )
        for convolution in convolutions:
            convolution.document_positions = positions
        try:
            if (
                inkling2_fused_gates_enabled()
                and kwargs.get("cache") is None
                and len(args) >= 2
                and isinstance(args[0], torch.Tensor)
                and args[0].is_cuda
            ):
                is_loop = hasattr(self, "q_message_gate")
                hidden_states = args[0]
                block_states = args[1]
                if is_loop:
                    messages = args[2] if len(args) >= 3 else kwargs.get("messages", None)
                    cache_offset = kwargs.get("cache_offset", 0)
                    extra = {
                        k: v
                        for k, v in kwargs.items()
                        if k not in ("messages", "attention_mask", "relative_distance", "conv_mask", "cache", "cache_offset")
                    }
                else:
                    messages = None
                    cache_offset = None
                    extra = {
                        k: v
                        for k, v in kwargs.items()
                        if k not in ("attention_mask", "relative_distance", "conv_mask", "cache")
                    }
                exec_modes = getattr(self, "_halo_exec_modes", None)
                mode = (
                    exec_modes.get(int(cache_offset or 0), 2)
                    if (exec_modes is not None and self.training and torch.is_grad_enabled())
                    else 2
                )
                attn_mask = kwargs.get("attention_mask")
                rel_dist = kwargs.get("relative_distance")
                c_mask = kwargs.get("conv_mask")
                if mode == 0:
                    layer_ref = self
                    co_val = cache_offset
                    extra_kw = extra
                    if messages is not None:
                        def _ckpt_full_msg(h_t, bs_t, msg_t):
                            return _fused_decoder_layer_body(
                                layer_ref,
                                hidden_states=h_t,
                                block_states=bs_t,
                                messages=msg_t,
                                attention_mask=attn_mask,
                                relative_distance=rel_dist,
                                conv_mask=c_mask,
                                cache=None,
                                cache_offset=co_val,
                                ckpt_mlp=False,
                                **extra_kw,
                            )
                        return torch.utils.checkpoint.checkpoint(
                            _ckpt_full_msg, hidden_states, block_states, messages, use_reentrant=False
                        )
                    def _ckpt_full_nomsg(h_t, bs_t):
                        return _fused_decoder_layer_body(
                            layer_ref,
                            hidden_states=h_t,
                            block_states=bs_t,
                            messages=None,
                            attention_mask=attn_mask,
                            relative_distance=rel_dist,
                            conv_mask=c_mask,
                            cache=None,
                            cache_offset=co_val,
                            ckpt_mlp=False,
                            **extra_kw,
                        )
                    return torch.utils.checkpoint.checkpoint(
                        _ckpt_full_nomsg, hidden_states, block_states, use_reentrant=False
                    )
                return _fused_decoder_layer_body(
                    self,
                    hidden_states=hidden_states,
                    block_states=block_states,
                    messages=messages,
                    attention_mask=attn_mask,
                    relative_distance=rel_dist,
                    conv_mask=c_mask,
                    cache=None,
                    cache_offset=cache_offset,
                    ckpt_mlp=(mode == 1),
                    **extra,
                )
            return upstream(self, *args, **kwargs)
        finally:
            for convolution in convolutions:
                convolution.document_positions = None

    return forward


def crossing_taps(position_ids: torch.Tensor, kernel_size: int) -> tuple[tuple[int, torch.Tensor], ...]:
    """Per lag, the tokens of a one-row ``position_ids`` whose tap at that lag reaches into the previous document:
    ``position < lag <= token index``. Empty on a row holding one document."""
    cache = getattr(position_ids, _CROSSING_TAPS_ATTR, None)
    if cache is None:
        cache = {}
        setattr(position_ids, _CROSSING_TAPS_ATTR, cache)
    if kernel_size not in cache:
        positions = position_ids[0]
        index = torch.arange(positions.shape[0], device=positions.device)
        taps = []
        for lag in range(1, kernel_size):
            tokens = torch.nonzero((positions < lag) & (index >= lag)).squeeze(-1)
            if tokens.numel():
                taps.append((lag, tokens))
        cache[kernel_size] = tuple(taps)
    return cache[kernel_size]


def _has_restart(position_ids: torch.Tensor) -> bool:
    restarts = getattr(position_ids, _RESTARTS_ATTR, None)
    if restarts is None:
        restarts = positions_restart(position_ids)
        setattr(position_ids, _RESTARTS_ATTR, restarts)
    return restarts


def _layer_crossing_taps(convolution, hidden_states: torch.Tensor) -> tuple[tuple[int, torch.Tensor], ...]:
    positions = getattr(convolution, "document_positions", None)
    if positions is None or positions.dim() != 2:
        return ()
    if positions.shape[0] != 1:
        if _has_restart(positions):
            raise ValueError(
                f"position_ids of shape {tuple(positions.shape)} restart inside a row: the short convolutions stop "
                "their taps at document starts on one [1, N] row only; packed documents run as one [1, N] row."
            )
        return ()
    taps = crossing_taps(positions, convolution.conv_kernel_size)
    if taps and hidden_states.shape[0] != 1:
        raise ValueError(
            f"A batch of {hidden_states.shape[0]} rows shares one position_ids row that restarts; packed documents "
            "run as one [1, N] row."
        )
    return taps


def _short_convolution_forward(upstream):
    """Fused atomic-free Triton static causal short convolution on CUDA (both unpacked and packed rows, eliminating
    the fp32 upcast, [B,S,H]<->[B,H,S] transposes, and packed index_add loop), falling back on CPU/cached decode."""

    @takes_legacy_cache_names
    def forward(self, hidden_states, dynamic_input=None, cache=None, conv_mask=None, cache_offset=0, **kwargs):
        if cache is None and hidden_states.is_cuda:
            doc_pos = getattr(self, "document_positions", None)
            if doc_pos is not None and doc_pos.dim() == 2 and doc_pos.shape[0] == 1 and hidden_states.shape[0] == 1:
                positions = doc_pos[0]
            else:
                taps = _layer_crossing_taps(self, hidden_states)
                positions = doc_pos[0] if taps else None
            weight = self.conv1d.weight.squeeze(1)
            fused = fused_static_short_conv(hidden_states, weight, self.conv1d.bias, conv_mask, positions)
            if fused is not None:
                return fused
        taps = () if cache is not None else _layer_crossing_taps(self, hidden_states)
        if not taps:
            return upstream(
                self,
                hidden_states,
                dynamic_input,
                cache=cache,
                conv_mask=conv_mask,
                cache_offset=cache_offset,
                **kwargs,
            )
        input_dtype = hidden_states.dtype
        residual = hidden_states.float()
        context = inkling2_modeling.apply_mask_to_padding_states(residual, conv_mask).transpose(1, 2)
        weight = self.conv1d.weight.squeeze(1)
        out = inkling2_modeling.causal_conv1d_fn(context, weight, self.conv1d.bias)
        # Output t sums weight[:, K - 1 - lag] * x[t - lag]; remove the terms whose source token is another document's.
        for lag, tokens in taps:
            leaked = weight[:, self.conv_kernel_size - 1 - lag, None] * context[0][:, tokens - lag]
            out = out.index_add(-1, tokens, -leaked.to(out.dtype).unsqueeze(0))
        out = (out.transpose(1, 2) + residual) / math.sqrt(self.conv_kernel_size + 1)
        return out.to(input_dtype)

    return forward


def _dynamic_short_convolution_forward(upstream):
    """Fused atomic-free Triton convolution on CUDA (both unpacked and packed rows, avoiding the fp32 unfold tensor),
    falling back to upstream or eager masked unfold on CPU/cached decode."""

    @takes_legacy_cache_names
    def forward(self, hidden_states, dynamic_input, cache=None, conv_mask=None, cache_offset=0, **kwargs):
        if cache is None and hidden_states.is_cuda:
            doc_pos = getattr(self, "document_positions", None)
            if doc_pos is not None and doc_pos.dim() == 2 and doc_pos.shape[0] == 1 and hidden_states.shape[0] == 1:
                positions = doc_pos[0]
            else:
                taps = _layer_crossing_taps(self, hidden_states)
                positions = doc_pos[0] if taps else None
            batch_size, seq_len, _ = hidden_states.shape
            dynamic_weights = self.weight_proj(dynamic_input).view(
                batch_size, seq_len, self.num_heads, self.conv_kernel_size
            )
            fused = fused_dynamic_short_conv(hidden_states, dynamic_weights, self.static_weight, conv_mask, positions)
            if fused is not None:
                return fused
        taps = () if cache is not None else _layer_crossing_taps(self, hidden_states)
        if not taps:
            return upstream(
                self,
                hidden_states,
                dynamic_input,
                cache=cache,
                conv_mask=conv_mask,
                cache_offset=cache_offset,
                **kwargs,
            )
        kernel_size = self.conv_kernel_size
        input_dtype = hidden_states.dtype
        batch_size, seq_len, hidden_size = hidden_states.shape
        dynamic_weights = self.weight_proj(dynamic_input).float()
        dynamic_weights = dynamic_weights.view(batch_size, seq_len, self.num_heads, 1, kernel_size)
        weights = self.static_weight.float().T.view(self.num_heads, -1, kernel_size) + dynamic_weights
        # The tap at lag l reads the token l back, which is in this token's document only while l <= its position.
        positions = self.document_positions[0]
        reach = positions[:, None] >= torch.arange(kernel_size, device=positions.device)
        weights = weights * reach[None, :, None, None, :]

        residual = hidden_states.float()
        context = inkling2_modeling.apply_mask_to_padding_states(residual, conv_mask).transpose(1, 2)
        context = F.pad(context, (kernel_size - 1, 0))
        windows = context.unfold(-1, kernel_size, 1).flip(-1).transpose(1, 2)
        windows = windows.reshape(batch_size, seq_len, self.num_heads, -1, kernel_size)
        out = (windows * weights).sum(-1).reshape(batch_size, seq_len, hidden_size)
        return ((out + residual) / math.sqrt(2 * kernel_size + 1)).to(input_dtype)

    return forward


_CONVOLUTION_PARAMETERS = ("self", "hidden_states", "dynamic_input", "cache", "conv_mask", "cache_offset", "kwargs")


def _patch_module(modeling, prefix: str, decoder_layers: tuple[str, ...]) -> None:
    """One modeling module's copies of the Inkling 2 classes, ``prefix`` naming them (``Inkling2``, ``Inkling2Loop``)."""

    def cls(name: str):
        return getattr(modeling, f"{prefix}{name}")

    router = cls("TopKRouter")
    if router.forward is _router_forward:
        return
    upstream = {
        "relative_distance": modeling.get_relative_distance,
        "relative_position_bias": cls("RelativePositionBias").forward,
        "short_convolution": cls("ShortConvolution").forward,
        "dynamic_short_convolution": cls("DynamicShortConvolution").forward,
    }
    verify_upstream_parameters(router.forward, ("self", "hidden_states"), "_router_forward")
    verify_upstream_parameters(
        upstream["relative_distance"], ("inputs_embeds", "cache", "is_sliding"), "_relative_distance_forward"
    )
    verify_upstream_parameters(
        upstream["relative_position_bias"],
        ("self", "hidden_states", "relative_distance", "position_ids"),
        "_relative_position_bias_forward",
    )
    verify_upstream_parameters(upstream["short_convolution"], _CONVOLUTION_PARAMETERS, "_short_convolution_forward")
    verify_upstream_parameters(
        upstream["dynamic_short_convolution"], _CONVOLUTION_PARAMETERS, "_dynamic_short_convolution_forward"
    )
    verify_upstream_parameters(
        cls("BlockAttentionResidual").forward,
        ("self", "block_states", "partial_block_states"),
        "_block_attention_residual_forward",
    )
    patch_layer_forward(router, _router_forward)
    modeling.get_relative_distance = _relative_distance_forward(upstream["relative_distance"])
    patch_layer_forward(cls("BlockAttentionResidual"), _block_attention_residual_forward)
    patch_layer_forward(
        cls("RelativePositionBias"), _relative_position_bias_forward(upstream["relative_position_bias"])
    )
    patch_layer_forward(cls("ShortConvolution"), _short_convolution_forward(upstream["short_convolution"]))
    patch_layer_forward(
        cls("DynamicShortConvolution"), _dynamic_short_convolution_forward(upstream["dynamic_short_convolution"])
    )
    for name, fn, params in (
        ("L2Clip", _l2_clip_forward, ("self", "hidden_states")),
        ("ScaledL2Clip", _scaled_l2_clip_forward, ("self", "hidden_states", "position_ids")),
        ("LogScaledL2Clip", _log_scaled_l2_clip_forward, ("self", "hidden_states", "position_ids")),
        ("UnweightedRMSNorm", _unweighted_rmsnorm_forward, ("self", "hidden_states")),
        ("RMSNorm", _weighted_rmsnorm_forward, ("self", "hidden_states")),
    ):
        target = getattr(modeling, f"{prefix}{name}", None)
        if target is not None:
            verify_upstream_parameters(target.forward, params, fn.__name__)
            patch_layer_forward(target, fn)
    for name in decoder_layers:
        layer = cls(name)
        patch_layer_forward(layer, _decoder_layer_forward(layer.forward))




def inkling2_fused_head_loss_enabled() -> bool:
    """Whether Inkling 2 / Inkling-2-Mini training forwards use Liger's chunked fused linear cross-entropy with
    softcap and unpadded-vocab row slicing instead of materializing full fp32 ``[B, S, V]`` logits."""
    return env_flag("HALO_INKLING2_FUSED_HEAD_LOSS", True)


def _can_use_fused_inkling2_head(
    model: nn.Module,
    labels: torch.Tensor | None,
    shift_labels: torch.Tensor | None,
    logits_to_keep: int | torch.Tensor,
) -> bool:
    if not (inkling2_fused_head_loss_enabled() and model.training):
        return False
    if labels is None and shift_labels is None:
        return False
    if not (isinstance(logits_to_keep, int) and logits_to_keep == 0):
        return False
    head = getattr(model, "lm_head", None)
    if not isinstance(head, nn.Linear) or type(head).forward is not nn.Linear.forward:
        return False
    return not any(getattr(m, "base_layer", None) is head for m in model.modules())



def _maybe_offload_frozen_vision_inkling2(model: nn.Module, is_text_only: bool) -> None:
    if not env_flag("HALO_INKLING2_OFFLOAD_VISION", True):
        return
    base = getattr(model, "model", model)
    lm = getattr(base, "language_model", None)
    if lm is None:
        return
    sub_names = ("vision_tower", "vision_model", "multi_modal_projector", "visual")
    if not is_text_only:
        off = getattr(model, "_halo_offloaded_vision", None)
        if off:
            dev = next(lm.parameters()).device
            for name in list(off):
                sub = getattr(base, name, None)
                if sub is not None:
                    sub.to(dev)
            model._halo_offloaded_vision = set()
        return
    if getattr(model, "_halo_vision_checked", False):
        return
    model._halo_vision_checked = True
    lm_ptrs = {par.data_ptr() for par in lm.parameters()}
    off: set[str] = set()
    for name in sub_names:
        sub = getattr(base, name, None)
        if not isinstance(sub, nn.Module):
            continue
        pars = list(sub.parameters())
        if not pars or not any(par.is_cuda for par in pars):
            continue
        if any(par.requires_grad for par in pars):
            continue
        if any(par.data_ptr() in lm_ptrs for par in pars):
            continue
        sub.to("cpu")
        off.add(name)
    if off:
        model._halo_offloaded_vision = off
        torch.cuda.empty_cache()


def _maybe_patch_inkling2_lora_fastpath(model: nn.Module) -> None:
    """Replace vanilla single-adapter zero-dropout PEFT LoRA Linear forwards inside Inkling-2
    with rank-space scaling (ha * s on [M, r] instead of [M, N]) + cuBLAS-epilogue
    torch.addmm fusion (eliminates both [M, N] scale and [M, N] residual-add kernels)."""
    if getattr(model, "_halo_inkling2_lora_fast", False) or not env_flag("HALO_INKLING2_FAST_LORA", True):
        return
    model._halo_inkling2_lora_fast = True
    for mod in model.modules():
        base = getattr(mod, "base_layer", None)
        if type(base) is not nn.Linear or base.bias is not None or base.weight.requires_grad or not base.weight.is_cuda:
            continue
        if getattr(mod, "merged", False) or getattr(mod, "disable_adapters", False):
            continue
        if getattr(mod, "lora_magnitude_vector", None):
            continue
        active = getattr(mod, "active_adapters", None)
        if not active or len(active) != 1:
            continue
        act = active[0]
        la_map = getattr(mod, "lora_A", None)
        lb_map = getattr(mod, "lora_B", None)
        sc_map = getattr(mod, "scaling", None)
        dp_map = getattr(mod, "lora_dropout", None)
        if not (la_map and lb_map and sc_map and act in la_map and act in lb_map and act in sc_map):
            continue
        la, lb = la_map[act], lb_map[act]
        if type(la) is not nn.Linear or type(lb) is not nn.Linear or la.bias is not None or lb.bias is not None:
            continue
        if dp_map is not None and act in dp_map:
            dp = dp_map[act]
            if not isinstance(dp, nn.Identity) and not (isinstance(dp, nn.Dropout) and getattr(dp, "p", 1.0) == 0.0):
                continue
        orig_fwd = mod.forward
        scale = float(sc_map[act])

        def _make_fast(m, b_lin, a_lin, b_lora, sc, fallback, act_name):
            def _fast_fwd(x, *args, **kwargs):
                if args or kwargs or getattr(m, "merged", False) or getattr(m, "disable_adapters", False):
                    return fallback(x, *args, **kwargs)
                if getattr(m, "active_adapters", None) != [act_name]:
                    return fallback(x, *args, **kwargs)
                base_out = F.linear(x, b_lin.weight)
                x_a = x if x.dtype == a_lin.weight.dtype else x.to(a_lin.weight.dtype)
                ha = F.linear(x_a, a_lin.weight) * sc
                if b_lora.weight.dtype == base_out.dtype and ha.dtype == base_out.dtype and base_out.is_contiguous():
                    return torch.addmm(
                        base_out.reshape(-1, base_out.shape[-1]),
                        ha.reshape(-1, ha.shape[-1]),
                        b_lora.weight.t(),
                    ).reshape_as(base_out)
                return base_out + F.linear(ha, b_lora.weight).to(base_out.dtype)
            return _fast_fwd

        mod.forward = _make_fast(mod, base, la, lb, scale, orig_fwd, act)


def _apply_inkling2_selective_gc(model: nn.Module, batch_size: int, seq_len: int, device: torch.device) -> None:
    """Bypass gradient checkpointing on the backward-tail Inkling-2 layers that fit safely inside unused GPU VRAM.
    Cached once per ``n_tokens`` (zero per-step CUDA syncs in scored steps)."""
    if not (env_flag("HALO_INKLING2_SELECTIVE_GC", True) and device.type == "cuda"):
        return
    base = getattr(model, "model", model)
    lm = getattr(base, "language_model", base)
    layers = getattr(lm, "layers", None)
    if not layers:
        return

    orig_gc = getattr(model, "_halo_orig_layer_gc", None)
    if orig_gc is None:
        cur = [bool(getattr(l, "gradient_checkpointing", False)) for l in layers]
        if not any(cur):
            return
        orig_gc = cur
        model._halo_orig_layer_gc = orig_gc

    if not (model.training and torch.is_grad_enabled()):
        for l, flag in zip(layers, orig_gc):
            l.gradient_checkpointing = flag
            l._halo_exec_modes = None
        return

    use_moe_gc = env_flag("HALO_INKLING2_MOE_GC", False) and inkling2_fused_gates_enabled()
    cache = getattr(model, "_halo_sel_gc_cache_v6", None)
    if cache is None:
        cache = {}
        model._halo_sel_gc_cache_v6 = cache

    n_tokens = int(batch_size * seq_len)
    shape_key = (int(batch_size), int(seq_len), bool(use_moe_gc))
    plan = cache.get(shape_key)
    if plan is None:
        n_layers = len(layers)
        cfg = getattr(lm, "config", getattr(model, "config", None))
        text_cfg = getattr(cfg, "text_config", cfg)
        H = int(getattr(text_cfg, "hidden_size", 2304))
        head_dim = int(getattr(text_cfg, "head_dim", 128))
        Dq = int(getattr(text_cfg, "num_attention_heads", 24)) * head_dim
        moe_i = int(getattr(text_cfg, "moe_intermediate_size", getattr(text_cfg, "intermediate_size", 1152)))
        top_k = int(getattr(text_cfg, "num_experts_per_tok", 8))

        is_loop = "Loop" in type(model).__name__
        loop_start = int(getattr(text_cfg, "loop_layer_index_start", getattr(text_cfg, "loop_start_layer", 6))) if is_loop else n_layers
        loop_end = int(getattr(text_cfg, "loop_layer_index_end", getattr(text_cfg, "loop_end_layer", n_layers - 6))) if is_loop else n_layers
        num_loops = int(getattr(text_cfg, "loop_num_passes", getattr(text_cfg, "num_loops", 3))) if is_loop else 1
        num_loop_layers = max(0, loop_end - loop_start)

        total_bytes = torch.cuda.get_device_properties(device).total_memory
        base_alloc = torch.cuda.memory_allocated(device)
        safety_gib = float(os.environ.get("HALO_INKLING2_GC_SAFETY_GIB", "2.0"))
        baseline_act_bytes = int(n_tokens * 1.56 * (1024**2))
        avail = max(0, total_bytes - base_alloc - int(safety_gib * (1024**3)) - baseline_act_bytes)
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            t_av = torch.tensor([avail], device=device, dtype=torch.int64)
            torch.distributed.all_reduce(t_av, op=torch.distributed.ReduceOp.MIN)
            avail = int(t_av.item())

        if use_moe_gc:
            # Build ordered virtual execution schedule: (layer_idx, cache_offset)
            execs: list[tuple[int, int]] = []
            for i in range(0, min(loop_start, n_layers)):
                execs.append((i, 0))
            if is_loop and num_loop_layers > 0:
                for lp in range(num_loops):
                    co = 0 if lp == 0 else (n_layers + (lp - 1) * num_loop_layers - loop_start)
                    for i in range(loop_start, loop_end):
                        execs.append((i, co))
                for i in range(loop_end, n_layers):
                    execs.append((i, 0))
            attn_scale = float(os.environ.get("HALO_INKLING2_ATTNLIVE_SCALE", "1.45"))
            moe_scale = float(os.environ.get("HALO_INKLING2_MOELIVE_SCALE", "1.80"))
            per_attn = int(attn_scale * n_tokens * 2 * (14 * H + 6 * Dq))
            per_moe = int(moe_scale * n_tokens * 2 * (4 * top_k * moe_i))
            modes = [0 if orig_gc[li] else 2 for li, _ in execs]
            used = 0
            # Pass 1: upgrade FULL_GC (0) -> MOE_GC+ATTN_LIVE (1) in backward-free order (~12 ms/GiB)
            for idx in range(len(execs) - 1, -1, -1):
                if modes[idx] == 0 and used + per_attn <= avail:
                    modes[idx] = 1
                    used += per_attn
            # Pass 2: upgrade MOE_GC+ATTN_LIVE (1) -> NO_GC (2) with remaining budget (~3 ms/GiB)
            for idx in range(len(execs) - 1, -1, -1):
                if modes[idx] == 1 and used + per_moe <= avail:
                    modes[idx] = 2
                    used += per_moe
            per_layer_modes: list[dict[int, int]] = [{} for _ in range(n_layers)]
            for (li, co), m in zip(execs, modes):
                per_layer_modes[li][co] = m
            plan = ("moe_gc", tuple(tuple(sorted(d.items())) for d in per_layer_modes))
            n_full = sum(1 for m in modes if m == 0)
            n_moe = sum(1 for m in modes if m == 1)
            n_no = sum(1 for m in modes if m == 2)
            logger.info(
                "opt-inkling v6 3-band GC: shape=(%d,%d) execs=%d -> full_gc=%d moe_gc+attn_live=%d nogc=%d (avail=%.2f GiB)",
                batch_size, seq_len, len(execs), n_full, n_moe, n_no, avail / (1024**3),
            )
        else:
            mult = [num_loops if (loop_start <= i < loop_end) else 1 for i in range(n_layers)]
            per_exec = int(1.80 * n_tokens * 2 * (14 * H + 6 * Dq + 4 * top_k * moe_i))
            keep_ckpt = list(orig_gc)
            used = 0
            for idx in range(n_layers - 1, -1, -1):
                if not keep_ckpt[idx]:
                    continue
                cost = mult[idx] * per_exec
                if used + cost <= avail:
                    keep_ckpt[idx] = False
                    used += cost
            plan = ("layer_gc", tuple(keep_ckpt))
        cache[shape_key] = plan

    if getattr(model, "_halo_inkling2_last_gc_plan", None) != plan:
        kind, payload = plan
        if kind == "moe_gc":
            for layer, items in zip(layers, payload):
                layer.gradient_checkpointing = False
                layer._halo_exec_modes = dict(items)
        else:
            for layer, flag in zip(layers, payload):
                layer.gradient_checkpointing = flag
                layer._halo_exec_modes = None
        model._halo_inkling2_last_gc_plan = plan




class _ChunkedFrozenHeadCESumFn(torch.autograd.Function):
    """Large-chunk zero-sync frozen LM-head CE using SM120 cuBLAS + in-place liger_cross_entropy_kernel.

    Eliminates LigerFusedLinearCrossEntropy tiny M=16/128 chunks (which fall back to cutlass_80 and
    re-read the 926 MB lm_head weight 57-67x per step) with a single reusable [C, V] buffer (C=1024 = 392 MiB).
    """

    @staticmethod
    def forward(ctx, h_valid, weight, targets_valid, softcap, ignore_index, chunk_size):
        from liger_kernel.ops import cross_entropy as _lce
        liger_cross_entropy_kernel = _lce.liger_cross_entropy_kernel
        MAX_FUSED_SIZE = getattr(_lce, "MAX_FUSED_SIZE", 65536 // 2)
        infer_device_arch = getattr(_lce, "infer_device_arch", lambda: "blackwell" if torch.cuda.get_device_capability()[0] >= 10 else "hopper")
        is_hip = getattr(_lce, "is_hip", lambda: False)
        import triton

        M, H = h_valid.shape
        V = weight.shape[0]
        c_max = min(M, max(1, int(chunk_size)))
        h2 = h_valid.contiguous()
        t2 = targets_valid.contiguous()
        w2 = weight
        logits_buf = torch.empty((c_max, V), device=h2.device, dtype=h2.dtype)
        loss_1d = torch.empty((c_max,), device=h2.device, dtype=torch.float32)
        dh = torch.empty_like(h2)
        dummy_acc = torch.empty((1,), device=h2.device, dtype=torch.float32)
        dummy_pred = torch.empty((1,), device=h2.device, dtype=torch.int64)

        BLOCK_SIZE = min(MAX_FUSED_SIZE, triton.next_power_of_2(V))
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
            torch.mm(h2[s:e], w2.T, out=lc)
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
                BLOCK_SIZE=BLOCK_SIZE,
                HAS_WEIGHT=False,
                HAS_SOFTCAPPING=has_softcap,
                HAS_GRADIENTS=True,
                num_warps=ce_num_warps,
            )
            total_loss = total_loss + loss_1d[:c_len].sum()
            torch.mm(lc, w2, out=dh[s:e])

        del logits_buf, loss_1d
        ctx.save_for_backward(dh)
        return total_loss

    @staticmethod
    def backward(ctx, grad_loss):
        (dh,) = ctx.saved_tensors
        return dh * grad_loss.to(dh.dtype), None, None, None, None, None


def _fast_frozen_head_ce_sum(head, transform, h_valid, t_valid, frozen_head: bool, return_token_accuracy: bool):
    if (
        frozen_head
        and not return_token_accuracy
        and h_valid.is_cuda
        and getattr(head, "bias", None) is None
        and env_flag("HALO_INKLING2_FAST_CE", True)
    ):
        h_in = transform.scale_hidden(h_valid)
        if transform.logit_scale is not None:
            h_in = h_in * transform.logit_scale
        w_kept, _ = transform.kept_rows(head.weight, None)
        chunk_sz = int(os.environ.get("HALO_INKLING2_CE_CHUNK", "1024"))
        loss_sum = _ChunkedFrozenHeadCESumFn.apply(
            h_in, w_kept, t_valid, transform.softcap, LABEL_IGNORE_INDEX, chunk_sz
        )
        return loss_sum, None
    return fused_head_ce_sum(
        head,
        transform,
        h_valid,
        t_valid,
        frozen_head=frozen_head,
        return_predicted_tokens=bool(return_token_accuracy),
    )


def _build_fused_inkling2_causal_forward(original_forward, output_cls):
    @functools.wraps(original_forward)
    def forward(
        self,
        input_ids=None,
        pixel_values=None,
        image_grid_thw=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        labels=None,
        use_cache=None,
        logits_to_keep=0,
        mm_encoder_outputs=None,
        **kwargs,
    ):
        shift_labels = kwargs.get("shift_labels")
        if not _can_use_fused_inkling2_head(self, labels, shift_labels, logits_to_keep):
            return original_forward(
                self,
                input_ids=input_ids,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                inputs_embeds=inputs_embeds,
                labels=labels,
                use_cache=use_cache,
                logits_to_keep=logits_to_keep,
                mm_encoder_outputs=mm_encoder_outputs,
                **kwargs,
            )

        num_items_in_batch = kwargs.pop("num_items_in_batch", None)
        return_token_accuracy = kwargs.pop("return_token_accuracy", False)
        kwargs.pop("shift_labels", None)

        is_text_only = pixel_values is None and mm_encoder_outputs is None
        _maybe_offload_frozen_vision_inkling2(self, is_text_only=is_text_only)
        _maybe_patch_inkling2_lora_fastpath(self)
        if input_ids is not None:
            _apply_inkling2_selective_gc(self, int(input_ids.shape[0]), int(input_ids.shape[1]), input_ids.device)
        elif inputs_embeds is not None:
            _apply_inkling2_selective_gc(self, int(inputs_embeds.shape[0]), int(inputs_embeds.shape[1]), inputs_embeds.device)

        outputs = self.model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            mm_encoder_outputs=mm_encoder_outputs,
            **kwargs,
        )

        hidden_states = outputs.last_hidden_state
        if shift_labels is None:
            flat_hidden = hidden_states[:, :-1, :].reshape(-1, hidden_states.shape[-1])
            flat_targets = labels[:, 1:].reshape(-1)
        else:
            flat_hidden = hidden_states.reshape(-1, hidden_states.shape[-1])
            flat_targets = shift_labels.reshape(-1)

        transform = resolve_head_transform_spec(type(self)).transform(self.config)
        frozen_head = not self.lm_head.weight.requires_grad and (
            self.lm_head.bias is None or not self.lm_head.bias.requires_grad
        )
        valid_mask = flat_targets != LABEL_IGNORE_INDEX
        valid_idx = valid_mask.nonzero(as_tuple=True)[0]
        m_valid = int(valid_idx.numel())
        if m_valid == 0:
            loss_sum = flat_hidden.sum().float() * 0.0
            predicted_tokens = torch.zeros_like(flat_targets)
        elif m_valid == flat_targets.numel():
            loss_sum, predicted_tokens = _fast_frozen_head_ce_sum(
                self.lm_head,
                transform,
                flat_hidden,
                flat_targets,
                frozen_head=frozen_head,
                return_token_accuracy=bool(return_token_accuracy),
            )
        else:
            h_valid = flat_hidden.index_select(0, valid_idx)
            t_valid = flat_targets.index_select(0, valid_idx)
            loss_sum, pred_valid = _fast_frozen_head_ce_sum(
                self.lm_head,
                transform,
                h_valid,
                t_valid,
                frozen_head=frozen_head,
                return_token_accuracy=bool(return_token_accuracy),
            )
            if return_token_accuracy:
                predicted_tokens = torch.zeros_like(flat_targets)
                predicted_tokens.index_copy_(0, valid_idx, pred_valid)
            else:
                predicted_tokens = pred_valid
        if num_items_in_batch is not None:
            denom = num_items_in_batch.to(loss_sum.device) if isinstance(num_items_in_batch, torch.Tensor) else num_items_in_batch
            loss = loss_sum / denom
        else:
            valid = (flat_targets != LABEL_IGNORE_INDEX).sum().clamp(min=1)
            loss = loss_sum / valid

        out = output_cls(
            loss=loss,
            logits=None,
            cache=outputs.cache,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            image_outputs=outputs.image_outputs,
            video_outputs=outputs.video_outputs,
            router_logits=outputs.router_logits,
        )
        if return_token_accuracy:
            valid_mask = flat_targets != LABEL_IGNORE_INDEX
            valid_count = valid_mask.sum().clamp(min=1)
            out.token_accuracy = ((predicted_tokens == flat_targets) & valid_mask).sum().float() / valid_count
        return out

    forward._halo_inkling2_fused_head = True
    return forward


def apply_inkling2_patches() -> None:
    """Inkling 2's and Inkling-2-Mini's modules, each patched once."""
    _patch_module(inkling2_modeling, "Inkling2", ("SlidingDecoderLayer", "FullDecoderLayer"))
    message_residual = inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual
    message_gate = inkling2_loop_modeling.Inkling2LoopMessageGate
    if message_residual.forward is not _message_attention_residual_forward:
        verify_upstream_parameters(
            message_residual.forward,
            ("self", "block_states", "partial_block_states", "loop_layer_idx"),
            "_message_attention_residual_forward",
        )
        verify_upstream_parameters(message_gate.forward, ("self", "hidden_states", "message"), "_message_gate_forward")
    _patch_module(
        inkling2_loop_modeling,
        "Inkling2Loop",
        ("SlidingDecoderLayer", "FullDecoderLayer", "SlidingLoopDecoderLayer", "FullLoopDecoderLayer"),
    )
    if message_residual.forward is not _message_attention_residual_forward:
        patch_layer_forward(message_residual, _message_attention_residual_forward)
        patch_layer_forward(message_gate, _message_gate_forward)
    # A later pass hands each looped layer its messages as an fp32 positional input, which one process keeps fp32. The
    # FSDP2 wrap's forward-input cast would round them to the run dtype at every looped layer, so it is left off.
    for name in ("SlidingLoopDecoderLayer", "FullLoopDecoderLayer"):
        setattr(getattr(inkling2_loop_modeling, f"Inkling2Loop{name}"), FP32_INTERLAYER_RESIDUAL_ATTR, True)
    for mod, gated_name in (
        (inkling2_modeling, "Inkling2GatedOutputProjection"),
        (inkling2_loop_modeling, "Inkling2LoopGatedOutputProjection"),
    ):
        gated_cls = getattr(mod, gated_name, None)
        if gated_cls is not None and gated_cls.forward is not _gated_output_projection_forward:
            verify_upstream_parameters(
                gated_cls.forward,
                ("self", "attn_output", "hidden_states"),
                "_gated_output_projection_forward",
            )
            gated_cls.forward = _gated_output_projection_forward
    for mod, cls_name, out_name in (
        (inkling2_modeling, "Inkling2ForConditionalGeneration", "Inkling2CausalLMOutputWithPast"),
        (inkling2_loop_modeling, "Inkling2LoopForConditionalGeneration", "Inkling2LoopCausalLMOutputWithPast"),
    ):
        cls = getattr(mod, cls_name, None)
        out_cls = getattr(mod, out_name, None)
        if cls is not None and out_cls is not None and not getattr(cls.forward, "_halo_inkling2_fused_head", False):
            cls.forward = _build_fused_inkling2_causal_forward(cls.forward, out_cls)

