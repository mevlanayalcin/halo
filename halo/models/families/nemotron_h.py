
"""Toolkit patches for upstream Nemotron-H and its Radio vision tower: the Mamba scan rewritten per group and per
document, and the two values no serving engine reads the way upstream's trainer does. Idempotent; a moved upstream
signature fails loud. The composite's head accessors, which change no forward, are set at import."""

import functools
import logging
from types import ModuleType
from typing import NamedTuple

import peft.tuners.tuners_utils as peft_tuners_utils
import torch
import torch.nn.functional as F
import transformers.models.nemotron_h.modeling_nemotron_h as nemotron_modeling
import transformers.models.nemotron_h_omni.modeling_nemotron_h_omni as omni_modeling
import transformers.models.radio.modeling_radio as radio_modeling
import triton
from liger_kernel.ops import cross_entropy as _liger_ce
from liger_kernel.transformers import LigerCrossEntropyLoss
from torch import nn
from transformers.modeling_outputs import MoeCausalLMOutputWithPast

from halo.env import env_flag, env_int
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.kernels.mamba2_ssd import hybrid_mamba2_chunk_scan
from halo.kernels.nemotron_grouped_rms_norm_gated import fused_nemotron_grouped_rms_norm_gated
from halo.kernels.relu2 import fused_relu2
from halo.models.attention.tensor_memo import TensorMemo
from halo.models.gradient_checkpointing import apply_distributed_selective_gc, patch_layer_forward
from halo.models.head_transform import IDENTITY_HEAD_TRANSFORM, HeadTransform, fused_head_ce_sum
from halo.models.row_documents import row_documents
from halo.models.upstream.conversion_overrides import NEMOTRON_H_COMPOSITE_CLASS
from halo.models.upstream.upstream_guard import verify_upstream_parameters
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# Documents share a scan while the padded batch they make costs at most this over their tokens. A short document's cost
# is mostly the scan's own, so a row of them gains from sharing, and a skewed row pays the longest for every member.
_MAX_PADDED_AREA = 1.25


class _RowLayout(NamedTuple):
    """Every document in row-major order: each row's lengths, and the documents sharing a padded batch, longest
    first."""

    lengths_per_row: tuple[tuple[int, ...], ...]
    batches: tuple[tuple[int, ...], ...]


def _padded_batches(lengths: list[int]) -> tuple[tuple[int, ...], ...]:
    batches: list[list[int]] = []
    tokens = 0
    for index in sorted(range(len(lengths)), key=lengths.__getitem__, reverse=True):
        if batches and lengths[batches[-1][0]] * (len(batches[-1]) + 1) <= _MAX_PADDED_AREA * (
            tokens + lengths[index]
        ):
            batches[-1].append(index)
            tokens += lengths[index]
        else:
            batches.append([index])
            tokens = lengths[index]
    return tuple(tuple(batch) for batch in batches)


def _resolve_row_layout(seq_idx: torch.Tensor) -> _RowLayout:
    batch, length = seq_idx.shape
    per_row: list[list[int]] = [[] for _ in range(batch)]
    for document in row_documents(seq_idx, None, batch, length, seq_idx.device):
        per_row[document.row].append(document.stop - document.start)
    return _RowLayout(
        tuple(tuple(lengths) for lengths in per_row),
        _padded_batches([length for lengths in per_row for length in lengths]),
    )


# Every Mamba layer of a forward and its recompute read one host copy of the row's boundaries.
_row_layout = TensorMemo(_resolve_row_layout)


def _grouped_chunk_scan(hidden_states, dt, A, B, C, chunk_size, D, dt_bias, initial_states, dt_softplus, dt_limit):
    """Upstream's chunk scan, with the state contractions per group, as a group's heads share B and C and upstream
    copies them per head. Letters as upstream's: batch, chunk, l and s positions in a chunk, head, p head_dim, n state;
    g a group and q a head within it. Returns the output and the state past the last chunk."""
    batch, length, heads, head_dim = hidden_states.shape
    groups, state_size = B.shape[2:]
    heads_per_group = heads // groups

    dt = dt + dt_bias.to(dt.dtype)
    if dt_softplus:
        dt = F.softplus(dt)
    dt = torch.clamp(dt, min=dt_limit[0], max=dt_limit[1]).float()

    hidden_states = hidden_states.float()
    pad_size = (chunk_size - length % chunk_size) % chunk_size
    residual = D[..., None] * nemotron_modeling.pad_tensor_by_size(hidden_states, pad_size)

    x, A, B, C = (
        nemotron_modeling.reshape_into_chunks(tensor, pad_size, chunk_size)
        for tensor in (hidden_states * dt[..., None], A.to(hidden_states.dtype) * dt, B.float(), C.float())
    )
    chunks = x.shape[1]
    A = A.permute(0, 3, 1, 2)
    A_cumsum = torch.cumsum(A, dim=-1)

    L = torch.exp(nemotron_modeling.segment_sum(A))
    G = torch.einsum("bclgn,bcsgn->bclsg", C, B)
    M = G.repeat_interleave(heads_per_group, dim=-1) * L.permute(0, 2, 3, 4, 1)
    del G, L
    y_diag = torch.einsum("bclsh,bcshp->bclhp", M, x)
    del M

    decay = torch.exp(A_cumsum[:, :, :, -1:] - A_cumsum).permute(0, 2, 3, 1)[..., None]
    x_decay = (x * decay).reshape(batch, chunks, chunk_size, groups, heads_per_group, head_dim)
    states = torch.einsum("bclgn,bclgqp->bcgqpn", B, x_decay).reshape(batch, chunks, heads, head_dim, state_size)
    del x_decay

    previous = (
        torch.zeros_like(states[:, :1])
        if initial_states is None
        else initial_states[:, None].to(dtype=states.dtype, device=states.device)
    )
    decay_chunk = nemotron_modeling.segment_sum(F.pad(A_cumsum[:, :, :, -1], (1, 0)))
    joined = torch.cat([previous, states], dim=1)
    new_states = torch.einsum("bzch,bzhpn->bchpn", torch.exp(decay_chunk).transpose(1, 3), joined)
    states, final_state = new_states[:, :-1], new_states[:, -1]

    grouped_states = states.reshape(batch, chunks, groups, heads_per_group, head_dim, state_size)
    y_off = (
        torch.einsum("bclgn,bcgqpn->bclgqp", C, grouped_states).reshape(batch, chunks, chunk_size, heads, head_dim)
        * torch.exp(A_cumsum).permute(0, 2, 3, 1)[..., None]
    )

    output = (y_diag + y_off).reshape(batch, -1, heads, head_dim) + residual
    return (output[:, :length] if pad_size > 0 else output), final_state


def _split_documents(tensor: torch.Tensor, lengths_per_row: tuple[tuple[int, ...], ...]) -> list[torch.Tensor]:
    """One split per row, as one slice per document would zero-fill the whole row per document in the backward."""
    return [
        piece for row, lengths in zip(tensor.unbind(0), lengths_per_row, strict=True) for piece in row.split(lengths)
    ]


def _padded_stack(pieces: list[torch.Tensor]) -> torch.Tensor:
    longest = pieces[0].shape[0]
    return torch.stack(
        [
            piece
            if piece.shape[0] == longest
            else F.pad(piece, (0, 0) * (piece.dim() - 1) + (0, longest - piece.shape[0]))
            for piece in pieces
        ]
    )


def _scan_documents(layout: _RowLayout, hidden_states, dt, A, B, C, **scan_arguments) -> torch.Tensor:
    """Each document alone from a zero state, chunks counted from its first token, whichever row and batch it takes."""
    pieces = [_split_documents(tensor, layout.lengths_per_row) for tensor in (hidden_states, dt, B, C)]
    lengths = [length for row in layout.lengths_per_row for length in row]
    outputs: list[torch.Tensor | None] = [None] * len(lengths)
    for batch in layout.batches:
        hidden_batch, dt_batch, b_batch, c_batch = (_padded_stack([part[i] for i in batch]) for part in pieces)
        scanned, _ = _grouped_chunk_scan(hidden_batch, dt_batch, A, b_batch, c_batch, **scan_arguments)
        for index, row in zip(batch, scanned.unbind(0), strict=True):
            outputs[index] = row[: lengths[index]]
    return torch.cat(outputs).reshape(hidden_states.shape)


@functools.wraps(nemotron_modeling.mamba2_chunk_scan)
def _document_chunk_scan(
    hidden_states,
    dt,
    A,
    B,
    C,
    chunk_size,
    D,
    dt_bias,
    initial_states,
    dt_softplus,
    dt_limit,
    return_final_states,
    seq_idx=None,
    **_kwargs,
):
    """Autocast off, as it would run the state contractions of this fp32 body in bf16."""
    scan_arguments = {
        "chunk_size": chunk_size,
        "D": D,
        "dt_bias": dt_bias,
        "dt_softplus": dt_softplus,
        "dt_limit": dt_limit,
    }
    with torch.autocast(hidden_states.device.type, enabled=False):
        layout = None if seq_idx is None else _row_layout(seq_idx)
        multi_doc = layout is not None and sum(map(len, layout.lengths_per_row)) > hidden_states.shape[0]
        if multi_doc and (initial_states is not None or return_final_states):
            raise ValueError(
                "A row holding several documents has no one state to carry through a cache; seq_idx marks "
                "training rows, which take none."
            )
        if initial_states is None and not return_final_states:
            fused = hybrid_mamba2_chunk_scan(
                hidden_states, dt, A, B, C, chunk_size, D, dt_bias, dt_softplus, dt_limit,
                seq_idx=seq_idx if multi_doc else None,
            )
            if fused is not None:
                return fused
        if multi_doc:
            return _scan_documents(layout, hidden_states, dt, A, B, C, initial_states=None, **scan_arguments)
        output, final_state = _grouped_chunk_scan(
            hidden_states, dt, A, B, C, initial_states=initial_states, **scan_arguments
        )
    return (output, final_state) if return_final_states else output


def _no_fused_scan(*_args, **_kwargs) -> None:
    """The mixer's own path, so the fused kernel a later ``mamba-ssm`` install would select cannot read ``in_proj`` and
    ``out_proj`` past their adapters, or refuse ``seq_idx``."""
    return None


def _patch_mamba_mixer() -> None:
    mixer_cls = nemotron_modeling.NemotronHMamba2Mixer
    original_init, original_forward = mixer_cls.__init__, mixer_cls.forward

    @functools.wraps(original_init)
    def __init__(self, config, *args, **kwargs):
        original_init(self, config, *args, **kwargs)
        # Upstream clamps at ``time_step_min``; both engines apply (0, inf) whether a release declares it or not.
        self.time_step_limit = tuple(config.time_step_limit)

    @functools.wraps(original_forward)
    def forward(self, *args, **kwargs):
        if not isinstance(self.conv1d, nn.Conv1d):
            raise TypeError(
                f"Nemotron-H's Mamba mixer reads conv1d.weight directly, so the {type(self.conv1d).__name__} on it "
                f"would be bypassed. Leave conv1d out of lora_target_modules; in_proj and out_proj take adapters."
            )
        if _nemotron_packed_lora_enabled():
            _maybe_wrap_fast_lora_1proj(self.in_proj)
            _maybe_wrap_fast_lora_1proj(self.out_proj)
        return original_forward(self, *args, **kwargs)

    mixer_cls.__init__ = __init__
    patch_layer_forward(mixer_cls, forward)


def _require_peft_mamba_target_check():
    check = getattr(peft_tuners_utils, "_check_lora_target_modules_mamba", None)
    if check is None:
        raise RuntimeError(
            "peft.tuners.tuners_utils defines no _check_lora_target_modules_mamba in this peft release, but the "
            "toolkit's replacement (apply_nemotron_h_patches) wraps it to let LoRA on Nemotron-H's out_proj past "
            "PEFT's Mamba target check: re-derive it on this release's target check."
        )
    return check


def _patch_peft_mamba_target_check(stock_check) -> None:
    """PEFT refuses LoRA on ``out_proj`` of every Mamba model type, as a fused scan reads its weight past the adapter;
    with that scan pinned off (:func:`_no_fused_scan`) the mixer calls it as a module. ``conv1d`` stays refused."""

    @functools.wraps(stock_check)
    def check(peft_config, model, target_name):
        if target_name == "out_proj" and getattr(getattr(model, "config", None), "model_type", None) == "nemotron_h":
            return
        stock_check(peft_config, model, target_name)

    peft_tuners_utils._check_lora_target_modules_mamba = check



def _patch_nemotron_mlp() -> None:
    """Replace ``NemotronHMLP.forward`` relu2 activation (shared expert + dense MLP layers) with fused Triton relu2."""
    mlp_cls = nemotron_modeling.NemotronHMLP
    original_forward = mlp_cls.forward

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.is_cuda and (
            getattr(self.act_fn, "__name__", "") == "relu2" or type(self.act_fn).__name__ == "ReLUSquaredActivation"
        ):
            if _nemotron_packed_lora_enabled():
                up = _call_nemotron_1proj(self.up_proj, x)
                act = fused_relu2(up)
                return _call_nemotron_1proj(self.down_proj, act if act is not None else self.act_fn(up))
            up = self.up_proj(x)
            act = fused_relu2(up)
            if act is not None:
                return self.down_proj(act)
            return self.down_proj(self.act_fn(up))
        return original_forward(self, x)

    patch_layer_forward(mlp_cls, forward)


def _patch_grouped_rms_norm_gated() -> None:
    """Replace ``NemotronHRMSNormGated.forward`` with the fused Triton grouped gated RMSNorm kernel on CUDA."""
    norm_cls = nemotron_modeling.NemotronHRMSNormGated
    original_forward = norm_cls.forward

    @functools.wraps(original_forward)
    def forward(self, hidden_states, gate=None):
        fused = fused_nemotron_grouped_rms_norm_gated(
            hidden_states, self.weight, self.group_size, self.variance_epsilon, gate=gate
        )
        if fused is not None:
            return fused
        return original_forward(self, hidden_states, gate=gate)

    patch_layer_forward(norm_cls, forward)

def _patch_radio_layer_scale() -> None:
    """The release stores no ``lambda1`` and neither engine reads one, so a trained value would serve as 1.0. A buffer,
    since an eager load of a checkpoint carrying it would turn a frozen parameter trainable again."""
    scale_cls = radio_modeling.RadioLayerScale
    original_init = scale_cls.__init__

    @functools.wraps(original_init)
    def __init__(self, config):
        original_init(self, config)
        self.register_buffer("lambda1", self._parameters.pop("lambda1").data)

    scale_cls.__init__ = __init__


def _composite_output_embeddings(self) -> nn.Module:
    return self.language_model.get_output_embeddings()


def _set_composite_output_embeddings(self, new_embeddings: nn.Module) -> None:
    self.language_model.set_output_embeddings(new_embeddings)


def set_composite_head_accessors(module: ModuleType) -> None:
    """On the composite ``module`` defines, transformers' or the release's own file an export carries. Upstream's
    accessors look for ``lm_head`` on the composite, which holds it under ``language_model``: a reader would find no
    head, and a resize would grow the embedding alone."""
    composite = getattr(module, NEMOTRON_H_COMPOSITE_CLASS, None)
    if isinstance(composite, type):
        composite.get_output_embeddings = _composite_output_embeddings
        composite.set_output_embeddings = _set_composite_output_embeddings


# At import, as a tool resizing a checkpoint takes no family patch.
set_composite_head_accessors(omni_modeling)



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
        and (not return_token_accuracy or torch.cuda.is_current_stream_capturing())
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

    fast_loss = _fast_chunked_frozen_ce_sum(
        head, transform, kept_hidden, kept_targets, frozen_head=frozen_head, return_token_accuracy=return_token_accuracy
    )
    if fast_loss is not None:
        return fast_loss, None, valid_count

    if est_bytes <= _head_dense_max_bytes() and head.weight.untyped_storage().nbytes() > 0:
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


def nemotron_fused_head_enabled() -> bool:
    return env_flag("HALO_NEMOTRON_FUSED_HEAD_LOSS", default=True)


def _can_use_fused_nemotron_head(model, labels, shift_labels, logits_to_keep) -> bool:
    if not nemotron_fused_head_enabled():
        return False
    if labels is None and shift_labels is None:
        return False
    if not (isinstance(logits_to_keep, int) and logits_to_keep == 0):
        return False
    head = getattr(model, "lm_head", None)
    if type(head) is not torch.nn.Linear or not head.weight.is_cuda:
        return False
    return not getattr(head, "active_adapter", None)


def _patch_nemotron_fused_head() -> None:
    cls = getattr(nemotron_modeling, "NemotronHForCausalLM", None)
    if cls is None:
        return
    original_forward = cls.forward
    if getattr(original_forward, "_halo_nemotron_fused_head", False):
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
        logits_to_keep=0,
        **kwargs,
    ):
        shift_labels = kwargs.get("shift_labels")
        if not _can_use_fused_nemotron_head(self, labels, shift_labels, logits_to_keep):
            return original_forward(
                self,
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                inputs_embeds=inputs_embeds,
                labels=labels,
                use_cache=use_cache,
                logits_to_keep=logits_to_keep,
                **kwargs,
            )

        num_items_in_batch = kwargs.pop("num_items_in_batch", None)
        return_token_accuracy = kwargs.pop("return_token_accuracy", False)
        kwargs.pop("shift_labels", None)

        if input_ids is not None:
            _prepack_nemotron_sm120_weights(self, input_ids.device)
            apply_distributed_selective_gc(self, int(input_ids.numel()), input_ids.device)
        elif inputs_embeds is not None:
            _prepack_nemotron_sm120_weights(self, inputs_embeds.device)
            apply_distributed_selective_gc(self, int(inputs_embeds.shape[0] * inputs_embeds.shape[1]), inputs_embeds.device)
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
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

        out = MoeCausalLMOutputWithPast(
            loss=loss,
            logits=None,
            cache=outputs.cache,
            hidden_states=outputs.hidden_states,
            attentions=getattr(outputs, "attentions", None),
        )
        if return_token_accuracy:
            out.token_accuracy = tok_acc
        return out

    forward._halo_nemotron_fused_head = True
    patch_layer_forward(cls, forward)


def _nemotron_packed_lora_enabled() -> bool:
    return env_flag("HALO_NEMOTRON_PACKED_LORA", default=True)


def _nemotron_is_plain_frozen_linear(mod) -> bool:
    return (
        type(mod) is torch.nn.Linear
        and not mod.weight.requires_grad
        and (mod.bias is None or not mod.bias.requires_grad)
        and mod.weight.is_cuda
    )


def _nemotron_extract_vanilla_lora(mod):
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
    if drop is not None and (isinstance(drop, torch.nn.Identity) or float(getattr(drop, "p", 0.0)) == 0.0):
        drop = None
    base = mod.base_layer
    if not _nemotron_is_plain_frozen_linear(base):
        return None
    a = mod.lora_A[name]
    b = mod.lora_B[name]
    if type(a) is not torch.nn.Linear or type(b) is not torch.nn.Linear or a.bias is not None or b.bias is not None:
        return None
    s = float(mod.scaling[name])
    return base, a, b, s, drop


def _sm120_nemotron_enabled(device: torch.device) -> bool:
    if device.type != "cuda" or torch.cuda.get_device_capability(device)[0] < 12:
        return False
    if not env_flag("HALO_NEMOTRON_SM120", default=True):
        return False
    from halo.kernels.sm120_fp8_linear import sm120_fp8_linear_enabled
    from halo.kernels.sm120_nvfp4_linear import sm120_nvfp4_linear_enabled
    return sm120_fp8_linear_enabled() and sm120_nvfp4_linear_enabled()


def _prepack_nemotron_sm120_weights(model: torch.nn.Module, device: torch.device) -> bool:
    """Pre-pack frozen NemotronH MoE experts (NVFP4/MXFP8), QKV/1-proj LoRAs (Hybrid FP8/NVFP4), & FP8 lm_head."""
    if not _sm120_nemotron_enabled(device):
        return False
    if getattr(model, "_halo_nemotron_sm120_prepacked", False):
        return True
    model._halo_nemotron_sm120_prepacked = True
    from halo.kernels.sm120_bf16_frozen_moe import get_or_pack_bf16_experts, sm120_bf16_frozen_moe_enabled
    from halo.kernels.sm120_fp8_linear import quantize_rowwise_fp8
    from halo.kernels.sm120_nvfp4_linear import get_or_pack_hybrid_weight

    with torch.no_grad():
        for mod in model.modules():
            if sm120_bf16_frozen_moe_enabled():
                for attr in ("up_proj", "down_proj", "gate_up_proj", "gate_proj"):
                    w = getattr(mod, attr, None)
                    if isinstance(w, torch.Tensor) and not w.requires_grad and w.ndim == 3 and w.dtype == torch.bfloat16:
                        get_or_pack_bf16_experts(w, free_bf16=True)
            if hasattr(mod, "q_proj") and hasattr(mod, "k_proj") and hasattr(mod, "v_proj"):
                lq = _nemotron_extract_vanilla_lora(mod.q_proj)
                lk = _nemotron_extract_vanilla_lora(mod.k_proj)
                lv = _nemotron_extract_vanilla_lora(mod.v_proj)
                if lq is not None and lk is not None and lv is not None:
                    pk = _nemotron_pack_frozen_weights(mod, "_halo_qkv_packed", (lq[0], lk[0], lv[0]))
                    if pk is not None and pk[0].dtype == torch.bfloat16 and pk[0].shape[0] % 16 == 0 and pk[0].shape[1] % 16 == 0:
                        get_or_pack_hybrid_weight(pk[0], free_bf16=True)
            if getattr(mod, "_halo_fast_lora_1proj_wrapped", False):
                li = _nemotron_extract_vanilla_lora(mod)
                if li is not None and li[0].bias is None and li[0].weight.dtype == torch.bfloat16 and li[0].weight.shape[0] % 16 == 0 and li[0].weight.shape[1] % 16 == 0:
                    get_or_pack_hybrid_weight(li[0].weight, free_bf16=True)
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
                if False and hw._base is None and not _is_tied:
                    hw.untyped_storage().resize_(0)
                setattr(hw, "_halo_sm120_fp8_head_pack", pack)
    torch.cuda.empty_cache()
    return True


def _nemotron_pack_frozen_weights(owner, attr: str, bases: tuple[torch.nn.Linear, ...]):
    in_dim = bases[0].weight.shape[1]
    dtype = bases[0].weight.dtype
    device = bases[0].weight.device
    if any(b.weight.shape[1] != in_dim or b.weight.dtype != dtype or b.weight.device != device or b.bias is not None for b in bases):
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


class _NemotronPacked3ProjLinearLoRAFn(torch.autograd.Function):
    """Fused frozen packed QKV GEMM + BF16 Tensor-Core in-place LoRA addmm (single x save)."""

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
        ctx.orig_shape = orig_shape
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
        dxl = None
        if ctx.has_sep_xl:
            if ctx.needs_input_grad[0]:
                gy_all = torch.cat((g1, g2, g3), dim=-1)
                dx = F.linear(gy_all, w_packed.T).view(*ctx.orig_shape)
                if dx.dtype != gd1.dtype:
                    dx = dx.to(gd1.dtype)
            if ctx.needs_input_grad[12]:
                dxl = (dha @ w_a_c).view(*ctx.orig_shape)
                if dxl.dtype != gd1.dtype:
                    dxl = dxl.to(gd1.dtype)
        elif ctx.needs_input_grad[0]:
            gy_all = torch.cat((g1, g2, g3), dim=-1)
            dx2 = F.linear(gy_all, w_packed.T)
            torch.addmm(dx2, dha, w_a_c, out=dx2)
            dx = dx2.view(*ctx.orig_shape)
            if dx.dtype != gd1.dtype:
                dx = dx.to(gd1.dtype)
        return dx, None, None, dwa1, dwa2, dwa3, dwb1, dwb2, dwb3, None, None, None, dxl


class _NemotronPacked1ProjLinearLoRAFn(torch.autograd.Function):
    """Fused frozen Linear (+ optional bias) GEMM + BF16 Tensor-Core in-place LoRA addmm."""

    @staticmethod
    def forward(ctx, x, w_base, b_base, wa, wb, scale, x_lora=None):
        orig_shape = x.shape
        x2 = x.reshape(-1, orig_shape[-1])
        xl2 = x2 if x_lora is None else x_lora.reshape(-1, orig_shape[-1])
        x_dt = x2.dtype
        y2 = F.linear(x2, w_base, b_base)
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
                dx = F.linear(gy2, w_base.T).view(*gy.shape[:-1], xl2.shape[-1])
                if dx.dtype != gy.dtype:
                    dx = dx.to(gy.dtype)
            if ctx.needs_input_grad[6]:
                dxl = (dha @ wa_c).view(*gy.shape[:-1], xl2.shape[-1])
                if dxl.dtype != gy.dtype:
                    dxl = dxl.to(gy.dtype)
        elif ctx.needs_input_grad[0]:
            dx2 = F.linear(gy2, w_base.T)
            torch.addmm(dx2, dha, wa_c, out=dx2)
            dx = dx2.view(*gy.shape[:-1], xl2.shape[-1])
            if dx.dtype != gy.dtype:
                dx = dx.to(gy.dtype)
        return dx, None, None, dwa, dwb, None, dxl


def _call_nemotron_1proj(mod: nn.Module, x: torch.Tensor) -> torch.Tensor:
    if x.is_cuda:
        lora_info = _nemotron_extract_vanilla_lora(mod)
        if lora_info is not None:
            base, a, b, s, drop = lora_info
            xl = drop(x) if (drop is not None and mod.training) else None
            return _NemotronPacked1ProjLinearLoRAFn.apply(x, base.weight, base.bias, a.weight, b.weight, s, xl)
    return mod(x)


def _maybe_wrap_fast_lora_1proj(mod: nn.Module) -> None:
    if getattr(mod, "_halo_fast_lora_1proj_wrapped", False):
        return
    if _nemotron_extract_vanilla_lora(mod) is None:
        return
    orig_fwd = mod.forward

    def fast_fwd(x: torch.Tensor, *args, **kwargs):
        if not args and not kwargs and x.is_cuda and _nemotron_packed_lora_enabled():
            lora_info = _nemotron_extract_vanilla_lora(mod)
            if lora_info is not None:
                base, a, b, s, drop = lora_info
                dp_p = float(getattr(drop, "p", 0.0)) if (drop is not None and mod.training) else 0.0
                if (
                    _sm120_nemotron_enabled(x.device)
                    and x.dtype == torch.bfloat16
                    and base.bias is None
                    and base.weight.shape[0] % 16 == 0
                    and base.weight.shape[1] % 16 == 0
                ):
                    from halo.kernels.sm120_nvfp4_linear import sm120_hybrid_frozen_lora
                    return sm120_hybrid_frozen_lora(x, base.weight, a.weight, b.weight, s, free_bf16=True, dropout_p=dp_p)
                xl = drop(x) if (drop is not None and mod.training) else None
                return _NemotronPacked1ProjLinearLoRAFn.apply(x, base.weight, base.bias, a.weight, b.weight, s, xl)
        return orig_fwd(x, *args, **kwargs)

    module = mod
    module.forward = fast_fwd
    mod._halo_fast_lora_1proj_wrapped = True


def _patch_nemotron_attention() -> None:
    attn_cls = getattr(nemotron_modeling, "NemotronHAttention", None)
    if attn_cls is None:
        return
    orig_fwd = attn_cls.forward
    if getattr(orig_fwd, "_halo_nemotron_packed_attn", False):
        return

    @functools.wraps(orig_fwd)
    def fast_attn(self, hidden_states, attention_mask=None, cache=None, **kwargs):
        if not (_nemotron_packed_lora_enabled() and hidden_states.is_cuda):
            return orig_fwd(self, hidden_states, attention_mask=attention_mask, cache=cache, **kwargs)
        lq = _nemotron_extract_vanilla_lora(self.q_proj)
        lk = _nemotron_extract_vanilla_lora(self.k_proj)
        lv = _nemotron_extract_vanilla_lora(self.v_proj)
        lo = _nemotron_extract_vanilla_lora(self.o_proj)
        if lq is None and lo is None:
            return orig_fwd(self, hidden_states, attention_mask=attention_mask, cache=cache, **kwargs)

        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)
        if lq is not None and lk is not None and lv is not None:
            bq, aq, bq_b, sq, dq = lq
            bk, ak, bk_b, sk, dk = lk
            bv, av, bv_b, sv, dv = lv
            packed = _nemotron_pack_frozen_weights(self, "_halo_qkv_packed", (bq, bk, bv))
            if packed is not None:
                w_qkv, widths_qkv = packed
                qkv_dp = float(getattr(dq, "p", 0.0)) if (dq is not None and self.training) else 0.0
                if _sm120_nemotron_enabled(hidden_states.device) and hidden_states.dtype == torch.bfloat16 and w_qkv.shape[0] % 16 == 0 and w_qkv.shape[1] % 16 == 0:
                    from halo.kernels.sm120_nvfp4_linear import sm120_qkvg_with_lora
                    dq_w, dk_w, dv_w = widths_qkv
                    qkv_out = sm120_qkvg_with_lora(
                        hidden_states, w_qkv, (dq_w, dk_w, dv_w, 0),
                        aq.weight, bq_b.weight, sq, ak.weight, bk_b.weight, sk, av.weight, bv_b.weight, sv,
                        dropout_p=qkv_dp, free_bf16=True, use_hybrid=True,
                    )
                    q_lin, k_lin, v_lin = qkv_out.split(widths_qkv, dim=-1)
                else:
                    xl_qkv = dq(hidden_states) if (dq is not None and self.training) else None
                    q_lin, k_lin, v_lin = _NemotronPacked3ProjLinearLoRAFn.apply(
                        hidden_states, w_qkv, widths_qkv, aq.weight, ak.weight, av.weight, bq_b.weight, bk_b.weight, bv_b.weight, sq, sk, sv, xl_qkv
                    )
            else:
                q_lin, k_lin, v_lin = self.q_proj(hidden_states), self.k_proj(hidden_states), self.v_proj(hidden_states)
        else:
            q_lin, k_lin, v_lin = self.q_proj(hidden_states), self.k_proj(hidden_states), self.v_proj(hidden_states)

        query_states = q_lin.view(hidden_shape).transpose(1, 2)
        key_states = k_lin.view(hidden_shape).transpose(1, 2)
        value_states = v_lin.view(hidden_shape).transpose(1, 2)
        if cache is not None:
            key_states, value_states = cache.update(key_states, value_states, self.layer_idx, kwargs=kwargs)
        attention_interface = nemotron_modeling.ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation, nemotron_modeling.eager_attention_forward
        )
        attn_output, attn_weights = attention_interface(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling,
            **kwargs,
        )
        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        if lo is not None:
            bo, ao, bo_b, so, do_drop = lo
            o_dp = float(getattr(do_drop, "p", 0.0)) if (do_drop is not None and self.training) else 0.0
            if _sm120_nemotron_enabled(attn_output.device) and attn_output.dtype == torch.bfloat16 and bo.bias is None and bo.weight.shape[0] % 16 == 0 and bo.weight.shape[1] % 16 == 0:
                from halo.kernels.sm120_nvfp4_linear import sm120_hybrid_frozen_lora
                attn_output = sm120_hybrid_frozen_lora(attn_output, bo.weight, ao.weight, bo_b.weight, so, free_bf16=True, dropout_p=o_dp)
            else:
                xl_o = do_drop(attn_output) if (do_drop is not None and self.training) else None
                attn_output = _NemotronPacked1ProjLinearLoRAFn.apply(attn_output, bo.weight, bo.bias, ao.weight, bo_b.weight, so, xl_o)
        else:
            attn_output = self.o_proj(attn_output)
        return attn_output, attn_weights

    fast_attn._halo_nemotron_packed_attn = True
    patch_layer_forward(attn_cls, fast_attn)


def apply_nemotron_h_patches() -> None:
    if nemotron_modeling.mamba2_chunk_scan is _document_chunk_scan:
        return
    patch = "apply_nemotron_h_patches"
    verify_upstream_parameters(
        nemotron_modeling.mamba2_chunk_scan,
        (
            "hidden_states",
            "dt",
            "A",
            "B",
            "C",
            "chunk_size",
            "D",
            "dt_bias",
            "initial_states",
            "dt_softplus",
            "dt_limit",
            "return_final_states",
            "kwargs",
        ),
        patch,
    )
    mixer_cls = nemotron_modeling.NemotronHMamba2Mixer
    verify_upstream_parameters(mixer_cls.__init__, ("self", "config", "layer_idx", "initialize_mixer_weights"), patch)
    verify_upstream_parameters(
        mixer_cls.forward, ("self", "hidden_states", "cache", "attention_mask", "kwargs"), patch
    )
    verify_upstream_parameters(
        nemotron_modeling.NemotronHRMSNormGated.forward, ("self", "hidden_states", "gate"), patch
    )
    verify_upstream_parameters(radio_modeling.RadioLayerScale.__init__, ("self", "config"), patch)
    peft_mamba_check = _require_peft_mamba_target_check()
    verify_upstream_parameters(peft_mamba_check, ("peft_config", "model", "target_name"), patch)
    nemotron_modeling.mamba2_chunk_scan = _document_chunk_scan
    nemotron_modeling.mamba2_split_conv1d_scan_combined = _no_fused_scan
    _patch_mamba_mixer()
    _patch_grouped_rms_norm_gated()
    _patch_nemotron_mlp()
    _patch_nemotron_attention()
    _patch_nemotron_fused_head()
    _patch_radio_layer_scale()
    _patch_peft_mamba_target_check(peft_mamba_check)
    if is_global_main_process():
        logger.info(
            "Patched Nemotron-H's Mamba scan per group and document, its time-step limit, Radio's lambda1, and PEFT's "
            "Mamba target check to admit out_proj"
        )
