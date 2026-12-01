"""EP layer for Mistral4 MoE: group-limited routing with a softmax score, no correction bias,
and default side-stream shared-expert overlap beside DeepEP dispatch/combine."""

from __future__ import annotations

import os

import torch

from halo.distributed.expert_parallel.moe_layer.shared_experts_layer import EPGroupLimitedMoELayerBase
from halo.models.moe.family_specs import MISTRAL4


class EPMistral4MoELayer(EPGroupLimitedMoELayerBase):
    HF_MODULE_NAMES = ("Mistral4MoE",)
    FAMILY = MISTRAL4

    def _routing_scores(self, router_logits: torch.Tensor) -> torch.Tensor:
        """``Mistral4TopkRouter`` scores with a softmax over all experts."""
        return router_logits.softmax(dim=-1)

    def _dispatch_compute_combine_shared(self, flat, experts, weights, input_dtype, orig_shape, shared_fn):
        """Overlap Mistral-Small-4's 12,288-wide shared expert on a side CUDA stream beside DeepEP dispatch/combine
        by default when ``ep_size > 1`` (opt out with ``HALO_EP_SHARED_OVERLAP=0``)."""
        if (
            shared_fn is not None
            and self.ep_size > 1
            and flat.is_cuda
            and os.environ.get("HALO_EP_SHARED_OVERLAP", "1").strip().lower() not in ("0", "false", "no", "off")
        ):
            from halo.distributed.expert_parallel.moe_layer.layer import _shared_overlap_streams  # noqa: PLC0415

            idx = flat.device.index if flat.device.index is not None else torch.cuda.current_device()
            side = _shared_overlap_streams.get(idx)
            if side is None:
                side = torch.cuda.Stream(device=idx)
                _shared_overlap_streams[idx] = side
            current = torch.cuda.current_stream(device=idx)
            side.wait_stream(current)
            with torch.cuda.stream(side):
                flat.record_stream(side)
                shared = shared_fn()
            routed = self._dispatch_compute_combine(flat, experts, weights, input_dtype).view(*orig_shape)
            current.wait_stream(side)
            shared.record_stream(current)
            return routed + shared
        return super()._dispatch_compute_combine_shared(flat, experts, weights, input_dtype, orig_shape, shared_fn)
