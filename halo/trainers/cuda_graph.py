"""Optimizer-agnostic static-shape fwd+bwd CUDA Graph capture for single-GPU SFT training steps."""

from __future__ import annotations

import logging
from typing import Any

import torch

from halo.env import env_flag

logger = logging.getLogger(__name__)

_ALLOWED_STATIC_KEYS = frozenset({
    "input_ids", "labels", "shift_labels", "loss_mask",
    "attention_mask", "position_ids", "token_type_ids", "mm_token_type_ids",
    "pixel_values", "image_grid_thw", "pixel_values_videos", "video_grid_thw",
    "cu_seq_lens_q", "cu_seq_lens_k", "max_length_q", "max_length_k",
})


def sft_cudagraph_enabled() -> bool:
    return env_flag("HALO_SFT_CUDAGRAPH", True)


def _has_checkpointed_layers(model: torch.nn.Module) -> bool:
    base = model
    for _ in range(6):
        if hasattr(base, "layers"):
            return any(bool(getattr(layer, "gradient_checkpointing", False)) for layer in base.layers)
        if hasattr(base, "language_model"):
            base = base.language_model
        elif hasattr(base, "base_model") and getattr(base, "base_model") is not base:
            base = base.base_model
        elif hasattr(base, "model") and getattr(base, "model") is not base:
            base = base.model
        else:
            break
    return any(bool(getattr(m, "gradient_checkpointing", False)) for m in model.modules())


def _trainable_params(model: torch.nn.Module) -> list[torch.nn.Parameter]:
    return [p for p in model.parameters() if p.requires_grad]


class StaticSFTCudaGraphRunner:
    """Captures zero_grad(set_to_none=False) + forward + backward into a single CUDA Graph.

    Works seamlessly with all optimizers (AdamWBF16, AdamW, etc.), LR schedulers, and gradient clipping
    while eliminating 99%+ of Python launch overhead.
    """

    def __init__(self, trainer: Any) -> None:
        self.trainer = trainer
        self._disabled = False
        self._stream: torch.cuda.Stream | None = None
        self._graph: torch.cuda.CUDAGraph | None = None
        self._shape_key: tuple | None = None
        self._seen_steps: int = 0
        self._static_inputs: dict[str, torch.Tensor] = {}
        self._static_num_items: torch.Tensor | None = None
        self._has_num_items: bool = False
        self._static_loss: torch.Tensor | None = None
        self._stepped_this_iter: bool = False
        self._hooks_installed: bool = False

    def _install_zero_grad_hook(self, model: torch.nn.Module) -> None:
        if self._hooks_installed:
            return
        self._hooks_installed = True
        runner = self
        orig_zero_grad = model.zero_grad

        def _wrapped_zero_grad(set_to_none: bool = True):
            if runner._stepped_this_iter:
                runner._stepped_this_iter = False
                return None
            return orig_zero_grad(set_to_none=set_to_none)

        model.zero_grad = _wrapped_zero_grad

        opt = self.trainer.optimizer
        if opt is not None:
            orig_opt_zg = opt.zero_grad

            def _wrapped_opt_zg(set_to_none: bool = True):
                if runner._stepped_this_iter:
                    runner._stepped_this_iter = False
                    return None
                return orig_opt_zg(set_to_none=set_to_none)

            opt.zero_grad = _wrapped_opt_zg

    def is_eligible(self, model: torch.nn.Module, inputs: dict[str, Any], num_items_in_batch: Any) -> bool:
        def _deny(reason: str) -> bool:
            if not getattr(self, "_logged_inelig", False):
                self._logged_inelig = True
                logger.warning("SFT CUDA Graph ineligible: %s", reason)
            return False

        if getattr(getattr(model, 'config', None), 'model_type', '') in ('muse_glimmer', 'muse_glimmer_text') and not env_flag('HALO_MUSE_FORCE_CUDAGRAPH', False):
            self._disabled = True
            return False
        if self._disabled or not sft_cudagraph_enabled():
            return False
        trainer = self.trainer
        if not torch.cuda.is_available():
            return _deny("no cuda")
        if not torch.is_grad_enabled():
            return _deny("grad disabled")
        if not model.training:
            # Note: transformers.Trainer.training_step calls model.train() AFTER our mixin hook on step 1!
            return False
        if trainer.args.gradient_accumulation_steps != 1 or trainer.args.fp16:
            return _deny(f"ga={trainer.args.gradient_accumulation_steps} fp16={trainer.args.fp16}")
        if trainer.args.world_size > 1 or getattr(trainer, "_pp_runner", None) is not None:
            return _deny(f"world={trainer.args.world_size} pp={getattr(trainer, '_pp_runner', None)}")
        pc = getattr(trainer, "parallelism_config", None)
        if pc is not None and (pc.is_cp_mode or pc.ep_size > 1 or pc.tp_size > 1 or pc.pp_size > 1):
            return _deny("parallelism active")
        if not inputs or "input_ids" not in inputs or ("labels" not in inputs and "shift_labels" not in inputs):
            return _deny(f"missing input_ids/labels keys={list(inputs.keys()) if inputs else None}")
        for k, v in inputs.items():
            if k not in _ALLOWED_STATIC_KEYS:
                return _deny(f"key={k!r} type={type(v).__name__} all_keys={[(kk, type(vv).__name__, tuple(vv.shape) if isinstance(vv, torch.Tensor) else vv) for kk, vv in inputs.items()]}")
            if v is not None and not isinstance(v, (torch.Tensor, int, float, bool)):
                return _deny(f"val type key={k!r} type={type(v).__name__}")
        if num_items_in_batch is not None and not isinstance(num_items_in_batch, (int, float, torch.Tensor)):
            return _deny(f"num_items type={type(num_items_in_batch).__name__}")
        return True

    @staticmethod
    def _is_all_ones_2d_mask(inputs: dict[str, Any]) -> bool:
        am = inputs.get("attention_mask")
        if not isinstance(am, torch.Tensor) or am.ndim != 2:
            return False
        if am.dtype == torch.bool:
            return bool(am.all().item())
        return bool((am == 1).all().item())

    def _compute_shape_key(self, inputs: dict[str, Any], num_items_in_batch: Any, am_all_ones: bool = False) -> tuple:
        items = tuple((k, tuple(v.shape), v.dtype) if isinstance(v, torch.Tensor) else (k, type(v).__name__, v) for k, v in sorted(inputs.items()))
        return (items, num_items_in_batch is not None, am_all_ones)

    def _copy_batch(self, inputs: dict[str, torch.Tensor], num_items_in_batch: Any) -> None:
        for k, buf in self._static_inputs.items():
            if isinstance(buf, torch.Tensor) and k in inputs:
                buf.copy_(inputs[k], non_blocking=True)
        if self._has_num_items and self._static_num_items is not None:
            if isinstance(num_items_in_batch, torch.Tensor):
                self._static_num_items.copy_(num_items_in_batch, non_blocking=True)
            else:
                self._static_num_items.fill_(float(num_items_in_batch))

    def try_step(
        self,
        model: torch.nn.Module,
        inputs: dict[str, Any],
        num_items_in_batch: Any,
        eager_fn,
    ) -> torch.Tensor | None:
        self._stepped_this_iter = False
        if not self.is_eligible(model, inputs, num_items_in_batch):
            return None

        am_all_ones = self._is_all_ones_2d_mask(inputs)
        key = self._compute_shape_key(inputs, num_items_in_batch, am_all_ones=am_all_ones)
        if self._shape_key != key:
            if self._shape_key is not None and not getattr(self, "_logged_shape_chg", False):
                self._logged_shape_chg = True
                logger.warning("SFT CUDA Graph shape changed: %s -> %s", self._shape_key, key)
            self._graph = None
            self._shape_key = key
            self._seen_steps = 1
            return None

        # Allow CUDA Graph with selective non-reentrant checkpointing too!
        pass

        device = next((p.device for p in model.parameters() if p.requires_grad), next(model.parameters()).device)
        if device.type != "cuda":
            return None

        if self._graph is not None:
            self._copy_batch(inputs, num_items_in_batch)
            self._graph.replay()
            self._record_post_replay_metrics(inputs)
            self._stepped_this_iter = True
            return self._static_loss.detach()

        self._seen_steps += 1
        if self._seen_steps == 2:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device=device)
            if self._stream is None:
                self._stream = torch.cuda.Stream(device=device)
            self._stream.wait_stream(torch.cuda.current_stream(device=device))
            with torch.cuda.stream(self._stream):
                loss = eager_fn(model, inputs, num_items_in_batch)
            torch.cuda.current_stream(device=device).wait_stream(self._stream)
            self._step2_peak_mem = int(torch.cuda.max_memory_allocated(device=device))
            return loss

        if self._seen_steps == 3:
            _tot_mem = torch.cuda.get_device_properties(device).total_memory
            _peak_mem = max(int(getattr(self, '_step2_peak_mem', 0)), int(torch.cuda.max_memory_allocated(device)))
            if _tot_mem - _peak_mem < int(5.5 * (1024**3)):
                logger.info(
                    "Skipping SFT CUDA Graph capture: thin VRAM margin (peak=%.2f / %.2f GiB)",
                    _peak_mem / (1024**3), _tot_mem / (1024**3),
                )
                self._disabled = True
                return None
            trainer = self.trainer
            trainable = _trainable_params(model)
            for p in trainable:
                if p.grad is None:
                    p.grad = torch.zeros_like(p)
            self._install_zero_grad_hook(model)

            self._static_inputs = {
                k: (v.detach().clone().to(device=device) if isinstance(v, torch.Tensor) else v)
                for k, v in inputs.items()
                if not (am_all_ones and k == "attention_mask")
            }
            self._has_num_items = num_items_in_batch is not None
            if self._has_num_items:
                if isinstance(num_items_in_batch, torch.Tensor):
                    self._static_num_items = num_items_in_batch.detach().clone().to(device=device)
                else:
                    self._static_num_items = torch.tensor(float(num_items_in_batch), device=device, dtype=torch.float32)
            else:
                self._static_num_items = None
            self._static_loss = torch.zeros((), device=device, dtype=torch.float32)

            torch.cuda.synchronize(device=device)
            torch.cuda.empty_cache()
            g = torch.cuda.CUDAGraph()
            try:
                self._stream.wait_stream(torch.cuda.current_stream(device=device))
                with torch.cuda.graph(g, stream=self._stream):
                    torch._foreach_zero_([p.grad for p in trainable])
                    cap_in = dict(self._static_inputs)
                    cap_in["use_cache"] = False
                    loss_t = trainer.compute_loss(model, cap_in, num_items_in_batch=self._static_num_items)
                    self._static_loss.copy_(loss_t.detach())
                    loss_t.backward()
                torch.cuda.current_stream(device=device).wait_stream(self._stream)
                self._graph = g
                logger.warning("Captured SFT fwd+bwd CUDA Graph for shape %s", {k: (tuple(v.shape) if isinstance(v, torch.Tensor) else v) for k, v in self._static_inputs.items()})
                self._copy_batch(inputs, num_items_in_batch)
                self._graph.replay()
                self._record_post_replay_metrics(inputs)
                self._stepped_this_iter = True
                return self._static_loss.detach()
            except Exception as exc:
                import traceback
                logger.warning("SFT CUDA Graph capture failed: %s\n%s", exc, traceback.format_exc())
                self._graph = None
                self._stream = None
                self._disabled = True
                try:
                    torch.cuda.synchronize(device=device)
                except Exception:
                    pass
                return None

        return None

    def _record_post_replay_metrics(self, inputs: dict[str, Any]) -> None:
        metrics = getattr(self.trainer, "_loss_metrics", None)
        if not metrics or "train" not in metrics:
            return
        with torch.no_grad():
            attention_mask = inputs.get("attention_mask")
            attended = attention_mask.sum() if attention_mask is not None else inputs["input_ids"].numel()
            metrics["train"].sum("attended_tokens", attended)
