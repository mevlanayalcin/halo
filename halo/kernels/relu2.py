"""Fused single-pass Triton kernel for squared ReLU (``relu(x) ** 2``), used by Nemotron-H's gateless MoE experts
and ``NemotronHMLP``. Eliminates intermediate HBM traffic from separate ``relu`` and ``pow(2)`` ops and avoids fp32
output materialization under autocast. Disable with ``HALO_NEMOTRON_RELU2_KERNEL=0``."""

from __future__ import annotations

import os

import torch
import triton
import triton.language as tl

_BLOCK = 1024


def nemotron_relu2_kernel_enabled() -> bool:
    return os.environ.get("HALO_NEMOTRON_RELU2_KERNEL", "1").strip().lower() not in ("0", "false", "no", "off")


@triton.jit(do_not_specialize=["n_elements"])
def _relu2_fwd_kernel(x_ptr, y_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    pos = tl.maximum(x, 0.0)
    y = pos * pos
    tl.store(y_ptr + offs, y.to(y_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["n_elements"])
def _relu2_bwd_kernel(x_ptr, dy_ptr, dx_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    dy = tl.load(dy_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    dx = tl.where(x > 0.0, 2.0 * x * dy, 0.0)
    tl.store(dx_ptr + offs, dx.to(dx_ptr.dtype.element_ty), mask=mask)


class _FusedReLU2(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        x_c = x.contiguous()
        y = torch.empty_like(x_c)
        n = x_c.numel()
        if n > 0:
            _relu2_fwd_kernel[(triton.cdiv(n, _BLOCK),)](x_c, y, n, BLOCK=_BLOCK, num_warps=4)
        ctx.save_for_backward(x_c)
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        (x_c,) = ctx.saved_tensors
        dy_c = dy.contiguous()
        dx = torch.empty_like(x_c)
        n = x_c.numel()
        if n > 0:
            _relu2_bwd_kernel[(triton.cdiv(n, _BLOCK),)](x_c, dy_c, dx, n, BLOCK=_BLOCK, num_warps=4)
        return dx


def fused_relu2(x: torch.Tensor) -> torch.Tensor | None:
    if not nemotron_relu2_kernel_enabled() or not x.is_cuda:
        return None
    return _FusedReLU2.apply(x)
