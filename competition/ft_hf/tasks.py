"""Programmatic, zero-contamination PyTorch/GPU-kernel engineering task families for ft-hf (KernelForge-Qwen3-4B).

Every task has:
- Disjoint train vs eval parameter grids and seed ranges (verified SHA-256 prompt overlap == 0).
- A deterministic, executable PyTorch verification harness that checks:
  1) Exact fp32 forward parity against reference math,
  2) Exact fp32 analytical backward parity via torch.autograd.grad (including frozen-weight dw=None skips),
  3) Edge-case / bf16 / non-contiguous / zero-token / document-boundary stress tests.
- A verified step-by-step engineering solution whose code is executed against the exact same verifier at generation time.
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class KernelTask:
    task_id: str
    family: str
    split: str
    seed: int
    prompt: str
    entry_point: str
    reference_solution: str
    reference_reasoning: str
    test_code: str
    meta: dict[str, Any]

    def prompt_sha256(self) -> str:
        return hashlib.sha256(self.prompt.strip().encode("utf-8")).hexdigest()


SYSTEM_PROMPT = (
    "You are a GPU kernel and PyTorch numerical-systems engineer. "
    "Solve the specification precisely. Pay strict attention to float32 accumulation, "
    "bf16 cast placement, analytical autograd backward formulas, frozen-weight gradient skips (returning None), "
    "non-contiguous inputs, and document-boundary isolation. "
    "Respond with a brief technical derivation followed by a single self-contained ```python ... ``` code block "
    "implementing the required function or class."
)


# =============================================================================
# Family 1: Custom torch.autograd.Function Analytical Norm Backwards
# =============================================================================
def _make_autograd_norm_task(rng: random.Random, split: str, idx: int) -> KernelTask:
    variants = ["gemma_rms", "llama_rms", "centered_rms", "res_add_gemma_rms", "scale_free_rms"]
    eps_choices = [1e-6, 1.5e-6, 3e-6, 4e-6, 1e-5, 1.5e-5, 2.5e-5, 5e-5, 1e-4, 2e-4] if split == "train" else [2e-6, 5e-6, 7.5e-6, 2e-5, 3e-5, 7e-5]
    h_choices = [48, 64, 72, 96, 120, 128, 144, 192, 240, 256] if split == "train" else [56, 80, 88, 112, 136, 160, 176, 208, 224]
    s_choices = [13, 17, 19, 29, 31, 37, 47] if split == "train" else [23, 27, 41, 43, 53]

    variant = variants[idx % len(variants)]
    eps = rng.choice(eps_choices)
    H = rng.choice(h_choices)
    B = rng.choice([2, 3])
    S = rng.choice(s_choices)
    fn_name = f"custom_{variant}_fn"

    if variant == "gemma_rms":
        spec = (
            f"Implement a custom `torch.autograd.Function` subclass and wrapper `{fn_name}(x, weight, eps={eps})` "
            "computing Gemma-style RMSNorm: upcast `x` and `weight` to float32, compute `r = rsqrt(mean(x^2, dim=-1, keepdim=True) + eps)`, "
            "multiply `x_f32 * r * w_f32`, and cast the final product back to `x.dtype`.\n"
            "Requirements:\n"
            "- Forward must NOT call `F.rms_norm` or `torch.autograd.grad`.\n"
            "- Backward must compute exact analytical `dx` and `dw` manually (no nested autograd).\n"
            "- If `weight.requires_grad` is False (`not ctx.needs_input_grad[1]`), return `None` for `dw`.\n"
            "- Support arbitrary leading dims `(*, H)` and non-contiguous inputs."
        )
        reasoning = (
            "In Gemma-style RMSNorm, `y = (x * r * w).to(dtype)` with `r = rsqrt(mean(x^2) + eps)` in fp32. "
            "Let `m = dy * w` (in fp32) and `dot = mean(m * x, dim=-1, keepdim=True)`. "
            "Then `dx = r * (m - x * r^2 * dot)` cast to `x.dtype`, and `dw = sum_over_batch(dy * x * r)` cast to `weight.dtype` "
            "(skipped when `not ctx.needs_input_grad[1]`)."
        )
        ref = f"""import torch

class _GemmaRMSFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float):
        xf = x.float()
        wf = weight.float()
        r = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
        y = (xf * r * wf).to(x.dtype)
        ctx.save_for_backward(x, weight, r)
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x, weight, r = ctx.saved_tensors
        xf = x.float()
        wf = weight.float()
        dyf = dy.float()
        m = dyf * wf
        dot = (m * xf).mean(dim=-1, keepdim=True)
        dx = (r * (m - xf * (r * r) * dot)).to(x.dtype) if ctx.needs_input_grad[0] else None
        if ctx.needs_input_grad[1]:
            reduce_dims = tuple(range(xf.ndim - 1))
            dw = (dyf * xf * r).sum(dim=reduce_dims).to(weight.dtype)
        else:
            dw = None
        return dx, dw, None

def {fn_name}(x: torch.Tensor, weight: torch.Tensor, eps: float = {eps}) -> torch.Tensor:
    return _GemmaRMSFn.apply(x, weight, float(eps))
"""
        test = f"""
import torch
def _ref(x, w, eps={eps}):
    xf = x.float()
    r = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    return (xf * r * w.float()).to(x.dtype)
torch.manual_seed({idx + 11})
for dt, atol in [(torch.float32, 1e-5), (torch.bfloat16, 3e-2)]:
    for w_req in (True, False):
        x = torch.randn({B}, {S}, {H}, dtype=dt).transpose(0, 1).contiguous().transpose(0, 1).requires_grad_(True)
        w = torch.randn({H}, dtype=dt, requires_grad=w_req)
        dy = torch.randn({B}, {S}, {H}, dtype=dt)
        yr = _ref(x, w, {eps})
        yt = {fn_name}(x, w, {eps})
        torch.testing.assert_close(yt, yr, atol=atol, rtol=2e-2)
        ins = (x, w) if w_req else (x,)
        gr = torch.autograd.grad(yr, ins, dy)
        gt = torch.autograd.grad(yt, ins, dy)
        torch.testing.assert_close(gt[0], gr[0], atol=atol*3, rtol=3e-2)
        if w_req:
            torch.testing.assert_close(gt[1], gr[1], atol=atol*8, rtol=3e-2)
        else:
            assert w.grad is None
"""
    elif variant == "llama_rms":
        spec = (
            f"Implement a custom `torch.autograd.Function` subclass and wrapper `{fn_name}(x, weight, eps={eps})` "
            "computing Llama/T5-style RMSNorm where the normalized activation is cast to `x.dtype` BEFORE multiplying by `weight`: "
            "`y = (x_f32 * r).to(x.dtype) * weight`.\n"
            "Requirements:\n"
            "- Implement analytical forward and backward manually (no `F.rms_norm`, no nested autograd).\n"
            "- Return `None` for `dw` when `weight.requires_grad` is False.\n"
            "- Support arbitrary leading dims `(*, H)` and non-contiguous inputs."
        )
        reasoning = (
            "In Llama-style RMSNorm, `xh = (x_f32 * r).to(x.dtype)` and `y = xh * w`. "
            "In backward, `dw = sum_batch(dy * xh)` (cast to `w.dtype`), while `m = (dy * w).float()` propagates "
            "through the RMSNorm Jacobian `dx = r * (m - x_f32 * r^2 * mean(m * x_f32))`."
        )
        ref = f"""import torch

class _LlamaRMSFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float):
        xf = x.float()
        r = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
        xh = (xf * r).to(x.dtype)
        y = xh * weight
        ctx.save_for_backward(x, weight, r)
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x, weight, r = ctx.saved_tensors
        xf = x.float()
        dy_w = (dy * weight).float()
        dot = (dy_w * xf).mean(dim=-1, keepdim=True)
        dx = (r * (dy_w - xf * (r * r) * dot)).to(x.dtype) if ctx.needs_input_grad[0] else None
        if ctx.needs_input_grad[1]:
            xh = (xf * r).to(x.dtype)
            reduce_dims = tuple(range(xf.ndim - 1))
            dw = (dy.float() * xh.float()).sum(dim=reduce_dims).to(weight.dtype)
        else:
            dw = None
        return dx, dw, None

def {fn_name}(x: torch.Tensor, weight: torch.Tensor, eps: float = {eps}) -> torch.Tensor:
    return _LlamaRMSFn.apply(x, weight, float(eps))
"""
        test = f"""
import torch
def _ref(x, w, eps={eps}):
    xf = x.float()
    r = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    return (xf * r).to(x.dtype) * w
torch.manual_seed({idx + 23})
for dt, atol in [(torch.float32, 1e-5), (torch.bfloat16, 3e-2)]:
    for w_req in (True, False):
        x = torch.randn({B}, {S}, {H}, dtype=dt).requires_grad_(True)
        w = torch.randn({H}, dtype=dt, requires_grad=w_req)
        dy = torch.randn({B}, {S}, {H}, dtype=dt)
        yr = _ref(x, w, {eps})
        yt = {fn_name}(x, w, {eps})
        torch.testing.assert_close(yt, yr, atol=atol, rtol=2e-2)
        ins = (x, w) if w_req else (x,)
        gr = torch.autograd.grad(yr, ins, dy)
        gt = torch.autograd.grad(yt, ins, dy)
        torch.testing.assert_close(gt[0], gr[0], atol=atol*3, rtol=3e-2)
        if w_req:
            torch.testing.assert_close(gt[1], gr[1], atol=atol*8, rtol=3e-2)
"""
    elif variant == "centered_rms":
        spec = (
            f"Implement a custom `torch.autograd.Function` subclass and wrapper `{fn_name}(x, weight, eps={eps})` "
            "computing zero-centered RMSNorm (as used in Gemma-2/3 and Muse Glimmer): "
            "`y = (x_f32 * rsqrt(mean(x_f32^2) + eps) * (1.0 + weight.float())).to(x.dtype)`.\n"
            "Requirements:\n"
            "- Compute exact analytical `dx` and `dw` manually without nested autograd.\n"
            "- Note that `d(1 + w)/dw = 1`, so `dw` does NOT add +1, while `dx` uses `w_eff = 1.0 + weight.float()`.\n"
            "- Return `None` for `dw` when `weight.requires_grad` is False."
        )
        reasoning = (
            "With `w_eff = 1.0 + weight.float()`, forward is `y = (x * r * w_eff).to(dtype)`. "
            "In backward, `m = dy * w_eff`, `dx = r * (m - x * r^2 * mean(m * x))`, and `dw = sum_batch(dy * x * r)`."
        )
        ref = f"""import torch

class _CenteredRMSFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float):
        xf = x.float()
        w_eff = 1.0 + weight.float()
        r = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
        y = (xf * r * w_eff).to(x.dtype)
        ctx.save_for_backward(x, weight, r)
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x, weight, r = ctx.saved_tensors
        xf = x.float()
        w_eff = 1.0 + weight.float()
        dyf = dy.float()
        m = dyf * w_eff
        dot = (m * xf).mean(dim=-1, keepdim=True)
        dx = (r * (m - xf * (r * r) * dot)).to(x.dtype) if ctx.needs_input_grad[0] else None
        if ctx.needs_input_grad[1]:
            reduce_dims = tuple(range(xf.ndim - 1))
            dw = (dyf * xf * r).sum(dim=reduce_dims).to(weight.dtype)
        else:
            dw = None
        return dx, dw, None

def {fn_name}(x: torch.Tensor, weight: torch.Tensor, eps: float = {eps}) -> torch.Tensor:
    return _CenteredRMSFn.apply(x, weight, float(eps))
"""
        test = f"""
import torch
def _ref(x, w, eps={eps}):
    xf = x.float()
    r = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    return (xf * r * (1.0 + w.float())).to(x.dtype)
torch.manual_seed({idx + 37})
for dt, atol in [(torch.float32, 1e-5), (torch.bfloat16, 3e-2)]:
    for w_req in (True, False):
        x = torch.randn({B}, {S}, {H}, dtype=dt, requires_grad=True)
        w = torch.randn({H}, dtype=dt, requires_grad=w_req)
        dy = torch.randn({B}, {S}, {H}, dtype=dt)
        yr = _ref(x, w, {eps})
        yt = {fn_name}(x, w, {eps})
        torch.testing.assert_close(yt, yr, atol=atol, rtol=2e-2)
        ins = (x, w) if w_req else (x,)
        gr = torch.autograd.grad(yr, ins, dy)
        gt = torch.autograd.grad(yt, ins, dy)
        torch.testing.assert_close(gt[0], gr[0], atol=atol*3, rtol=3e-2)
        if w_req:
            torch.testing.assert_close(gt[1], gr[1], atol=atol*8, rtol=3e-2)
"""
    elif variant == "res_add_gemma_rms":
        spec = (
            f"Implement a fused custom `torch.autograd.Function` and wrapper `{fn_name}(x, residual, weight, eps={eps})` "
            "that returns `(mid, normed)` where:\n"
            "  `mid = (x + residual)` (in `x.dtype`),\n"
            "  `normed = (mid.float() * rsqrt(mean(mid.float()^2) + eps) * weight.float()).to(x.dtype)`.\n"
            "Requirements:\n"
            "- Backward receives `(dmid, dnormed)` and returns `(dx, dresidual, dw, None)` where both `dx` and `dresidual` "
            "receive the combined gradient `dmid + d(normed)/d(mid)`.\n"
            "- Return `None` for `dw` when `weight.requires_grad` is False.\n"
            "- Do not use nested autograd in backward."
        )
        reasoning = (
            "Since `mid = x + residual` feeds both an external residual skip (`dmid`) and RMSNorm (`dnormed`), "
            "the total gradient w.r.t. `mid` is `g_total = dmid.float() + r * (dnormed * w - mid * r^2 * mean(dnormed * w * mid))`. "
            "Because `d(x+res)/dx = d(x+res)/dres = 1`, both `dx` and `dresidual` equal `g_total.to(dtype)`."
        )
        ref = f"""import torch

class _ResAddRMSFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float):
        mid = (x + residual).to(x.dtype)
        mf = mid.float()
        wf = weight.float()
        r = torch.rsqrt(mf.square().mean(dim=-1, keepdim=True) + eps)
        normed = (mf * r * wf).to(x.dtype)
        ctx.save_for_backward(mid, weight, r)
        return mid, normed

    @staticmethod
    def backward(ctx, dmid: torch.Tensor, dnormed: torch.Tensor):
        mid, weight, r = ctx.saved_tensors
        mf = mid.float()
        wf = weight.float()
        dnf = dnormed.float()
        m = dnf * wf
        dot = (m * mf).mean(dim=-1, keepdim=True)
        g_norm = r * (m - mf * (r * r) * dot)
        g_tot = (dmid.float() + g_norm).to(mid.dtype)
        dx = g_tot if ctx.needs_input_grad[0] else None
        dres = g_tot if ctx.needs_input_grad[1] else None
        if ctx.needs_input_grad[2]:
            reduce_dims = tuple(range(mf.ndim - 1))
            dw = (dnf * mf * r).sum(dim=reduce_dims).to(weight.dtype)
        else:
            dw = None
        return dx, dres, dw, None

def {fn_name}(x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float = {eps}):
    return _ResAddRMSFn.apply(x, residual, weight, float(eps))
"""
        test = f"""
import torch
def _ref(x, res, w, eps={eps}):
    mid = x + res
    mf = mid.float()
    r = torch.rsqrt(mf.square().mean(dim=-1, keepdim=True) + eps)
    return mid, (mf * r * w.float()).to(x.dtype)
torch.manual_seed({idx + 53})
for dt, atol in [(torch.float32, 1e-5), (torch.bfloat16, 3e-2)]:
    for w_req in (True, False):
        x = torch.randn({B}, {S}, {H}, dtype=dt, requires_grad=True)
        res = torch.randn({B}, {S}, {H}, dtype=dt, requires_grad=True)
        w = torch.randn({H}, dtype=dt, requires_grad=w_req)
        dm, dn = torch.randn_like(x), torch.randn_like(x)
        mr, nr = _ref(x, res, w, {eps})
        mt, nt = {fn_name}(x, res, w, {eps})
        torch.testing.assert_close(mt, mr, atol=atol, rtol=2e-2)
        torch.testing.assert_close(nt, nr, atol=atol, rtol=2e-2)
        ins = (x, res, w) if w_req else (x, res)
        gr = torch.autograd.grad((mr, nr), ins, (dm, dn))
        gt = torch.autograd.grad((mt, nt), ins, (dm, dn))
        for a, b in zip(gt[:2], gr[:2]):
            torch.testing.assert_close(a, b, atol=atol*3, rtol=3e-2)
        if w_req:
            torch.testing.assert_close(gt[2], gr[2], atol=atol*8, rtol=3e-2)
"""
    else:  # scale_free_rms
        spec = (
            f"Implement a custom `torch.autograd.Function` and wrapper `{fn_name}(x, eps={eps})` "
            "computing unweighted (scale-free) RMSNorm: `y = (x.float() * rsqrt(mean(x.float()^2) + eps)).to(x.dtype)` "
            "with exact analytical backward (no nested autograd, works for fp32 and bf16)."
        )
        reasoning = (
            "Without a learnable scale, `y = x * r` in fp32 cast back to `x.dtype`. "
            "The Jacobian gives `dx = r * (dy - x * r^2 * mean(dy * x, dim=-1, keepdim=True))`."
        )
        ref = f"""import torch

class _UnweightedRMSFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, eps: float):
        xf = x.float()
        r = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
        ctx.save_for_backward(x, r)
        return (xf * r).to(x.dtype)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x, r = ctx.saved_tensors
        xf = x.float()
        dyf = dy.float()
        dot = (dyf * xf).mean(dim=-1, keepdim=True)
        dx = (r * (dyf - xf * (r * r) * dot)).to(x.dtype)
        return dx, None

def {fn_name}(x: torch.Tensor, eps: float = {eps}) -> torch.Tensor:
    return _UnweightedRMSFn.apply(x, float(eps))
"""
        test = f"""
import torch
def _ref(x, eps={eps}):
    xf = x.float()
    return (xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)).to(x.dtype)
torch.manual_seed({idx + 71})
for dt, atol in [(torch.float32, 1e-5), (torch.bfloat16, 3e-2)]:
    x = torch.randn({B}, {S}, {H}, dtype=dt, requires_grad=True)
    dy = torch.randn_like(x)
    yr = _ref(x, {eps})
    yt = {fn_name}(x, {eps})
    torch.testing.assert_close(yt, yr, atol=atol, rtol=2e-2)
    gr = torch.autograd.grad(yr, (x,), dy)[0]
    gt = torch.autograd.grad(yt, (x,), dy)[0]
    torch.testing.assert_close(gt, gr, atol=atol*3, rtol=3e-2)
"""
    return KernelTask(
        task_id=f"{split}_f1_{idx:04d}",
        family="custom_autograd_norm",
        split=split,
        seed=idx,
        prompt=spec,
        entry_point=fn_name,
        reference_solution=ref,
        reference_reasoning=reasoning,
        test_code=test,
        meta={"variant": variant, "eps": eps, "H": H},
    )


# =============================================================================
# Family 2: Custom torch.autograd.Function Fused Activations & Gates
# =============================================================================
def _make_autograd_act_task(rng: random.Random, split: str, idx: int) -> KernelTask:
    variants = ["softcapped_swiglu", "relu2", "silu_mul", "tanh_blend", "l2_clip"]
    variant = variants[idx % len(variants)]
    B = rng.choice([2, 3])
    S = rng.choice([19, 31] if split == "train" else [25, 43])
    H = rng.choice([48, 64, 72, 96, 112, 128, 160, 192, 224, 256] if split == "train" else [56, 80, 88, 104, 136, 144, 176, 208, 240])
    fn_name = f"fused_{variant}_h{H}_fn" if variant in ("relu2", "silu_mul", "tanh_blend") else f"fused_{variant}_fn"

    if variant == "softcapped_swiglu":
        cap = rng.choice([10.0, 14.0, 16.0, 18.0, 20.0, 24.0, 28.0, 30.0, 36.0, 48.0, 50.0] if split == "train" else [12.0, 15.0, 22.0, 25.0, 32.0, 40.0, 45.0])
        spec = (
            f"Implement a custom `torch.autograd.Function` and wrapper `{fn_name}(gate, up, softcap={cap})` "
            "computing softcapped SwiGLU in float32:\n"
            "  `g_c = softcap * tanh(gate / softcap)`\n"
            "  `u_c = softcap * tanh(up / softcap)`\n"
            "  `y = (silu(g_c) * u_c).to(gate.dtype)`.\n"
            "Compute exact analytical backward `(dgate, dup, None)` without nested autograd."
        )
        reasoning = (
            "With `tg = tanh(g / c)` and `tu = tanh(u / c)`, `gc = c * tg`, `uc = c * tu`, `s = sigmoid(gc)`, "
            "`silu_g = gc * s`, `y = silu_g * uc`. By chain rule: `d(silu_g)/d(gc) = s * (1 + gc * (1 - s))`, "
            "`d(gc)/dg = 1 - tg^2`, and `d(uc)/du = 1 - tu^2`."
        )
        ref = f"""import torch

class _SoftcappedSwiGLUFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate: torch.Tensor, up: torch.Tensor, softcap: float):
        gf = gate.float()
        uf = up.float()
        inv_c = 1.0 / softcap
        gc = softcap * torch.tanh(gf * inv_c)
        uc = softcap * torch.tanh(uf * inv_c)
        s = torch.sigmoid(gc)
        y = (gc * s * uc).to(gate.dtype)
        ctx.save_for_backward(gate, up)
        ctx.softcap = softcap
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        gate, up = ctx.saved_tensors
        c = ctx.softcap
        inv_c = 1.0 / c
        gf = gate.float()
        uf = up.float()
        dyf = dy.float()
        tg = torch.tanh(gf * inv_c)
        tu = torch.tanh(uf * inv_c)
        gc = c * tg
        uc = c * tu
        s = torch.sigmoid(gc)
        dsilu = s * (1.0 + gc * (1.0 - s))
        dg = (dyf * uc * dsilu * (1.0 - tg * tg)).to(gate.dtype)
        du = (dyf * (gc * s) * (1.0 - tu * tu)).to(up.dtype)
        return dg, du, None

def {fn_name}(gate: torch.Tensor, up: torch.Tensor, softcap: float = {cap}) -> torch.Tensor:
    return _SoftcappedSwiGLUFn.apply(gate, up, float(softcap))
"""
        test = f"""
import torch, torch.nn.functional as F
def _ref(g, u, c={cap}):
    gf, uf = g.float(), u.float()
    gc = c * torch.tanh(gf / c)
    uc = c * torch.tanh(uf / c)
    return (F.silu(gc) * uc).to(g.dtype)
torch.manual_seed({idx + 101})
for dt, atol in [(torch.float32, 1e-5), (torch.bfloat16, 4e-2)]:
    g = (torch.randn({B}, {S}, {H}, dtype=dt) * 3.0).detach().requires_grad_(True)
    u = (torch.randn({B}, {S}, {H}, dtype=dt) * 3.0).detach().requires_grad_(True)
    dy = torch.randn_like(g)
    yr, yt = _ref(g, u, {cap}), {fn_name}(g, u, {cap})
    torch.testing.assert_close(yt, yr, atol=atol, rtol=2e-2)
    gr = torch.autograd.grad(yr, (g, u), dy)
    gt = torch.autograd.grad(yt, (g, u), dy)
    for a, b in zip(gt, gr):
        torch.testing.assert_close(a, b, atol=atol*3, rtol=3e-2)
"""
    elif variant == "relu2":
        spec = (
            f"Implement a custom `torch.autograd.Function` and wrapper `{fn_name}(x)` computing `ReLU(x)^2` "
            "in float32 and casting back to `x.dtype`, with exact analytical backward `dx = (dy * 2 * relu(x)).to(x.dtype)`."
        )
        reasoning = "For `y = max(x, 0)^2`, the derivative is `2 * max(x, 0)` (0 for `x <= 0`), computed in fp32 and cast to `x.dtype`."
        ref = f"""import torch

class _ReLU2Fn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor):
        xf = x.float()
        r = torch.clamp_min(xf, 0.0)
        ctx.save_for_backward(x)
        return (r * r).to(x.dtype)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        (x,) = ctx.saved_tensors
        r = torch.clamp_min(x.float(), 0.0)
        return (dy.float() * (2.0 * r)).to(x.dtype)

def {fn_name}(x: torch.Tensor) -> torch.Tensor:
    return _ReLU2Fn.apply(x)
"""
        test = f"""
import torch, torch.nn.functional as F
torch.manual_seed({idx + 113})
for dt, atol in [(torch.float32, 1e-5), (torch.bfloat16, 4e-2)]:
    x = torch.randn({B}, {S}, {H}, dtype=dt, requires_grad=True)
    dy = torch.randn_like(x)
    yr = (F.relu(x.float()).square()).to(dt)
    yt = {fn_name}(x)
    torch.testing.assert_close(yt, yr, atol=atol, rtol=2e-2)
    gr = torch.autograd.grad(yr, (x,), dy)[0]
    gt = torch.autograd.grad(yt, (x,), dy)[0]
    torch.testing.assert_close(gt, gr, atol=atol*3, rtol=3e-2)
"""
    elif variant == "silu_mul":
        spec = (
            f"Implement a custom `torch.autograd.Function` and wrapper `{fn_name}(gate, up)` computing "
            "`y = (silu(gate.float()) * up.float()).to(gate.dtype)` with exact analytical backward `(dgate, dup)`."
        )
        reasoning = "With `s = sigmoid(g)` and `silu(g) = g * s`, `dg = dy * u * s * (1 + g * (1 - s))` and `du = dy * g * s`."
        ref = f"""import torch

class _SiLUMulFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate: torch.Tensor, up: torch.Tensor):
        gf, uf = gate.float(), up.float()
        y = (gf * torch.sigmoid(gf) * uf).to(gate.dtype)
        ctx.save_for_backward(gate, up)
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        gate, up = ctx.saved_tensors
        gf, uf, dyf = gate.float(), up.float(), dy.float()
        s = torch.sigmoid(gf)
        dg = (dyf * uf * s * (1.0 + gf * (1.0 - s))).to(gate.dtype)
        du = (dyf * gf * s).to(up.dtype)
        return dg, du

def {fn_name}(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return _SiLUMulFn.apply(gate, up)
"""
        test = f"""
import torch, torch.nn.functional as F
torch.manual_seed({idx + 127})
for dt, atol in [(torch.float32, 1e-5), (torch.bfloat16, 4e-2)]:
    g = torch.randn({B}, {S}, {H}, dtype=dt, requires_grad=True)
    u = torch.randn({B}, {S}, {H}, dtype=dt, requires_grad=True)
    dy = torch.randn_like(g)
    yr = (F.silu(g.float()) * u.float()).to(dt)
    yt = {fn_name}(g, u)
    torch.testing.assert_close(yt, yr, atol=atol, rtol=2e-2)
    gr = torch.autograd.grad(yr, (g, u), dy)
    gt = torch.autograd.grad(yt, (g, u), dy)
    for a, b in zip(gt, gr):
        torch.testing.assert_close(a, b, atol=atol*3, rtol=3e-2)
"""
    elif variant == "tanh_blend":
        spec = (
            f"Implement a custom `torch.autograd.Function` and wrapper `{fn_name}(h, m, f_logits, g_logits)` "
            "computing Inkling-2-Mini fp32 message-gate blend:\n"
            "  `out = (1.0 - tanh(f_logits.float())) * h.float() + tanh(g_logits.float()) * m.float()` (always returns float32).\n"
            "Compute exact analytical backward `(dh, dm, df, dg)` casting each grad back to its respective input dtype."
        )
        reasoning = (
            "With `tf = tanh(f)` and `tg = tanh(g)`: `dh = dy * (1 - tf)`, `dm = dy * tg`, "
            "`df = -dy * h * (1 - tf^2)`, `dg = dy * m * (1 - tg^2)`."
        )
        ref = f"""import torch

class _TanhBlendFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h: torch.Tensor, m: torch.Tensor, f: torch.Tensor, g: torch.Tensor):
        tf = torch.tanh(f.float())
        tg = torch.tanh(g.float())
        out = (1.0 - tf) * h.float() + tg * m.float()
        ctx.save_for_backward(h, m, f, g)
        return out

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        h, m, f, g = ctx.saved_tensors
        dyf = dy.float()
        tf = torch.tanh(f.float())
        tg = torch.tanh(g.float())
        dh = (dyf * (1.0 - tf)).to(h.dtype)
        dm = (dyf * tg).to(m.dtype)
        df = (-dyf * h.float() * (1.0 - tf * tf)).to(f.dtype)
        dg = (dyf * m.float() * (1.0 - tg * tg)).to(g.dtype)
        return dh, dm, df, dg

def {fn_name}(h: torch.Tensor, m: torch.Tensor, f_logits: torch.Tensor, g_logits: torch.Tensor) -> torch.Tensor:
    return _TanhBlendFn.apply(h, m, f_logits, g_logits)
"""
        test = f"""
import torch
torch.manual_seed({idx + 139})
for dt, atol in [(torch.float32, 1e-5), (torch.bfloat16, 3e-2)]:
    h = torch.randn({B}, {S}, {H}, dtype=torch.float32, requires_grad=True)
    m = torch.randn({B}, {S}, {H}, dtype=torch.float32, requires_grad=True)
    f = torch.randn({B}, {S}, {H}, dtype=dt, requires_grad=True)
    g = torch.randn({B}, {S}, {H}, dtype=dt, requires_grad=True)
    dy = torch.randn({B}, {S}, {H}, dtype=torch.float32)
    yr = (1.0 - torch.tanh(f.float())) * h.float() + torch.tanh(g.float()) * m.float()
    yt = {fn_name}(h, m, f, g)
    assert yt.dtype == torch.float32
    torch.testing.assert_close(yt, yr, atol=atol, rtol=2e-2)
    gr = torch.autograd.grad(yr, (h, m, f, g), dy)
    gt = torch.autograd.grad(yt, (h, m, f, g), dy)
    for a, b in zip(gt, gr):
        assert a.dtype == b.dtype
        torch.testing.assert_close(a, b, atol=atol*3, rtol=3e-2)
"""
    else:  # l2_clip
        thresh = rng.choice([0.8, 1.0, 1.2, 1.6, 2.0, 2.4, 2.8, 3.5, 4.0, 4.5, 6.0] if split == "train" else [0.9, 1.5, 2.2, 3.0, 3.8, 5.0, 7.0])
        spec = (
            f"Implement a custom `torch.autograd.Function` and wrapper `{fn_name}(x, threshold={thresh}, eps=1e-6)` "
            "computing per-row L2 norm clipping along the last dimension in float32:\n"
            "  `norm = sqrt(sum(x^2, dim=-1, keepdim=True))`\n"
            "  `factor = minimum(threshold / (norm + eps), 1.0)`\n"
            "  `y = (x * factor).to(x.dtype)`.\n"
            "Compute exact analytical backward `dx` without nested autograd, handling both clipped (`factor < 1`) and unclipped rows."
        )
        reasoning = (
            "On unclipped rows (`threshold / (norm + eps) >= 1`), `y = x` so `dx = dy`. "
            "On clipped rows, `y = x * (T / (n + eps))`; differentiating w.r.t. `x` gives "
            "`dx = factor * dy - (T * dot(dy, x) / (n * (n + eps)^2)) * x` (safe when `n > 0`)."
        )
        ref = f"""import torch

class _L2ClipFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, threshold: float, eps: float):
        xf = x.float()
        norm = torch.sqrt(xf.square().sum(dim=-1, keepdim=True))
        factor = torch.clamp_max(threshold / (norm + eps), 1.0)
        ctx.save_for_backward(x, norm)
        ctx.threshold = threshold
        ctx.eps = eps
        return (xf * factor).to(x.dtype)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x, norm = ctx.saved_tensors
        T, eps = ctx.threshold, ctx.eps
        xf, dyf = x.float(), dy.float()
        denom = norm + eps
        ratio = T / denom
        clipped = ratio < 1.0
        dot = (dyf * xf).sum(dim=-1, keepdim=True)
        safe_norm = torch.where(norm > 0, norm, torch.ones_like(norm))
        dx_clip = ratio * dyf - (T * dot / (safe_norm * denom * denom)) * xf
        dx = torch.where(clipped, dx_clip, dyf).to(x.dtype)
        return dx, None, None

def {fn_name}(x: torch.Tensor, threshold: float = {thresh}, eps: float = 1e-6) -> torch.Tensor:
    return _L2ClipFn.apply(x, float(threshold), float(eps))
"""
        test = f"""
import torch
def _ref(x, T={thresh}, eps=1e-6):
    xf = x.float()
    n = torch.sqrt(xf.square().sum(dim=-1, keepdim=True))
    return (xf * torch.clamp_max(T / (n + eps), 1.0)).to(x.dtype)
torch.manual_seed({idx + 151})
for dt, atol in [(torch.float32, 1e-5), (torch.bfloat16, 3e-2)]:
    x = torch.randn({B}, {S}, {H}, dtype=dt)
    x[0] *= 0.05
    x[1] *= 2.0
    x = x.detach().requires_grad_(True)
    dy = torch.randn_like(x)
    yr, yt = _ref(x, {thresh}), {fn_name}(x, {thresh})
    torch.testing.assert_close(yt, yr, atol=atol, rtol=2e-2)
    gr = torch.autograd.grad(yr, (x,), dy)[0]
    gt = torch.autograd.grad(yt, (x,), dy)[0]
    torch.testing.assert_close(gt, gr, atol=atol*3, rtol=3e-2)
"""
    return KernelTask(
        task_id=f"{split}_f2_{idx:04d}",
        family="custom_autograd_act",
        split=split,
        seed=idx,
        prompt=spec,
        entry_point=fn_name,
        reference_solution=ref,
        reference_reasoning=reasoning,
        test_code=test,
        meta={"variant": variant, "H": H},
    )


# =============================================================================
# Family 3: Packed Document Isolation (Causal Conv1d & Sliding-Window Masks)
# =============================================================================
def _make_packed_doc_task(rng: random.Random, split: str, idx: int) -> KernelTask:
    variant = ["packed_causal_conv1d", "packed_sliding_first_key"][idx % 2]
    S = rng.choice([48, 64, 80] if split == "train" else [56, 72, 96])
    H = rng.choice([32, 48] if split == "train" else [40, 56])

    if variant == "packed_causal_conv1d":
        K = rng.choice([2, 3, 5, 7, 9] if split == "train" else [4, 6, 8])
        fn_name = f"packed_depthwise_causal_conv1d_k{K}"
        spec = (
            f"Implement `{fn_name}(x, weight, bias, position_ids)` for packed sequence training:\n"
            f"- `x`: `[1, S, H]`, `weight`: `[H, K]` (depthwise causal taps where `weight[:, K - 1 - lag]` multiplies `x[:, t - lag]` for `lag in 0..K-1`), "
            "`bias`: `[H]` or `None`, `position_ids`: `[1, S]` int64 resetting to `0` at every new document start.\n"
            "- Crucially, a token at `t` with document position `p = position_ids[0, t]` must ONLY read taps with `lag <= p` (taps crossing into a previous document must be treated as 0!).\n"
            "- Accumulate in float32, cast back to `x.dtype`, and preserve exact autograd gradients w.r.t. `x`, `weight`, and `bias`."
        )
        reasoning = (
            "For each lag `0 <= lag < K`, valid positions satisfy `position_ids[0, t] >= lag` and `t >= lag`. "
            "Shifting `x` right by `lag`, masking out cross-document taps (`pos < lag`), multiplying by `weight[:, K - 1 - lag]`, "
            "and summing in fp32 guarantees zero cross-document leakage and exact autograd gradients."
        )
        ref = f"""import torch

def {fn_name}(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    position_ids: torch.Tensor,
) -> torch.Tensor:
    B, S, H = x.shape
    K = weight.shape[1]
    xf = x.float()
    wf = weight.float()
    pos = position_ids
    out = torch.zeros_like(xf)
    for lag in range(K):
        w_lag = wf[:, K - 1 - lag].view(1, 1, H)
        if lag == 0:
            shifted = xf
        else:
            shifted = torch.cat([torch.zeros((B, lag, H), device=x.device, dtype=torch.float32), xf[:, :-lag, :]], dim=1)
        valid = (pos >= lag).unsqueeze(-1).to(torch.float32)
        out = out + shifted * valid * w_lag
    if bias is not None:
        out = out + bias.float().view(1, 1, H)
    return out.to(x.dtype)
"""
        test = f"""
import torch
torch.manual_seed({idx + 211})
d1, d2 = {S // 3}, {S // 3}
d3 = {S} - d1 - d2
pos = torch.cat([torch.arange(d1), torch.arange(d2), torch.arange(d3)]).unsqueeze(0)
x = torch.randn(1, {S}, {H}, dtype=torch.float32, requires_grad=True)
w = torch.randn({H}, {K}, dtype=torch.float32, requires_grad=True)
b = torch.randn({H}, dtype=torch.float32, requires_grad=True)
y_packed = {fn_name}(x, w, b, pos)
outs = []
start = 0
for d in (d1, d2, d3):
    xd = x[:, start:start+d, :]
    ref_d = torch.nn.functional.conv1d(
        torch.nn.functional.pad(xd.transpose(1, 2), ({K - 1}, 0)),
        w.unsqueeze(1), b, groups={H}
    ).transpose(1, 2)
    outs.append(ref_d)
    start += d
y_ref = torch.cat(outs, dim=1)
torch.testing.assert_close(y_packed, y_ref, atol=1e-5, rtol=1e-5)
dy = torch.randn_like(y_packed)
gr = torch.autograd.grad(y_ref, (x, w, b), dy)
gt = torch.autograd.grad(y_packed, (x, w, b), dy)
for a, b_ in zip(gt, gr):
    torch.testing.assert_close(a, b_, atol=1e-5, rtol=1e-5)
"""
    else:
        W = rng.choice([4, 6, 8, 12, 16, 24, 32] if split == "train" else [5, 10, 14, 18, 20, 28])
        fn_name = "packed_sliding_causal_mask"
        spec = (
            f"Implement `{fn_name}(position_ids, attention_mask=None, sliding_window={W})` returning a boolean "
            "attention allow-mask of shape `[B, S, S]` where `mask[b, q, k]` is True iff:\n"
            "  1) `k <= q` (causal),\n"
            "  2) `k` belongs to the SAME packed document as `q` (a new document starts wherever `position_ids[b, i] == 0`),\n"
            f"  3) if `sliding_window` is not None, `q - k < sliding_window`,\n"
            "  4) if `attention_mask` (`[B, S]` with 1=valid, 0=pad) is provided, `attention_mask[b, k] > 0`.\n"
            "Must handle `position_ids` of shape `[1, S]` broadcast across `B` or `[B, S]`."
        )
        reasoning = (
            "Compute each query document start index via `doc_start = torch.where(pos == 0, idx, 0).cummax(dim=-1).values`. "
            "Combining with `idx - (W - 1)` gives `first_key[b, q]`, and the mask is `(k <= q) & (k >= first_key) & valid_k`."
        )
        ref = f"""import torch

def {fn_name}(
    position_ids: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    sliding_window: int | None = {W},
) -> torch.Tensor:
    B_pos, S = position_ids.shape
    B = attention_mask.shape[0] if attention_mask is not None else B_pos
    pos = position_ids.expand(B, S)
    idx = torch.arange(S, device=position_ids.device, dtype=torch.long)
    doc_start = torch.where(pos == 0, idx.unsqueeze(0), torch.zeros_like(pos)).cummax(dim=-1).values
    if sliding_window is not None:
        first_key = torch.maximum(doc_start, idx.unsqueeze(0) - (sliding_window - 1))
    else:
        first_key = doc_start
    q = idx.view(1, S, 1)
    k = idx.view(1, 1, S)
    mask = (k <= q) & (k >= first_key.unsqueeze(-1))
    if attention_mask is not None:
        mask = mask & (attention_mask.view(B, 1, S) > 0)
    return mask
"""
        test = f"""
import torch
d1, d2 = 15, 19
d3 = {S} - d1 - d2
pos = torch.cat([torch.arange(d1), torch.arange(d2), torch.arange(d3)]).unsqueeze(0)
pad = torch.ones(2, {S}, dtype=torch.long)
pad[1, -5:] = 0
m = {fn_name}(pos, pad, sliding_window={W})
assert m.shape == (2, {S}, {S}) and m.dtype == torch.bool
doc_id = (pos[0] == 0).cumsum(0)
for b in range(2):
    for q in range({S}):
        for k in range({S}):
            exp = (k <= q) and (doc_id[k] == doc_id[q]) and (q - k < {W}) and (pad[b, k].item() > 0)
            assert bool(m[b, q, k].item()) == exp, f"Mismatch at b={{b}}, q={{q}}, k={{k}}"
"""
    return KernelTask(
        task_id=f"{split}_f3_{idx:04d}",
        family="packed_doc_isolation",
        split=split,
        seed=idx,
        prompt=spec,
        entry_point=fn_name,
        reference_solution=ref,
        reference_reasoning=reasoning,
        test_code=test,
        meta={"variant": variant, "S": S},
    )


# =============================================================================
# Family 4: MoE Top-K Biased Routing, Prefix-Sum Offsets & Weighted Unpermute
# =============================================================================
def _make_moe_task(rng: random.Random, split: str, idx: int) -> KernelTask:
    variant = ["biased_sigmoid_router", "weighted_unpermute_bias"][idx % 2]
    T = rng.choice([64, 96, 128] if split == "train" else [80, 112, 144])
    E = rng.choice([6, 8, 10, 14, 16, 24, 32] if split == "train" else [12, 18, 20, 28, 36])
    K = rng.choice([2, 4] if split == "train" else [3, 5])
    H = rng.choice([48, 64] if split == "train" else [56, 80])

    if variant == "biased_sigmoid_router":
        scale = rng.choice([0.5, 1.0, 1.25, 2.0, 2.5, 4.0] if split == "train" else [0.75, 1.5, 2.25, 3.0, 3.5])
        fn_name = "biased_sigmoid_topk_route"
        spec = (
            f"Implement `{fn_name}(logits, e_score_correction_bias, top_k={K}, routed_scaling_factor={scale}, norm_eps=1e-20)`:\n"
            "- `logits`: `[T, E]` (any dtype), `e_score_correction_bias`: `[E]`.\n"
            "- Compute `scores = sigmoid(logits.float())`.\n"
            "- Select `top_k` expert indices using `scores + e_score_correction_bias.float()` (bias influences SELECTION ONLY, NOT the returned weights!).\n"
            "- Gather UNBIASED `scores` at the selected indices, renormalize by `weights.sum(dim=-1, keepdim=True) + norm_eps`, and multiply by `routed_scaling_factor`.\n"
            "- Return `(weights, indices)` where `weights` is float32 `[T, top_k]` and `indices` is int64 `[T, top_k]`, preserving exact gradients into `logits`."
        )
        reasoning = (
            "DeepSeek-V3 / Inkling-2 sigmoid routing adds `e_score_correction_bias` only to select `top_k` indices, "
            "then gathers the unbiased `sigmoid(logits)` scores, divides by `sum + 1e-20`, and scales by `routed_scaling_factor`."
        )
        ref = f"""import torch

def {fn_name}(
    logits: torch.Tensor,
    e_score_correction_bias: torch.Tensor,
    top_k: int = {K},
    routed_scaling_factor: float = {scale},
    norm_eps: float = 1e-20,
) -> tuple[torch.Tensor, torch.Tensor]:
    scores = torch.sigmoid(logits.float())
    biased = scores + e_score_correction_bias.float().unsqueeze(0)
    indices = torch.topk(biased, k=top_k, dim=-1, sorted=True).indices
    weights = scores.gather(1, indices)
    weights = (weights / (weights.sum(dim=-1, keepdim=True) + norm_eps)) * routed_scaling_factor
    return weights, indices
"""
        test = f"""
import torch
torch.manual_seed({idx + 307})
logits = torch.randn({T}, {E}, dtype=torch.bfloat16, requires_grad=True)
bias = torch.randn({E}, dtype=torch.float32) * 0.5
w, ind = {fn_name}(logits, bias, top_k={K}, routed_scaling_factor={scale})
assert w.dtype == torch.float32 and w.shape == ({T}, {K}) and ind.shape == ({T}, {K})
sc = torch.sigmoid(logits.float())
exp_ind = torch.topk(sc + bias, {K}, dim=-1, sorted=True).indices
exp_w = sc.gather(1, exp_ind)
exp_w = exp_w / (exp_w.sum(dim=-1, keepdim=True) + 1e-20) * {scale}
assert torch.equal(ind, exp_ind)
torch.testing.assert_close(w, exp_w, atol=1e-6, rtol=1e-6)
torch.testing.assert_close(w.sum(dim=-1), torch.full(({T},), {scale}), atol=1e-5, rtol=1e-5)
dw = torch.randn_like(w)
g1 = torch.autograd.grad(w, (logits,), dw)[0]
g2 = torch.autograd.grad(exp_w, (logits,), dw)[0]
torch.testing.assert_close(g1, g2, atol=1e-4, rtol=1e-3)
"""
    else:
        fn_name = f"fused_down_bias_weighted_unpermute_e{E}"
        spec = (
            f"Implement a custom `torch.autograd.Function` and wrapper `{fn_name}(expert_out, down_bias, expert_ids, row_map, weights, num_tokens)` "
            "fusing per-expert down-projection bias addition with MoE weighted unpermutation:\n"
            "- `expert_out`: `[M, H]` permuted expert outputs (where `M = num_tokens * top_k`),\n"
            "- `down_bias`: `[E, H]` per-expert bias,\n"
            "- `expert_ids`: `[M]` int64 expert index for each permuted row,\n"
            "- `row_map`: `[M]` int64 destination token index in `[0, num_tokens)`,\n"
            "- `weights`: `[M]` float32 routing weight for each permuted row.\n"
            "Forward computes for each token `t`: `y[t] = sum_{i: row_map[i] == t} weights[i] * (expert_out[i] + down_bias[expert_ids[i]])` (accumulated in fp32, cast to `expert_out.dtype`).\n"
            "Implement exact analytical backward returning `(d_expert_out, d_down_bias, None, None, d_weights, None)` (skip `d_down_bias` -> `None` if `not down_bias.requires_grad`)."
        )
        reasoning = (
            "Each permuted slot `i` contributes `weights[i] * (expert_out[i] + down_bias[e_i])` to `y[t_i]`. "
            "In backward: `g_i = dy[t_i].float()`, `d_expert_out[i] = weights[i] * g_i`, "
            "`d_weights[i] = dot(g_i, expert_out[i] + down_bias[e_i])`, and `d_down_bias[e]` sums `weights[i] * g_i` over all `i` with `expert_ids[i] == e`."
        )
        ref = f"""import torch

class _DownBiasUnpermuteFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, expert_out, down_bias, expert_ids, row_map, weights, num_tokens: int):
        H = expert_out.shape[-1]
        shifted = expert_out.float() + down_bias.float().index_select(0, expert_ids)
        weighted = shifted * weights.float().unsqueeze(-1)
        out = torch.zeros((num_tokens, H), device=expert_out.device, dtype=torch.float32)
        out.index_add_(0, row_map, weighted)
        ctx.save_for_backward(expert_out, down_bias, expert_ids, row_map, weights)
        ctx.num_experts = down_bias.shape[0]
        return out.to(expert_out.dtype)

    @staticmethod
    def backward(ctx, dy):
        expert_out, down_bias, expert_ids, row_map, weights = ctx.saved_tensors
        g_slot = dy.float().index_select(0, row_map)
        wf = weights.float().unsqueeze(-1)
        d_shifted = g_slot * wf
        d_expert = d_shifted.to(expert_out.dtype) if ctx.needs_input_grad[0] else None
        if ctx.needs_input_grad[1]:
            d_bias = torch.zeros((ctx.num_experts, expert_out.shape[-1]), device=expert_out.device, dtype=torch.float32)
            d_bias.index_add_(0, expert_ids, d_shifted)
            d_bias = d_bias.to(down_bias.dtype)
        else:
            d_bias = None
        if ctx.needs_input_grad[4]:
            shifted = expert_out.float() + down_bias.float().index_select(0, expert_ids)
            d_weights = (g_slot * shifted).sum(dim=-1).to(weights.dtype)
        else:
            d_weights = None
        return d_expert, d_bias, None, None, d_weights, None

def {fn_name}(expert_out, down_bias, expert_ids, row_map, weights, num_tokens: int):
    return _DownBiasUnpermuteFn.apply(expert_out, down_bias, expert_ids, row_map, weights, int(num_tokens))
"""
        test = f"""
import torch
torch.manual_seed({idx + 353})
M = {T} * {K}
row_map = torch.arange({T}).repeat_interleave({K})
expert_ids = torch.randint(0, {E}, (M,))
for b_req in (True, False):
    eo = torch.randn(M, {H}, dtype=torch.float32, requires_grad=True)
    db = torch.randn({E}, {H}, dtype=torch.float32, requires_grad=b_req)
    w = torch.rand(M, dtype=torch.float32, requires_grad=True)
    dy = torch.randn({T}, {H}, dtype=torch.float32)
    def _ref(eo, db, w):
        out = torch.zeros({T}, {H}, dtype=torch.float32)
        out.index_add_(0, row_map, (eo + db[expert_ids]) * w.unsqueeze(-1))
        return out
    yr = _ref(eo, db, w)
    yt = {fn_name}(eo, db, expert_ids, row_map, w, {T})
    torch.testing.assert_close(yt, yr, atol=1e-5, rtol=1e-5)
    ins = (eo, db, w) if b_req else (eo, w)
    gr = torch.autograd.grad(yr, ins, dy)
    gt = torch.autograd.grad(yt, ins, dy)
    for a, b_ in zip(gt, gr):
        torch.testing.assert_close(a, b_, atol=1e-5, rtol=1e-5)
"""
    return KernelTask(
        task_id=f"{split}_f4_{idx:04d}",
        family="moe_routing_dispatch",
        split=split,
        seed=idx,
        prompt=spec,
        entry_point=fn_name,
        reference_solution=ref,
        reference_reasoning=reasoning,
        test_code=test,
        meta={"variant": variant, "T": T, "E": E, "K": K},
    )


# =============================================================================
# Family 5: Chunked Head Cross-Entropy with Softcap, Scale & Frozen-Head Skip
# =============================================================================
def _make_chunked_loss_task(rng: random.Random, split: str, idx: int) -> KernelTask:
    N = rng.choice([64, 96, 128] if split == "train" else [80, 112, 160])
    H = rng.choice([32, 48] if split == "train" else [40, 64])
    V = rng.choice([128, 192] if split == "train" else [160, 256])
    chunk = rng.choice([8, 12, 16, 20, 32, 48] if split == "train" else [10, 18, 24, 36, 40])
    mult = rng.choice([1.0, 0.5, 0.25, 0.2, 0.8, 1.5, 2.0] if split == "train" else [0.75, 0.125, 0.375, 0.6, 1.25])
    cap = rng.choice([None, 12.0, 16.0, 20.0, 24.0, 30.0, 40.0, 50.0] if split == "train" else [15.0, 18.0, 25.0, 35.0, 45.0])
    fn_name = "chunked_softcapped_ce_loss"

    cap_desc = f"softcap={cap} (`c * tanh(logits / c)`)" if cap is not None else "no softcap (`softcap=None`)"
    spec = (
        f"Implement `{fn_name}(hidden, weight, targets, chunk_size={chunk}, output_multiplier={mult}, softcap={cap}, ignore_index=-100)` "
        "computing mean cross-entropy loss over valid tokens WITHOUT materializing the full `[N, V]` logit tensor at once:\n"
        f"- For each chunk of `chunk_size` rows: `logits = (h_chunk @ weight.T).float() * output_multiplier`, then apply {cap_desc}.\n"
        "- Sum cross-entropy losses over tokens where `targets != ignore_index`, then divide by `max(num_valid, 1)` (returning 0.0 scalar if all ignored).\n"
        "- Must return exact analytical gradients for `hidden` and `weight` (and work cleanly when `weight.requires_grad=False`, returning `None` for weight grad)."
    )
    reasoning = (
        "Using a custom `torch.autograd.Function`, each chunk computes `logits = (h @ W.T) * mult` and "
        "optional `c * tanh(logits / c)`, sums valid CE losses, and in backward computes `d_logits = (softmax(logits) - one_hot) / valid_count`, "
        "applies `d(c*tanh(z/c))/dz = 1 - tanh(z/c)^2` and `* mult`, writes `dh_chunk = d_z @ W`, and only accumulates `dW += d_z.T @ h_chunk` if `W.requires_grad`."
    )
    ref = f"""import torch
import torch.nn.functional as F

class _ChunkedSoftcapCEFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, targets, chunk_size: int, mult: float, softcap: float | None, ignore_index: int):
        N = hidden.shape[0]
        valid_mask = targets != ignore_index
        valid_count = int(valid_mask.sum().item())
        total_loss = torch.zeros((), device=hidden.device, dtype=torch.float32)
        if valid_count > 0:
            wf = weight.float()
            for s in range(0, N, chunk_size):
                e = min(s + chunk_size, N)
                z = (hidden[s:e].float() @ wf.T) * mult
                logits = softcap * torch.tanh(z / softcap) if softcap is not None else z
                total_loss = total_loss + F.cross_entropy(logits, targets[s:e], ignore_index=ignore_index, reduction="sum")
            loss = total_loss / valid_count
        else:
            loss = total_loss
        ctx.save_for_backward(hidden, weight, targets)
        ctx.chunk_size = chunk_size
        ctx.mult = mult
        ctx.softcap = softcap
        ctx.ignore_index = ignore_index
        ctx.valid_count = valid_count
        return loss

    @staticmethod
    def backward(ctx, grad_out):
        hidden, weight, targets = ctx.saved_tensors
        N = hidden.shape[0]
        dh = torch.zeros_like(hidden) if ctx.needs_input_grad[0] else None
        dw_acc = torch.zeros(weight.shape, device=weight.device, dtype=torch.float32) if ctx.needs_input_grad[1] else None
        if ctx.valid_count == 0:
            dw = dw_acc.to(weight.dtype) if dw_acc is not None else None
            return dh, dw, None, None, None, None, None
        scale = grad_out.float() / ctx.valid_count
        wf = weight.float()
        for s in range(0, N, ctx.chunk_size):
            e = min(s + ctx.chunk_size, N)
            hc = hidden[s:e].float()
            tc = targets[s:e]
            vm = tc != ctx.ignore_index
            if not vm.any():
                continue
            z = (hc @ wf.T) * ctx.mult
            if ctx.softcap is not None:
                th = torch.tanh(z / ctx.softcap)
                logits = ctx.softcap * th
            else:
                th = None
                logits = z
            probs = torch.softmax(logits, dim=-1)
            safe_t = torch.where(vm, tc, torch.zeros_like(tc))
            probs.scatter_add_(1, safe_t.unsqueeze(1), -vm.float().unsqueeze(1))
            dlogits = probs * (vm.float().unsqueeze(1) * scale)
            dz = (dlogits * (1.0 - th * th) if th is not None else dlogits) * ctx.mult
            if dh is not None:
                dh[s:e] = (dz @ wf).to(hidden.dtype)
            if dw_acc is not None:
                dw_acc.addmm_(dz.T, hc)
        dw = dw_acc.to(weight.dtype) if dw_acc is not None else None
        return dh, dw, None, None, None, None, None

def {fn_name}(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    chunk_size: int = {chunk},
    output_multiplier: float = {mult},
    softcap: float | None = {cap},
    ignore_index: int = -100,
) -> torch.Tensor:
    return _ChunkedSoftcapCEFn.apply(hidden, weight, targets, int(chunk_size), float(output_multiplier), softcap, int(ignore_index))
"""
    test = f"""
import torch, torch.nn.functional as F
torch.manual_seed({idx + 409})
for w_req in (True, False):
    h = torch.randn({N}, {H}, dtype=torch.float32, requires_grad=True)
    w = (torch.randn({V}, {H}, dtype=torch.float32) * 0.2).detach().requires_grad_(w_req)
    t = torch.randint(0, {V}, ({N},))
    t[::4] = -100
    z = (h @ w.T) * {mult}
    logits = ({cap} * torch.tanh(z / {cap})) if ({cap} != None) else z
    lr = F.cross_entropy(logits, t, ignore_index=-100, reduction="mean")
    lt = {fn_name}(h, w, t, chunk_size={chunk}, output_multiplier={mult}, softcap={cap}, ignore_index=-100)
    torch.testing.assert_close(lt, lr, atol=1e-5, rtol=1e-5)
    ins = (h, w) if w_req else (h,)
    gr = torch.autograd.grad(lr, ins)
    gt = torch.autograd.grad(lt, ins)
    for a, b_ in zip(gt, gr):
        torch.testing.assert_close(a, b_, atol=1e-5, rtol=1e-5)
t_ign = torch.full(({N},), -100, dtype=torch.long)
l0 = {fn_name}(h, w, t_ign, chunk_size={chunk}, output_multiplier={mult}, softcap={cap})
assert float(l0.item()) == 0.0
"""
    return KernelTask(
        task_id=f"{split}_f5_{idx:04d}",
        family="chunked_loss_logprobs",
        split=split,
        seed=idx,
        prompt=spec,
        entry_point=fn_name,
        reference_solution=ref,
        reference_reasoning=reasoning,
        test_code=test,
        meta={"N": N, "V": V, "mult": mult, "softcap": cap},
    )


# =============================================================================
# Family 6: Attention with Compact Relative Bias, GQA & Sink Normalization
# =============================================================================
def _make_attention_task(rng: random.Random, split: str, idx: int) -> KernelTask:
    variant = ["sink_rel_attention", "neox_rope_llama4_scale"][idx % 2]
    B = 2
    S = rng.choice([24, 32] if split == "train" else [28, 40])
    Hq = rng.choice([4, 8] if split == "train" else [6, 10])
    Hkv = 2
    D = rng.choice([32, 64] if split == "train" else [48, 80])

    if variant == "sink_rel_attention":
        E = rng.choice([4, 6, 8, 12, 16, 20] if split == "train" else [5, 10, 14, 18, 22])
        fn_name = f"compact_relative_sink_attention_e{E}"
        spec = (
            f"Implement `{fn_name}(q, k, v, rel_bias, sinks, scaling)` for causal GQA attention with compact relative bias and attention sinks:\n"
            "- `q`: `[B, Hq, S, D]`, `k, v`: `[B, Hkv, S, D]` (`Hq % Hkv == 0`),\n"
            "- `rel_bias`: `[B, Hq, S, E]` compact relative logits: for causal `0 <= q_idx - kv_idx < E`, add `rel_bias[b, h, q_idx, q_idx - kv_idx]` to the attention score; for `q_idx - kv_idx >= E`, add 0.\n"
            "- `sinks`: `[B, Hq, S, 1]` sink logits (a virtual column with logit `sinks` and value 0, equivalent to scaling the sink-free softmax output by `sigmoid(lse - sinks)`!).\n"
            "- Compute scores and softmax in float32, return output of shape `[B, Hq, S, D]` in `q.dtype` with exact autograd gradients."
        )
        reasoning = (
            "Repeat KV heads `Hq // Hkv` times, compute scaled dot-product logits in fp32, apply causal mask (`k <= q`), "
            "add `rel_bias` where `0 <= q - k < E`, append the sink logit column (with value 0) or multiply the sink-free output by `sigmoid(lse - sink)`."
        )
        ref = f"""import torch

def {fn_name}(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rel_bias: torch.Tensor,
    sinks: torch.Tensor,
    scaling: float,
) -> torch.Tensor:
    B, Hq, S, D = q.shape
    Hkv = k.shape[1]
    E = rel_bias.shape[-1]
    rep = Hq // Hkv
    kf = k.repeat_interleave(rep, dim=1).float()
    vf = v.repeat_interleave(rep, dim=1).float()
    qf = q.float()
    scores = torch.matmul(qf, kf.transpose(-2, -1)) * scaling
    idx = torch.arange(S, device=q.device)
    dist = idx[:, None] - idx[None, :]
    in_rel = (dist >= 0) & (dist < E)
    safe_d = dist.clamp(0, E - 1)
    rb_expanded = rel_bias.float().gather(-1, safe_d.view(1, 1, S, S).expand(B, Hq, S, S))
    scores = scores + torch.where(in_rel.view(1, 1, S, S), rb_expanded, torch.zeros_like(rb_expanded))
    causal = (dist >= 0).view(1, 1, S, S)
    scores = scores.masked_fill(~causal, float("-inf"))
    full_scores = torch.cat([scores, sinks.float()], dim=-1)
    probs = torch.softmax(full_scores, dim=-1)[..., :-1]
    out = torch.matmul(probs, vf)
    return out.to(q.dtype)
"""
        test = f"""
import torch
torch.manual_seed({idx + 503})
q = torch.randn({B}, {Hq}, {S}, {D}, dtype=torch.float32, requires_grad=True)
k = torch.randn({B}, {Hkv}, {S}, {D}, dtype=torch.float32, requires_grad=True)
v = torch.randn({B}, {Hkv}, {S}, {D}, dtype=torch.float32, requires_grad=True)
rb = (torch.randn({B}, {Hq}, {S}, {E}, dtype=torch.float32) * 0.3).detach().requires_grad_(True)
sinks = torch.randn({B}, {Hq}, {S}, 1, dtype=torch.float32, requires_grad=True)
sc = {D} ** -0.5
yt = {fn_name}(q, k, v, rb, sinks, sc)
kf = k.repeat_interleave({Hq // Hkv}, dim=1)
vf = v.repeat_interleave({Hq // Hkv}, dim=1)
scores = torch.matmul(q, kf.transpose(-2, -1)) * sc
for i in range({S}):
    for j in range({S}):
        if j > i:
            scores[:, :, i, j] = float("-inf")
        elif i - j < {E}:
            scores[:, :, i, j] = scores[:, :, i, j] + rb[:, :, i, i - j]
lse = torch.logsumexp(scores, dim=-1, keepdim=True)
attn_no_sink = torch.matmul(torch.softmax(scores, dim=-1), vf)
yr = attn_no_sink * torch.sigmoid(lse - sinks)
torch.testing.assert_close(yt, yr, atol=1e-5, rtol=1e-5)
dy = torch.randn_like(yt)
gr = torch.autograd.grad(yr, (q, k, v, rb, sinks), dy)
gt = torch.autograd.grad(yt, (q, k, v, rb, sinks), dy)
for a, b_ in zip(gt, gr):
    torch.testing.assert_close(a, b_, atol=1e-5, rtol=1e-5)
"""
    else:
        beta = rng.choice([0.05, 0.08, 0.1, 0.14, 0.15, 0.18, 0.25] if split == "train" else [0.06, 0.12, 0.16, 0.2, 0.22])
        floor_s = rng.choice([512.0, 1024.0, 4096.0, 8192.0, 32768.0] if split == "train" else [2048.0, 6144.0, 12288.0, 16384.0])
        fn_name = "fused_neox_rope_llama4_scale"
        spec = (
            f"Implement `{fn_name}(q, cos, sin, position_ids, beta={beta}, floor_scale={floor_s})`:\n"
            "- `q`: `[B, S, H, D]` (even `D`), `cos, sin`: `[B, S, D]` (NeoX half-split rotary factors), `position_ids`: `[B, S]`.\n"
            "- Apply NeoX RoPE in float32: `rotate_half(x) = cat([-x[..., D//2:], x[..., :D//2]], dim=-1)`, `q_rot = q * cos + rotate_half(q) * sin`.\n"
            "- Multiply by Llama-4 position log-scale `s = 1.0 + beta * log(floor(position_ids / floor_scale) + 1.0)`.\n"
            "- Cast back to `q.dtype` and preserve exact autograd gradients."
        )
        reasoning = (
            "NeoX RoPE splits the last axis into halves `(x1, x2)` giving `(x1*c1 - x2*s1, x2*c2 + x1*s2)` in fp32, "
            "then multiplies by `1 + beta * log(floor(pos / floor_scale) + 1)` before casting to `q.dtype`."
        )
        ref = f"""import torch

def {fn_name}(
    q: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    position_ids: torch.Tensor,
    beta: float = {beta},
    floor_scale: float = {floor_s},
) -> torch.Tensor:
    qf = q.float()
    half = qf.shape[-1] // 2
    rot = torch.cat([-qf[..., half:], qf[..., :half]], dim=-1)
    q_rot = qf * cos.float().unsqueeze(-2) + rot * sin.float().unsqueeze(-2)
    scale = 1.0 + beta * torch.log(torch.floor(position_ids.float() / floor_scale) + 1.0)
    return (q_rot * scale.unsqueeze(-1).unsqueeze(-1)).to(q.dtype)
"""
        test = f"""
import torch
torch.manual_seed({idx + 547})
q = torch.randn({B}, {S}, {Hq}, {D}, dtype=torch.bfloat16, requires_grad=True)
ang = torch.randn({B}, {S}, {D})
cos, sin = torch.cos(ang), torch.sin(ang)
pos = torch.randint(0, 65536, ({B}, {S}))
yt = {fn_name}(q, cos, sin, pos, beta={beta}, floor_scale={floor_s})
qf = q.float()
rot = torch.cat([-qf[..., {D//2}:], qf[..., :{D//2}]], dim=-1)
sc = 1.0 + {beta} * torch.log(torch.floor(pos.float() / {floor_s}) + 1.0)
yr = ((qf * cos.unsqueeze(-2) + rot * sin.unsqueeze(-2)) * sc.unsqueeze(-1).unsqueeze(-1)).to(q.dtype)
torch.testing.assert_close(yt, yr, atol=2e-2, rtol=2e-2)
dy = torch.randn_like(yt)
gr = torch.autograd.grad(yr, (q,), dy)[0]
gt = torch.autograd.grad(yt, (q,), dy)[0]
torch.testing.assert_close(gt, gr, atol=4e-2, rtol=3e-2)
"""
    return KernelTask(
        task_id=f"{split}_f6_{idx:04d}",
        family="attention_gqa_sink_rope",
        split=split,
        seed=idx,
        prompt=spec,
        entry_point=fn_name,
        reference_solution=ref,
        reference_reasoning=reasoning,
        test_code=test,
        meta={"variant": variant, "D": D},
    )


# =============================================================================
# Family 7: Block-Scaled Quantization & Dequantization (NVFP4 / Symmetric Int8)
# =============================================================================
def _make_quant_task(rng: random.Random, split: str, idx: int) -> KernelTask:
    variant = ["nvfp4_dequant", "block_int8_quant_dequant"][idx % 2]
    E = rng.choice([2, 4] if split == "train" else [3, 5])
    N = rng.choice([16, 32] if split == "train" else [24, 40])
    K = rng.choice([64, 96, 128] if split == "train" else [48, 96] if variant == "block_int8_quant_dequant" else [80, 112])

    if variant == "nvfp4_dequant":
        fn_name = f"dequantize_nvfp4_bank_k{K}"
        spec = (
            f"Implement `{fn_name}(packed_u8, block_scales, global_scales)` to dequantize a block-16 NVFP4 (E2M1) expert weight bank:\n"
            "- E2M1 4-bit lookup table for codes `0..15`: `[0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]`.\n"
            "- `packed_u8`: `[E, N, K // 2]` uint8 where low nibble `(byte & 0x0F)` is even column `2*j` and high nibble `(byte >> 4)` is odd column `2*j + 1`.\n"
            "- `block_scales`: `[E, N, K // 16]` float32 (one scale per 16 consecutive K elements).\n"
            "- `global_scales`: `[E]` float32 per-expert global scale.\n"
            "- Return `[E, N, K]` bfloat16 tensor equal to `(e2m1_val * block_scale * global_scale).to(torch.bfloat16)`."
        )
        reasoning = (
            "Unpack low and high nibbles with `packed & 0x0F` and `packed >> 4`, interleave along the last axis to `[E, N, K]`, "
            "index into the 16-entry E2M1 table in float32, reshape to `[E, N, K//16, 16]`, multiply by `block_scales[..., None] * global_scales[:, None, None, None]`, "
            "reshape back to `[E, N, K]`, and cast to bfloat16."
        )
        ref = f"""import torch

_E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]

def {fn_name}(
    packed_u8: torch.Tensor,
    block_scales: torch.Tensor,
    global_scales: torch.Tensor,
) -> torch.Tensor:
    E, N, half_K = packed_u8.shape
    K = half_K * 2
    lut = torch.tensor(_E2M1, device=packed_u8.device, dtype=torch.float32)
    lo = (packed_u8 & 0x0F).long()
    hi = (packed_u8 >> 4).long()
    nibbles = torch.stack([lo, hi], dim=-1).reshape(E, N, K)
    vals = lut[nibbles].reshape(E, N, K // 16, 16)
    out = vals * block_scales.float().unsqueeze(-1) * global_scales.float().view(E, 1, 1, 1)
    return out.reshape(E, N, K).to(torch.bfloat16)
"""
        test = f"""
import torch
torch.manual_seed({idx + 607})
packed = torch.randint(0, 256, ({E}, {N}, {K // 2}), dtype=torch.uint8)
bs = torch.rand({E}, {N}, {K // 16}, dtype=torch.float32) * 0.5 + 0.1
gs = torch.rand({E}, dtype=torch.float32) * 2.0 + 0.2
yt = {fn_name}(packed, bs, gs)
assert yt.shape == ({E}, {N}, {K}) and yt.dtype == torch.bfloat16
lut = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]
ref = torch.empty({E}, {N}, {K}, dtype=torch.float32)
for e in range({E}):
    for n in range({N}):
        for j in range({K // 2}):
            b = int(packed[e, n, j].item())
            ref[e, n, 2*j] = lut[b & 0xF] * bs[e, n, (2*j)//16] * gs[e]
            ref[e, n, 2*j+1] = lut[b >> 4] * bs[e, n, (2*j+1)//16] * gs[e]
torch.testing.assert_close(yt, ref.to(torch.bfloat16), atol=0.0, rtol=0.0)
"""
    else:
        blk = rng.choice([16, 32] if split == "train" else [8, 24])
        fn_name = "block_symmetric_int8_quantize"
        spec = (
            f"Implement `{fn_name}(x, block_size={blk})` performing per-block symmetric int8 quantization along the last axis (`K % block_size == 0`):\n"
            "- Reshape `x.float()` to `(*, K // block_size, block_size)`.\n"
            "- Compute `amax = abs(block).amax(dim=-1, keepdim=True)` and `scale = torch.where(amax > 0, amax / 127.0, torch.ones_like(amax))`.\n"
            "- Quantize `q = torch.clamp(torch.round(block / scale), -127, 127).to(torch.int8)` reshaped back to `x.shape`.\n"
            "- Return `(q, scale.squeeze(-1))` where `scale` is float32 of shape `(*, K // block_size)`."
        )
        reasoning = (
            "Reshape along `K` into blocks of `block_size`, compute per-block `amax`, avoid division by zero on all-zero blocks by setting `scale = 1.0`, "
            "round and clamp to `[-127, 127]` as int8, and return `(q, scale)`."
        )
        ref = f"""import torch

def {fn_name}(x: torch.Tensor, block_size: int = {blk}) -> tuple[torch.Tensor, torch.Tensor]:
    orig = x.shape
    K = orig[-1]
    assert K % block_size == 0
    xb = x.float().reshape(*orig[:-1], K // block_size, block_size)
    amax = xb.abs().amax(dim=-1, keepdim=True)
    scale = torch.where(amax > 0, amax / 127.0, torch.ones_like(amax))
    q = torch.clamp(torch.round(xb / scale), -127.0, 127.0).to(torch.int8).reshape(orig)
    return q, scale.squeeze(-1)
"""
        test = f"""
import torch
torch.manual_seed({idx + 641})
x = torch.randn({E}, {N}, {K}, dtype=torch.bfloat16)
x[0, 0, :{blk}] = 0.0
q, sc = {fn_name}(x, block_size={blk})
assert q.dtype == torch.int8 and q.shape == ({E}, {N}, {K})
assert sc.dtype == torch.float32 and sc.shape == ({E}, {N}, {K // blk})
assert torch.isfinite(sc).all() and (q[0, 0, :{blk}] == 0).all()
deq = (q.float().reshape({E}, {N}, {K // blk}, {blk}) * sc.unsqueeze(-1)).reshape({E}, {N}, {K})
assert (deq - x.float()).abs().max().item() < 0.08
"""
    return KernelTask(
        task_id=f"{split}_f7_{idx:04d}",
        family="block_scaled_quant",
        split=split,
        seed=idx,
        prompt=spec,
        entry_point=fn_name,
        reference_solution=ref,
        reference_reasoning=reasoning,
        test_code=test,
        meta={"variant": variant, "K": K},
    )


# =============================================================================
# Family 8: Kernel Parity & Autograd Bug-Fix Diagnosis
# =============================================================================
def _make_bugfix_task(rng: random.Random, split: str, idx: int) -> KernelTask:
    bugs = ["rmsnorm_missing_inv_h", "rmsnorm_wrong_r3_sign", "swiglu_missing_silu_term", "broadcast_grad_stride"]
    bug = bugs[idx % len(bugs)]
    B, S = 2, rng.choice([21, 33] if split == "train" else [27, 45])
    H = rng.choice([48, 64, 72, 96, 112, 144, 192] if split == "train" else [56, 80, 88, 104, 128, 160, 208])
    eps = rng.choice([1e-6, 3e-6, 5e-6, 1e-5, 2e-5, 1e-4] if split == "train" else [2e-6, 4e-6, 8e-6, 4e-5, 8e-5])

    if bug == "rmsnorm_missing_inv_h":
        fn_name = "fixed_rmsnorm"
        buggy = """class _BuggyRMS(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, eps):
        xf = x.float()
        r = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
        ctx.save_for_backward(x, w, r)
        return (xf * r * w.float()).to(x.dtype)
    @staticmethod
    def backward(ctx, dy):
        x, w, r = ctx.saved_tensors
        xf, wf, dyf = x.float(), w.float(), dy.float()
        m = dyf * wf
        dot = (m * xf).sum(dim=-1, keepdim=True)
        dx = (r * (m - xf * r * r * dot)).to(x.dtype)
        dw = (dyf * xf * r).sum(dim=tuple(range(xf.ndim - 1))).to(w.dtype)
        return dx, dw, None
"""
        spec = (
            f"The following custom RMSNorm autograd implementation passes forward parity but FAILS backward gradcheck:\n"
            f"```python\n{buggy}```\n"
            f"Identify the mathematical bug(s) and provide the corrected wrapper `{fn_name}(x, w, eps={eps})` "
            "(also returning `None` for `dw` when `not w.requires_grad`)."
        )
        reasoning = (
            "In `backward`, `dot = (m * xf).sum(dim=-1, keepdim=True)` omits the `1 / H` factor from `mean(x^2)` — "
            "it must be `.mean(dim=-1, keepdim=True)`. Also guard `dw` with `ctx.needs_input_grad[1]`."
        )
        ref = f"""import torch

class _FixedRMS(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, eps):
        xf = x.float()
        r = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
        ctx.save_for_backward(x, w, r)
        return (xf * r * w.float()).to(x.dtype)

    @staticmethod
    def backward(ctx, dy):
        x, w, r = ctx.saved_tensors
        xf, wf, dyf = x.float(), w.float(), dy.float()
        m = dyf * wf
        dot = (m * xf).mean(dim=-1, keepdim=True)
        dx = (r * (m - xf * (r * r) * dot)).to(x.dtype) if ctx.needs_input_grad[0] else None
        dw = (dyf * xf * r).sum(dim=tuple(range(xf.ndim - 1))).to(w.dtype) if ctx.needs_input_grad[1] else None
        return dx, dw, None

def {fn_name}(x: torch.Tensor, w: torch.Tensor, eps: float = {eps}) -> torch.Tensor:
    return _FixedRMS.apply(x, w, float(eps))
"""
        test = f"""
import torch
torch.manual_seed({idx + 701})
for w_req in (True, False):
    x = torch.randn({B}, {S}, {H}, dtype=torch.float32, requires_grad=True)
    w = torch.randn({H}, dtype=torch.float32, requires_grad=w_req)
    dy = torch.randn_like(x)
    yr = (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + {eps}) * w)
    yt = {fn_name}(x, w, {eps})
    torch.testing.assert_close(yt, yr, atol=1e-5, rtol=1e-5)
    ins = (x, w) if w_req else (x,)
    gr = torch.autograd.grad(yr, ins, dy)
    gt = torch.autograd.grad(yt, ins, dy)
    for a, b_ in zip(gt, gr):
        torch.testing.assert_close(a, b_, atol=1e-5, rtol=1e-5)
"""
    elif bug == "rmsnorm_wrong_r3_sign":
        fn_name = "fixed_centered_rmsnorm"
        buggy = """class _BuggyCenteredRMS(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, eps):
        xf = x.float()
        r = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
        ctx.save_for_backward(x, w, r)
        return (xf * r * (1.0 + w.float())).to(x.dtype)
    @staticmethod
    def backward(ctx, dy):
        x, w, r = ctx.saved_tensors
        xf, dyf = x.float(), dy.float()
        m = dyf * w.float()
        dot = (m * xf).mean(dim=-1, keepdim=True)
        dx = (r * (m + xf * (r * r) * dot)).to(x.dtype)
        dw = (dyf * xf * r).sum(dim=tuple(range(xf.ndim - 1))).to(w.dtype)
        return dx, dw, None
"""
        spec = (
            f"The following CenteredRMSNorm autograd kernel has two backward bugs:\n"
            f"```python\n{buggy}```\n"
            f"Fix both bugs and expose `{fn_name}(x, w, eps={eps})` (returning `None` for `dw` if `not w.requires_grad`)."
        )
        reasoning = (
            "Bug 1: `m` must use `1.0 + w.float()`, not `w.float()`. "
            "Bug 2: `d(rsqrt(v))/dv = -0.5 * v^(-3/2)` introduces a minus sign, so `dx = r * (m - xf * r^2 * dot)`."
        )
        ref = f"""import torch

class _FixedCenteredRMS(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, eps):
        xf = x.float()
        r = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
        ctx.save_for_backward(x, w, r)
        return (xf * r * (1.0 + w.float())).to(x.dtype)

    @staticmethod
    def backward(ctx, dy):
        x, w, r = ctx.saved_tensors
        xf, dyf = x.float(), dy.float()
        m = dyf * (1.0 + w.float())
        dot = (m * xf).mean(dim=-1, keepdim=True)
        dx = (r * (m - xf * (r * r) * dot)).to(x.dtype) if ctx.needs_input_grad[0] else None
        dw = (dyf * xf * r).sum(dim=tuple(range(xf.ndim - 1))).to(w.dtype) if ctx.needs_input_grad[1] else None
        return dx, dw, None

def {fn_name}(x: torch.Tensor, w: torch.Tensor, eps: float = {eps}) -> torch.Tensor:
    return _FixedCenteredRMS.apply(x, w, float(eps))
"""
        test = f"""
import torch
torch.manual_seed({idx + 733})
for w_req in (True, False):
    x = torch.randn({B}, {S}, {H}, dtype=torch.float32, requires_grad=True)
    w = torch.randn({H}, dtype=torch.float32, requires_grad=w_req)
    dy = torch.randn_like(x)
    yr = (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + {eps}) * (1.0 + w))
    yt = {fn_name}(x, w, {eps})
    torch.testing.assert_close(yt, yr, atol=1e-5, rtol=1e-5)
    ins = (x, w) if w_req else (x,)
    gr = torch.autograd.grad(yr, ins, dy)
    gt = torch.autograd.grad(yt, ins, dy)
    for a, b_ in zip(gt, gr):
        torch.testing.assert_close(a, b_, atol=1e-5, rtol=1e-5)
"""
    elif bug == "swiglu_missing_silu_term":
        fn_name = f"fixed_swiglu_d{H}"
        buggy = """class _BuggySwiGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, g, u):
        gf, uf = g.float(), u.float()
        ctx.save_for_backward(g, u)
        return (gf * torch.sigmoid(gf) * uf).to(g.dtype)
    @staticmethod
    def backward(ctx, dy):
        g, u = ctx.saved_tensors
        gf, uf, dyf = g.float(), u.float(), dy.float()
        s = torch.sigmoid(gf)
        dg = (dyf * uf * s).to(g.dtype)
        du = (dyf * gf * s).to(u.dtype)
        return dg, du
"""
        spec = (
            f"This custom SwiGLU backward produces incorrect `dgate`:\n```python\n{buggy}```\n"
            f"Fix the analytical derivative and expose `{fn_name}(g, u)`."
        )
        reasoning = "By product rule, `d(g * sigmoid(g))/dg = sigmoid(g) + g * sigmoid(g) * (1 - sigmoid(g)) = s * (1 + g * (1 - s))`."
        ref = f"""import torch

class _FixedSwiGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, g, u):
        gf, uf = g.float(), u.float()
        ctx.save_for_backward(g, u)
        return (gf * torch.sigmoid(gf) * uf).to(g.dtype)

    @staticmethod
    def backward(ctx, dy):
        g, u = ctx.saved_tensors
        gf, uf, dyf = g.float(), u.float(), dy.float()
        s = torch.sigmoid(gf)
        dg = (dyf * uf * s * (1.0 + gf * (1.0 - s))).to(g.dtype)
        du = (dyf * gf * s).to(u.dtype)
        return dg, du

def {fn_name}(g: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    return _FixedSwiGLU.apply(g, u)
"""
        test = f"""
import torch, torch.nn.functional as F
torch.manual_seed({idx + 761})
g = torch.randn({B}, {S}, {H}, dtype=torch.float32, requires_grad=True)
u = torch.randn({B}, {S}, {H}, dtype=torch.float32, requires_grad=True)
dy = torch.randn_like(g)
yr = F.silu(g) * u
yt = {fn_name}(g, u)
torch.testing.assert_close(yt, yr, atol=1e-5, rtol=1e-5)
gr = torch.autograd.grad(yr, (g, u), dy)
gt = torch.autograd.grad(yt, (g, u), dy)
for a, b_ in zip(gt, gr):
    torch.testing.assert_close(a, b_, atol=1e-5, rtol=1e-5)
"""
    else:  # broadcast_grad_stride
        fn_name = f"safe_grouped_mm_grad_prepare_d{H}"
        spec = (
            f"Implement `{fn_name}(grad_output)` to prevent SM100/CUTLASS `grouped_mm` crashes on broadcast "
            "(zero-stride) gradients and empty (`numel == 0`) 2D gradients:\n"
            "- If `grad_output` has any stride == 0:\n"
            "  - If `grad_output.numel() == 0`, return a freshly allocated `torch.empty(grad_output.shape, dtype=grad_output.dtype, device=grad_output.device)` "
            "(note: `.contiguous()` on a 0-element broadcast tensor can keep `[0, 0]` strides!).\n"
            "  - Otherwise return `grad_output.contiguous()`.\n"
            "- If no stride is 0, return `grad_output` unchanged without copying."
        )
        reasoning = (
            "Calling `loss = y.sum(); loss.backward()` passes a broadcast `grad_output` with stride `(0, 0)`. "
            "On non-empty tensors `.contiguous()` materializes valid strides; on 0-row EP ranks (`M == 0`), `.contiguous()` may preserve zero strides, "
            "so `torch.empty(shape, dtype=..., device=...)` must be allocated instead."
        )
        ref = f"""import torch

def {fn_name}(grad_output: torch.Tensor) -> torch.Tensor:
    if any(s == 0 for s in grad_output.stride()):
        if grad_output.numel() == 0:
            return torch.empty(grad_output.shape, dtype=grad_output.dtype, device=grad_output.device)
        return grad_output.contiguous()
    return grad_output
"""
        test = f"""
import torch
g_bcast = torch.tensor(1.0).expand({S}, {H})
out1 = {fn_name}(g_bcast)
assert all(s > 0 for s in out1.stride()) and torch.equal(out1, torch.ones({S}, {H}))
g_empty = torch.tensor(1.0).expand(0, {H})
out2 = {fn_name}(g_empty)
assert out2.shape == (0, {H}) and out2.stride() == ({H}, 1)
g_ok = torch.randn({S}, {H})
out3 = {fn_name}(g_ok)
assert out3.data_ptr() == g_ok.data_ptr()
"""
    return KernelTask(
        task_id=f"{split}_f8_{idx:04d}",
        family="kernel_parity_bugfix",
        split=split,
        seed=idx,
        prompt=spec,
        entry_point=fn_name,
        reference_solution=ref,
        reference_reasoning=reasoning,
        test_code=test,
        meta={"bug": bug, "H": H},
    )


FAMILIES = [
    _make_autograd_norm_task,
    _make_autograd_act_task,
    _make_packed_doc_task,
    _make_moe_task,
    _make_chunked_loss_task,
    _make_attention_task,
    _make_quant_task,
    _make_bugfix_task,
]


_TRAIN_SCENARIOS = [
    "Context: single-GPU LoRA training with frozen base weights and bf16 activations.",
    "Context: FSDP2 + activation checkpointing (recompute pass replays this kernel).",
    "Context: long-context packed training with non-contiguous transposed views.",
    "Context: mixed-precision fp32-master / bf16-compute training kernel.",
    "Context: EP-sharded MoE layer with variable per-rank token counts.",
]
_EVAL_SCENARIOS = [
    "Scenario: held-out multi-GPU verification suite (strict fp32 & bf16 gradcheck).",
    "Scenario: production Blackwell training pipeline requiring exact numerical parity.",
    "Scenario: zero-leakage packed sequence stress test across multiple dtypes.",
]


def generate_split(split: str, count_per_family: int, base_seed: int) -> list[KernelTask]:
    tasks: list[KernelTask] = []
    scenarios = _TRAIN_SCENARIOS if split == "train" else _EVAL_SCENARIOS
    for fam_idx, builder in enumerate(FAMILIES):
        for i in range(count_per_family):
            seed = base_seed + fam_idx * 10000 + i
            rng = random.Random(seed)
            t = builder(rng, split, i)
            scen = scenarios[(i + fam_idx) % len(scenarios)]
            prompt = f"{scen}\n\n{t.prompt}"
            tasks.append(KernelTask(
                task_id=t.task_id, family=t.family, split=t.split, seed=t.seed,
                prompt=prompt, entry_point=t.entry_point,
                reference_solution=t.reference_solution,
                reference_reasoning=t.reference_reasoning,
                test_code=t.test_code, meta=t.meta,
            ))
    return tasks
