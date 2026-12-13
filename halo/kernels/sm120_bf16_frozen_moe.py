"""SM120+ Frozen BF16->NVFP4/MXFP8 MoE Grouped GEMM (reusable across GptOss, Gemma4, NemotronH).

Uses zero-sync dynamic atomic-absmax NVFP4 quantization (zero clipping, zero underflow, 100% CUDA Graph safe)
with tuned SM120 Blackwell Tensor Core tiles.
"""

from __future__ import annotations

import os
import torch
import triton

from halo.kernels.sm120_nvfp4_moe import (
    _mxfp8_gmm_np_kernel,
    _nvfp4_gmm_np_dyn_kernel,
    get_or_build_gmm_tile_table,
    quantize_act_mxfp8,
    quantize_act_nvfp4,
    quantize_act_nvfp4_dyn,
)


def sm120_bf16_frozen_moe_mode() -> str:
    return os.environ.get("HALO_SM120_BF16_MOE", "hybrid").strip().lower()


def sm120_bf16_frozen_moe_enabled() -> bool:
    return sm120_bf16_frozen_moe_mode() not in ("", "0", "false", "off", "no")


def _launch_nvfp4_gmm_dyn_safe(
    aq: torch.Tensor,
    as_: torch.Tensor,
    ags: torch.Tensor,
    wq: torch.Tensor,
    ws: torch.Tensor,
    wgs: torch.Tensor,
    out: torch.Tensor,
    offs: torch.Tensor,
    E: int,
    N: int,
    K: int,
) -> None:
    """Launch _nvfp4_gmm_np_dyn_kernel with tuned SM120 tiles & power-of-2 K_REM for any K % 64 == 0."""
    M = aq.shape[0]
    avg_m = M // max(1, E)
    if K % 256 == 192:
        BK = 128
        BM, BN, nw, ns, n_first = (64, 256, 8, 2, False) if avg_m <= 96 else (128, 128, 8, 3, True)
    elif avg_m <= 96:
        BM, BN, BK, nw, ns, n_first = 64, 256, 256, 8, 2, False
    else:
        BM, BN, BK, nw, ns, n_first = 128, 128, 256, 8, 3, True
    te, tm0, tm1, tot, max_tiles = get_or_build_gmm_tile_table(offs, M, E, BM)
    num_n = triton.cdiv(N, BN)
    _nvfp4_gmm_np_dyn_kernel[(max_tiles * num_n,)](
        aq, as_, ags, wq, ws, wgs, out, te, tm0, tm1, tot,
        aq.stride(0), aq.stride(1), as_.stride(0), as_.stride(1),
        wq.stride(0), wq.stride(1), wq.stride(2),
        ws.stride(0), ws.stride(1), ws.stride(2),
        out.stride(0), out.stride(1),
        N=N, K=K, BM=BM, BN=BN, BK=BK, N_FIRST=n_first, num_warps=nw, num_stages=ns,
    )


def _launch_mxfp8_gmm_safe(
    aq: torch.Tensor,
    as_: torch.Tensor,
    wq: torch.Tensor,
    ws: torch.Tensor,
    out: torch.Tensor,
    offs: torch.Tensor,
    E: int,
    N: int,
    K: int,
) -> None:
    M = aq.shape[0]
    avg_m = M // max(1, E)
    BK = 128
    BM, BN, nw, ns = (64, 128, 4, 3) if avg_m <= 96 else (128, 128, 8, 3)
    te, tm0, tm1, tot, max_tiles = get_or_build_gmm_tile_table(offs, M, E, BM)
    num_n = triton.cdiv(N, BN)
    _mxfp8_gmm_np_kernel[(max_tiles * num_n,)](
        aq, as_, wq, ws, out, te, tm0, tm1, tot,
        aq.stride(0), aq.stride(1), as_.stride(0), as_.stride(1),
        wq.stride(0), wq.stride(1), wq.stride(2),
        ws.stride(0), ws.stride(1), ws.stride(2),
        out.stride(0), out.stride(1),
        N=N, K=K, BM=BM, BN=BN, BK=BK, num_warps=nw, num_stages=ns,
    )


def get_or_pack_bf16_experts(
    weight_3d: torch.Tensor,
    *,
    free_bf16: bool = True,
    mode: str | None = None,
):
    """Pack frozen BF16 expert tensor [E, K, N] into SM120 Hybrid / MXFP8 / NVFP4 banks."""
    cached = getattr(weight_3d, "_halo_sm120_bf16_moe_pack", None)
    if cached is not None:
        return cached
    if weight_3d.ndim != 3 or weight_3d.requires_grad or weight_3d.dtype != torch.bfloat16 or not weight_3d.is_cuda:
        return None
    E, K, N = (int(weight_3d.shape[0]), int(weight_3d.shape[1]), int(weight_3d.shape[2]))
    if K % 64 != 0 or N % 64 != 0:
        return None
    eff_mode = (mode or sm120_bf16_frozen_moe_mode()).lower()
    use_mxfp8_fwd = eff_mode in ("hybrid", "mxfp8_fwd", "mxfp8", "mxfp8_both")
    use_mxfp8_bwd = eff_mode in ("mxfp8", "mxfp8_both")
    dev = weight_3d.device

    with torch.no_grad():
        if use_mxfp8_fwd:
            fq = torch.empty((E, N, K), dtype=torch.float8_e4m3fn, device=dev)
            fs = torch.empty((E, N, K // 32), dtype=torch.uint8, device=dev)
            fgs = None
        else:
            fq = torch.empty((E, N, K // 2), dtype=torch.uint8, device=dev)
            fs = torch.empty((E, N, K // 16), dtype=torch.float8_e4m3fn, device=dev)
            fgs = torch.ones((E,), dtype=torch.float32, device=dev)

        if use_mxfp8_bwd:
            bq = torch.empty((E, K, N), dtype=torch.float8_e4m3fn, device=dev)
            bs = torch.empty((E, K, N // 32), dtype=torch.uint8, device=dev)
            bgs = None
        else:
            bq = torch.empty((E, K, N // 2), dtype=torch.uint8, device=dev)
            bs = torch.empty((E, K, N // 16), dtype=torch.float8_e4m3fn, device=dev)
            bgs = torch.ones((E,), dtype=torch.float32, device=dev)

        chunk = 16
        for lo in range(0, E, chunk):
            hi = min(lo + chunk, E)
            c = hi - lo
            w_kn = weight_3d[lo:hi].contiguous()
            w_sc_kn = None
            gs_e = None
            if (not use_mxfp8_fwd) or (not use_mxfp8_bwd):
                amax_e = w_kn.abs().amax(dim=(1, 2)).float().clamp(min=1e-6)
                gs_e = amax_e / (6.0 * 448.0)
                w_sc_kn = (w_kn.float() / gs_e[:, None, None]).to(torch.bfloat16)

            if use_mxfp8_bwd:
                qb, sb = quantize_act_mxfp8(w_kn.view(c * K, N))
                bq[lo:hi] = qb.view(c, K, N)
                bs[lo:hi] = sb.view(c, K, N // 32)
            else:
                bgs[lo:hi] = gs_e
                qb, sb = quantize_act_nvfp4(w_sc_kn.view(c * K, N), lift=1.0)
                bq[lo:hi] = qb.view(c, K, N // 2)
                bs[lo:hi] = sb.view(c, K, N // 16)

            if use_mxfp8_fwd:
                w_nk = w_kn.transpose(1, 2).contiguous()
                qf, sf = quantize_act_mxfp8(w_nk.view(c * N, K))
                fq[lo:hi] = qf.view(c, N, K)
                fs[lo:hi] = sf.view(c, N, K // 32)
            else:
                fgs[lo:hi] = gs_e
                w_sc_nk = w_sc_kn.transpose(1, 2).contiguous()
                qf, sf = quantize_act_nvfp4(w_sc_nk.view(c * N, K), lift=1.0)
                fq[lo:hi] = qf.view(c, N, K // 2)
                fs[lo:hi] = sf.view(c, N, K // 16)

        if free_bf16 and weight_3d._base is None:
            weight_3d.untyped_storage().resize_(0)

        pack = (use_mxfp8_fwd, use_mxfp8_bwd, fq, fs, fgs, bq, bs, bgs, E, K, N)
        setattr(weight_3d, "_halo_sm120_bf16_moe_pack", pack)
    return pack


class _SM120FrozenBF16GroupedMM(torch.autograd.Function):
    @staticmethod
    def forward(ctx, mat_a: torch.Tensor, weight_3d: torch.Tensor, offs: torch.Tensor):
        pack = get_or_pack_bf16_experts(weight_3d, free_bf16=True)
        use_mxfp8_fwd, use_mxfp8_bwd, fq, fs, fgs, bq, bs, bgs, E, K, N = pack
        offs_i32 = offs.to(torch.int32)
        M = mat_a.shape[0]
        out = torch.empty((M, N), dtype=mat_a.dtype, device=mat_a.device)
        if M > 0:
            a_c = mat_a.contiguous()
            if use_mxfp8_fwd:
                aq, as_ = quantize_act_mxfp8(a_c)
                _launch_mxfp8_gmm_safe(aq, as_, fq, fs, out, offs_i32, E, N, K)
            else:
                aq, as_, ags = quantize_act_nvfp4_dyn(a_c)
                _launch_nvfp4_gmm_dyn_safe(aq, as_, ags, fq, fs, fgs, out, offs_i32, E, N, K)
        ctx.pack = (use_mxfp8_bwd, bq, bs, bgs, E, K, N)
        ctx.save_for_backward(offs_i32)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        if not ctx.needs_input_grad[0]:
            return None, None, None
        (offs_i32,) = ctx.saved_tensors
        use_mxfp8_bwd, bq, bs, bgs, E, K, N = ctx.pack
        M = grad_out.shape[0]
        dx = torch.empty((M, K), dtype=grad_out.dtype, device=grad_out.device)
        if M > 0:
            g_c = grad_out.contiguous()
            if use_mxfp8_bwd:
                gq, gs = quantize_act_mxfp8(g_c)
                _launch_mxfp8_gmm_safe(gq, gs, bq, bs, dx, offs_i32, E, K, N)
            else:
                gq, gs, ggs = quantize_act_nvfp4_dyn(g_c)
                _launch_nvfp4_gmm_dyn_safe(gq, gs, ggs, bq, bs, bgs, dx, offs_i32, E, K, N)
        return dx, None, None


def maybe_sm120_frozen_bf16_grouped_mm(
    mat_a: torch.Tensor,
    mat_b: torch.Tensor,
    offs: torch.Tensor | None,
) -> torch.Tensor | None:
    if (
        offs is None
        or mat_b.requires_grad
        or mat_b.ndim != 3
        or not mat_a.is_cuda
        or mat_a.dtype != torch.bfloat16
        or mat_b.dtype != torch.bfloat16
        or not sm120_bf16_frozen_moe_enabled()
        or torch.cuda.get_device_capability(mat_a.device)[0] < 12
    ):
        return None
    K, N = int(mat_b.shape[1]), int(mat_b.shape[2])
    if K % 64 != 0 or N % 64 != 0:
        return None
    return _SM120FrozenBF16GroupedMM.apply(mat_a, mat_b, offs)
