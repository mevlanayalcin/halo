"""``torch.nn.functional.grouped_mm`` with a backward that materializes the broadcast (zero-stride) grads SM100+
rejects (``"Invalid strides/sizes, got [0, 0, 0]"``), offsets cast to int32, and a persistent zero-sync Triton
grouped GEMM kernel for SM120+ (e.g. RTX 6000 PRO) where PyTorch's ``GroupMM.cu`` has no native CUTLASS kernel
and otherwise falls back to a serial per-expert host loop with D2H offset syncs."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.autograd import Function

from halo.env import env_str

try:
    import triton
    import triton.language as tl
except Exception:  # pragma: no cover - CPU-only environments
    triton = None
    tl = None

# torch's grouped GEMM reads every operand's trailing stride as a multiple of this; a rank or width below it is refused
# with a stride error at the first matmul, not at construction.
GROUPED_MM_STRIDE_ALIGNMENT_BYTES = 16
# torch's bf16 grouped GEMM (GroupMM.cu, SM 9.x and 10.x) takes a small CUTLASS tile where the rows per group (for the
# weight gradient, the weight's input width) or the output width is at most this, else a large one: two per layout.
GROUPED_MM_SMALL_TILE_DIM = 128

_sm_count_cache: dict[int, int] = {}
_cap_cache: dict[int, tuple[int, int]] = {}


def _triton_grouped_mm_enabled(mat_a: torch.Tensor, mat_b: torch.Tensor, offs: torch.Tensor | None) -> bool:
    if triton is None or offs is None:
        return False
    if not (mat_a.is_cuda and mat_b.is_cuda and offs.is_cuda):
        return False
    if mat_a.dim() != 2 or mat_b.dim() != 3 or offs.dim() != 1:
        return False
    if mat_a.dtype != torch.bfloat16 or mat_b.dtype != torch.bfloat16:
        return False
    if mat_b.shape[0] != offs.shape[0] or mat_a.shape[1] != mat_b.shape[1]:
        return False
    flag = (env_str("HALO_TRITON_GROUPED_MM") or "auto").strip().lower()
    if flag in ("0", "false", "no", "off"):
        return False
    if flag in ("1", "true", "yes", "on", "force"):
        return True
    dev_idx = mat_a.device.index or 0
    cap = _cap_cache.get(dev_idx)
    if cap is None:
        cap = torch.cuda.get_device_capability(mat_a.device)
        _cap_cache[dev_idx] = cap
    # PyTorch GroupMM.cu ships CUTLASS kernels for SM 9.x and 10.x; SM 12.x (RTX 6000 PRO / Blackwell workstation)
    # falls back to a serial per-expert host loop with blocking D2H offset copies.
    return cap[0] >= 12


if triton is not None:

    @triton.jit
    def _persistent_grouped_mm_2d3d_kernel(
        A_ptr,
        B_ptr,
        C_ptr,
        offs_ptr,
        E,
        K,
        N,
        stride_am,
        stride_ak,
        stride_be,
        stride_bk,
        stride_bn,
        stride_cm,
        stride_cn,
        NUM_PROGS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        GROUP_M: tl.constexpr,
        K_DIV: tl.constexpr,
        N_DIV: tl.constexpr,
        A_ROW_MAJOR: tl.constexpr,
        B_ROW_MAJOR: tl.constexpr,
        B_COL_MAJOR: tl.constexpr,
        C_ROW_MAJOR: tl.constexpr,
    ):
        pid = tl.program_id(0)
        num_n_tiles = tl.cdiv(N, BLOCK_N)
        tile_idx = pid
        tile_base = 0
        prev_end = tl.full((), 0, dtype=tl.int32)
        offs_k_base = tl.arange(0, BLOCK_K)
        num_k_iters = tl.cdiv(K, BLOCK_K)

        for e in range(E):
            end_m = tl.load(offs_ptr + e)
            m_len = end_m - prev_end
            num_m_tiles = tl.cdiv(m_len, BLOCK_M)
            num_tiles = num_m_tiles * num_n_tiles
            if num_tiles > 0:
                b_expert_base = B_ptr + tl.cast(e, tl.int64) * stride_be
                while tile_idx >= tile_base and tile_idx < tile_base + num_tiles:
                    local_idx = tile_idx - tile_base
                    if GROUP_M > 1:
                        num_pid_in_group = GROUP_M * num_n_tiles
                        group_id = local_idx // num_pid_in_group
                        first_pid_m = group_id * GROUP_M
                        group_size_m = tl.minimum(num_m_tiles - first_pid_m, GROUP_M)
                        tile_m = first_pid_m + (local_idx % group_size_m)
                        tile_n = (local_idx % num_pid_in_group) // group_size_m
                    else:
                        tile_m = local_idx // num_n_tiles
                        tile_n = local_idx % num_n_tiles

                    offs_m = tile_m * BLOCK_M + tl.arange(0, BLOCK_M)
                    offs_n = tile_n * BLOCK_N + tl.arange(0, BLOCK_N)
                    row_m = prev_end + offs_m
                    mask_m = offs_m < m_len

                    # Constexpr stride-1 branches let Triton prove contiguity=1 at compile time and emit
                    # 128-bit vectorized cp.async pipelined loads for both forward and transposed backward dgrad.
                    if A_ROW_MAJOR:
                        a_ptrs = A_ptr + tl.cast(row_m[:, None], tl.int64) * stride_am + offs_k_base[None, :]
                    else:
                        a_ptrs = (
                            A_ptr
                            + tl.cast(row_m[:, None], tl.int64) * stride_am
                            + tl.cast(offs_k_base[None, :], tl.int64) * stride_ak
                        )

                    if B_ROW_MAJOR:
                        b_ptrs = b_expert_base + tl.cast(offs_k_base[:, None], tl.int64) * stride_bk + offs_n[None, :]
                    elif B_COL_MAJOR:
                        b_ptrs = b_expert_base + offs_k_base[:, None] + tl.cast(offs_n[None, :], tl.int64) * stride_bn
                    else:
                        b_ptrs = (
                            b_expert_base
                            + tl.cast(offs_k_base[:, None], tl.int64) * stride_bk
                            + tl.cast(offs_n[None, :], tl.int64) * stride_bn
                        )

                    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
                    if K_DIV and N_DIV:
                        for _ in range(num_k_iters):
                            a = tl.load(a_ptrs, mask=mask_m[:, None], other=0.0)
                            b = tl.load(b_ptrs)
                            acc = tl.dot(a, b, acc, out_dtype=tl.float32)
                            if A_ROW_MAJOR:
                                a_ptrs += BLOCK_K
                            else:
                                a_ptrs += BLOCK_K * stride_ak
                            if B_COL_MAJOR:
                                b_ptrs += BLOCK_K
                            else:
                                b_ptrs += BLOCK_K * stride_bk
                    else:
                        mask_n = offs_n < N
                        k_rem = K
                        for _ in range(num_k_iters):
                            mask_k = offs_k_base < k_rem
                            a = tl.load(a_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0)
                            b = tl.load(b_ptrs, mask=mask_k[:, None] & mask_n[None, :], other=0.0)
                            acc = tl.dot(a, b, acc, out_dtype=tl.float32)
                            if A_ROW_MAJOR:
                                a_ptrs += BLOCK_K
                            else:
                                a_ptrs += BLOCK_K * stride_ak
                            if B_COL_MAJOR:
                                b_ptrs += BLOCK_K
                            else:
                                b_ptrs += BLOCK_K * stride_bk
                            k_rem -= BLOCK_K

                    if C_ROW_MAJOR:
                        c_ptrs = C_ptr + tl.cast(row_m[:, None], tl.int64) * stride_cm + offs_n[None, :]
                    else:
                        c_ptrs = (
                            C_ptr
                            + tl.cast(row_m[:, None], tl.int64) * stride_cm
                            + tl.cast(offs_n[None, :], tl.int64) * stride_cn
                        )
                    if N_DIV:
                        tl.store(c_ptrs, acc.to(tl.bfloat16), mask=mask_m[:, None])
                    else:
                        mask_n = offs_n < N
                        tl.store(c_ptrs, acc.to(tl.bfloat16), mask=mask_m[:, None] & mask_n[None, :])
                    tile_idx += NUM_PROGS
                tile_base += num_tiles
            prev_end = end_m


def _parse_one_spec(spec: str) -> tuple[int, int, int, int, int, int, int]:
    parts = [int(x) for x in spec.split(",")]
    while len(parts) < 7:
        parts.append([64, 128, 64, 4, 3, 4, 1][len(parts)])
    return tuple(parts[:7])  # type: ignore[return-value]


def _parse_tile_spec(avg_m: int) -> tuple[int, int, int, int, int, int, int]:
    """Return ``(block_m, block_n, block_k, num_warps, num_stages, group_m, cta_mult)``."""
    spec = (env_str("HALO_TRITON_GROUPED_MM_TILE") or "adaptive").strip().lower()
    if "|" in spec:
        s_lo, s_hi = spec.split("|", 1)
        return _parse_one_spec(s_lo if avg_m <= 96 else s_hi)
    if "," in spec:
        return _parse_one_spec(spec)
    if spec == "small":
        return 64, 128, 64, 4, 3, 4, 1
    if spec == "large":
        return 128, 128, 64, 8, 2, 4, 1
    if spec == "m128s3":
        return 128, 128, 64, 8, 3, 4, 1
    if spec == "wide":
        return 64, 256, 64, 8, 2, 4, 1
    # Adaptive default based on host-known average tokens per expert (zero CUDA sync).
    # SM120 has 99 KB shared memory/SM: 64x128x64 stages=3 uses <=72 KB and 128x128x64 stages=2 uses <=64 KB.
    if avg_m <= 96:
        return 64, 128, 64, 4, 4, 4, 1
    return 128, 128, 64, 8, 3, 4, 1


def _triton_grouped_mm_2d3d(mat_a: torch.Tensor, mat_b: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    M_total, K = mat_a.shape
    E, _, N = mat_b.shape
    out = torch.empty((M_total, N), device=mat_a.device, dtype=mat_a.dtype)
    if M_total == 0 or E == 0 or K == 0 or N == 0:
        return out
    if offs.dtype != torch.int32 or not offs.is_contiguous():
        offs = offs.to(torch.int32).contiguous()
    dev_idx = mat_a.device.index or 0
    num_sms = _sm_count_cache.get(dev_idx)
    if num_sms is None:
        num_sms = torch.cuda.get_device_properties(mat_a.device).multi_processor_count
        _sm_count_cache[dev_idx] = num_sms

    avg_m = M_total // max(E, 1)
    block_m, block_n, block_k, num_warps, num_stages, group_m, cta_mult = _parse_tile_spec(avg_m)
    num_progs = num_sms * cta_mult

    stride_am, stride_ak = mat_a.stride(0), mat_a.stride(1)
    stride_be, stride_bk, stride_bn = mat_b.stride(0), mat_b.stride(1), mat_b.stride(2)
    stride_cm, stride_cn = out.stride(0), out.stride(1)

    _persistent_grouped_mm_2d3d_kernel[(num_progs,)](
        mat_a,
        mat_b,
        out,
        offs,
        E,
        K,
        N,
        stride_am,
        stride_ak,
        stride_be,
        stride_bk,
        stride_bn,
        stride_cm,
        stride_cn,
        NUM_PROGS=num_progs,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        GROUP_M=group_m,
        K_DIV=(K % block_k == 0),
        N_DIV=(N % block_n == 0),
        A_ROW_MAJOR=(stride_ak == 1),
        B_ROW_MAJOR=(stride_bn == 1),
        B_COL_MAJOR=(stride_bk == 1 and stride_bn != 1),
        C_ROW_MAJOR=(stride_cn == 1),
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return out


def grouped_mm_raw(mat_a: torch.Tensor, mat_b: torch.Tensor, *, offs: torch.Tensor | None = None) -> torch.Tensor:
    """Raw (non-autograd) grouped GEMM dispatching to persistent zero-sync Triton on SM120+."""
    if _triton_grouped_mm_enabled(mat_a, mat_b, offs):
        return _triton_grouped_mm_2d3d(mat_a, mat_b, offs)
    return F.grouped_mm(mat_a, mat_b, offs=offs)




@triton.jit
def _grouped_mm_2d2d_grad_b_kernel(
    a_ptr, g_ptr, out_ptr, offs_ptr,
    K, N,
    stride_am, stride_ak,
    stride_gm, stride_gn,
    stride_oe, stride_ok, stride_on,
    BK: tl.constexpr, BN: tl.constexpr, BM: tl.constexpr,
):
    pid_k = tl.program_id(0)
    pid_n = tl.program_id(1)
    e = tl.program_id(2)
    m_start = 0 if e == 0 else tl.load(offs_ptr + e - 1)
    m_end = tl.load(offs_ptr + e)
    rk = pid_k * BK + tl.arange(0, BK)
    rn = pid_n * BN + tl.arange(0, BN)
    mask_k = rk < K
    mask_n = rn < N
    acc = tl.zeros((BK, BN), dtype=tl.float32)
    m = m_start
    while m < m_end:
        rm = m + tl.arange(0, BM)
        mask_m = rm < m_end
        a_t = tl.load(
            a_ptr + rm[None, :] * stride_am + rk[:, None] * stride_ak,
            mask=mask_k[:, None] & mask_m[None, :],
            other=0.0,
        )
        g = tl.load(
            g_ptr + rm[:, None] * stride_gm + rn[None, :] * stride_gn,
            mask=mask_m[:, None] & mask_n[None, :],
            other=0.0,
        )
        acc = tl.dot(a_t, g, acc=acc, out_dtype=tl.float32)
        m += BM
    tl.store(
        out_ptr + e * stride_oe + rk[:, None] * stride_ok + rn[None, :] * stride_on,
        acc.to(out_ptr.dtype.element_ty),
        mask=mask_k[:, None] & mask_n[None, :],
    )


def _triton_grouped_mm_2d2d_grad_b(
    mat_a: torch.Tensor, grad_output: torch.Tensor, offs: torch.Tensor
) -> torch.Tensor:
    E = int(offs.shape[0])
    K = int(mat_a.shape[1])
    N = int(grad_output.shape[1])
    out = torch.empty((E, K, N), dtype=mat_a.dtype, device=mat_a.device)
    if E == 0 or K == 0 or N == 0:
        return out.zero_()
    BK = 16 if K <= 16 else (32 if K <= 32 else 64)
    BN = 16 if N <= 16 else (32 if N <= 32 else 64)
    BM = 64
    grid = (triton.cdiv(K, BK), triton.cdiv(N, BN), E)
    _grouped_mm_2d2d_grad_b_kernel[grid](
        mat_a, grad_output, out, offs,
        K, N,
        mat_a.stride(0), mat_a.stride(1),
        grad_output.stride(0), grad_output.stride(1),
        out.stride(0), out.stride(1), out.stride(2),
        BK=BK, BN=BN, BM=BM, num_warps=4, num_stages=2,
    )
    return out


def grouped_mm_grads(mat_a, mat_b, grad_output, offs, needs_a: bool, needs_b: bool):
    """``grad_output`` and the operands must already share a dtype, as mixed-dtype ``grouped_mm`` raises."""
    if any(s == 0 for s in grad_output.stride()):
        if grad_output.numel() == 0:
            # ``contiguous()`` keeps a 0-element broadcast grad's [0, 0] strides, and the kernel validates strides even
            # at M == 0, which an EP rank routed zero tokens reaches.
            grad_output = torch.empty(grad_output.shape, dtype=grad_output.dtype, device=grad_output.device)
        else:
            grad_output = grad_output.contiguous()
    grad_a = grouped_mm_raw(grad_output, mat_b.transpose(-2, -1), offs=offs) if needs_a else None
    if needs_b:
        if (
            offs is not None
            and mat_a.is_cuda
            and grad_output.is_cuda
            and mat_a.ndim == 2
            and grad_output.ndim == 2
            and mat_a.dtype in (torch.bfloat16, torch.float16)
            and grad_output.dtype == mat_a.dtype
            and torch.cuda.get_device_capability(mat_a.device)[0] >= 12
        ):
            grad_b = _triton_grouped_mm_2d2d_grad_b(mat_a, grad_output, offs.to(torch.int32))
        else:
            grad_b = F.grouped_mm(mat_a.transpose(-2, -1), grad_output, offs=offs)
    else:
        grad_b = None
    return grad_a, grad_b


class _GroupedMMFunction(Function):
    """``aten::_grouped_mm`` registers no autocast kernel, so the output carries ``mat_a``'s dtype even
    inside the expert compute's ``autocast`` scope, and ``backward`` hands ``grad_output`` on uncast."""

    @staticmethod
    def forward(ctx, mat_a, mat_b, offs):
        if offs is not None:
            offs = offs.to(torch.int32)
        ctx.save_for_backward(mat_a, mat_b, offs)
        return grouped_mm_raw(mat_a, mat_b, offs=offs)

    @staticmethod
    def backward(ctx, grad_output):
        mat_a, mat_b, offs = ctx.saved_tensors
        grad_mat_a, grad_mat_b = grouped_mm_grads(
            mat_a, mat_b, grad_output, offs, ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        )
        return grad_mat_a, grad_mat_b, None


def grouped_mm(mat_a, mat_b, *, offs=None):
    if (
        offs is not None
        and not mat_b.requires_grad
        and mat_b.ndim == 3
        and mat_a.is_cuda
        and mat_a.dtype == torch.bfloat16
        and mat_b.dtype == torch.bfloat16
        and torch.cuda.get_device_capability(mat_a.device)[0] >= 12
    ):
        from halo.kernels.sm120_bf16_frozen_moe import maybe_sm120_frozen_bf16_grouped_mm
        out = maybe_sm120_frozen_bf16_grouped_mm(mat_a, mat_b, offs)
        if out is not None:
            return out
    return _GroupedMMFunction.apply(mat_a, mat_b, offs)
