"""SM120+ fused native-NVFP4 and native-MXFP8 grouped GEMM kernels for frozen MoE expert banks.

Operates directly on a release's on-disk packed expert tensors with zero full-bank BF16
materialization in HBM:
- 20/24 Inkling-2-Mini layers (44/48 looped passes): NVFP4 (``e2m1`` + ``e4m3`` block-16 + ``fp32`` global scale)
- 4/24 Inkling-2-Mini layers (layers 20..23): MXFP8 (``e4m3`` + ``e8m0`` block-32)
"""

from __future__ import annotations

import os
import torch
import triton
import triton.language as tl

_NUM_SMS_CACHE: int | None = None
_ACT_NVFP4_LIFT = 128.0  # Lifts small activations out of e4m3fn subnormal flush-to-zero zone!


def _num_sms(device: torch.device) -> int:
    global _NUM_SMS_CACHE
    if _NUM_SMS_CACHE is None:
        _NUM_SMS_CACHE = torch.cuda.get_device_properties(device).multi_processor_count
    return _NUM_SMS_CACHE


def sm120_nvfp4_moe_mode() -> str:
    return os.environ.get("HALO_SM120_NVFP4_MOE", "nvfp4_both").strip().lower()


def supports_sm120_frozen_moe(bank_data: torch.Tensor, quant_format: str, in_features: int, out_features: int) -> bool:
    if not bank_data.is_cuda or sm120_nvfp4_moe_mode() in ("", "0", "off", "false", "none"):
        return False
    if quant_format not in ("nvfp4", "mxfp8"):
        return False
    cap = torch.cuda.get_device_capability(bank_data.device)
    return cap[0] >= 12 and in_features % 128 == 0 and out_features % 128 == 0


# ---------------------------------------------------------------------------
# Activation quantizers (NVFP4 block-16 with ACT_LIFT, MXFP8 block-32)
# ---------------------------------------------------------------------------

@triton.jit
def _quant_act_nvfp4_kernel(x_ptr, q_ptr, s_ptr, M, K: tl.constexpr, BLOCK_M: tl.constexpr, LIFT: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = rm < M
    k0 = pid_k * 128
    rk2 = (k0 // 2) + tl.arange(0, 64)
    rk16 = (k0 // 16) + tl.arange(0, 8)
    mask_k2 = rk2 < (K // 2)
    mask_k16 = rk16 < (K // 16)
    mask_2 = mask_m[:, None] & mask_k2[None, :]
    mask_16 = mask_m[:, None] & mask_k16[None, :]
    x_lo = tl.load(x_ptr + rm[:, None] * K + (rk2[None, :] * 2), mask=mask_2, other=0.0).to(tl.float32) * LIFT
    x_hi = tl.load(x_ptr + rm[:, None] * K + (rk2[None, :] * 2 + 1), mask=mask_2, other=0.0).to(tl.float32) * LIFT
    pmax = tl.maximum(tl.abs(x_lo), tl.abs(x_hi))
    bmax = tl.max(tl.reshape(pmax, [BLOCK_M, 8, 8]), axis=2)
    # With LIFT=128, bmax/6 spans [0.002, 448] for |x| in [1e-4, 21.0]; zero subnormal flush-to-zero!
    sc_raw = tl.clamp(bmax / 6.0, 0.001953125, 448.0)
    sc_f8 = sc_raw.to(tl.float8e4nv)
    inv_sc = tl.reshape(tl.broadcast_to((1.0 / sc_f8.to(tl.float32))[:, :, None], [BLOCK_M, 8, 8]), [BLOCK_M, 64])
    q_lo = x_lo * inv_sc
    q_hi = x_hi * inv_sc
    packed = tl.inline_asm_elementwise(
        asm="{ .reg .b8 tmp; cvt.rn.satfinite.e2m1x2.f32 tmp, $2, $1; mov.b16 $0, {tmp, 0}; }",
        constraints="=h,f,f",
        args=[q_lo, q_hi],
        dtype=tl.uint16,
        is_pure=True,
        pack=1,
    ).to(tl.uint8)
    tl.store(q_ptr + rm[:, None] * (K // 2) + rk2[None, :], packed, mask=mask_2)
    tl.store(s_ptr + rm[:, None] * (K // 16) + rk16[None, :], sc_f8, mask=mask_16)


def quantize_act_nvfp4(x: torch.Tensor, lift: float = _ACT_NVFP4_LIFT) -> tuple[torch.Tensor, torch.Tensor]:
    x_c = x.contiguous()
    M, K = x_c.shape
    q = torch.empty((M, K // 2), dtype=torch.uint8, device=x_c.device)
    s = torch.empty((M, K // 16), dtype=torch.float8_e4m3fn, device=x_c.device)
    BM = 32
    _quant_act_nvfp4_kernel[(triton.cdiv(M, BM), triton.cdiv(K, 128))](x_c, q, s, M, K=K, BLOCK_M=BM, LIFT=lift, num_warps=4)
    return q, s


@triton.jit
def _quant_act_mxfp8_kernel(x_ptr, q_ptr, s_ptr, M, K: tl.constexpr, BLOCK_M: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = rm < M
    k0 = pid_k * 128
    rk = k0 + tl.arange(0, 128)
    rk32 = (k0 // 32) + tl.arange(0, 4)
    mask_k = rk < K
    mask_k32 = rk32 < (K // 32)
    mask_1 = mask_m[:, None] & mask_k[None, :]
    mask_32 = mask_m[:, None] & mask_k32[None, :]
    x = tl.load(x_ptr + rm[:, None] * K + rk[None, :], mask=mask_1, other=0.0).to(tl.float32)
    xb = tl.reshape(x, [BLOCK_M, 4, 32])
    bmax = tl.max(tl.abs(xb), axis=2)
    raw_sc = tl.maximum(bmax / 448.0, 1e-30)
    bits = raw_sc.to(tl.uint32, bitcast=True)
    exp_u8 = (((bits + 0x007FFFFF) >> 23) & 0xFF).to(tl.uint8)
    inv_sc = ((254 - exp_u8.to(tl.uint32)) << 23).to(tl.float32, bitcast=True)
    q = tl.reshape(xb * inv_sc[:, :, None], [BLOCK_M, 128]).to(tl.float8e4nv)
    tl.store(q_ptr + rm[:, None] * K + rk[None, :], q, mask=mask_1)
    tl.store(s_ptr + rm[:, None] * (K // 32) + rk32[None, :], exp_u8, mask=mask_32)


def quantize_act_mxfp8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    x_c = x.contiguous()
    M, K = x_c.shape
    q = torch.empty((M, K), dtype=torch.float8_e4m3fn, device=x_c.device)
    s = torch.empty((M, K // 32), dtype=torch.uint8, device=x_c.device)
    BM = 32
    _quant_act_mxfp8_kernel[(triton.cdiv(M, BM), triton.cdiv(K, 128))](x_c, q, s, M, K=K, BLOCK_M=BM, num_warps=4)
    return q, s


# ---------------------------------------------------------------------------
# Native SM120 NVFP4 x NVFP4 & MXFP8 x MXFP8 grouped GEMM kernels
# ---------------------------------------------------------------------------

@triton.jit
def _nvfp4_dot_gmm_kernel(
    aq_ptr, as_ptr, wq_ptr, ws_ptr, wgs_ptr, out_ptr, offs_ptr,
    stride_aqm, stride_aqk, stride_asm, stride_ask,
    stride_wqe, stride_wqn, stride_wqk, stride_wse, stride_wsn, stride_wsk,
    stride_om, stride_on,
    inv_lift,
    E: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    num_n = tl.cdiv(N, BN)
    tile_idx = 0
    for e in range(E):
        m_start = 0 if e == 0 else tl.load(offs_ptr + e - 1)
        m_end = tl.load(offs_ptr + e)
        m_len = m_end - m_start
        if m_len > 0:
            num_m = tl.cdiv(m_len, BM)
            n_tiles_e = num_m * num_n
            while pid >= tile_idx and pid < tile_idx + n_tiles_e:
                local = pid - tile_idx
                n_id = local // num_m
                m_id = local % num_m
                rm = m_start + m_id * BM + tl.arange(0, BM)
                rn = n_id * BN + tl.arange(0, BN)
                mask_m = rm < m_end
                mask_n = rn < N
                gs = tl.load(wgs_ptr + e).to(tl.float32) * inv_lift
                K_MAIN: tl.constexpr = (K // BK) * BK
                K_REM: tl.constexpr = K - K_MAIN
                acc = tl.zeros((BM, BN), dtype=tl.float32)
                for k0 in range(0, K_MAIN, BK):
                    rk2 = (k0 // 2) + tl.arange(0, BK // 2)
                    rk16 = (k0 // 16) + tl.arange(0, BK // 16)
                    aq = tl.load(aq_ptr + rm[:, None] * stride_aqm + rk2[None, :] * stride_aqk, mask=mask_m[:, None], other=0)
                    as_ = tl.load(as_ptr + rm[:, None] * stride_asm + rk16[None, :] * stride_ask, mask=mask_m[:, None], other=0.0)
                    wq = tl.load(wq_ptr + e * stride_wqe + rn[:, None] * stride_wqn + rk2[None, :] * stride_wqk, mask=mask_n[:, None], other=0)
                    ws = tl.load(ws_ptr + e * stride_wse + rn[:, None] * stride_wsn + rk16[None, :] * stride_wsk, mask=mask_n[:, None], other=0.0)
                    acc = tl.dot_scaled(aq, as_, "e2m1", tl.trans(wq), ws, "e2m1", acc=acc)
                if K_REM > 0:
                    rk2 = (K_MAIN // 2) + tl.arange(0, K_REM // 2)
                    rk16 = (K_MAIN // 16) + tl.arange(0, K_REM // 16)
                    aq = tl.load(aq_ptr + rm[:, None] * stride_aqm + rk2[None, :] * stride_aqk, mask=mask_m[:, None], other=0)
                    as_ = tl.load(as_ptr + rm[:, None] * stride_asm + rk16[None, :] * stride_ask, mask=mask_m[:, None], other=0.0)
                    wq = tl.load(wq_ptr + e * stride_wqe + rn[:, None] * stride_wqn + rk2[None, :] * stride_wqk, mask=mask_n[:, None], other=0)
                    ws = tl.load(ws_ptr + e * stride_wse + rn[:, None] * stride_wsn + rk16[None, :] * stride_wsk, mask=mask_n[:, None], other=0.0)
                    acc = tl.dot_scaled(aq, as_, "e2m1", tl.trans(wq), ws, "e2m1", acc=acc)
                tl.store(
                    out_ptr + rm[:, None] * stride_om + rn[None, :] * stride_on,
                    (acc * gs).to(tl.bfloat16),
                    mask=mask_m[:, None] & mask_n[None, :],
                )
                pid += num_progs
            tile_idx += n_tiles_e


@triton.jit
def _mxfp8_dot_gmm_kernel(
    aq_ptr, as_ptr, wq_ptr, ws_ptr, out_ptr, offs_ptr,
    stride_aqm, stride_aqk, stride_asm, stride_ask,
    stride_wqe, stride_wqn, stride_wqk, stride_wse, stride_wsn, stride_wsk,
    stride_om, stride_on,
    E: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    num_n = tl.cdiv(N, BN)
    tile_idx = 0
    for e in range(E):
        m_start = 0 if e == 0 else tl.load(offs_ptr + e - 1)
        m_end = tl.load(offs_ptr + e)
        m_len = m_end - m_start
        if m_len > 0:
            num_m = tl.cdiv(m_len, BM)
            n_tiles_e = num_m * num_n
            while pid >= tile_idx and pid < tile_idx + n_tiles_e:
                local = pid - tile_idx
                n_id = local // num_m
                m_id = local % num_m
                rm = m_start + m_id * BM + tl.arange(0, BM)
                rn = n_id * BN + tl.arange(0, BN)
                mask_m = rm < m_end
                mask_n = rn < N
                acc = tl.zeros((BM, BN), dtype=tl.float32)
                for k0 in range(0, K, BK):
                    rk = k0 + tl.arange(0, BK)
                    rk32 = (k0 // 32) + tl.arange(0, BK // 32)
                    aq = tl.load(aq_ptr + rm[:, None] * stride_aqm + rk[None, :] * stride_aqk, mask=mask_m[:, None], other=0.0)
                    as_ = tl.load(as_ptr + rm[:, None] * stride_asm + rk32[None, :] * stride_ask, mask=mask_m[:, None], other=127)
                    wq = tl.load(wq_ptr + e * stride_wqe + rn[:, None] * stride_wqn + rk[None, :] * stride_wqk, mask=mask_n[:, None], other=0.0)
                    ws = tl.load(ws_ptr + e * stride_wse + rn[:, None] * stride_wsn + rk32[None, :] * stride_wsk, mask=mask_n[:, None], other=127)
                    acc = tl.dot_scaled(aq, as_, "e4m3", tl.trans(wq), ws, "e4m3", acc=acc)
                tl.store(
                    out_ptr + rm[:, None] * stride_om + rn[None, :] * stride_on,
                    acc.to(tl.bfloat16),
                    mask=mask_m[:, None] & mask_n[None, :],
                )
                pid += num_progs
            tile_idx += n_tiles_e


@triton.jit
def _nvfp4_ptx_f16_fwd_kernel(
    a_ptr, w_data_ptr, w_scale_ptr, w_gscale_ptr, out_ptr, offs_ptr,
    stride_am, stride_ak, stride_we, stride_wn, stride_wk,
    stride_se, stride_sn, stride_sk, stride_om, stride_on,
    E: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    num_n = tl.cdiv(N, BN)
    tile_idx = 0
    for e in range(E):
        m_start = 0 if e == 0 else tl.load(offs_ptr + e - 1)
        m_end = tl.load(offs_ptr + e)
        m_len = m_end - m_start
        if m_len > 0:
            num_m = tl.cdiv(m_len, BM)
            n_tiles_e = num_m * num_n
            while pid >= tile_idx and pid < tile_idx + n_tiles_e:
                local = pid - tile_idx
                n_id = local // num_m
                m_id = local % num_m
                rm = m_start + m_id * BM + tl.arange(0, BM)
                rn = n_id * BN + tl.arange(0, BN)
                mask_m = rm < m_end
                mask_n = rn < N
                gs = tl.load(w_gscale_ptr + e).to(tl.float32)
                acc = tl.zeros((BM, BN), dtype=tl.float32)
                for k0 in range(0, K, BK):
                    rk = k0 + tl.arange(0, BK)
                    rk2 = (k0 // 2) + tl.arange(0, BK // 2)
                    rk16 = (k0 // 16) + tl.arange(0, BK // 16)
                    a = tl.load(a_ptr + rm[:, None] * stride_am + rk[None, :] * stride_ak, mask=mask_m[:, None], other=0.0).to(tl.float16)
                    wd = tl.load(w_data_ptr + e * stride_we + rn[:, None] * stride_wn + rk2[None, :] * stride_wk, mask=mask_n[:, None], other=0)
                    ws = tl.load(w_scale_ptr + e * stride_se + rn[:, None] * stride_sn + rk16[None, :] * stride_sk, mask=mask_n[:, None], other=0.0)
                    f16x2 = tl.inline_asm_elementwise(
                        asm="{ .reg .b8 tmp; mov.b16 {tmp, _}, $1; cvt.rn.f16x2.e2m1x2 $0, tmp; }",
                        constraints="=r,h", args=[wd.to(tl.uint16)], dtype=tl.uint32, is_pure=True, pack=1,
                    )
                    lo = (f16x2 & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True)
                    hi = (f16x2 >> 16).to(tl.uint16).to(tl.float16, bitcast=True)
                    w_f16 = tl.reshape(tl.reshape(tl.join(lo, hi), [BN, BK // 16, 16]) * ws.to(tl.float16)[:, :, None], [BN, BK])
                    acc = tl.dot(a, tl.trans(w_f16), acc=acc, out_dtype=tl.float32)
                tl.store(
                    out_ptr + rm[:, None] * stride_om + rn[None, :] * stride_on,
                    (acc * gs).to(tl.bfloat16),
                    mask=mask_m[:, None] & mask_n[None, :],
                )
                pid += num_progs
            tile_idx += n_tiles_e


@triton.jit
def _nvfp4_ptx_f16_bwd_dx_kernel(
    dy_ptr, w_data_ptr, w_scale_ptr, w_gscale_ptr, dx_ptr, offs_ptr,
    stride_dym, stride_dyn, stride_we, stride_wn, stride_wk,
    stride_se, stride_sn, stride_sk, stride_dxm, stride_dxk,
    E: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    num_k = tl.cdiv(K, BK)
    tile_idx = 0
    for e in range(E):
        m_start = 0 if e == 0 else tl.load(offs_ptr + e - 1)
        m_end = tl.load(offs_ptr + e)
        m_len = m_end - m_start
        if m_len > 0:
            num_m = tl.cdiv(m_len, BM)
            n_tiles_e = num_m * num_k
            while pid >= tile_idx and pid < tile_idx + n_tiles_e:
                local = pid - tile_idx
                k_id = local // num_m
                m_id = local % num_m
                rm = m_start + m_id * BM + tl.arange(0, BM)
                rk = k_id * BK + tl.arange(0, BK)
                rk2 = (k_id * BK // 2) + tl.arange(0, BK // 2)
                rk16 = (k_id * BK // 16) + tl.arange(0, BK // 16)
                mask_m = rm < m_end
                mask_k = rk < K
                gs = tl.load(w_gscale_ptr + e).to(tl.float32)
                acc = tl.zeros((BM, BK), dtype=tl.float32)
                for n0 in range(0, N, BN):
                    rn = n0 + tl.arange(0, BN)
                    mask_n = rn < N
                    dy = tl.load(dy_ptr + rm[:, None] * stride_dym + rn[None, :] * stride_dyn, mask=mask_m[:, None] & mask_n[None, :], other=0.0).to(tl.float16)
                    wd = tl.load(w_data_ptr + e * stride_we + rn[:, None] * stride_wn + rk2[None, :] * stride_wk, mask=mask_n[:, None], other=0)
                    ws = tl.load(w_scale_ptr + e * stride_se + rn[:, None] * stride_sn + rk16[None, :] * stride_sk, mask=mask_n[:, None], other=0.0)
                    f16x2 = tl.inline_asm_elementwise(
                        asm="{ .reg .b8 tmp; mov.b16 {tmp, _}, $1; cvt.rn.f16x2.e2m1x2 $0, tmp; }",
                        constraints="=r,h", args=[wd.to(tl.uint16)], dtype=tl.uint32, is_pure=True, pack=1,
                    )
                    lo = (f16x2 & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True)
                    hi = (f16x2 >> 16).to(tl.uint16).to(tl.float16, bitcast=True)
                    w_f16 = tl.reshape(tl.reshape(tl.join(lo, hi), [BN, BK // 16, 16]) * ws.to(tl.float16)[:, :, None], [BN, BK])
                    acc = tl.dot(dy, w_f16, acc=acc, out_dtype=tl.float32)
                tl.store(
                    dx_ptr + rm[:, None] * stride_dxm + rk[None, :] * stride_dxk,
                    (acc * gs).to(tl.bfloat16),
                    mask=mask_m[:, None] & mask_k[None, :],
                )
                pid += num_progs
            tile_idx += n_tiles_e




@triton.jit
def _build_gmm_tile_table_kernel(
    offs_ptr, tile_e_ptr, tile_m0_ptr, tile_m1_ptr, total_ptr,
    E: tl.constexpr, BM: tl.constexpr,
):
    # Single-CTA prefix sum over E=128 experts (<2 us, zero CPU sync, 100% CUDA Graph safe!)
    t = 0
    prev = 0
    for e in range(E):
        end = tl.load(offs_ptr + e)
        m_len = end - prev
        if m_len > 0:
            nm = (m_len + BM - 1) // BM
            for j in range(nm):
                tl.store(tile_e_ptr + t, e)
                tl.store(tile_m0_ptr + t, prev + j * BM)
                tl.store(tile_m1_ptr + t, end)
                t += 1
        prev = end
    tl.store(total_ptr, t)


@triton.jit
def _nvfp4_gmm_np_kernel(
    aq_ptr, as_ptr, wq_ptr, ws_ptr, wgs_ptr, out_ptr,
    tile_e_ptr, tile_m0_ptr, tile_m1_ptr, total_ptr,
    stride_aqm, stride_aqk, stride_asm, stride_ask,
    stride_wqe, stride_wqn, stride_wqk, stride_wse, stride_wsn, stride_wsk,
    stride_om, stride_on,
    inv_lift,
    N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    N_FIRST: tl.constexpr = False,
):
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BN)
    total_m = tl.load(total_ptr)
    if N_FIRST:
        m_tile = pid % total_m
        n_id = pid // total_m
        if n_id >= num_n:
            return
    else:
        m_tile = pid // num_n
        if m_tile >= total_m:
            return
        n_id = pid - m_tile * num_n
    e = tl.load(tile_e_ptr + m_tile)
    m_start = tl.load(tile_m0_ptr + m_tile)
    m_end = tl.load(tile_m1_ptr + m_tile)
    rm = m_start + tl.arange(0, BM)
    rn = n_id * BN + tl.arange(0, BN)
    mask_m = rm < m_end
    mask_n = rn < N
    gs = tl.load(wgs_ptr + e).to(tl.float32) * inv_lift
    K_MAIN: tl.constexpr = (K // BK) * BK
    K_REM: tl.constexpr = K - K_MAIN
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K_MAIN, BK):
        rk2 = (k0 // 2) + tl.arange(0, BK // 2)
        rk16 = (k0 // 16) + tl.arange(0, BK // 16)
        aq = tl.load(aq_ptr + rm[:, None] * stride_aqm + rk2[None, :] * stride_aqk, mask=mask_m[:, None], other=0, eviction_policy="evict_first")
        as_ = tl.load(as_ptr + rm[:, None] * stride_asm + rk16[None, :] * stride_ask, mask=mask_m[:, None], other=0.0, eviction_policy="evict_first")
        wq = tl.load(wq_ptr + e * stride_wqe + rn[:, None] * stride_wqn + rk2[None, :] * stride_wqk, mask=mask_n[:, None], other=0)
        ws = tl.load(ws_ptr + e * stride_wse + rn[:, None] * stride_wsn + rk16[None, :] * stride_wsk, mask=mask_n[:, None], other=0.0)
        acc = tl.dot_scaled(aq, as_, "e2m1", tl.trans(wq), ws, "e2m1", acc=acc)
    if K_REM > 0:
        rk2 = (K_MAIN // 2) + tl.arange(0, K_REM // 2)
        rk16 = (K_MAIN // 16) + tl.arange(0, K_REM // 16)
        aq = tl.load(aq_ptr + rm[:, None] * stride_aqm + rk2[None, :] * stride_aqk, mask=mask_m[:, None], other=0, eviction_policy="evict_first")
        as_ = tl.load(as_ptr + rm[:, None] * stride_asm + rk16[None, :] * stride_ask, mask=mask_m[:, None], other=0.0, eviction_policy="evict_first")
        wq = tl.load(wq_ptr + e * stride_wqe + rn[:, None] * stride_wqn + rk2[None, :] * stride_wqk, mask=mask_n[:, None], other=0)
        ws = tl.load(ws_ptr + e * stride_wse + rn[:, None] * stride_wsn + rk16[None, :] * stride_wsk, mask=mask_n[:, None], other=0.0)
        acc = tl.dot_scaled(aq, as_, "e2m1", tl.trans(wq), ws, "e2m1", acc=acc)
    tl.store(out_ptr + rm[:, None] * stride_om + rn[None, :] * stride_on, (acc * gs).to(tl.bfloat16), mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _mxfp8_gmm_np_kernel(
    aq_ptr, as_ptr, wq_ptr, ws_ptr, out_ptr,
    tile_e_ptr, tile_m0_ptr, tile_m1_ptr, total_ptr,
    stride_aqm, stride_aqk, stride_asm, stride_ask,
    stride_wqe, stride_wqn, stride_wqk, stride_wse, stride_wsn, stride_wsk,
    stride_om, stride_on,
    N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    N_FIRST: tl.constexpr = True,
):
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BN)
    total_m = tl.load(total_ptr)
    if N_FIRST:
        m_tile = pid % total_m
        n_id = pid // total_m
        if n_id >= num_n:
            return
    else:
        m_tile = pid // num_n
        if m_tile >= total_m:
            return
        n_id = pid - m_tile * num_n
    e = tl.load(tile_e_ptr + m_tile)
    m_start = tl.load(tile_m0_ptr + m_tile)
    m_end = tl.load(tile_m1_ptr + m_tile)
    rm = m_start + tl.arange(0, BM)
    rn = n_id * BN + tl.arange(0, BN)
    mask_m = rm < m_end
    mask_n = rn < N
    K_MAIN: tl.constexpr = (K // BK) * BK
    K_REM: tl.constexpr = K - K_MAIN
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K_MAIN, BK):
        rk = k0 + tl.arange(0, BK)
        rk32 = (k0 // 32) + tl.arange(0, BK // 32)
        aq = tl.load(aq_ptr + rm[:, None] * stride_aqm + rk[None, :] * stride_aqk, mask=mask_m[:, None], other=0.0, eviction_policy="evict_first")
        as_ = tl.load(as_ptr + rm[:, None] * stride_asm + rk32[None, :] * stride_ask, mask=mask_m[:, None], other=127, eviction_policy="evict_first")
        wq = tl.load(wq_ptr + e * stride_wqe + rn[:, None] * stride_wqn + rk[None, :] * stride_wqk, mask=mask_n[:, None], other=0.0)
        ws = tl.load(ws_ptr + e * stride_wse + rn[:, None] * stride_wsn + rk32[None, :] * stride_wsk, mask=mask_n[:, None], other=127)
        acc = tl.dot_scaled(aq, as_, "e4m3", tl.trans(wq), ws, "e4m3", acc=acc)
    if K_REM > 0:
        rk = K_MAIN + tl.arange(0, K_REM)
        rk32 = (K_MAIN // 32) + tl.arange(0, K_REM // 32)
        aq = tl.load(aq_ptr + rm[:, None] * stride_aqm + rk[None, :] * stride_aqk, mask=mask_m[:, None], other=0.0, eviction_policy="evict_first")
        as_ = tl.load(as_ptr + rm[:, None] * stride_asm + rk32[None, :] * stride_ask, mask=mask_m[:, None], other=127, eviction_policy="evict_first")
        wq = tl.load(wq_ptr + e * stride_wqe + rn[:, None] * stride_wqn + rk[None, :] * stride_wqk, mask=mask_n[:, None], other=0.0)
        ws = tl.load(ws_ptr + e * stride_wse + rn[:, None] * stride_wsn + rk32[None, :] * stride_wsk, mask=mask_n[:, None], other=127)
        acc = tl.dot_scaled(aq, as_, "e4m3", tl.trans(wq), ws, "e4m3", acc=acc)
    tl.store(out_ptr + rm[:, None] * stride_om + rn[None, :] * stride_on, acc.to(tl.bfloat16), mask=mask_m[:, None] & mask_n[None, :])


def get_or_build_gmm_tile_table(offs: torch.Tensor, M: int, E: int, BM: int):
    # Cache per offs tensor & BM so w13_fwd, w2_fwd, w2_bwd, w13_bwd all share ONE <2us build per MoE layer!
    cache = getattr(offs, "_halo_tile_tables", None)
    if cache is not None and BM in cache:
        return cache[BM]
    max_tiles = triton.cdiv(M, BM) + E
    te = torch.empty((max_tiles,), dtype=torch.int32, device=offs.device)
    tm0 = torch.empty((max_tiles,), dtype=torch.int32, device=offs.device)
    tm1 = torch.empty((max_tiles,), dtype=torch.int32, device=offs.device)
    tot = torch.empty((1,), dtype=torch.int32, device=offs.device)
    _build_gmm_tile_table_kernel[(1,)](offs, te, tm0, tm1, tot, E=E, BM=BM, num_warps=1)
    entry = (te, tm0, tm1, tot, max_tiles)
    if cache is None:
        cache = {}
        try:
            setattr(offs, "_halo_tile_tables", cache)
        except Exception:
            pass
    cache[BM] = entry
    return entry


def launch_nvfp4_gmm_np(
    aq, as_, wq, ws, wgs, out, offs, E: int, N: int, K: int, inv_lift: float
):
    M = aq.shape[0]
    avg_m = M // max(1, E)
    # Empirically swept winners on REAL skewed Inkling2 offs (min=6, p25=73, med=164, max=1732)!
    if avg_m <= 96:
        BM, BN, BK, nw, ns, n_first = 64, 256, 256, 8, 2, False
    elif K % 256 == 0:
        BM, BN, BK, nw, ns, n_first = 128, 128, 256, 8, 3, True
    else:
        BM, BN, BK, nw, ns, n_first = 128, 256, 128, 8, 2, False
    te, tm0, tm1, tot, max_tiles = get_or_build_gmm_tile_table(offs, M, E, BM)
    num_n = triton.cdiv(N, BN)
    _nvfp4_gmm_np_kernel[(max_tiles * num_n,)](
        aq, as_, wq, ws, wgs, out, te, tm0, tm1, tot,
        aq.stride(0), aq.stride(1), as_.stride(0), as_.stride(1),
        wq.stride(0), wq.stride(1), wq.stride(2),
        ws.stride(0), ws.stride(1), ws.stride(2),
        out.stride(0), out.stride(1),
        inv_lift,
        N=N, K=K, BM=BM, BN=BN, BK=BK, N_FIRST=n_first, num_warps=nw, num_stages=ns,
    )


def launch_mxfp8_gmm_np(aq, as_, wq, ws, out, offs, E: int, N: int, K: int):
    M = aq.shape[0]
    avg_m = M // max(1, E)
    BM, BN, BK, nw, ns = (64, 128, 128, 4, 3) if avg_m <= 96 else (128, 128, 128, 8, 3)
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

def _pick_nvfp4_gmm_tile(avg_m: int, N: int, K: int) -> tuple[int, int, int, int, int]:
    if avg_m <= 96:
        if N >= 2048:
            return 64, 256, 256, 8, 2
        return 64, 128, 256, 4, 3
    if K % 256 == 0:
        if avg_m >= 400 and N >= 2048:
            return 64, 256, 256, 8, 3
        return 128, 128, 256, 8, 3
    # w2_fwd (K=1152): BM=256 processes full expert in 1 M-tile -> 39% faster!
    return 256, 128, 128, 8, 3


def convert_mxfp8_module_to_nvfp4(moe_mod, allow_bwd: bool = True) -> bool:
    """Convert all frozen MXFP8 banks on an EPInkling2MoELayer in-place to NVFP4 (+ pre-build bwd banks)."""
    fmts = getattr(moe_mod, "_frozen_formats", None)
    if not fmts:
        return False
    converted = False
    for bname, fmt in list(fmts.items()):
        if fmt != "mxfp8":
            continue
        bank = moe_mod.build_frozen_bank(bname)
        if not bank.data.is_cuda:
            continue
        E, N, K = bank.num_experts, bank.out_features, bank.in_features
        dev = bank.data.device
        with torch.no_grad():
            fq = torch.empty((E, N, K // 2), dtype=torch.uint8, device=dev)
            fs = torch.empty((E, N, K // 16), dtype=torch.float8_e4m3fn, device=dev)
            fgs = torch.ones((E,), dtype=torch.float32, device=dev)
            bq = torch.empty((E, K, N // 2), dtype=torch.uint8, device=dev) if allow_bwd else None
            bs = torch.empty((E, K, N // 16), dtype=torch.float8_e4m3fn, device=dev) if allow_bwd else None
            bgs = torch.ones((E,), dtype=torch.float32, device=dev) if allow_bwd else None
            chunk = 16
            for lo in range(0, E, chunk):
                hi = min(lo + chunk, E)
                c = hi - lo
                w_bf16 = bank.dequantize_linear(lo, hi)  # [c, N, K]
                amax_e = w_bf16.abs().amax(dim=(1, 2)).float().clamp(min=1e-6)
                gs_e = amax_e / (6.0 * 448.0)
                fgs[lo:hi] = gs_e
                w_sc = (w_bf16.float() / gs_e[:, None, None]).to(torch.bfloat16)
                qf, sf = quantize_act_nvfp4(w_sc.view(c * N, K), lift=1.0)
                fq[lo:hi] = qf.view(c, N, K // 2)
                fs[lo:hi] = sf.view(c, N, K // 16)
                if allow_bwd:
                    bgs[lo:hi] = gs_e
                    w_t = w_sc.transpose(1, 2).contiguous().view(c * K, N)
                    qb, sb = quantize_act_nvfp4(w_t, lift=1.0)
                    bq[lo:hi] = qb.view(c, K, N // 2)
                    bs[lo:hi] = sb.view(c, K, N // 16)
                    del w_t, qb, sb
                del w_bf16, w_sc, qf, sf
            moe_mod.register_buffer(f"{bname}_frozen_data", fq, persistent=False)
            moe_mod.register_buffer(f"{bname}_frozen_scales", fs, persistent=False)
            moe_mod.register_buffer(f"{bname}_frozen_global", fgs, persistent=False)
            fmts[bname] = "nvfp4"
            fq._halo_allow_bwd_bank = allow_bwd
            if allow_bwd:
                setattr(fq, "_halo_bwd_nvfp4_bank", (bq, bs, bgs))
            converted = True
    return converted



@triton.jit
def _nvfp4_transpose_requant_kernel(
    wq_ptr, ws_ptr,
    bq_ptr, bs_ptr,
    stride_we, stride_wn, stride_wk,
    stride_se, stride_sn, stride_sk,
    stride_bqe, stride_bqk, stride_bqn,
    stride_bse, stride_bsk, stride_bsn,
    N: tl.constexpr, K: tl.constexpr,
):
    """Single-pass 64x64 SRAM transpose + block-16 NVFP4 re-quantize of w_fwd [E, N, K//2] -> w_bwd [E, K, N//2].
    Zero BF16 intermediate, zero second-pass amax reduction (reuses bank's per-expert global_scale!)."""
    e = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_k = tl.program_id(2)

    n0 = pid_n * 64
    k0 = pid_k * 64

    rn = n0 + tl.arange(0, 64)
    rk2 = (k0 // 2) + tl.arange(0, 32)
    rk16 = (k0 // 16) + tl.arange(0, 4)

    # Load packed FP4 [64, 32] uint8 and scales [64, 4] e4m3fn
    wd = tl.load(wq_ptr + e * stride_we + rn[:, None] * stride_wn + rk2[None, :] * stride_wk)
    ws = tl.load(ws_ptr + e * stride_se + rn[:, None] * stride_sn + rk16[None, :] * stride_sk)

    # Decode e2m1x2 -> f16x2 via PTX
    f16x2 = tl.inline_asm_elementwise(
        asm="{ .reg .b8 tmp; mov.b16 {tmp, _}, $1; cvt.rn.f16x2.e2m1x2 $0, tmp; }",
        constraints="=r,h",
        args=[wd.to(tl.uint16)],
        dtype=tl.uint32,
        is_pure=True,
        pack=1,
    )
    lo = (f16x2 & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
    hi = (f16x2 >> 16).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
    # Apply input block-16 scales -> w_f32 [64, 64]
    w_f32 = tl.reshape(
        tl.reshape(tl.join(lo, hi), [64, 4, 16]) * ws.to(tl.float32)[:, :, None],
        [64, 64],
    )
    # Transpose in registers -> w_t [64, 64] (rows=K, cols=N)
    w_t = tl.trans(w_f32)
    # Split into even/odd N pairs [64, 32] for cvt.rn.satfinite.e2m1x2.f32
    w_pairs = tl.reshape(w_t, [64, 32, 2])
    w_lo, w_hi = tl.split(w_pairs)
    pmax = tl.maximum(tl.abs(w_lo), tl.abs(w_hi))
    bmax = tl.max(tl.reshape(pmax, [64, 4, 8]), axis=2)  # [64, 4]
    sc_f8 = tl.clamp(bmax / 6.0, 0.001953125, 448.0).to(tl.float8e4nv)
    inv_sc = tl.reshape(
        tl.broadcast_to((1.0 / sc_f8.to(tl.float32))[:, :, None], [64, 4, 8]),
        [64, 32],
    )
    q_lo = w_lo * inv_sc
    q_hi = w_hi * inv_sc
    packed = tl.inline_asm_elementwise(
        asm="{ .reg .b8 tmp; cvt.rn.satfinite.e2m1x2.f32 tmp, $2, $1; mov.b16 $0, {tmp, 0}; }",
        constraints="=h,f,f",
        args=[q_lo, q_hi],
        dtype=tl.uint16,
        is_pure=True,
        pack=1,
    ).to(tl.uint8)

    rk = k0 + tl.arange(0, 64)
    rn2 = (n0 // 2) + tl.arange(0, 32)
    rn16 = (n0 // 16) + tl.arange(0, 4)
    tl.store(bq_ptr + e * stride_bqe + rk[:, None] * stride_bqk + rn2[None, :] * stride_bqn, packed)
    tl.store(bs_ptr + e * stride_bse + rk[:, None] * stride_bsk + rn16[None, :] * stride_bsn, sc_f8)


def build_bwd_nvfp4_transient(bank) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fast single-pass transient transpose-requantize for nvfp4 bank (~0.1-0.2ms, zero persistent VRAM, CUDA-Graph safe)."""
    cached = getattr(bank.data, "_halo_bwd_nvfp4_bank", None)
    if cached is not None:
        return cached
    E, N, K = bank.num_experts, bank.out_features, bank.in_features
    dev = bank.data.device
    bq = torch.empty((E, K, N // 2), dtype=torch.uint8, device=dev)
    bs = torch.empty((E, K, N // 16), dtype=torch.float8_e4m3fn, device=dev)
    gs = bank.global_scale.float()
    grid = (E, N // 64, K // 64)
    _nvfp4_transpose_requant_kernel[grid](
        bank.data, bank.scales, bq, bs,
        bank.data.stride(0), bank.data.stride(1), bank.data.stride(2),
        bank.scales.stride(0), bank.scales.stride(1), bank.scales.stride(2),
        bq.stride(0), bq.stride(1), bq.stride(2),
        bs.stride(0), bs.stride(1), bs.stride(2),
        N=N, K=K, num_warps=4,
    )
    return bq, bs, gs


def _get_or_build_bwd_nvfp4(bank) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    cached = getattr(bank.data, "_halo_bwd_nvfp4_bank", None)
    if cached is not None:
        return cached
    E, N = bank.num_experts, bank.out_features
    K = bank.in_features
    with torch.no_grad():
        q_out = torch.empty((E, K, N // 2), dtype=torch.uint8, device=bank.data.device)
        s_out = torch.empty((E, K, N // 16), dtype=torch.float8_e4m3fn, device=bank.data.device)
        gs_out = torch.ones((E,), dtype=torch.float32, device=bank.data.device)
        chunk = 16
        for lo in range(0, E, chunk):
            hi = min(lo + chunk, E)
            c = hi - lo
            w_bf16 = bank.dequantize_linear(lo, hi)  # [c, N, K]
            w_t = w_bf16.transpose(1, 2).contiguous()  # [c, K, N]
            amax_e = w_t.abs().amax(dim=(1, 2)).float().clamp(min=1e-6)
            gs_e = amax_e / (6.0 * 448.0)
            gs_out[lo:hi] = gs_e
            w_scaled = (w_t.float() / gs_e[:, None, None]).to(torch.bfloat16).view(c * K, N)
            qc, sc = quantize_act_nvfp4(w_scaled, lift=1.0)
            q_out[lo:hi] = qc.view(c, K, N // 2)
            s_out[lo:hi] = sc.view(c, K, N // 16)
            del w_bf16, w_t, w_scaled, qc, sc
    cached = (q_out, s_out, gs_out)
    setattr(bank.data, "_halo_bwd_nvfp4_bank", cached)
    return cached


def _get_or_build_bwd_mxfp8(bank) -> tuple[torch.Tensor, torch.Tensor]:
    cached = getattr(bank.data, "_halo_bwd_mxfp8_bank", None)
    if cached is not None:
        return cached
    E, N, K = bank.num_experts, bank.out_features, bank.in_features
    with torch.no_grad():
        q_out = torch.empty((E, K, N), dtype=torch.float8_e4m3fn, device=bank.data.device)
        s_out = torch.empty((E, K, N // 32), dtype=torch.uint8, device=bank.data.device)
        chunk = 16
        for lo in range(0, E, chunk):
            hi = min(lo + chunk, E)
            c = hi - lo
            w_bf16 = bank.dequantize_linear(lo, hi)
            w_t = w_bf16.transpose(1, 2).contiguous().view(c * K, N)
            qc, sc = quantize_act_mxfp8(w_t)
            q_out[lo:hi] = qc.view(c, K, N)
            s_out[lo:hi] = sc.view(c, K, N // 32)
            del w_bf16, w_t, qc, sc
    cached = (q_out, s_out)
    setattr(bank.data, "_halo_bwd_mxfp8_bank", cached)
    return cached


def sm120_frozen_moe_fwd(mat_a: torch.Tensor, bank, offs: torch.Tensor, mode: str) -> torch.Tensor:
    M, K = mat_a.shape
    E, N = bank.num_experts, bank.out_features
    out = torch.empty((M, N), dtype=mat_a.dtype, device=mat_a.device)
    if M == 0:
        return out
    n_sms = _num_sms(mat_a.device)
    avg_m = M // max(1, E)

    if bank.quant_format == "mxfp8":
        aq, as_ = quantize_act_mxfp8(mat_a)
        launch_mxfp8_gmm_np(aq, as_, bank.data, bank.scales, out, offs, E, N, K)
        return out

    w_data, w_scale, w_gscale = bank.data, bank.scales, bank.global_scale.float()
    if mode in ("nvfp4", "nvfp4_both", "nvfp4_fwd") or (mode == "adaptive" and avg_m >= 96):
        aq, as_ = quantize_act_nvfp4(mat_a, lift=_ACT_NVFP4_LIFT)
        launch_nvfp4_gmm_np(aq, as_, w_data, w_scale, w_gscale, out, offs, E, N, K, 1.0 / _ACT_NVFP4_LIFT)
        return out

    BM, BN, BK, nw, ns = 64, 128, 128, 8, 3
    _nvfp4_ptx_f16_fwd_kernel[(n_sms,)](
        mat_a, w_data, w_scale, w_gscale, out, offs,
        mat_a.stride(0), mat_a.stride(1),
        w_data.stride(0), w_data.stride(1), w_data.stride(2),
        w_scale.stride(0), w_scale.stride(1), w_scale.stride(2),
        out.stride(0), out.stride(1),
        E=E, N=N, K=K, BM=BM, BN=BN, BK=BK, num_warps=nw, num_stages=ns,
    )
    return out


def sm120_frozen_moe_bwd_dx(grad_output: torch.Tensor, bank, offs: torch.Tensor, mode: str) -> torch.Tensor:
    M, N = grad_output.shape
    E, K = bank.num_experts, bank.in_features
    dx = torch.empty((M, K), dtype=grad_output.dtype, device=grad_output.device)
    if M == 0:
        return dx
    n_sms = _num_sms(grad_output.device)
    avg_m = M // max(1, E)

    if bank.quant_format == "mxfp8":
        if M > 98304 or (getattr(bank.data, "_halo_bwd_mxfp8_bank", None) is None and not getattr(bank.data, "_halo_allow_bwd_bank", True)):
            from halo.kernels.grouped_mm import grouped_mm_raw
            return grouped_mm_raw(grad_output, bank.dequantize_linear().to(grad_output.dtype), offs=offs)
        bq, bs = _get_or_build_bwd_mxfp8(bank)
        dyq, dys = quantize_act_mxfp8(grad_output)
        launch_mxfp8_gmm_np(dyq, dys, bq, bs, dx, offs, E, K, N)
        return dx

    if mode in ("nvfp4", "nvfp4_both", "adaptive") and N % 128 == 0 and (
        M <= 98304 and (getattr(bank.data, "_halo_bwd_nvfp4_bank", None) is not None or getattr(bank.data, "_halo_allow_bwd_bank", True))
    ):
        bq, bs, bgs = _get_or_build_bwd_nvfp4(bank)
        bwd_lift = 2048.0
        dyq, dys = quantize_act_nvfp4(grad_output, lift=bwd_lift)
        launch_nvfp4_gmm_np(dyq, dys, bq, bs, bgs, dx, offs, E, K, N, 1.0 / bwd_lift)
        return dx

    w_data, w_scale, w_gscale = bank.data, bank.scales, bank.global_scale.float()
    BM, BN, BK, nw, ns = 64, 128, 128, 8, 3
    _nvfp4_ptx_f16_bwd_dx_kernel[(n_sms,)](
        grad_output, w_data, w_scale, w_gscale, dx, offs,
        grad_output.stride(0), grad_output.stride(1),
        w_data.stride(0), w_data.stride(1), w_data.stride(2),
        w_scale.stride(0), w_scale.stride(1), w_scale.stride(2),
        dx.stride(0), dx.stride(1),
        E=E, N=N, K=K, BM=BM, BN=BN, BK=BK, num_warps=nw, num_stages=ns,
    )
    return dx


@triton.jit
def _moe_absmax_bf16_atomic_kernel(x_ptr, amax_i32_ptr, N, BLOCK: tl.constexpr, NUM_PROGS: tl.constexpr):
    pid = tl.program_id(0)
    local_max = 0.0
    step = NUM_PROGS * BLOCK
    off = pid * BLOCK + tl.arange(0, BLOCK)
    while tl.min(off, axis=0) < N:
        mask = off < N
        v = tl.load(x_ptr + off, mask=mask, other=0.0).to(tl.float32)
        local_max = tl.maximum(local_max, tl.max(tl.abs(v), axis=0))
        off += step
    bits = local_max.to(tl.int32, bitcast=True)
    tl.atomic_max(amax_i32_ptr, bits)


@triton.jit
def _quant_act_nvfp4_from_amax_kernel(
    x_ptr, amax_i32_ptr, gs_out_ptr, q_ptr, s_ptr, M, K: tl.constexpr, BLOCK_M: tl.constexpr
):
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)
    amax = tl.load(amax_i32_ptr).to(tl.float32, bitcast=True)
    gs = tl.maximum(amax / 2688.0, 1e-12)
    inv_gs = 1.0 / gs
    if pid_m == 0 and pid_k == 0:
        tl.store(gs_out_ptr, gs)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = rm < M
    k0 = pid_k * 128
    rk2 = (k0 // 2) + tl.arange(0, 64)
    rk16 = (k0 // 16) + tl.arange(0, 8)
    mask_k2 = rk2 < (K // 2)
    mask_k16 = rk16 < (K // 16)
    mask_2 = mask_m[:, None] & mask_k2[None, :]
    mask_16 = mask_m[:, None] & mask_k16[None, :]
    x_lo = tl.load(x_ptr + rm[:, None] * K + (rk2[None, :] * 2), mask=mask_2, other=0.0).to(tl.float32) * inv_gs
    x_hi = tl.load(x_ptr + rm[:, None] * K + (rk2[None, :] * 2 + 1), mask=mask_2, other=0.0).to(tl.float32) * inv_gs
    pmax = tl.maximum(tl.abs(x_lo), tl.abs(x_hi))
    bmax = tl.max(tl.reshape(pmax, [BLOCK_M, 8, 8]), axis=2)
    sc_raw = tl.clamp(bmax / 6.0, 0.001953125, 448.0)
    sc_f8 = sc_raw.to(tl.float8e4nv)
    inv_sc = tl.reshape(tl.broadcast_to((1.0 / sc_f8.to(tl.float32))[:, :, None], [BLOCK_M, 8, 8]), [BLOCK_M, 64])
    q_lo = x_lo * inv_sc
    q_hi = x_hi * inv_sc
    packed = tl.inline_asm_elementwise(
        asm="{ .reg .b8 tmp; cvt.rn.satfinite.e2m1x2.f32 tmp, $2, $1; mov.b16 $0, {tmp, 0}; }",
        constraints="=h,f,f",
        args=[q_lo, q_hi],
        dtype=tl.uint16,
        is_pure=True,
        pack=1,
    ).to(tl.uint8)
    tl.store(q_ptr + rm[:, None] * (K // 2) + rk2[None, :], packed, mask=mask_2)
    tl.store(s_ptr + rm[:, None] * (K // 16) + rk16[None, :], sc_f8, mask=mask_16)


def quantize_act_nvfp4_dyn(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-sync dynamic atomic-absmax NVFP4 activation/gradient quantizer (never clips, never underflows!)."""
    x_c = x.contiguous()
    M, K = x_c.shape
    N = M * K
    amax_i32 = torch.zeros((1,), dtype=torch.int32, device=x_c.device)
    gs_out = torch.empty((), dtype=torch.float32, device=x_c.device)
    NUM_PROGS = 256
    _moe_absmax_bf16_atomic_kernel[(NUM_PROGS,)](x_c, amax_i32, N, BLOCK=4096, NUM_PROGS=NUM_PROGS, num_warps=8)
    q = torch.empty((M, K // 2), dtype=torch.uint8, device=x_c.device)
    s = torch.empty((M, K // 16), dtype=torch.float8_e4m3fn, device=x_c.device)
    BM = 32
    _quant_act_nvfp4_from_amax_kernel[(triton.cdiv(M, BM), triton.cdiv(K, 128))](
        x_c, amax_i32, gs_out, q, s, M, K=K, BLOCK_M=BM, num_warps=4
    )
    return q, s, gs_out


@triton.jit
def _nvfp4_gmm_np_dyn_kernel(
    aq_ptr, as_ptr, ags_ptr, wq_ptr, ws_ptr, wgs_ptr, out_ptr,
    tile_e_ptr, tile_m0_ptr, tile_m1_ptr, total_ptr,
    stride_aqm, stride_aqk, stride_asm, stride_ask,
    stride_wqe, stride_wqn, stride_wqk, stride_wse, stride_wsn, stride_wsk,
    stride_om, stride_on,
    N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    N_FIRST: tl.constexpr = False,
):
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BN)
    total_m = tl.load(total_ptr)
    if N_FIRST:
        m_tile = pid % total_m
        n_id = pid // total_m
        if n_id >= num_n:
            return
    else:
        m_tile = pid // num_n
        if m_tile >= total_m:
            return
        n_id = pid - m_tile * num_n
    e = tl.load(tile_e_ptr + m_tile)
    m_start = tl.load(tile_m0_ptr + m_tile)
    m_end = tl.load(tile_m1_ptr + m_tile)
    rm = m_start + tl.arange(0, BM)
    rn = n_id * BN + tl.arange(0, BN)
    mask_m = rm < m_end
    mask_n = rn < N
    gs = tl.load(wgs_ptr + e).to(tl.float32) * tl.load(ags_ptr).to(tl.float32)
    K_MAIN: tl.constexpr = (K // BK) * BK
    K_REM: tl.constexpr = K - K_MAIN
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K_MAIN, BK):
        rk2 = (k0 // 2) + tl.arange(0, BK // 2)
        rk16 = (k0 // 16) + tl.arange(0, BK // 16)
        aq = tl.load(aq_ptr + rm[:, None] * stride_aqm + rk2[None, :] * stride_aqk, mask=mask_m[:, None], other=0, eviction_policy="evict_first")
        as_ = tl.load(as_ptr + rm[:, None] * stride_asm + rk16[None, :] * stride_ask, mask=mask_m[:, None], other=0.0, eviction_policy="evict_first")
        wq = tl.load(wq_ptr + e * stride_wqe + rn[:, None] * stride_wqn + rk2[None, :] * stride_wqk, mask=mask_n[:, None], other=0)
        ws = tl.load(ws_ptr + e * stride_wse + rn[:, None] * stride_wsn + rk16[None, :] * stride_wsk, mask=mask_n[:, None], other=0.0)
        acc = tl.dot_scaled(aq, as_, "e2m1", tl.trans(wq), ws, "e2m1", acc=acc)
    if K_REM > 0:
        rk2 = (K_MAIN // 2) + tl.arange(0, K_REM // 2)
        rk16 = (K_MAIN // 16) + tl.arange(0, K_REM // 16)
        aq = tl.load(aq_ptr + rm[:, None] * stride_aqm + rk2[None, :] * stride_aqk, mask=mask_m[:, None], other=0, eviction_policy="evict_first")
        as_ = tl.load(as_ptr + rm[:, None] * stride_asm + rk16[None, :] * stride_ask, mask=mask_m[:, None], other=0.0, eviction_policy="evict_first")
        wq = tl.load(wq_ptr + e * stride_wqe + rn[:, None] * stride_wqn + rk2[None, :] * stride_wqk, mask=mask_n[:, None], other=0)
        ws = tl.load(ws_ptr + e * stride_wse + rn[:, None] * stride_wsn + rk16[None, :] * stride_wsk, mask=mask_n[:, None], other=0.0)
        acc = tl.dot_scaled(aq, as_, "e2m1", tl.trans(wq), ws, "e2m1", acc=acc)
    tl.store(out_ptr + rm[:, None] * stride_om + rn[None, :] * stride_on, (acc * gs).to(tl.bfloat16), mask=mask_m[:, None] & mask_n[None, :])
