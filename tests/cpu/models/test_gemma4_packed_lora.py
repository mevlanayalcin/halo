import pytest
import torch
import torch.nn.functional as F

from halo.models.families.gemma4 import (
    _gemma4_pack_frozen_weights,
    _Gemma4Packed1ProjLinearLoRAFn,
    _Gemma4Packed2ProjLinearLoRAFn,
    _Gemma4Packed3ProjLinearLoRAFn,
)


def test_gemma4_packed_2proj_qk_lora_parity():
    torch.manual_seed(0)
    B, S, H, r = 2, 7, 32, 8
    wq, wk = 64, 16
    for dt_x, dt_w, tol in [
        (torch.float64, torch.float64, 1e-10),
        (torch.float32, torch.float32, 1e-4),
        (torch.bfloat16, torch.float32, 5e-2),
    ]:
        for req_x in (True, False):
            x = torch.randn(B, S, H, dtype=dt_x, requires_grad=req_x)
            w_q = torch.randn(wq, H, dtype=dt_x)
            w_k = torch.randn(wk, H, dtype=dt_x)
            w_pk = torch.cat((w_q, w_k), dim=0).contiguous()
            wa1 = torch.randn(r, H, dtype=dt_w, requires_grad=True)
            wa2 = torch.randn(r, H, dtype=dt_w, requires_grad=True)
            wb1 = torch.randn(wq, r, dtype=dt_w, requires_grad=True)
            wb2 = torch.randn(wk, r, dtype=dt_w, requires_grad=True)
            s1, s2 = 2.0, 1.5

            q, k = _Gemma4Packed2ProjLinearLoRAFn.apply(x, w_pk, (wq, wk), wa1, wa2, wb1, wb2, s1, s2)
            ((q.float() ** 2).sum() + 0.7 * (k.float() ** 2).sum()).backward()
            g_opt = (x.grad.clone() if req_x else None, wa1.grad.clone(), wa2.grad.clone(), wb1.grad.clone(), wb2.grad.clone())

            xr = x.detach().clone().requires_grad_(req_x)
            wa1r, wa2r = wa1.detach().clone().requires_grad_(True), wa2.detach().clone().requires_grad_(True)
            wb1r, wb2r = wb1.detach().clone().requires_grad_(True), wb2.detach().clone().requires_grad_(True)
            qr = F.linear(xr, w_q) + F.linear(F.linear(xr, wa1r.to(dt_x)) * s1, wb1r.to(dt_x))
            kr = F.linear(xr, w_k) + F.linear(F.linear(xr, wa2r.to(dt_x)) * s2, wb2r.to(dt_x))
            ((qr.float() ** 2).sum() + 0.7 * (kr.float() ** 2).sum()).backward()
            g_ref = (xr.grad, wa1r.grad, wa2r.grad, wb1r.grad, wb2r.grad)

            for yo, yr in ((q, qr), (k, kr)):
                d = (yo.float() - yr.float()).abs().max().item()
                rel = d / (yr.float().abs().max().item() + 1e-8)
                assert d <= tol or rel <= tol
            for go, gr_t in zip(g_opt, g_ref, strict=True):
                if go is None:
                    assert gr_t is None
                else:
                    d = (go.float() - gr_t.float()).abs().max().item()
                    rel = d / (gr_t.float().abs().max().item() + 1e-8)
                    assert d <= tol or rel <= tol


def test_gemma4_packed_3proj_qkv_and_1proj_o_parity():
    torch.manual_seed(1)
    B, S, H, r = 2, 7, 32, 8
    wq, wk, wv = 64, 32, 32
    x = torch.randn(B, S, H, dtype=torch.float64, requires_grad=True)
    w_q = torch.randn(wq, H, dtype=torch.float64)
    w_k = torch.randn(wk, H, dtype=torch.float64)
    w_v = torch.randn(wv, H, dtype=torch.float64)
    w_pk = torch.cat((w_q, w_k, w_v), dim=0).contiguous()
    wa1 = torch.randn(r, H, dtype=torch.float64, requires_grad=True)
    wa2 = torch.randn(r, H, dtype=torch.float64, requires_grad=True)
    wa3 = torch.randn(r, H, dtype=torch.float64, requires_grad=True)
    wb1 = torch.randn(wq, r, dtype=torch.float64, requires_grad=True)
    wb2 = torch.randn(wk, r, dtype=torch.float64, requires_grad=True)
    wb3 = torch.randn(wv, r, dtype=torch.float64, requires_grad=True)

    q, k, v = _Gemma4Packed3ProjLinearLoRAFn.apply(x, w_pk, (wq, wk, wv), wa1, wa2, wa3, wb1, wb2, wb3, 2.0, 1.5, 0.5)
    ((q ** 2).sum() + 0.7 * (k ** 2).sum() + 1.3 * (v ** 2).sum()).backward()

    xr = x.detach().clone().requires_grad_(True)
    wa1r, wa2r, wa3r = [t.detach().clone().requires_grad_(True) for t in (wa1, wa2, wa3)]
    wb1r, wb2r, wb3r = [t.detach().clone().requires_grad_(True) for t in (wb1, wb2, wb3)]
    qr = F.linear(xr, w_q) + F.linear(F.linear(xr, wa1r) * 2.0, wb1r)
    kr = F.linear(xr, w_k) + F.linear(F.linear(xr, wa2r) * 1.5, wb2r)
    vr = F.linear(xr, w_v) + F.linear(F.linear(xr, wa3r) * 0.5, wb3r)
    ((qr ** 2).sum() + 0.7 * (kr ** 2).sum() + 1.3 * (vr ** 2).sum()).backward()

    assert (q - qr).abs().max().item() < 1e-10
    assert (x.grad - xr.grad).abs().max().item() < 1e-10
    assert (wa1.grad - wa1r.grad).abs().max().item() < 1e-10
    assert (wb3.grad - wb3r.grad).abs().max().item() < 1e-10

    # 1-proj + weight packer
    owner = torch.nn.Module()
    lq, lk, lv = torch.nn.Linear(16, 32, bias=False), torch.nn.Linear(16, 8, bias=False), torch.nn.Linear(16, 8, bias=False)
    w_ref = lq.weight.clone()
    wp, widths = _gemma4_pack_frozen_weights(owner, "_pk", (lq, lk, lv))
    assert widths == (32, 8, 8) and torch.equal(lq.weight, w_ref)

    x1 = torch.randn(B, S, H, dtype=torch.float64, requires_grad=True)
    w1 = torch.randn(H, H, dtype=torch.float64)
    wa = torch.randn(r, H, dtype=torch.float64, requires_grad=True)
    wb = torch.randn(H, r, dtype=torch.float64, requires_grad=True)
    y1 = _Gemma4Packed1ProjLinearLoRAFn.apply(x1, w1, wa, wb, 2.0)
    (y1 ** 2).sum().backward()
    x1r, war, wbr = x1.detach().clone().requires_grad_(True), wa.detach().clone().requires_grad_(True), wb.detach().clone().requires_grad_(True)
    y1r = F.linear(x1r, w1) + F.linear(F.linear(x1r, war) * 2.0, wbr)
    (y1r ** 2).sum().backward()
    assert (y1 - y1r).abs().max().item() < 1e-10
    assert (x1.grad - x1r.grad).abs().max().item() < 1e-10
    assert (wa.grad - war.grad).abs().max().item() < 1e-10
    assert (wb.grad - wbr.grad).abs().max().item() < 1e-10


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
