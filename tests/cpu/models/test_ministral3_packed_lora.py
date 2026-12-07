import pytest
import torch
import torch.nn.functional as F

from halo.models.families.mistral4 import (
    _cached_llama4_attn_scale,
    _M3FusedPackedLoRAMLPFn,
    _M3Packed1ProjLinearLoRAFn,
    _M3Packed2ProjLinearLoRAFn,
    _M3Packed3ProjLinearLoRAFn,
)


def test_packed_2proj_linear_lora_parity():
    torch.manual_seed(0)
    B, S, H, I, r = 2, 7, 32, 48, 8
    for dt_x, dt_w, tol in [
        (torch.float64, torch.float64, 1e-10),
        (torch.float32, torch.float32, 1e-4),
        (torch.bfloat16, torch.float32, 5e-2),
    ]:
        for req_x in (True, False):
            x = torch.randn(B, S, H, dtype=dt_x, requires_grad=req_x)
            wg = torch.randn(I, H, dtype=dt_x)
            wu = torch.randn(I, H, dtype=dt_x)
            w_pk = torch.cat((wg, wu), dim=0).contiguous()
            wa1 = torch.randn(r, H, dtype=dt_w, requires_grad=True)
            wa2 = torch.randn(r, H, dtype=dt_w, requires_grad=True)
            wb1 = torch.randn(I, r, dtype=dt_w, requires_grad=True)
            wb2 = torch.randn(I, r, dtype=dt_w, requires_grad=True)
            s1, s2 = 2.0, 1.5

            y_opt = _M3Packed2ProjLinearLoRAFn.apply(x, w_pk, (I, I), wa1, wa2, wb1, wb2, s1, s2)
            (y_opt.float() ** 2).sum().backward()
            g_opt = (x.grad.clone() if req_x else None, wa1.grad.clone(), wa2.grad.clone(), wb1.grad.clone(), wb2.grad.clone())

            xr = x.detach().clone().requires_grad_(req_x)
            wa1r = wa1.detach().clone().requires_grad_(True)
            wa2r = wa2.detach().clone().requires_grad_(True)
            wb1r = wb1.detach().clone().requires_grad_(True)
            wb2r = wb2.detach().clone().requires_grad_(True)
            gr = F.linear(xr, wg) + F.linear(F.linear(xr, wa1r.to(dt_x)) * s1, wb1r.to(dt_x))
            ur = F.linear(xr, wu) + F.linear(F.linear(xr, wa2r.to(dt_x)) * s2, wb2r.to(dt_x))
            y_ref = torch.cat((gr, ur), dim=-1)
            (y_ref.float() ** 2).sum().backward()
            g_ref = (xr.grad, wa1r.grad, wa2r.grad, wb1r.grad, wb2r.grad)

            yd = (y_opt.float() - y_ref.float()).abs().max().item()
            yrel = yd / (y_ref.float().abs().max().item() + 1e-8)
            assert yd <= tol or yrel <= tol
            for go, gr_t in zip(g_opt, g_ref, strict=True):
                if go is None:
                    assert gr_t is None
                else:
                    d = (go.float() - gr_t.float()).abs().max().item()
                    rel = d / (gr_t.float().abs().max().item() + 1e-8)
                    assert d <= tol or rel <= tol


def test_packed_3proj_qkv_strided_views_and_1proj_parity():
    torch.manual_seed(1)
    B, S, H, r = 2, 5, 32, 8
    wq, wk, wv = 32, 16, 16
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
    q, k, v = _M3Packed3ProjLinearLoRAFn.apply(x, w_pk, (wq, wk, wv), wa1, wa2, wa3, wb1, wb2, wb3, 2.0, 1.5, 0.5)
    qv = q.view(B, S, 4, 8).transpose(1, 2)
    kv = k.view(B, S, 2, 8).transpose(1, 2)
    vv = v.view(B, S, 2, 8).transpose(1, 2)
    assert qv.stride(-1) == 1 and kv.stride(-1) == 1 and vv.stride(-1) == 1
    ((qv ** 2).sum() + 0.7 * (kv ** 2).sum() + 1.3 * (vv ** 2).sum()).backward()

    xr = x.detach().clone().requires_grad_(True)
    wa1r, wa2r, wa3r = [t.detach().clone().requires_grad_(True) for t in (wa1, wa2, wa3)]
    wb1r, wb2r, wb3r = [t.detach().clone().requires_grad_(True) for t in (wb1, wb2, wb3)]
    qr = (F.linear(xr, w_q) + F.linear(F.linear(xr, wa1r) * 2.0, wb1r)).view(B, S, 4, 8).transpose(1, 2)
    kr = (F.linear(xr, w_k) + F.linear(F.linear(xr, wa2r) * 1.5, wb2r)).view(B, S, 2, 8).transpose(1, 2)
    vr = (F.linear(xr, w_v) + F.linear(F.linear(xr, wa3r) * 0.5, wb3r)).view(B, S, 2, 8).transpose(1, 2)
    ((qr ** 2).sum() + 0.7 * (kr ** 2).sum() + 1.3 * (vr ** 2).sum()).backward()
    assert (qv - qr).abs().max().item() < 1e-10
    assert (x.grad - xr.grad).abs().max().item() < 1e-10
    assert (wa1.grad - wa1r.grad).abs().max().item() < 1e-10
    assert (wb3.grad - wb3r.grad).abs().max().item() < 1e-10

    # 1-proj
    x1 = torch.randn(B, S, H, dtype=torch.float64, requires_grad=True)
    w1 = torch.randn(H, H, dtype=torch.float64)
    wa = torch.randn(r, H, dtype=torch.float64, requires_grad=True)
    wb = torch.randn(H, r, dtype=torch.float64, requires_grad=True)
    y1 = _M3Packed1ProjLinearLoRAFn.apply(x1, w1, wa, wb, 2.0)
    (y1 ** 2).sum().backward()
    x1r = x1.detach().clone().requires_grad_(True)
    war = wa.detach().clone().requires_grad_(True)
    wbr = wb.detach().clone().requires_grad_(True)
    y1r = F.linear(x1r, w1) + F.linear(F.linear(x1r, war) * 2.0, wbr)
    (y1r ** 2).sum().backward()
    assert (y1 - y1r).abs().max().item() < 1e-10
    assert (x1.grad - x1r.grad).abs().max().item() < 1e-10
    assert (wa.grad - war.grad).abs().max().item() < 1e-10
    assert (wb.grad - wbr.grad).abs().max().item() < 1e-10


def test_cached_llama4_attn_scale():
    calls = 0

    class _FakeMod:
        @staticmethod
        def get_llama_4_attn_scale(position_ids, beta, orig_max):
            nonlocal calls
            calls += 1
            return position_ids.float() * beta + float(orig_max)

    pos = torch.arange(16).unsqueeze(0)
    v1 = _cached_llama4_attn_scale(_FakeMod, pos, 0.1, 16384)
    v2 = _cached_llama4_attn_scale(_FakeMod, pos, 0.1, 16384)
    assert calls == 1 and v1 is v2
    pos.add_(1)
    v3 = _cached_llama4_attn_scale(_FakeMod, pos, 0.1, 16384)
    assert calls == 2 and not torch.equal(v1, v3)


@pytest.mark.parametrize("save_gu", [True, False])
@pytest.mark.parametrize("with_dropout", [False, True])
def test_m3_fused_packed_lora_mlp_parity(save_gu: bool, with_dropout: bool):
    torch.manual_seed(17)
    B, S, H, inter, r = 2, 5, 16, 24, 4
    sg, su, sd = 0.5, 0.75, 0.25
    w_g = torch.randn(inter, H)
    w_u = torch.randn(inter, H)
    w_gu = torch.cat((w_g, w_u), dim=0).contiguous()
    w_d = torch.randn(H, inter)
    wa_g0 = torch.randn(r, H)
    wa_u0 = torch.randn(r, H)
    wb_g0 = torch.randn(inter, r)
    wb_u0 = torch.randn(inter, r)
    wa_d0 = torch.randn(r, inter)
    wb_d0 = torch.randn(H, r)
    x0 = torch.randn(B, S, H)
    xl0 = torch.randn(B, S, H) if with_dropout else None
    gy = torch.randn(B, S, H)

    # Reference
    xr = x0.clone().requires_grad_(True)
    xlr = xl0.clone().requires_grad_(True) if with_dropout else None
    xl_in = xlr if with_dropout else xr
    wag_r, wau_r = wa_g0.clone().requires_grad_(True), wa_u0.clone().requires_grad_(True)
    wbg_r, wbu_r = wb_g0.clone().requires_grad_(True), wb_u0.clone().requires_grad_(True)
    wad_r, wbd_r = wa_d0.clone().requires_grad_(True), wb_d0.clone().requires_grad_(True)
    g_r = F.linear(xr, w_g) + F.linear(F.linear(xl_in, wag_r), wbg_r) * sg
    u_r = F.linear(xr, w_u) + F.linear(F.linear(xl_in, wau_r), wbu_r) * su
    act_r = F.silu(g_r) * u_r
    y_r = F.linear(act_r, w_d) + F.linear(F.linear(act_r, wad_r), wbd_r) * sd
    y_r.backward(gy)

    # Optimized fused MLP
    xo = x0.clone().requires_grad_(True)
    xlo = xl0.clone().requires_grad_(True) if with_dropout else None
    wag_o, wau_o = wa_g0.clone().requires_grad_(True), wa_u0.clone().requires_grad_(True)
    wbg_o, wbu_o = wb_g0.clone().requires_grad_(True), wb_u0.clone().requires_grad_(True)
    wad_o, wbd_o = wa_d0.clone().requires_grad_(True), wb_d0.clone().requires_grad_(True)
    y_o = _M3FusedPackedLoRAMLPFn.apply(
        xo, w_gu, (inter, inter), w_d, wag_o, wau_o, wbg_o, wbu_o, wad_o, wbd_o, sg, su, sd, xlo, save_gu
    )
    y_o.backward(gy)

    assert torch.allclose(y_o, y_r, atol=1e-4, rtol=1e-4)
    pairs = [
        (xo.grad, xr.grad),
        (wag_o.grad, wag_r.grad),
        (wau_o.grad, wau_r.grad),
        (wbg_o.grad, wbg_r.grad),
        (wbu_o.grad, wbu_r.grad),
        (wad_o.grad, wad_r.grad),
        (wbd_o.grad, wbd_r.grad),
    ]
    if with_dropout:
        pairs.append((xlo.grad, xlr.grad))
    for go, gr in pairs:
        assert torch.allclose(go, gr, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("save_gu", [True, False])
def test_m3_fused_packed_lora_mlp_down_dropout_parity(save_gu: bool):
    torch.manual_seed(29)
    B, S, H, inter, r = 2, 4, 16, 24, 4
    sg, su, sd, drop_p, seed = 0.5, 0.75, 0.25, 0.25, 12345
    w_g, w_u = torch.randn(inter, H), torch.randn(inter, H)
    w_gu = torch.cat((w_g, w_u), dim=0).contiguous()
    w_d = torch.randn(H, inter)
    wa_g0, wa_u0 = torch.randn(r, H), torch.randn(r, H)
    wb_g0, wb_u0 = torch.randn(inter, r), torch.randn(inter, r)
    wa_d0, wb_d0 = torch.randn(r, inter), torch.randn(H, r)
    x0, gy = torch.randn(B, S, H), torch.randn(B, S, H)

    xr = x0.clone().requires_grad_(True)
    wag_r, wau_r = wa_g0.clone().requires_grad_(True), wa_u0.clone().requires_grad_(True)
    wbg_r, wbu_r = wb_g0.clone().requires_grad_(True), wb_u0.clone().requires_grad_(True)
    wad_r, wbd_r = wa_d0.clone().requires_grad_(True), wb_d0.clone().requires_grad_(True)
    g_r = F.linear(xr, w_g) + F.linear(F.linear(xr, wag_r), wbg_r) * sg
    u_r = F.linear(xr, w_u) + F.linear(F.linear(xr, wau_r), wbu_r) * su
    act_r = F.silu(g_r) * u_r
    gen = torch.Generator().manual_seed(seed)
    keep = torch.rand((B * S, inter), generator=gen, dtype=torch.float32) >= drop_p
    act_dr = torch.where(keep.view(B, S, inter), act_r / (1.0 - drop_p), torch.zeros_like(act_r))
    y_r = F.linear(act_r, w_d) + F.linear(F.linear(act_dr, wad_r), wbd_r) * sd
    y_r.backward(gy)

    xo = x0.clone().requires_grad_(True)
    wag_o, wau_o = wa_g0.clone().requires_grad_(True), wa_u0.clone().requires_grad_(True)
    wbg_o, wbu_o = wb_g0.clone().requires_grad_(True), wb_u0.clone().requires_grad_(True)
    wad_o, wbd_o = wa_d0.clone().requires_grad_(True), wb_d0.clone().requires_grad_(True)
    y_o = _M3FusedPackedLoRAMLPFn.apply(
        xo, w_gu, (inter, inter), w_d, wag_o, wau_o, wbg_o, wbu_o, wad_o, wbd_o, sg, su, sd, None, save_gu, drop_p, seed
    )
    y_o.backward(gy)

    assert torch.allclose(y_o, y_r, atol=1e-4, rtol=1e-4)
    for go, gr in [
        (xo.grad, xr.grad),
        (wag_o.grad, wag_r.grad),
        (wau_o.grad, wau_r.grad),
        (wbg_o.grad, wbg_r.grad),
        (wbu_o.grad, wbu_r.grad),
        (wad_o.grad, wad_r.grad),
        (wbd_o.grad, wbd_r.grad),
    ]:
        assert torch.allclose(go, gr, atol=1e-4, rtol=1e-4)


def test_m3_packed_3proj_1proj_philox_dropout_parity():
    torch.manual_seed(37)
    B, S, H, d1, d2, d3, r = 2, 4, 16, 12, 8, 8, 4
    s1, s2, s3, dp, seed = 0.5, 0.25, 0.75, 0.25, 54321
    w1, w2, w3 = torch.randn(d1, H), torch.randn(d2, H), torch.randn(d3, H)
    wp = torch.cat((w1, w2, w3), dim=0).contiguous()
    wa1, wa2, wa3 = torch.randn(r, H), torch.randn(r, H), torch.randn(r, H)
    wb1, wb2, wb3 = torch.randn(d1, r), torch.randn(d2, r), torch.randn(d3, r)
    x0 = torch.randn(B, S, H)
    gq, gk, gv = torch.randn(B, S, d1), torch.randn(B, S, d2), torch.randn(B, S, d3)

    gen = torch.Generator().manual_seed(seed)
    keep = torch.rand((B * S, H), generator=gen, dtype=torch.float32) >= dp
    xr = x0.clone().requires_grad_(True)
    xdr = torch.where(keep.view(B, S, H), xr / (1.0 - dp), torch.zeros_like(xr))
    wa1r, wa2r, wa3r = wa1.clone().requires_grad_(True), wa2.clone().requires_grad_(True), wa3.clone().requires_grad_(True)
    wb1r, wb2r, wb3r = wb1.clone().requires_grad_(True), wb2.clone().requires_grad_(True), wb3.clone().requires_grad_(True)
    qr = F.linear(xr, w1) + F.linear(F.linear(xdr, wa1r), wb1r) * s1
    kr = F.linear(xr, w2) + F.linear(F.linear(xdr, wa2r), wb2r) * s2
    vr = F.linear(xr, w3) + F.linear(F.linear(xdr, wa3r), wb3r) * s3
    ((qr * gq).sum() + (kr * gk).sum() + (vr * gv).sum()).backward()

    xo = x0.clone().requires_grad_(True)
    wa1o, wa2o, wa3o = wa1.clone().requires_grad_(True), wa2.clone().requires_grad_(True), wa3.clone().requires_grad_(True)
    wb1o, wb2o, wb3o = wb1.clone().requires_grad_(True), wb2.clone().requires_grad_(True), wb3.clone().requires_grad_(True)
    qo, ko, vo = _M3Packed3ProjLinearLoRAFn.apply(
        xo, wp, (d1, d2, d3), wa1o, wa2o, wa3o, wb1o, wb2o, wb3o, s1, s2, s3, None, dp, seed
    )
    ((qo * gq).sum() + (ko * gk).sum() + (vo * gv).sum()).backward()

    assert torch.allclose(qo, qr, atol=1e-4, rtol=1e-4)
    assert torch.allclose(ko, kr, atol=1e-4, rtol=1e-4)
    assert torch.allclose(vo, vr, atol=1e-4, rtol=1e-4)
    for go, gr in [
        (xo.grad, xr.grad),
        (wa1o.grad, wa1r.grad),
        (wa2o.grad, wa2r.grad),
        (wa3o.grad, wa3r.grad),
        (wb1o.grad, wb1r.grad),
        (wb2o.grad, wb2r.grad),
        (wb3o.grad, wb3r.grad),
    ]:
        assert torch.allclose(go, gr, atol=1e-4, rtol=1e-4)

    # Also test 1-proj Philox dropout
    x1r = x0.clone().requires_grad_(True)
    x1dr = torch.where(keep.view(B, S, H), x1r / (1.0 - dp), torch.zeros_like(x1r))
    wa1r2, wb1r2 = wa1.clone().requires_grad_(True), wb1.clone().requires_grad_(True)
    y1r = F.linear(x1r, w1) + F.linear(F.linear(x1dr, wa1r2), wb1r2) * s1
    y1r.backward(gq)

    x1o = x0.clone().requires_grad_(True)
    wa1o2, wb1o2 = wa1.clone().requires_grad_(True), wb1.clone().requires_grad_(True)
    y1o = _M3Packed1ProjLinearLoRAFn.apply(x1o, w1, wa1o2, wb1o2, s1, None, dp, seed)
    y1o.backward(gq)
    assert torch.allclose(y1o, y1r, atol=1e-4, rtol=1e-4)
    for go, gr in [(x1o.grad, x1r.grad), (wa1o2.grad, wa1r2.grad), (wb1o2.grad, wb1r2.grad)]:
        assert torch.allclose(go, gr, atol=1e-4, rtol=1e-4)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
