import pytest
import torch
import torch.nn.functional as F
import transformers.models.gpt_oss.modeling_gpt_oss as gpt_oss_modeling

from halo.models.families.gpt_oss import (
    _gptoss_pack_frozen_weights,
    _GptOssPacked1ProjLinearLoRAFn,
    _GptOssPacked3ProjLinearLoRAFn,
)


def test_gptoss_packed_3proj_lora_parity_with_and_without_bias():
    torch.manual_seed(0)
    B, S, H, r = 2, 7, 32, 8
    wq, wk, wv = 64, 16, 16
    for with_bias in (True, False):
        for dt_x, dt_w, tol in [
            (torch.float64, torch.float64, 1e-10),
            (torch.float32, torch.float32, 1e-4),
            (torch.bfloat16, torch.float32, 5e-2),
        ]:
            for req_x in (True, False):
                x = torch.randn(B, S, H, dtype=dt_x, requires_grad=req_x)
                w_q = torch.randn(wq, H, dtype=dt_x)
                w_k = torch.randn(wk, H, dtype=dt_x)
                w_v = torch.randn(wv, H, dtype=dt_x)
                w_pk = torch.cat((w_q, w_k, w_v), dim=0).contiguous()
                if with_bias:
                    b_q = torch.randn(wq, dtype=dt_x)
                    b_k = torch.randn(wk, dtype=dt_x)
                    b_v = torch.randn(wv, dtype=dt_x)
                    b_pk = torch.cat((b_q, b_k, b_v), dim=0).contiguous()
                else:
                    b_q = b_k = b_v = b_pk = None
                wa1 = torch.randn(r, H, dtype=dt_w, requires_grad=True)
                wa2 = torch.randn(r, H, dtype=dt_w, requires_grad=True)
                wa3 = torch.randn(r, H, dtype=dt_w, requires_grad=True)
                wb1 = torch.randn(wq, r, dtype=dt_w, requires_grad=True)
                wb2 = torch.randn(wk, r, dtype=dt_w, requires_grad=True)
                wb3 = torch.randn(wv, r, dtype=dt_w, requires_grad=True)
                s1, s2, s3 = 2.0, 1.5, 0.5

                q, k, v = _GptOssPacked3ProjLinearLoRAFn.apply(
                    x, w_pk, b_pk, (wq, wk, wv), wa1, wa2, wa3, wb1, wb2, wb3, s1, s2, s3
                )
                ((q.float() ** 2).sum() + 0.7 * (k.float() ** 2).sum() + 1.3 * (v.float() ** 2).sum()).backward()
                g_opt = (
                    x.grad.clone() if req_x else None,
                    wa1.grad.clone(), wa2.grad.clone(), wa3.grad.clone(),
                    wb1.grad.clone(), wb2.grad.clone(), wb3.grad.clone(),
                )

                xr = x.detach().clone().requires_grad_(req_x)
                wa1r, wa2r, wa3r = [t.detach().clone().requires_grad_(True) for t in (wa1, wa2, wa3)]
                wb1r, wb2r, wb3r = [t.detach().clone().requires_grad_(True) for t in (wb1, wb2, wb3)]
                qr = F.linear(xr, w_q, b_q) + F.linear(F.linear(xr, wa1r.to(dt_x)) * s1, wb1r.to(dt_x))
                kr = F.linear(xr, w_k, b_k) + F.linear(F.linear(xr, wa2r.to(dt_x)) * s2, wb2r.to(dt_x))
                vr = F.linear(xr, w_v, b_v) + F.linear(F.linear(xr, wa3r.to(dt_x)) * s3, wb3r.to(dt_x))
                ((qr.float() ** 2).sum() + 0.7 * (kr.float() ** 2).sum() + 1.3 * (vr.float() ** 2).sum()).backward()
                g_ref = (xr.grad, wa1r.grad, wa2r.grad, wa3r.grad, wb1r.grad, wb2r.grad, wb3r.grad)

                for y_o, y_r in ((q, qr), (k, kr), (v, vr)):
                    d = (y_o.float() - y_r.float()).abs().max().item()
                    rel = d / (y_r.float().abs().max().item() + 1e-8)
                    assert d <= tol or rel <= tol
                for go, gr_t in zip(g_opt, g_ref, strict=True):
                    if go is None:
                        assert gr_t is None
                    else:
                        d = (go.float() - gr_t.float()).abs().max().item()
                        rel = d / (gr_t.float().abs().max().item() + 1e-8)
                        assert d <= tol or rel <= tol


def test_gptoss_packed_1proj_lora_parity_with_and_without_bias():
    torch.manual_seed(1)
    B, S, H_in, H_out, r = 2, 7, 64, 32, 8
    for with_bias in (True, False):
        for dt_x, dt_w, tol in [
            (torch.float64, torch.float64, 1e-10),
            (torch.float32, torch.float32, 1e-4),
            (torch.bfloat16, torch.float32, 5e-2),
        ]:
            for req_x in (True, False):
                x = torch.randn(B, S, H_in, dtype=dt_x, requires_grad=req_x)
                w = torch.randn(H_out, H_in, dtype=dt_x)
                b = torch.randn(H_out, dtype=dt_x) if with_bias else None
                wa = torch.randn(r, H_in, dtype=dt_w, requires_grad=True)
                wb = torch.randn(H_out, r, dtype=dt_w, requires_grad=True)
                s = 2.0
                y = _GptOssPacked1ProjLinearLoRAFn.apply(x, w, b, wa, wb, s)
                (y.float() ** 2).sum().backward()
                g_opt = (x.grad.clone() if req_x else None, wa.grad.clone(), wb.grad.clone())

                xr = x.detach().clone().requires_grad_(req_x)
                war = wa.detach().clone().requires_grad_(True)
                wbr = wb.detach().clone().requires_grad_(True)
                yr = F.linear(xr, w, b) + F.linear(F.linear(xr, war.to(dt_x)) * s, wbr.to(dt_x))
                (yr.float() ** 2).sum().backward()
                g_ref = (xr.grad, war.grad, wbr.grad)

                d = (y.float() - yr.float()).abs().max().item()
                rel = d / (yr.float().abs().max().item() + 1e-8)
                assert d <= tol or rel <= tol
                for go, gr_t in zip(g_opt, g_ref, strict=True):
                    if go is None:
                        assert gr_t is None
                    else:
                        dg = (go.float() - gr_t.float()).abs().max().item()
                        relg = dg / (gr_t.float().abs().max().item() + 1e-8)
                        assert dg <= tol or relg <= tol


def test_gptoss_pack_frozen_weights_and_bshd_rope_exact():
    torch.manual_seed(2)
    owner = torch.nn.Module()
    lq = torch.nn.Linear(16, 32, bias=True)
    lk = torch.nn.Linear(16, 8, bias=True)
    lv = torch.nn.Linear(16, 8, bias=True)
    wq_ref, bk_ref = lq.weight.clone(), lk.bias.clone()
    w_pk, b_pk, widths = _gptoss_pack_frozen_weights(owner, "_pk", (lq, lk, lv))
    assert widths == (32, 8, 8)
    assert w_pk.shape == (48, 16) and b_pk.shape == (48,)
    assert torch.equal(lq.weight, wq_ref) and torch.equal(lk.bias, bk_ref)
    w_pk2, b_pk2, _ = _gptoss_pack_frozen_weights(owner, "_pk", (lq, lk, lv))
    assert w_pk2 is w_pk and b_pk2 is b_pk

    # BSHD RoPE exact parity vs BHSD RoPE
    B, S, Hq, Hkv, D = 2, 11, 8, 2, 16
    q = torch.randn(B, S, Hq, D)
    k = torch.randn(B, S, Hkv, D)
    cos = torch.randn(B, S, D // 2)
    sin = torch.randn(B, S, D // 2)
    q_bshd, k_bshd = gpt_oss_modeling.apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=2)
    q_bhsd, k_bhsd = gpt_oss_modeling.apply_rotary_pos_emb(q.transpose(1, 2), k.transpose(1, 2), cos, sin, unsqueeze_dim=1)
    assert torch.equal(q_bshd, q_bhsd.transpose(1, 2))
    assert torch.equal(k_bshd, k_bhsd.transpose(1, 2))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
