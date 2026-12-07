"""Unit tests for Meta Muse Glimmer Halo integration, Liger text-only fix, packing, CP, and fused ops."""

from __future__ import annotations

import copy

import pytest
import torch
from transformers import MuseGlimmerConfig, MuseGlimmerForConditionalGeneration

from halo.distributed.context_parallel.families import ULYSSES_ATTENTION_MAP, MuseGlimmerUlyssesAttention
from halo.models.families.muse_glimmer import apply_muse_glimmer_patches
from halo.models.head_transform import resolve_head_transform_spec, verify_head_transform
from halo.models.segment_markers import packing_isolation_is_measured


def _tiny_muse_config() -> MuseGlimmerConfig:
    cfg = MuseGlimmerConfig(
        text_config={
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "vocab_size": 256,
            "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
            "layer_rope_theta": [500000.0, 500000.0, 500000.0, 0],
            "sliding_window": 16,
        },
        vision_config={
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "layer_types": ["full_attention"],
        },
        out_hidden_size=32,
        projector_hidden_size=32,
    )
    cfg._attn_implementation = "eager"
    cfg.text_config._attn_implementation = "eager"
    return cfg


def test_muse_glimmer_registered_for_packing_and_ulysses_cp():
    cfg = _tiny_muse_config()
    assert packing_isolation_is_measured(cfg) is True
    assert packing_isolation_is_measured(cfg.text_config) is True
    assert ULYSSES_ATTENTION_MAP["MuseGlimmerTextAttention"] is MuseGlimmerUlyssesAttention


def test_muse_glimmer_text_only_image_hidden_states_safe():
    apply_muse_glimmer_patches()
    cfg = _tiny_muse_config()
    model = MuseGlimmerForConditionalGeneration(cfg).eval()
    ids = torch.randint(1, 200, (1, 12))
    with torch.no_grad():
        base_out = model.model(input_ids=ids)
        causal_out = model(input_ids=ids, labels=ids)
    assert base_out.image_outputs is None
    assert base_out.image_hidden_states is None
    assert causal_out.image_hidden_states is None
    assert torch.isfinite(causal_out.loss)


@pytest.mark.parametrize("grad_ckpt", [False, True])
def test_muse_glimmer_patched_forward_backward_matches_upstream(monkeypatch, grad_ckpt: bool):
    apply_muse_glimmer_patches()
    torch.manual_seed(0)
    cfg = _tiny_muse_config()
    ref = MuseGlimmerForConditionalGeneration(cfg).train()
    cand = copy.deepcopy(ref).train()

    if grad_ckpt:
        ref.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        cand.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    ids = torch.randint(1, 200, (2, 16))
    labels = ids.clone()

    monkeypatch.setenv("HALO_MUSE_FUSED_KERNELS", "0")
    out_ref = ref(input_ids=ids, labels=labels)
    out_ref.loss.backward()

    monkeypatch.setenv("HALO_MUSE_FUSED_KERNELS", "1")
    out_cand = cand(input_ids=ids, labels=labels)
    out_cand.loss.backward()

    torch.testing.assert_close(out_cand.logits, out_ref.logits, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out_cand.loss, out_ref.loss, atol=1e-5, rtol=1e-5)

    checked = 0
    for (name, p_ref), (_, p_cand) in zip(ref.named_parameters(), cand.named_parameters(), strict=True):
        if p_ref.grad is None:
            assert p_cand.grad is None, f"Unexpected grad on {name}"
            continue
        assert p_cand.grad is not None, f"Missing grad on {name}"
        torch.testing.assert_close(p_cand.grad, p_ref.grad, atol=1e-4, rtol=1e-4, msg=f"Grad mismatch on {name}")
        checked += 1
    assert checked > 20


def test_muse_glimmer_head_transform():
    cfg = _tiny_muse_config()
    spec = resolve_head_transform_spec(MuseGlimmerForConditionalGeneration)
    transform = spec.transform(cfg)
    assert transform.logit_scale == cfg.text_config.output_multiplier
    assert transform.softcap == cfg.text_config.final_logit_softcapping
    verified = verify_head_transform(MuseGlimmerForConditionalGeneration, cfg)
    assert verified == transform


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
