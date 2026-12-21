"""Unit tests for TextConditionedDiT (AdaLN-Zero, Cross-Attention, CFG) and EMAModel."""

from __future__ import annotations

import torch

from src.models.dit import TextConditionedDiT
from src.models.ema import EMAModel


def _make_tiny_dit() -> TextConditionedDiT:
    return TextConditionedDiT(
        in_channels=4,
        input_size=16,
        patch_size=2,
        hidden_size=64,
        depth=2,
        num_heads=4,
        context_dim=32,
        cfg_drop_prob=0.2,
    )


def test_dit_adaln_zero_initial_output_and_backward() -> None:
    model = _make_tiny_dit()
    x = torch.randn(3, 4, 16, 16)
    t = torch.rand(3)
    ctx = torch.randn(3, 12, 32)
    pooled = torch.randn(3, 32)
    mask = torch.ones(3, 12, dtype=torch.long)

    # Due to AdaLN-Zero initialization, step-0 velocity output is identically zero
    model.eval()
    out_init = model(x, t, ctx, pooled, attention_mask=mask)
    assert out_init.shape == x.shape
    assert torch.allclose(out_init, torch.zeros_like(out_init), atol=1e-6)

    # Perturb final layer slightly and verify gradients flow cleanly through all components
    model.train()
    torch.nn.init.normal_(model.final_layer.linear.weight, std=0.02)
    torch.nn.init.normal_(model.final_layer.adaLN_modulation[-1].weight, std=0.02)
    out = model(x, t, ctx, pooled, attention_mask=mask)
    loss = out.pow(2).mean()
    loss.backward()

    assert model.x_embedder.weight.grad is not None
    assert model.context_proj.weight.grad is not None


def test_dit_batched_cfg_matches_explicit_formula() -> None:
    torch.manual_seed(7)
    model = _make_tiny_dit()
    torch.nn.init.normal_(model.final_layer.linear.weight, std=0.05)
    for block in model.blocks:
        torch.nn.init.normal_(block.adaLN_modulation[-1].weight, std=0.05)
    model.eval()

    x = torch.randn(2, 4, 16, 16)
    t = torch.tensor([0.25, 0.75])
    ctx = torch.randn(2, 10, 32)
    pooled = torch.randn(2, 32)
    cfg_scale = 4.5

    batched = model.forward_with_cfg(x, t, ctx, pooled, cfg_scale=cfg_scale)
    cond = model(x, t, ctx, pooled, force_drop_mask=torch.zeros(2, dtype=torch.bool))
    uncond = model(x, t, ctx, pooled, force_drop_mask=torch.ones(2, dtype=torch.bool))
    expected = uncond + cfg_scale * (cond - uncond)

    assert torch.allclose(batched, expected, atol=1e-5)


def test_ema_context_manager_swaps_and_restores_weights() -> None:
    model = _make_tiny_dit()
    ema = EMAModel(model, decay=0.5)

    orig_weight = model.x_embedder.weight.detach().clone()
    with torch.no_grad():
        model.x_embedder.weight.add_(10.0)
    updated_weight = model.x_embedder.weight.detach().clone()

    ema.update(model)
    with ema.average_parameters(model):
        # Shadow weight lies strictly between orig_weight and updated_weight
        assert not torch.allclose(model.x_embedder.weight, updated_weight)
        assert not torch.allclose(model.x_embedder.weight, orig_weight)

    # Original training weight restored upon exit
    assert torch.allclose(model.x_embedder.weight, updated_weight)
