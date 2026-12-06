"""Tests for SmolVLM prompt→image attention (policies/smolvlm_new.py)."""

from __future__ import annotations

import torch

from lerobot_attention_visualizer.policies.smolvlm_new import prompt_image_heatmap

# Synthetic layout: 64 image tokens at 4..67, 5 prompt tokens at 70..74.
T = 80
COLS = torch.arange(4, 68)
ROWS = torch.arange(70, 75)


def _attn(L: int = 2, H: int = 3, T: int = T) -> torch.Tensor:
    # Row-stochastic random attention, seeded for reproducibility.
    g = torch.Generator().manual_seed(0)
    return torch.randn(L, H, T, T, generator=g).softmax(-1)


def test_shape_and_finite():
    h = prompt_image_heatmap(_attn(), ROWS, COLS)
    assert h.shape == (8, 8) and torch.isfinite(h).all()


def test_mean_matches_manual():
    attn = _attn()
    # Default = mean over layers, heads, and prompt rows.
    expect = attn.mean((0, 1))[ROWS][:, COLS].mean(0).view(8, 8)
    assert torch.allclose(prompt_image_heatmap(attn, ROWS, COLS), expect)


def test_single_layer_and_token():
    attn = _attn()
    expect = attn[1].mean(0)[ROWS[2], COLS].view(8, 8)
    got = prompt_image_heatmap(attn, ROWS, COLS, layer=1, token=2)
    assert torch.allclose(got, expect)


def test_negative_token_is_last_row():
    attn = _attn()
    assert torch.allclose(
        prompt_image_heatmap(attn, ROWS, COLS, token=-1),
        prompt_image_heatmap(attn, ROWS, COLS, token=4),
    )


def test_row_major_grid():
    # One-hot attention to image column k must land at cell (k // 8, k % 8).
    a = torch.zeros(1, 1, T, T)
    a[..., ROWS, COLS[19]] = 1.0
    h = prompt_image_heatmap(a, ROWS, COLS)
    assert h[2, 3] == 1.0 and h.sum() == 1.0


def test_rollout_identity_layers():
    # Identity attention everywhere => rollout is identity => no image mass.
    a = torch.eye(T).expand(3, 2, T, T)
    got = prompt_image_heatmap(a, ROWS, COLS, rollout=True)
    assert torch.allclose(got, torch.zeros(8, 8))
