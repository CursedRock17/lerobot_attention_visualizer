"""Tests for SmolVLM prompt→image attention (policies/smolvlm_new.py)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

import lerobot_attention_visualizer.policies.smolvlm_new as mod
from lerobot_attention_visualizer.policies.smolvlm_new import (
    SmolVLMAttention,
    prompt_image_heatmap,
)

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


# ---------------------------------------------------------------------------
# SmolVLMAttention: fast tests (no model download)
# ---------------------------------------------------------------------------


def _fake_viz() -> SmolVLMAttention:
    # Skip __init__ (no weights); fill in what run() would have stored.
    v = SmolVLMAttention.__new__(SmolVLMAttention)
    v.attn = _attn()
    v.image_cols = COLS
    v.prompt_rows = ROWS
    v.input_ids = torch.zeros(T, dtype=torch.long)
    return v


def test_heatmap_before_run_raises():
    v = SmolVLMAttention.__new__(SmolVLMAttention)
    with pytest.raises(RuntimeError, match=r"call run\(\) first"):
        v.heatmap()


def test_log_overlay_before_run_raises():
    v = SmolVLMAttention.__new__(SmolVLMAttention)
    with pytest.raises(RuntimeError, match=r"call run\(\) first"):
        v.log_overlay(np.zeros((8, 8, 3), np.uint8))


def test_heatmap_delegates_to_pure_function():
    v = _fake_viz()
    expect = prompt_image_heatmap(v.attn, ROWS, COLS, layer=0, token=1)
    assert torch.allclose(v.heatmap(layer=0, token=1), expect)


def test_log_overlay_non_square(monkeypatch):
    seen = {}

    def fake_log(path, image, heat):
        seen.update(path=path, shape=heat.shape)

    monkeypatch.setattr(mod, "log_attention_overlay", fake_log)
    _fake_viz().log_overlay(np.zeros((480, 640, 3), np.uint8))
    assert seen["shape"] == (480, 640) and seen["path"] == "attention"


@pytest.mark.parametrize(
    "bad",
    [
        np.zeros((8, 8), np.uint8),
        np.zeros((8, 8, 4), np.uint8),
        np.zeros((8, 8, 3), np.float32),
    ],
)
def test_run_rejects_bad_image(bad):
    v = SmolVLMAttention.__new__(SmolVLMAttention)
    with pytest.raises(ValueError, match="HWC uint8 RGB"):
        v.run(bad, "what is this?")


def test_failed_run_clears_previous_state():
    # A run() that raises must not leave the last image's attention readable.
    v = _fake_viz()
    with pytest.raises(ValueError):
        v.run(np.zeros((8, 8), np.uint8), "what is this?")
    with pytest.raises(RuntimeError, match=r"call run\(\) first"):
        v.heatmap()


# ---------------------------------------------------------------------------
# SmolVLMAttention: slow tests (downloads ~1 GB, runs the real model)
# ---------------------------------------------------------------------------

PROMPT = "Where is the red square?"


@pytest.fixture(scope="module")
def viz():
    return SmolVLMAttention()


@pytest.fixture(scope="module")
def img():
    # White 480x640 canvas with a red 120x160 square in the top-left corner.
    a = np.full((480, 640, 3), 255, np.uint8)
    a[:120, :160] = (255, 0, 0)
    return a


@pytest.mark.slow
def test_real_model_structure(viz, img):
    viz.run(img, PROMPT)
    assert viz.attn.shape[0] == 32 and viz.attn.shape[1] == 15
    assert viz.image_cols.numel() == 64
    # bf16-safe tolerance; fp32 on CPU is far tighter.
    assert torch.allclose(viz.attn.sum(-1), torch.ones(()), atol=1e-2)
    assert "".join(viz.tokens()).strip() == PROMPT
    h = viz.heatmap()
    assert h.shape == (8, 8) and torch.isfinite(h).all()


@pytest.mark.slow
def test_empty_prompt_raises(viz, img):
    with pytest.raises(ValueError, match="prompt has no tokens"):
        viz.run(img, "   ")
