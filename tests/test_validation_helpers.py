"""Tests for eval/validation.py helpers (no model)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from lerobot_attention_visualizer.eval import validation as v


def test_scene_places_square_in_requested_cell():
    """With no jitter the red square exactly fills its 64-px cell (row 2, col 5)."""
    img = v.scene([("red_square", (2, 5), (0, 0))])
    red = (img[..., 0] == 255) & (img[..., 1] == 0)
    ys, xs = np.nonzero(red)
    # Rows 2*64..3*64-1, cols 5*64..6*64-1.
    assert (ys.min(), ys.max(), xs.min(), xs.max()) == (128, 191, 320, 383)


def test_scene_jitter_keeps_center_in_cell_and_on_image():
    """Jitter past the image edge is clamped: the square stays on the 512 px image and in its cell."""
    img = v.scene([("red_square", (7, 7), (8, 8))])  # pushed outward: clamped
    red = (img[..., 0] == 255) & (img[..., 1] == 0)
    ys, xs = np.nonzero(red)
    assert ys.max() == 511 and xs.max() == 511
    assert ((ys.mean() // 64), (xs.mean() // 64)) == (7, 7)


def test_cell_errors_signed_offset():
    """Peak one row below the truth: not exact, within 1, offset reported as peak - true."""
    e = v.cell_errors((3, 5), (2, 5))
    assert e == {"exact": False, "within1": True, "abs_err": 1.0, "drow": 1, "dcol": 0}


def test_bug_signatures():
    """A peak at (col, row) flags a transpose bug; on the diagonal transpose is undecidable (None)."""
    s = v.bug_signatures((5, 2), (2, 5))
    assert s["transpose"] is True and s["vflip"] is False and s["hflip"] is False
    assert v.bug_signatures((3, 3), (3, 3))["transpose"] is None  # diagonal: undefined


def test_within1_chance():
    """Chance of a random peak within one cell of a random true cell on the 8x8 grid."""
    # Pairs within 1: 4 corners x 4 + 24 edge cells x 6 + 36 inner cells x 9 = 484, out of 64 * 64.
    assert v.within1_chance() == pytest.approx(484 / 4096)


def test_swap_left_right_keeps_case():
    """left/right swap whole words only, keep each word's case, and report whether anything changed."""
    assert v.swap_left_right("man on LEFT, Right chair") == ("man on RIGHT, Left chair", True)
    assert v.swap_left_right("leftover cake") == ("leftover cake", False)


def test_hflip_box():
    """Mirroring an (x, y, w, h) box in a 100 px wide image moves x to 100 - x - w."""
    assert v.hflip_box([10, 20, 30, 40], 100) == [60, 20, 30, 40]


def test_pearson():
    """Pearson correlation of a map with itself is 1 and with its negation is -1."""
    a = torch.arange(64.0).view(8, 8)
    assert v.pearson(a, a) == pytest.approx(1.0)
    assert v.pearson(a, -a) == pytest.approx(-1.0)
