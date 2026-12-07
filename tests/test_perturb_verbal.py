"""Tests for eval/perturb.py and eval/verbal.py (no model)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from lerobot_attention_visualizer.eval import perturb as p
from lerobot_attention_visualizer.eval import verbal as v

IMG = np.random.default_rng(0).integers(0, 256, (240, 320, 3), dtype=np.uint8)
BOX = [100, 60, 80, 90]


def test_noise_deterministic_and_scaled():
    a = p.gaussian_noise(IMG, 0.2, seed=5)
    assert np.array_equal(a, p.gaussian_noise(IMG, 0.2, seed=5))
    d1 = np.abs(p.gaussian_noise(IMG, 0.1, 5).astype(int) - IMG).mean()
    d4 = np.abs(p.gaussian_noise(IMG, 0.4, 5).astype(int) - IMG).mean()
    assert d4 > 2 * d1


def test_blur_keeps_shape_and_smooths():
    b = p.gaussian_blur(IMG, 4.0)
    assert b.shape == IMG.shape and b.dtype == np.uint8
    assert np.abs(np.diff(b.astype(int), axis=1)).mean() < np.abs(np.diff(IMG.astype(int), axis=1)).mean() / 3


def test_blur_constant_image_unchanged():
    c = np.full((50, 70, 3), 77, np.uint8)
    assert np.array_equal(p.gaussian_blur(c, 8.0), c)


@pytest.mark.parametrize("frac", [0.10, 0.25, 0.40])
def test_occlusion_coverage_and_box_untouched(frac):
    m = p.occlusion_mask(IMG.shape[:2], BOX, frac, seed=3)
    assert abs(m.mean() - frac) <= 0.02 + 1e-9
    x, y, w, h = BOX
    assert not m[y:y + h, x:x + w].any()


def test_apply_condition_occlusion_reports_coverage():
    out, info = p.apply_condition(IMG, "occlusion_25", BOX, seed=1)
    assert 0.23 <= info["occlusion_achieved"] <= 0.27
    x, y, w, h = BOX
    assert np.array_equal(out[y:y + h, x:x + w], IMG[y:y + h, x:x + w])


@pytest.mark.parametrize("text,want", [
    ("top-left", "top-left"), ("Top left.", "top-left"), ("center", "center"),
    ("The bottom-center", "bottom-center"), ("middle right", "middle-right"),
    ("upper right", "top-right"), ("center-left", "middle-left"), ("Centre", "center"),
    ("I don't know", None), ("", None),
])
def test_parse_region(text, want):
    assert v.parse_region(text) == want


def test_regions_and_readout():
    hw = (300, 600)
    assert v.box_region([0, 0, 10, 10], hw) == "top-left"
    assert v.box_region([290, 140, 20, 20], hw) == "center"
    assert v.point_region(599.9, 299.9, hw) == "bottom-right"
    heat = torch.zeros(8, 8)
    heat[7, 0] = 1
    assert v.peak_region(heat, hw) == "bottom-left"
    heat = torch.zeros(8, 8)
    heat[3, 4] = 1  # cell center at (0.5625 W, 0.4375 H) -> center region
    assert v.peak_region(heat, hw) == "center"


def test_region_rect_and_intersect():
    hw = (300, 600)
    assert v.region_rect("center", hw) == (200, 100, 400, 200)
    assert v.region_intersects_box("center", [390, 190, 50, 50], hw)  # overlaps the corner
    assert not v.region_intersects_box("top-left", [200, 100, 10, 10], hw)  # touches only at a point
    assert not v.region_intersects_box(None, [0, 0, 600, 300], hw)
    assert v.regions_hit_by_box([0, 0, 600, 300], hw) == 9
    assert v.regions_hit_by_box([250, 120, 20, 20], hw) == 1


def test_parse_left_right_and_half():
    assert v.parse_left_right("Left.") == "left"
    assert v.parse_left_right("right side") == "right"
    assert v.parse_left_right("left and right") is None
    assert v.parse_left_right("upright") is None
    assert v.half_of_x(299.9, 600) == "left" and v.half_of_x(300, 600) == "right"


def test_reversed_template_has_same_options():
    import re as _re

    opts = lambda t: sorted(_re.findall(r"[a-z]+-[a-z]+|center", t.split("one of:")[1]))
    assert opts(v.VERBAL_TEMPLATE_REVERSED) == opts(v.VERBAL_TEMPLATE)


def test_box_straddles_midline():
    assert v.box_straddles_midline([90, 0, 20, 10], 200)
    assert not v.box_straddles_midline([0, 0, 100, 10], 200)  # ends exactly at the midline
    assert not v.box_straddles_midline([100, 0, 50, 10], 200)
