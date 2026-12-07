"""Tests for the attention-vs-box scoring functions (eval/grounding.py)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from lerobot_attention_visualizer.eval import grounding as g

HW = (480, 640)  # H, W


def _onehot(r: int, c: int) -> torch.Tensor:
    m = torch.zeros(8, 8)
    m[r, c] = 1.0
    return m


def _cell_box(r: int, c: int, hw=HW) -> list[float]:
    # Exact pixel box of grid cell (r, c).
    h, w = hw
    return [c * w / 8, r * h / 8, w / 8, h / 8]


def test_phrase_rows_picks_overlapping_tokens():
    pieces = ["Where", " is", " the", " red", " mug", "?"]
    rows = torch.arange(100, 106)
    prompt = "".join(pieces)
    start = prompt.index("red mug")
    got = g.phrase_rows(pieces, rows, start, start + len("red mug"))
    assert got.tolist() == [103, 104]


def test_reduce_attention_matches_manual():
    gen = torch.Generator().manual_seed(0)
    attn = torch.randn(4, 3, 90, 90, generator=gen).softmax(-1)
    rows, cols = torch.tensor([80, 82]), torch.arange(10, 74)
    got = g.reduce_attention(attn, rows, cols, layers=[1, 2])
    expect = attn[[1, 2]].mean(1)[:, rows][:, :, cols].mean((0, 1)).view(8, 8)
    assert torch.allclose(got, expect)


def test_relative_cancels_shared_hotspot():
    generic = torch.ones(8, 8)
    generic[7, 7] = 10.0  # a sink: hot under any prompt
    target = generic.clone()
    target[3, 4] = 3.0  # prompt-specific bump
    assert g.peak_cell(target) == (7, 7)
    assert g.peak_cell(g.relative(target, generic)) == (3, 4)


def test_center_baseline_peaks_in_middle_and_symmetric():
    m = g.center_baseline()
    assert torch.allclose(m, m.flip(0)) and torch.allclose(m, m.T)
    assert g.peak_cell(m) in {(3, 3), (3, 4), (4, 3), (4, 4)}


def test_pointing_hit_in_and_out():
    box = _cell_box(2, 5)
    assert g.pointing_hit(_onehot(2, 5), box, HW)
    assert not g.pointing_hit(_onehot(2, 6), box, HW)


def test_energy_in_box_bounds_and_uniform_equals_area():
    box = [100, 50, 200, 120]
    uniform = torch.ones(8, 8)
    assert g.energy_in_box(uniform, box, HW) == pytest.approx(g.box_area_fraction(box, HW), abs=1e-6)
    full = [0, 0, HW[1], HW[0]]
    assert g.energy_in_box(_onehot(1, 1), full, HW) == pytest.approx(1.0)


def test_energy_concentrated_beats_uniform():
    box = _cell_box(3, 3)
    assert g.energy_in_box(_onehot(3, 3), box, HW) > g.energy_in_box(torch.ones(8, 8), box, HW)


def test_box_clipped_to_image():
    assert g.box_area_fraction([-50, -50, 10_000, 10_000], HW) == pytest.approx(1.0)


def test_bootstrap_ci_contains_mean():
    mean, lo, hi = g.bootstrap_ci([0, 1] * 50)
    assert mean == pytest.approx(0.5) and lo < 0.5 < hi


def test_mcnemar_exact_known_values():
    # 10 discordant pairs all favoring A: p = 2 * 0.5**10.
    a = [True] * 10 + [True] * 5
    b = [False] * 10 + [True] * 5
    bb, cc, p = g.mcnemar_exact(a, b)
    assert (bb, cc) == (10, 0) and p == pytest.approx(2 * 0.5**10)
    assert g.mcnemar_exact(a, a)[2] == 1.0


def test_random_baseline_seeded():
    a = g.random_baseline(np.random.default_rng(1))
    b = g.random_baseline(np.random.default_rng(1))
    assert torch.equal(a, b) and a.shape == (8, 8)


def test_damped_relative_and_diff_map():
    from lerobot_attention_visualizer.eval.maps import damped_relative, diff_map

    c = torch.rand(8, 8) + 0.1
    gen = torch.rand(8, 8) + 0.1
    # lam = 0 is the original ratio; large lam tends to C up to scale.
    assert torch.allclose(damped_relative(c, gen, 0.0), c / gen)
    big = damped_relative(c, gen, 1e6)
    assert torch.allclose(big / big.sum(), c / c.sum(), atol=1e-5)
    # Undamped (lam = 0), a near-zero generic cell dominates the ratio: the D failure mode.
    gen2 = gen.clone()
    gen2[0, 0] = 1e-9
    assert g.peak_cell(damped_relative(c, gen2, 0.0)) == (0, 0)
    d = diff_map(c, gen)
    assert d.sum().abs() < 1e-5  # difference of two distributions
    assert torch.allclose(diff_map(gen, gen), torch.zeros(8, 8), atol=1e-7)


def test_cochran_armitage():
    # Flat proportions: no trend.
    r = g.cochran_armitage([10, 20, 30], [100, 200, 300])
    assert r["z"] == pytest.approx(0.0, abs=1e-12) and r["p"] == pytest.approx(1.0)
    # Decreasing proportions give a negative z; mirror gives the opposite sign.
    down = g.cochran_armitage([60, 40, 20], [100, 100, 100])
    up = g.cochran_armitage([20, 40, 60], [100, 100, 100])
    assert down["z"] < 0 and up["z"] == pytest.approx(-down["z"]) and down["p"] < 1e-6
    # Hand-computed: p_bar = 0.4, T = -40, Var = 0.24 * (500 - 300**2/300) = 48.
    assert down["z"] == pytest.approx(-40 / 48**0.5)


def test_binomial_test():
    assert g.binomial_test(10, 10, 0.5) == pytest.approx(2 * 0.5**10)
    assert g.binomial_test(5, 10, 0.5) == pytest.approx(1.0)
    # One-sided extreme vs a skewed null: P(X >= 9 | n=10, p=0.3) dominates the two-sided sum.
    p = g.binomial_test(9, 10, 0.3)
    assert 0 < p < 1e-3
