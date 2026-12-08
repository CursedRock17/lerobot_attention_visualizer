"""Score prompt->image attention maps against ground-truth boxes, plus the statistics tests.

Pure functions on tensors / arrays, so they can be unit-tested without the model
and reused for any dataset that gives (image, phrase, box).

Conventions
-----------
- An attention map is a (8, 8) tensor over the pixel-shuffled image-token grid,
  row-major with row 0 at the top, covering the whole image (SmolVLM stretches
  to 512x512, no pad).
- A box is (x, y, w, h) in original-image pixels (COCO convention).
- image_hw is (H, W) of the original image.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import torch
import torch.nn.functional as F

# Image tokens form a GRID x GRID map (64 tokens per image, no splitting).
GRID = 8


def phrase_rows(pieces: Sequence[str], prompt_rows: torch.Tensor, start: int, end: int) -> torch.Tensor:
    """Prompt-row positions whose characters overlap prompt[start:end].

    `pieces` are the prompt tokens as text, with "".join(pieces) == prompt
    (what SmolVLMAttention.tokens() returns). `prompt_rows` are their sequence
    positions. A token counts if any of its characters fall inside the span.
    """
    # Walk the pieces, tracking each one's [lo, hi) character span in the prompt.
    keep, pos = [], 0
    for i, piece in enumerate(pieces):
        lo, hi = pos, pos + len(piece)
        if lo < end and hi > start:
            keep.append(i)
        pos = hi
    return prompt_rows[keep]


def reduce_attention(
    attn: torch.Tensor,
    rows: torch.Tensor,
    cols: torch.Tensor,
    layers: Sequence[int] | None = None,
) -> torch.Tensor:
    """(L, H, T, T) attention -> (8, 8) map: mean over layers, heads and `rows`."""
    a = attn if layers is None else attn[list(layers)]
    a = a.float().mean(dim=1)  # heads -> (L, T, T)
    sub = a[:, rows][:, :, cols]  # (L, R, 64)
    return sub.mean(dim=(0, 1)).view(GRID, GRID)


def relative(target: torch.Tensor, generic: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Relative attention: target / generic-prompt attention, per cell.

    Cancels image positions that draw attention regardless of the prompt
    (sinks, positional hot spots). Zhang et al., "MLLMs Know Where to Look",
    ICLR 2025. The ratio blows up where generic is near zero; maps.diff_map (D*)
    avoids that.
    """
    return target / (generic + eps)


def center_baseline(sigma_cells: float = GRID / 4) -> torch.Tensor:
    """2-D Gaussian centered on the grid: the 'always look at the middle' map."""
    c = torch.arange(GRID, dtype=torch.float32) - (GRID - 1) / 2
    g = torch.exp(-(c**2) / (2 * sigma_cells**2))
    return g[:, None] * g[None, :]


def random_baseline(rng: np.random.Generator) -> torch.Tensor:
    """Uniform random map; its peak is a uniformly random cell."""
    return torch.from_numpy(rng.random((GRID, GRID)).astype(np.float32))


def peak_cell(heat: torch.Tensor) -> tuple[int, int]:
    """(row, col) of the hottest cell."""
    return divmod(int(heat.argmax()), GRID)


def pointing_hit(heat: torch.Tensor, box: Sequence[float], image_hw: tuple[int, int]) -> bool:
    """True if the center of the hottest cell lies inside the box."""
    # Peak cell center in original-image pixels (the grid spans the whole image).
    h, w = image_hw
    r, c = peak_cell(heat)
    px, py = (c + 0.5) * w / GRID, (r + 0.5) * h / GRID
    x, y, bw, bh = box
    return x <= px <= x + bw and y <= py <= y + bh


def upsample(heat: torch.Tensor, image_hw: tuple[int, int]) -> torch.Tensor:
    """Bilinear-upsample an (8, 8) map to image_hw, clamped non-negative."""
    up = F.interpolate(heat.float()[None, None], size=image_hw, mode="bilinear", align_corners=False)
    return up[0, 0].clamp_min(0.0)


def energy_in_box(heat: torch.Tensor, box: Sequence[float], image_hw: tuple[int, int]) -> float:
    """Share of the upsampled heat mass that falls inside the box (0..1).

    A uniform map scores box_area_fraction(); higher means more concentrated
    on the target.
    """
    up = upsample(heat, image_hw)
    total = float(up.sum())
    # An all-zero (or all-negative, after clamping) map has no mass to place.
    if total <= 0:
        return 0.0
    x0, y0, x1, y1 = _box_pixels(box, image_hw)
    return float(up[y0:y1, x0:x1].sum()) / total


def box_area_fraction(box: Sequence[float], image_hw: tuple[int, int]) -> float:
    """Box area / image area, clipped to the image (chance level for energy)."""
    x0, y0, x1, y1 = _box_pixels(box, image_hw)
    return (x1 - x0) * (y1 - y0) / (image_hw[0] * image_hw[1])


def _box_pixels(box: Sequence[float], image_hw: tuple[int, int]) -> tuple[int, int, int, int]:
    # Round outward to whole pixels and clip to the image.
    h, w = image_hw
    x, y, bw, bh = box
    x0, y0 = max(0, math.floor(x)), max(0, math.floor(y))
    x1, y1 = min(w, math.ceil(x + bw)), min(h, math.ceil(y + bh))
    return x0, y0, max(x0, x1), max(y0, y1)


def bootstrap_ci(
    values: Sequence[float], n_boot: int = 2000, alpha: float = 0.05, seed: int = 0
) -> tuple[float, float, float]:
    """(mean, lo, hi) percentile-bootstrap CI of the mean."""
    v = np.asarray(values, dtype=np.float64)
    if v.size == 0:
        return float("nan"), float("nan"), float("nan")
    # Resample with replacement n_boot times; the CI is the spread of those means.
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, v.size, (n_boot, v.size))].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(v.mean()), float(lo), float(hi)


def mcnemar_exact(hits_a: Sequence[bool], hits_b: Sequence[bool]) -> tuple[int, int, float]:
    """Exact two-sided McNemar test on paired hit/miss outcomes.

    Returns (b, c, p): b = A hit & B miss, c = A miss & B hit, and the p-value
    of a two-sided binomial test of b vs c at 0.5.
    """
    a = np.asarray(hits_a, dtype=bool)
    b_ = np.asarray(hits_b, dtype=bool)
    # Only discordant pairs carry information.
    b = int((a & ~b_).sum())
    c = int((~a & b_).sum())
    n = b + c
    if n == 0:
        return b, c, 1.0
    # Double the smaller binomial tail (capped at 1).
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return b, c, min(1.0, 2 * tail)


def cochran_armitage(successes: Sequence[int], totals: Sequence[int], scores: Sequence[float] | None = None) -> dict:
    """Cochran-Armitage test for a linear trend in proportions across ordered groups.

    Returns z (positive = proportion rises with score), two-sided p (normal
    approximation) and the per-group proportions.
    """
    x = np.asarray(successes, dtype=np.float64)
    n = np.asarray(totals, dtype=np.float64)
    t = np.arange(len(n), dtype=np.float64) if scores is None else np.asarray(scores, dtype=np.float64)
    # Empty groups add nothing and would divide by zero in the proportions.
    keep = n > 0
    x, n, t = x[keep], n[keep], t[keep]
    # Score-weighted deviation from the pooled rate, and its variance under no trend.
    big_n = n.sum()
    p_bar = x.sum() / big_n
    stat = float((t * (x - n * p_bar)).sum())
    var = float(p_bar * (1 - p_bar) * ((n * t**2).sum() - (n * t).sum() ** 2 / big_n))
    # Zero variance: all-or-nothing successes, or a single group / score level.
    if var <= 0:
        return {"z": float("nan"), "p": float("nan"), "proportions": (x / n).tolist()}
    z = stat / math.sqrt(var)
    return {"z": z, "p": math.erfc(abs(z) / math.sqrt(2)), "proportions": (x / n).tolist()}


def binomial_test(k: int, n: int, p: float) -> float:
    """Exact two-sided binomial test of k successes in n trials against rate p.

    p-value = total probability of outcomes no more likely than the observed one
    (the same convention as scipy.stats.binomtest).
    """
    if n == 0:
        return float("nan")

    def logpmf(i: int) -> float:
        """Log binomial probability of i successes; handles the degenerate p = 0 or 1."""
        if p in (0.0, 1.0):
            return 0.0 if (i == 0 and p == 0.0) or (i == n and p == 1.0) else -math.inf
        return (math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
                + i * math.log(p) + (n - i) * math.log1p(-p))

    # Sum every outcome at most as likely as k; the 1e-7 slack absorbs float rounding.
    obs = logpmf(k)
    total = sum(math.exp(lp) for lp in (logpmf(i) for i in range(n + 1)) if lp <= obs + 1e-7)
    return min(1.0, total)
