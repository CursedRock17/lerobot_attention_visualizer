"""Helpers for examples/validate_attention.py: synthetic scenes, cell metrics, flips, figures.

These check that the 8x8 map is wired to the right image cells (V1 position sweep,
mis-wiring signatures) and how it reacts to mirrored images / swapped words (V3).
Pure functions (numpy / torch / PIL), no model access.
Grid convention: cell index k = row * 8 + col, row 0 = top, col 0 = left.
"""

from __future__ import annotations

import re

import numpy as np
import torch
from PIL import Image, ImageDraw

from ..visualizer.overlay import patch_heatmap_to_image
from .grounding import GRID

# Scenes are drawn at the model resolution, so one grid cell is exactly CELL px.
SIZE = 512
CELL = SIZE // GRID  # 64 px
GREY = (128, 128, 128)
RED = (255, 0, 0)
BLUE = (0, 0, 255)


# ---------------------------------------------------------------------------
# Synthetic scenes
# ---------------------------------------------------------------------------
def _cell_origin(cell: tuple[int, int], jitter: tuple[int, int]) -> tuple[int, int]:
    """Top-left pixel of a one-cell shape at `cell`, shifted by jitter, kept on-image."""
    r, c = cell
    x = min(max(c * CELL + jitter[1], 0), SIZE - CELL)
    y = min(max(r * CELL + jitter[0], 0), SIZE - CELL)
    return x, y


def scene(
    shapes: list[tuple[str, tuple[int, int], tuple[int, int]]],
) -> np.ndarray:
    """512x512 mid-grey image with one-cell shapes.

    shapes: (kind, cell, jitter_px) with kind in {"red_square", "blue_circle"}.
    The shape is CELL x CELL px; |jitter| < CELL/2 keeps its center in `cell`.
    """
    img = Image.new("RGB", (SIZE, SIZE), GREY)
    draw = ImageDraw.Draw(img)
    for kind, cell, jitter in shapes:
        x, y = _cell_origin(cell, jitter)
        box = [x, y, x + CELL - 1, y + CELL - 1]
        if kind == "red_square":
            draw.rectangle(box, fill=RED)
        elif kind == "blue_circle":
            draw.ellipse(box, fill=BLUE)
        else:
            raise ValueError(kind)
    return np.array(img)


def v1_spec(seed: int, jitter_px: int = 8, repeats: int = 3) -> list[dict]:
    """V1 position-sweep layouts: every cell x `repeats`, jitter in [-jitter_px, jitter_px]."""
    rng = np.random.default_rng(seed)
    spec = []
    for rep in range(repeats):
        for k in range(GRID * GRID):
            r, c = divmod(k, GRID)
            jit = tuple(int(x) for x in rng.integers(-jitter_px, jitter_px + 1, 2))
            spec.append({"rep": rep, "true": (r, c), "jitter": jit})
    return spec


def chebyshev(a: tuple[int, int], b: tuple[int, int]) -> int:
    """Chessboard distance between two cells (diagonal neighbours are 1 apart)."""
    return max(abs(a[0] - b[0]), abs(a[1] - b[1]))


def cell_errors(peak: tuple[int, int], true: tuple[int, int]) -> dict:
    """Exact / within-1 hit, Euclidean |error| in cells, signed (drow, dcol) = peak - true."""
    dr, dc = peak[0] - true[0], peak[1] - true[1]
    return {
        "exact": peak == true,
        "within1": chebyshev(peak, true) <= 1,
        "abs_err": float(np.hypot(dr, dc)),
        "drow": dr,
        "dcol": dc,
    }


def bug_signatures(peak: tuple[int, int], true: tuple[int, int]) -> dict:
    """Would the peak be exactly right under a mis-wired grid?

    For true cells where the alternative differs from the truth: transposed
    (row<->col), vertically flipped, horizontally flipped. A mapping bug shows
    up as one of these rates beating the plain exact-hit rate.
    """
    # None where the alternative equals the truth (no evidence either way).
    r, c = true
    alts = {"transpose": (c, r), "vflip": (GRID - 1 - r, c), "hflip": (r, GRID - 1 - c)}
    return {k: (peak == v) if v != true else None for k, v in alts.items()}


def within1_chance() -> float:
    """P(uniform random peak is within one cell of a uniform random true cell)."""
    # Count the (true, peak) pairs within one cell; edge and corner cells have fewer neighbours.
    n = 0
    for r in range(GRID):
        for c in range(GRID):
            rows = min(r + 1, GRID - 1) - max(r - 1, 0) + 1
            cols = min(c + 1, GRID - 1) - max(c - 1, 0) + 1
            n += rows * cols
    return n / GRID**4


# ---------------------------------------------------------------------------
# Flips (V3)
# ---------------------------------------------------------------------------
_LR = re.compile(r"\b(left|right)\b", re.IGNORECASE)


def swap_left_right(phrase: str) -> tuple[str, bool]:
    """Swap the words left<->right (case kept). Returns (new_phrase, changed)."""

    def _sub(m: re.Match) -> str:
        """The opposite word, in the matched word's case (UPPER, Title or lower)."""
        w = m.group(0)
        new = "right" if w.lower() == "left" else "left"
        if w.isupper():
            return new.upper()
        if w[0].isupper():
            return new.capitalize()
        return new

    out = _LR.sub(_sub, phrase)
    return out, out != phrase


def hflip_box(box, width: int) -> list[float]:
    """Mirror an (x, y, w, h) box across the vertical center line."""
    x, y, w, h = box
    return [width - x - w, y, w, h]


def pearson(a: torch.Tensor, b: torch.Tensor) -> float:
    """Pearson correlation over all cells of two maps."""
    x = a.flatten().double()
    y = b.flatten().double()
    x, y = x - x.mean(), y - y.mean()
    den = float(x.norm() * y.norm())
    return float((x * y).sum()) / den if den > 0 else float("nan")


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def overlay(image: np.ndarray, heat8: torch.Tensor, peak: tuple[int, int] | None = None) -> Image.Image:
    """50/50 blend of image and 'hot' heatmap; optional cyan box on the peak cell."""
    # Same black -> red -> yellow -> white ramp as log_attention_overlay.
    heat = patch_heatmap_to_image(heat8, image.shape[:2])
    r, g, b = (np.clip(heat * 3 - k, 0, 1) for k in (0, 1, 2))
    hr = (np.stack([r, g, b], -1) * 255).astype(np.uint8)
    im = Image.fromarray((0.5 * image + 0.5 * hr).astype(np.uint8))
    if peak is not None:
        draw_cell(im, peak, (0, 255, 255), 3)
    return im


def draw_cell(im: Image.Image, cell: tuple[int, int], color, width: int = 2) -> None:
    """Outline one 8x8 grid cell of `im` in place."""
    h, w = im.height, im.width
    r, c = cell
    ImageDraw.Draw(im).rectangle(
        [c * w / GRID, r * h / GRID, (c + 1) * w / GRID - 1, (r + 1) * h / GRID - 1],
        outline=color, width=width,
    )


def sheet(panels: list[tuple[str, Image.Image]], width: int = 300) -> Image.Image:
    """Panels side by side, each scaled to `width`, with a title strip."""
    scaled = [(t, im.resize((width, round(im.height * width / im.width)))) for t, im in panels]
    h = max(im.height for _, im in scaled)
    out = Image.new("RGB", (width * len(scaled), h + 18), "white")
    d = ImageDraw.Draw(out)
    for i, (t, im) in enumerate(scaled):
        out.paste(im, (i * width, 18))
        d.text((i * width + 4, 3), t, fill="black")
    return out


def grid_figure(trials: list[dict], title: str, cell_px: int = 80) -> Image.Image:
    """8x8 board: cell shade = exact hits / repeats; red line true center -> peak on misses."""
    n = GRID * cell_px
    im = Image.new("RGB", (n, n + 24), "white")
    d = ImageDraw.Draw(im)
    d.text((4, 5), title, fill="black")
    # Shade each true cell green by its exact-hit rate (24 px title strip on top).
    by_cell: dict[tuple[int, int], list[dict]] = {}
    for t in trials:
        by_cell.setdefault(t["true"], []).append(t)
    for (r, c), ts in by_cell.items():
        frac = sum(t["peak"] == t["true"] for t in ts) / len(ts)
        shade = (int(255 - 175 * frac), 255, int(255 - 175 * frac))
        d.rectangle([c * cell_px, 24 + r * cell_px, (c + 1) * cell_px - 1, 24 + (r + 1) * cell_px - 1],
                    fill=shade, outline=(200, 200, 200))
    # One red line per miss, from the true cell center to a dot on the peak.
    for t in trials:
        (tr, tc), (pr, pc) = t["true"], t["peak"]
        if (tr, tc) == (pr, pc):
            continue
        x0, y0 = (tc + 0.5) * cell_px, 24 + (tr + 0.5) * cell_px
        x1, y1 = (pc + 0.5) * cell_px, 24 + (pr + 0.5) * cell_px
        d.line([x0, y0, x1, y1], fill=(220, 0, 0), width=1)
        d.ellipse([x1 - 3, y1 - 3, x1 + 3, y1 + 3], fill=(220, 0, 0))
    return im
