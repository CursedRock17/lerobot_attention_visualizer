"""Parse SmolVLM's verbal location answers and score them against boxes and attention peaks.

Used by eval_verbal.py (3x3 regions), followup_analysis.py (prompt ablations,
box-intersect re-scoring), eval_binary.py and demo_ood.py (binary left / right).
Regions are a 3x3 split of the original image, row-major:
  top-left    top-center    top-right
  middle-left center        middle-right
  bottom-left bottom-center bottom-right
"""

from __future__ import annotations

import re
from collections.abc import Sequence

import numpy as np
import torch

from .grounding import GRID, peak_cell

# Canonical region names, in row-major order (index = row * 3 + col).
REGIONS = [
    "top-left", "top-center", "top-right",
    "middle-left", "center", "middle-right",
    "bottom-left", "bottom-center", "bottom-right",
]
VERBAL_TEMPLATE = (
    "Where is the {phrase}? Answer with only one of: top-left, top-center, top-right, "
    "middle-left, center, middle-right, bottom-left, bottom-center, bottom-right."
)

# Spelling variants mapped onto the canonical names (after lower-casing and
# turning spaces / underscores into hyphens).
_ALIASES = {
    "upper-left": "top-left", "upper-right": "top-right", "upper-center": "top-center",
    "top-middle": "top-center", "upper-middle": "top-center",
    "lower-left": "bottom-left", "lower-right": "bottom-right", "lower-center": "bottom-center",
    "bottom-middle": "bottom-center", "lower-middle": "bottom-center",
    "center-left": "middle-left", "centre-left": "middle-left", "left-center": "middle-left",
    "center-right": "middle-right", "centre-right": "middle-right", "right-center": "middle-right",
    "middle-center": "center", "center-center": "center", "centre": "center", "middle": "center",
}
# Longest names first, so "middle-left" wins over the "middle" inside it;
# the lookarounds stop matches inside longer words.
_CANDIDATES = sorted(set(REGIONS) | set(_ALIASES), key=len, reverse=True)
_PATTERN = re.compile(r"(?<![a-z])(" + "|".join(re.escape(c) for c in _CANDIDATES) + r")(?![a-z])")


def parse_region(text: str) -> str | None:
    """First region named in `text` (longest match wins at a position), or None."""
    # Normalize "Top Left" / "top_left" to "top-left" before matching.
    t = re.sub(r"[\s_]+", "-", text.strip().lower())
    m = _PATTERN.search(t)
    if m is None:
        return None
    word = m.group(1)
    return _ALIASES.get(word, word)


def point_region(x: float, y: float, hw: tuple[int, int]) -> str:
    """3x3 region containing pixel (x, y) of an image of size hw = (H, W)."""
    # Clamp so points on the right / bottom edge land in the last region.
    h, w = hw
    col = min(2, max(0, int(3 * x / w)))
    row = min(2, max(0, int(3 * y / h)))
    return REGIONS[row * 3 + col]


def box_region(box: Sequence[float], hw: tuple[int, int]) -> str:
    """Ground truth: the 3x3 region containing the box center."""
    x, y, bw, bh = box
    return point_region(x + bw / 2, y + bh / 2, hw)


def peak_region(heat: torch.Tensor, hw: tuple[int, int]) -> str:
    """Attention readout: the 3x3 region containing the center of the peak 8x8 cell."""
    r, c = peak_cell(heat)
    h, w = hw
    return point_region((c + 0.5) * w / GRID, (r + 0.5) * h / GRID, hw)


def generate_answer(viz, image: np.ndarray, prompt: str, max_new_tokens: int = 8) -> str:
    """Greedy-decode SmolVLM's answer, with the same processor settings as run()."""
    from PIL import Image

    # Same chat layout as SmolVLMAttention.run(): image, prompt, then "Assistant:".
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
    text = viz.processor.apply_chat_template(messages, add_generation_prompt=True)
    inputs = viz.processor(text=text, images=[[Image.fromarray(image)]], return_tensors="pt").to(viz.device)
    # Greedy decoding keeps answers deterministic across runs.
    with torch.inference_mode():
        out = viz.model.generate(**inputs, do_sample=False, max_new_tokens=max_new_tokens)
    # Keep only the generated tokens, not the echoed input.
    new = out[0, inputs["input_ids"].shape[1]:]
    return viz.processor.tokenizer.decode(new, skip_special_tokens=True).strip()


# ---------------------------------------------------------------------------
# Follow-up scoring helpers
# ---------------------------------------------------------------------------
# Same question with the options listed in reverse, to test for option-order bias.
VERBAL_TEMPLATE_REVERSED = (
    "Where is the {phrase}? Answer with only one of: bottom-right, bottom-center, bottom-left, "
    "middle-right, center, middle-left, top-right, top-center, top-left."
)
# Binary left / right question; the regex accepts either word as a whole word only.
BINARY_TEMPLATE = "Is the {phrase} on the left or right side of the image? Answer left or right."
_LEFT_RIGHT = re.compile(r"(?<![a-z])(left|right)(?![a-z])")


def region_rect(region: str, hw: tuple[int, int]) -> tuple[float, float, float, float]:
    """Pixel rectangle (x0, y0, x1, y1) of a named 3x3 region of an image of size hw = (H, W)."""
    h, w = hw
    k = REGIONS.index(region)
    r, c = divmod(k, 3)
    return c * w / 3, r * h / 3, (c + 1) * w / 3, (r + 1) * h / 3


def region_intersects_box(region: str | None, box: Sequence[float], hw: tuple[int, int]) -> bool:
    """Box-intersect rule: the region rectangle overlaps the (x, y, w, h) box with positive area."""
    # An unparsed answer (None, or "" as read back from CSV) never counts as a hit.
    if region is None or region == "":
        return False
    x0, y0, x1, y1 = region_rect(region, hw)
    bx, by, bw, bh = box
    return min(x1, bx + bw) - max(x0, bx) > 0 and min(y1, by + bh) - max(y0, by) > 0


def regions_hit_by_box(box: Sequence[float], hw: tuple[int, int]) -> int:
    """How many of the 9 regions the box overlaps (uniform-guess chance = this / 9)."""
    return sum(region_intersects_box(r, box, hw) for r in REGIONS)


def parse_left_right(text: str) -> str | None:
    """'left' or 'right' if exactly one of them appears in the answer, else None."""
    found = set(_LEFT_RIGHT.findall(text.strip().lower()))
    return found.pop() if len(found) == 1 else None


def half_of_x(x: float, width: int) -> str:
    """'left' if x is in the left half of the image, else 'right'."""
    return "left" if x < width / 2 else "right"
# Second phrasing of the binary question, to check answers are not wording-specific.
BINARY_TEMPLATE_2 = (
    "Is the {phrase} in the left half or the right half of this image? Answer with one word: left or right."
)


def box_straddles_midline(box: Sequence[float], width: int) -> bool:
    """True if the (x, y, w, h) box crosses the vertical midline (ambiguous left/right item)."""
    x, _, w, _ = box
    return x < width / 2 < x + w
