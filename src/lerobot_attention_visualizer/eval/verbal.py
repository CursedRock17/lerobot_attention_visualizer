"""Verbal 3x3 location answers vs attention readout (eval_verbal.py).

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
_CANDIDATES = sorted(set(REGIONS) | set(_ALIASES), key=len, reverse=True)
_PATTERN = re.compile(r"(?<![a-z])(" + "|".join(re.escape(c) for c in _CANDIDATES) + r")(?![a-z])")


def parse_region(text: str) -> str | None:
    """First region named in `text` (longest match wins at a position), or None."""
    t = re.sub(r"[\s_]+", "-", text.strip().lower())
    m = _PATTERN.search(t)
    if m is None:
        return None
    word = m.group(1)
    return _ALIASES.get(word, word)


def point_region(x: float, y: float, hw: tuple[int, int]) -> str:
    """3x3 region containing pixel (x, y) of an image of size hw = (H, W)."""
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

    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
    text = viz.processor.apply_chat_template(messages, add_generation_prompt=True)
    inputs = viz.processor(text=text, images=[[Image.fromarray(image)]], return_tensors="pt").to(viz.device)
    with torch.inference_mode():
        out = viz.model.generate(**inputs, do_sample=False, max_new_tokens=max_new_tokens)
    new = out[0, inputs["input_ids"].shape[1]:]
    return viz.processor.tokenizer.decode(new, skip_special_tokens=True).strip()
