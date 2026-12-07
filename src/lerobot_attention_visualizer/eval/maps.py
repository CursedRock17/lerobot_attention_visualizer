"""The prompt->image map variants used by every evaluation script.

One definition, shared by examples/eval_refcoco.py and
examples/validate_attention.py, so "variant D" means the same thing everywhere.

  A  all prompt tokens, all decoder layers  (SmolVLMAttention.heatmap() default)
  B  phrase tokens, all layers
  C  phrase tokens, middle layers 8-23
  D  C / attention under GENERIC_PROMPT (relative attention, Zhang et al. 2025)
"""

from __future__ import annotations

import numpy as np
import torch

from . import grounding as g

TEMPLATE = "Where is the {phrase}?"
GENERIC_PROMPT = "Write a general description of the image."
MID_LAYERS = list(range(8, 24))
N_IMAGE_TOKENS = 64


def check_image_tokens(viz) -> None:
    """Assert the last run() saw exactly 64 contiguous image tokens."""
    cols = viz.image_cols
    if cols.numel() != N_IMAGE_TOKENS or not bool((cols.diff() == 1).all()):
        raise AssertionError(
            f"expected {N_IMAGE_TOKENS} contiguous image tokens, got {cols.numel()} "
            f"at {cols.tolist()}"
        )


def generic_map(viz, image: np.ndarray) -> torch.Tensor:
    """Attention to the image under the generic prompt (middle layers, all its tokens)."""
    viz.run(image, GENERIC_PROMPT)
    check_image_tokens(viz)
    return g.reduce_attention(viz.attn, viz.prompt_rows, viz.image_cols, MID_LAYERS)


def compute_maps(
    viz, image: np.ndarray, phrase: str, generic: torch.Tensor | None = None
) -> tuple[dict[str, torch.Tensor], dict]:
    """Maps A-D for (image, phrase), plus token bookkeeping.

    `generic` may be passed in when several phrases share one image (it depends
    only on the image). Returns (maps, info); info holds the phrase-token rows,
    whether the phrase lookup succeeded, and the token pieces.
    """
    prompt = TEMPLATE.format(phrase=phrase)
    viz.run(image, prompt)
    check_image_tokens(viz)
    pieces = viz.tokens()
    start = "".join(pieces).find(phrase)
    if start < 0:  # tokenizer normalized the text; fall back to all prompt rows
        rows, phrase_ok = viz.prompt_rows, False
    else:
        rows, phrase_ok = g.phrase_rows(pieces, viz.prompt_rows, start, start + len(phrase)), True
    info = {
        "prompt": prompt,
        "input_ids": viz.input_ids.clone(),  # this prompt's sequence (run() is overwritten by generic)
        "pieces": pieces,
        "prompt_rows": viz.prompt_rows.clone(),
        "phrase_rows": rows.clone(),
        "image_cols": viz.image_cols.clone(),
        "phrase_ok": phrase_ok,
    }
    maps = {
        "A": g.reduce_attention(viz.attn, viz.prompt_rows, viz.image_cols),
        "B": g.reduce_attention(viz.attn, rows, viz.image_cols),
        "C": g.reduce_attention(viz.attn, rows, viz.image_cols, MID_LAYERS),
    }
    if generic is None:
        generic = generic_map(viz, image)
    maps["D"] = g.relative(maps["C"], generic)
    maps["generic"] = generic
    return maps, info
