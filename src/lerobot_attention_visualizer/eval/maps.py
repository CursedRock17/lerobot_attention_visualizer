"""The prompt->image map variants used by every evaluation script.

One definition, shared by examples/eval_refcoco.py and
examples/validate_attention.py, so "variant D" means the same thing everywhere.

  A  all prompt tokens, all decoder layers  (SmolVLMAttention.heatmap() default)
  B  phrase tokens, all layers
  C  phrase tokens, middle layers 8-23
  D  C / attention under GENERIC_PROMPT (relative attention, Zhang et al. 2025)
  D* (key "Dstar") = C / sum(C) - G / sum(G), G = generic-prompt map. Exists
     because D's division blows up wherever G is near zero. Chosen on
     dev data only (seed-0 RefCOCO + V1 synthetic) by examples/select_dstar.py,
     run 20261207_014813: best mean of RefCOCO pointing hit and V1 exact-cell
     hit among D_s(lam) = C / (G + lam*mean(G)), lam in {0.1, 0.3, 1, 3}, and
     this difference map. Locked; do not re-tune on held-out data.
"""

from __future__ import annotations

import numpy as np
import torch

from . import grounding as g

# Grounding prompt, and the phrase-free prompt that gives the generic map G.
TEMPLATE = "Where is the {phrase}?"
GENERIC_PROMPT = "Write a general description of the image."
# Middle decoder layers used by maps C, D, D* and G.
MID_LAYERS = list(range(8, 24))
# Provenance of the locked D* choice, written into result files.
DSTAR = {"name": "D_diff", "definition": "C/sum(C) - G/sum(G)", "selected_by": "select_dstar.py run 20261207_014813"}
N_IMAGE_TOKENS = 64


def damped_relative(c: torch.Tensor, generic: torch.Tensor, lam: float) -> torch.Tensor:
    """D_s = C / (G + lam * mean(G)): relative attention with a damped denominator.

    lam = 0 recovers D. Larger lam stops near-zero generic cells (flat image
    regions) from blowing up the ratio; lam -> inf tends to C (up to scale).
    """
    return c / (generic + lam * generic.mean())


def diff_map(c: torch.Tensor, generic: torch.Tensor) -> torch.Tensor:
    """D_diff = C / sum(C) - G / sum(G): prompt attention minus generic, as shares."""
    return c / c.sum() - generic / generic.sum()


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
    """Maps A, B, C, D, Dstar and the generic map G for (image, phrase), plus token bookkeeping.

    `generic` may be passed in when several phrases share one image (it depends
    only on the image). Returns (maps, info); info holds the prompt, the token
    rows / cols, whether the phrase lookup succeeded, and the token pieces.
    """
    # Grounding forward pass.
    prompt = TEMPLATE.format(phrase=phrase)
    viz.run(image, prompt)
    check_image_tokens(viz)

    # Find which prompt tokens spell the phrase, by character span.
    pieces = viz.tokens()
    start = "".join(pieces).find(phrase)
    if start < 0:  # tokenizer normalized the text; fall back to all prompt rows
        rows, phrase_ok = viz.prompt_rows, False
    else:
        rows, phrase_ok = g.phrase_rows(pieces, viz.prompt_rows, start, start + len(phrase)), True

    # Copy the bookkeeping now; the generic run below overwrites viz's state.
    info = {
        "prompt": prompt,
        "input_ids": viz.input_ids.clone(),  # this prompt's sequence (run() is overwritten by generic)
        "pieces": pieces,
        "prompt_rows": viz.prompt_rows.clone(),
        "phrase_rows": rows.clone(),
        "image_cols": viz.image_cols.clone(),
        "phrase_ok": phrase_ok,
    }

    # A/B/C come from the grounding run, so build them before any generic run.
    maps = {
        "A": g.reduce_attention(viz.attn, viz.prompt_rows, viz.image_cols),
        "B": g.reduce_attention(viz.attn, rows, viz.image_cols),
        "C": g.reduce_attention(viz.attn, rows, viz.image_cols, MID_LAYERS),
    }

    # D and D* divide or subtract out what the image draws under a phrase-free prompt.
    if generic is None:
        generic = generic_map(viz, image)
    maps["D"] = g.relative(maps["C"], generic)
    maps["Dstar"] = diff_map(maps["C"], generic)
    maps["generic"] = generic
    return maps, info
