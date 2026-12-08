"""Evaluation helpers: map variants, box scoring, perturbations, verbal answers, held-out items.

The package root re-exports the box-scoring and statistics functions from grounding.py.
"""

from .grounding import (
    bootstrap_ci,
    box_area_fraction,
    center_baseline,
    energy_in_box,
    mcnemar_exact,
    peak_cell,
    phrase_rows,
    pointing_hit,
    random_baseline,
    reduce_attention,
    relative,
)

__all__ = [
    "bootstrap_ci",
    "box_area_fraction",
    "center_baseline",
    "energy_in_box",
    "mcnemar_exact",
    "peak_cell",
    "phrase_rows",
    "pointing_hit",
    "random_baseline",
    "reduce_attention",
    "relative",
]
