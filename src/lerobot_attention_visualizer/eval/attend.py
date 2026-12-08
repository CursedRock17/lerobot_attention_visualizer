"""One image + one phrase -> where SmolVLM looks, as maps, peaks and an overlay.

Shared by examples/attend_image.py (command line) and examples/live_demo.py
(phone / laptop browser), so both show exactly the maps used in the report.
"""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from . import grounding as g
from . import validation as val
from . import verbal as vb
from .maps import TEMPLATE, compute_maps

# Maps shown to a viewer, with their display names. A ignores the phrase and
# usually sits on the attention sink; D and D* are the report's readouts.
SHOWN = (("A", "A"), ("D", "D"), ("Dstar", "D*"))
# Overlays are drawn at this width; the model always sees the full image.
DISPLAY_W = 600


def load_image(source: str | Path | bytes) -> np.ndarray:
    """Read a jpg / png / HEIC file (path or raw bytes) as upright HWC uint8 RGB."""
    # Register HEIC support if it is installed; iPhones save HEIC by default.
    try:
        import pillow_heif

        pillow_heif.register_heif_opener()
    except ImportError:
        pass
    im = Image.open(io.BytesIO(source) if isinstance(source, bytes) else source)
    # Phones store portrait shots sideways plus an EXIF rotation flag.
    return np.asarray(ImageOps.exif_transpose(im).convert("RGB"))


def half(cell: tuple[int, int]) -> str:
    """Image half (left / right) of an 8x8 grid cell, by its column."""
    return "left" if cell[1] < g.GRID // 2 else "right"


def attend(viz, image: np.ndarray, phrase: str, ask: bool = False) -> tuple[dict, Image.Image]:
    """Run maps A, D, D* for "Where is the {phrase}?" and draw the overlay sheet.

    Returns (result, sheet). result holds the prompt, each map's peak cell
    (row, col; row 0 = top) and half, whether the phrase tokens were found and,
    with ask=True, the model's answer to the binary left/right question.
    sheet is original + A + D + D* side by side, peak cell boxed in cyan.
    """
    maps, info = compute_maps(viz, image, phrase)
    result = {"prompt": TEMPLATE.format(phrase=phrase), "phrase_ok": bool(info["phrase_ok"]), "peaks": {}}

    # Downscale once for drawing; peaks come from the 8x8 maps, not the pixels.
    h, w = image.shape[:2]
    small = np.asarray(Image.fromarray(image).resize((DISPLAY_W, round(DISPLAY_W * h / w))))
    panels = [("original", Image.fromarray(small))]
    for key, name in SHOWN:
        cell = g.peak_cell(maps[key])
        result["peaks"][name] = {"cell": list(cell), "half": half(cell)}
        # D* is a difference map; show only its positive part (scoring is unchanged).
        heat = maps[key].clamp_min(0) if key == "Dstar" else maps[key]
        panels.append((f"{name} peak {cell}", val.overlay(small, heat, cell)))

    # The verbal question from the binary intervention (phrasing 1).
    if ask:
        question = vb.BINARY_TEMPLATE.format(phrase=phrase)
        raw = vb.generate_answer(viz, image, question)
        result["verbal"] = {"question": question, "raw": raw, "parsed": vb.parse_left_right(raw)}
    return result, val.sheet(panels)
