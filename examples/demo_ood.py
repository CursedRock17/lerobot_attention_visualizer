"""Out-of-distribution demo on one phone photo (IMG_9421.HEIC) for the presentation.

Same model, no image splitting, layers 8-23 and eval/maps.py as the RefCOCO
runs. For each prompt "Where is the {phrase}?" it computes maps A, C, D and D*
and saves:

  sheets/<object>_sheet.png      original + A, C, D, D* overlays, peak cell boxed
                                 (validation-sheet style; D* display = positive part)
  figures/<object>_3panel.png    original, A, D at single-column width, 300 dpi

It also asks both binary left/right questions from eval/verbal.py per object
and writes summary.md / summary.json with each map's peak cell and the object
the cell center falls on. Object boxes are hand-drawn from the photo
(approximate, as fractions of width/height); no ground truth exists here.

Usage
-----
    conda activate lav
    python examples/demo_ood.py --image path/to/IMG_9421.HEIC
Writes outputs/ood_demo/<timestamp>/.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pillow_heif
import torch
from matplotlib.patches import Rectangle
from PIL import Image, ImageOps

from lerobot_attention_visualizer import SmolVLMAttention
from lerobot_attention_visualizer.eval import grounding as g
from lerobot_attention_visualizer.eval import validation as val
from lerobot_attention_visualizer.eval import verbal as vb
from lerobot_attention_visualizer.eval.maps import DSTAR, MID_LAYERS, TEMPLATE, compute_maps

MODEL_ID = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
SEED = 0
PHRASES = {"monster": "Monster Energy Can", "sprite": "Sprite can", "bottle": "white water bottle"}
MAPS = ["A", "C", "D", "Dstar"]
MAX_NEW_TOKENS = 8
DISPLAY_W = 600  # overlay width in px (the model still sees the full-resolution photo)
# Hand-drawn boxes (x0, y0, x1, y1) as fractions of the upright image, read off a gridded preview.
# Order = priority where boxes overlap (objects in front first).
OBJECTS = {
    "Sprite cans (stacked)": (0.008, 0.43, 0.28, 0.90),
    "Monster can": (0.286, 0.563, 0.473, 0.873),
    "white water bottle": (0.527, 0.366, 0.727, 0.846),
    "glass": (0.730, 0.567, 0.948, 0.818),
    "coaster": (0.273, 0.768, 0.558, 0.938),  # last: the Monster can stands on it
}
TARGET = {"monster": "Monster can", "sprite": "Sprite cans (stacked)", "bottle": "white water bottle"}


def load_photo(path: Path) -> np.ndarray:
    """Open a HEIC/JPEG photo upright (EXIF rotation applied) as HWC uint8 RGB."""
    # Lets PIL open iPhone .HEIC files.
    pillow_heif.register_heif_opener()
    return np.asarray(ImageOps.exif_transpose(Image.open(path)).convert("RGB"))


def object_at(cell: tuple[int, int]) -> str:
    """First hand box (in OBJECTS order, foreground first) containing the cell center, else background."""
    r, c = cell
    x, y = (c + 0.5) / 8, (r + 0.5) / 8
    return next((n for n, b in OBJECTS.items() if b[0] <= x <= b[2] and b[1] <= y <= b[3]), "background")


def display(heat: torch.Tensor, name: str) -> torch.Tensor:
    """Map as drawn: D* keeps only its positive part, other maps are unchanged."""
    return heat.clamp_min(0) if name == "Dstar" else heat  # D* is a difference map


def label(name: str) -> str:
    """Display name of a map key ("Dstar" -> "D*")."""
    return "D*" if name == "Dstar" else name


def three_panel(img: np.ndarray, maps: dict, phrase: str, path: Path) -> None:
    """Save the original, A and D overlays side by side (peak cell boxed) at single-column width."""
    h, w = img.shape[:2]
    fig, axes = plt.subplots(1, 3, figsize=(3.4, 3.4 * h / w / 3 + 0.35))
    panels = [("original", None), ("A", maps["A"]), ("D", maps["D"])]
    for ax, (t, heat) in zip(axes, panels):
        if heat is None:
            ax.imshow(img)
        else:
            ax.imshow(np.asarray(val.overlay(img, heat)))
            r, c = g.peak_cell(heat)
            ax.add_patch(Rectangle((c * w / 8, r * h / 8), w / 8, h / 8, fill=False, ec="cyan", lw=1.2))
        ax.set_title(t, fontsize=8, pad=2)
        ax.axis("off")
    fig.suptitle(f'"{TEMPLATE.format(phrase=phrase)}"', fontsize=7, y=0.995)
    fig.tight_layout(pad=0.2, w_pad=0.3)
    fig.savefig(path, dpi=300)
    plt.close(fig)


def main() -> None:
    """Compute the maps and both binary answers per object, save sheets/figures and the summary."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("outputs/ood_demo"))
    args = ap.parse_args()

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    out = args.out / datetime.now().strftime("%Y%m%d_%H%M%S")
    (out / "sheets").mkdir(parents=True)
    (out / "figures").mkdir()
    t0 = time.time()

    # The model gets the full photo; overlays and figures use a DISPLAY_W-wide copy.
    img = load_photo(args.image)
    H, W = img.shape[:2]
    small =np.asarray(Image.fromarray(img).resize((DISPLAY_W, round(DISPLAY_W * H / W)), Image.LANCZOS))
    Image.fromarray(small).save(out / "original.png")

    viz = SmolVLMAttention(MODEL_ID)
    generic, results = None, {}
    for key, phrase in PHRASES.items():
        # The generic-prompt map depends only on the image, so compute it once and reuse it.
        maps, info = compute_maps(viz, img, phrase, generic=generic)
        generic = maps["generic"]
        rec = {"phrase": phrase, "prompt": info["prompt"], "phrase_ok": bool(info["phrase_ok"]),
               "target": TARGET[key], "peaks": {}}
        # Each map's peak cell, the hand-boxed object under it, and its side (cols 0-3 = left).
        for m in MAPS:
            cell = g.peak_cell(maps[m])
            rec["peaks"][label(m)] = {"cell": list(cell), "object": object_at(cell),
                                      "side": "left" if cell[1] < 4 else "right"}
        # True side from the center of the target's hand box; then ask both binary phrasings.
        b = OBJECTS[TARGET[key]]
        rec["true_side"] = vb.half_of_x((b[0] + b[2]) / 2 * W, W)
        rec["verbal"] = {}
        for vk, tmpl in (("phrasing1", vb.BINARY_TEMPLATE), ("phrasing2", vb.BINARY_TEMPLATE_2)):
            q = tmpl.format(phrase=phrase)
            raw = vb.generate_answer(viz, img, q, MAX_NEW_TOKENS)
            rec["verbal"][vk] = {"question": q, "raw": raw, "parsed": vb.parse_left_right(raw)}
        results[key] = rec

        # Contact sheet (original + all four maps) and the 3-panel report figure.
        panels = [("original", Image.fromarray(small))]
        for m in MAPS:
            cell = g.peak_cell(maps[m])
            panels.append((f"{label(m)} peak {cell}: {object_at(cell)}",
                           val.overlay(small, display(maps[m], m), cell)))
        val.sheet(panels).save(out / "sheets" / f"{key}_sheet.png")
        three_panel(small, maps, phrase, out / "figures" / f"{key}_3panel.png")
        print(key, {k: (v["cell"], v["object"]) for k, v in rec["peaks"].items()},
              {k: v["raw"] for k, v in rec["verbal"].items()}, flush=True)

    config = {"model": MODEL_ID, "image": args.image.name, "image_hw": [H, W], "exif_transpose": True,
              "image_splitting": False, "layers": [min(MID_LAYERS), max(MID_LAYERS)],
              "template": TEMPLATE, "dstar": DSTAR, "seed": SEED, "max_new_tokens": MAX_NEW_TOKENS,
              "object_boxes_frac_xyxy": OBJECTS, "seconds": round(time.time() - t0, 1)}
    (out / "summary.json").write_text(json.dumps({"config": config, "results": results}, indent=2))

    # summary.md: a peak-cell table per prompt, then a left/right table (verbal vs D / D* readout).
    lines = ["# OOD demo: IMG_9421", "",
             f"Model {MODEL_ID}, no splitting, layers 8-23, maps from eval/maps.py. "
             "Object boxes are hand-drawn approximations; cell (row, col) on the 8x8 grid, row 0 = top.", "",
             "| prompt | target | " + " | ".join(label(m) for m in MAPS) + " |",
             "|---|---|" + "---|" * len(MAPS)]
    for r in results.values():
        cells = [f"{tuple(r['peaks'][label(m)]['cell'])} {r['peaks'][label(m)]['object']}" for m in MAPS]
        lines.append(f"| {r['prompt']} | {r['target']} | " + " | ".join(cells) + " |")
    lines += ["", "| object | true side | phrasing 1 | phrasing 2 | D-readout | D*-readout |", "|---|---|---|---|---|---|"]
    for r in results.values():
        v = r["verbal"]
        lines.append(f"| {r['phrase']} | {r['true_side']} | {v['phrasing1']['raw']!r} | {v['phrasing2']['raw']!r} "
                     f"| {r['peaks']['D']['side']} | {r['peaks']['D*']['side']} |")
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
