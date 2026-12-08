"""Where does SmolVLM look for a phrase? Generic single-image inference.

Computes maps A, D and D* (eval/maps.py; SmolVLM2-500M-Video-Instruct, no image
splitting, layers 8-23) for the prompt "Where is the {phrase}?", saves
overlay.png (original + A + D + D*, peak cell boxed in cyan) and prints each
map's peak cell (row, col) on the 8x8 grid and the image half it is in.
--ask also asks the model "Is the {phrase} on the left or right side of the
image? Answer left or right."

Usage
-----
    conda activate lav
    python examples/attend_image.py --image photo.HEIC --phrase "Monster Energy Can" --ask
Writes outputs/attend_image/<timestamp>/ unless --out is given.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from lerobot_attention_visualizer import SmolVLMAttention
from lerobot_attention_visualizer.eval import grounding as g
from lerobot_attention_visualizer.eval import validation as val
from lerobot_attention_visualizer.eval import verbal as vb
from lerobot_attention_visualizer.eval.maps import TEMPLATE, compute_maps

MODEL_ID = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"


def load_image(path: Path) -> np.ndarray:
    if path.suffix.lower() in {".heic", ".heif"}:
        import pillow_heif

        pillow_heif.register_heif_opener()
    return np.asarray(ImageOps.exif_transpose(Image.open(path)).convert("RGB"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", type=Path, required=True, help="jpg / png / HEIC")
    ap.add_argument("--phrase", required=True, help='object phrase, e.g. "Monster Energy Can"')
    ap.add_argument("--out", type=Path, default=None, help="default outputs/attend_image/<timestamp>/")
    ap.add_argument("--ask", action="store_true", help="also ask the verbal left/right question")
    args = ap.parse_args()
    out = args.out or Path("outputs/attend_image") / datetime.now().strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=True)

    img = load_image(args.image)
    h, w = img.shape[:2]
    viz = SmolVLMAttention(MODEL_ID)
    maps, info = compute_maps(viz, img, args.phrase)
    if not info["phrase_ok"]:
        print("warning: phrase tokens not found in the prompt; B-D fall back to all prompt tokens")

    small = Image.fromarray(img).resize((600, round(600 * h / w)))
    panels, result = [("original", small)], {"prompt": TEMPLATE.format(phrase=args.phrase), "peaks": {}}
    print(result["prompt"])
    for name, label in (("A", "A"), ("D", "D"), ("Dstar", "D*")):
        cell = g.peak_cell(maps[name])
        half = "left" if cell[1] < 4 else "right"
        result["peaks"][label] = {"cell": list(cell), "half": half}
        print(f"  {label:2s} peak cell (row, col) = {cell}  -> {half} half")
        heat = maps[name].clamp_min(0) if name == "Dstar" else maps[name]  # D* is a difference map
        panels.append((f"{label} peak {cell}", val.overlay(np.asarray(small), heat, cell)))
    if args.ask:
        q = vb.BINARY_TEMPLATE.format(phrase=args.phrase)
        raw = vb.generate_answer(viz, img, q)
        result["verbal"] = {"question": q, "raw": raw, "parsed": vb.parse_left_right(raw)}
        print(f"  verbal: {q!r} -> {raw!r}")
    val.sheet(panels).save(out / "overlay.png")
    (out / "result.json").write_text(json.dumps(result, indent=2))
    print(f"wrote {out}/overlay.png")


if __name__ == "__main__":
    main()
