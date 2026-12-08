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
For a phone-camera version in the browser, see examples/live_demo.py.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

from lerobot_attention_visualizer import SmolVLMAttention
from lerobot_attention_visualizer.eval.attend import attend, load_image

MODEL_ID = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", type=Path, required=True, help="jpg / png / HEIC")
    ap.add_argument("--phrase", required=True, help='object phrase, e.g. "Monster Energy Can"')
    ap.add_argument("--out", type=Path, default=None, help="default outputs/attend_image/<timestamp>/")
    ap.add_argument("--ask", action="store_true", help="also ask the verbal left/right question")
    args = ap.parse_args()
    out = args.out or Path("outputs/attend_image") / datetime.now().strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=True)

    # Load the model once, then one prompt pass per map family (see eval/maps.py).
    viz = SmolVLMAttention(MODEL_ID)
    result, sheet = attend(viz, load_image(args.image), args.phrase, ask=args.ask)

    # Without the phrase tokens, C/D/D* fall back to all prompt tokens; say so.
    if not result["phrase_ok"]:
        print("warning: phrase tokens not found in the prompt")
    print(result["prompt"])
    for name, peak in result["peaks"].items():
        print(f"  {name:2s} peak cell (row, col) = {tuple(peak['cell'])}  -> {peak['half']} half")
    if "verbal" in result:
        print(f"  verbal: {result['verbal']['question']!r} -> {result['verbal']['raw']!r}")

    sheet.save(out / "overlay.png")
    (out / "result.json").write_text(json.dumps(result, indent=2))
    print(f"wrote {out}/overlay.png")


if __name__ == "__main__":
    main()
