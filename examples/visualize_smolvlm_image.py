"""Stream SmolVLM prompt->image attention for one static image to rerun.

Runs SmolVLM2-500M once on (image, prompt), then logs the mean heatmap and
one heatmap per prompt token under `attention/` in the rerun viewer.

Usage
-----
Edit the constants below, then:
    source .venv/bin/activate   # puts the rerun viewer binary on PATH
    python examples/visualize_smolvlm_image.py
"""

from __future__ import annotations

import numpy as np
import rerun as rr

from lerobot_attention_visualizer import SmolVLMAttention

# ---------------------------------------------------------------------------
# Edit these to match your setup
# ---------------------------------------------------------------------------
IMAGE_PATH = None  # None = synthetic white canvas with a red top-left square
PROMPT = "Where is the red square?"
# ---------------------------------------------------------------------------


def load_image(path: str | None) -> np.ndarray:
    """HWC uint8 RGB image from `path`, or a synthetic test image if path is None."""
    # No path: 480x640 white canvas with a red 120x160 square at the top left.
    if path is None:
        img = np.full((480, 640, 3), 255, np.uint8)
        img[:120, :160] = (255, 0, 0)
        return img
    from PIL import Image, ImageOps

    # Phone JPEGs store pixels sideways plus an EXIF rotation tag; apply it.
    return np.array(ImageOps.exif_transpose(Image.open(path)).convert("RGB"))


def main() -> None:
    """Run the model once, log overlays to rerun and print per-layer diagnostics."""
    image = load_image(IMAGE_PATH)

    # One forward pass over (image, prompt) captures all decoder attention.
    viz = SmolVLMAttention()
    viz.run(image, PROMPT)

    # Show the prompt tokens so a single word can be picked by index.
    for i, piece in enumerate(viz.tokens()):
        print(f"  token {i}: {piece!r}")

    # Mean over layers, heads and prompt tokens, then one stream per token.
    rr.init("smolvlm_image_attention", spawn=True)
    viz.log_overlay(image)
    for i in range(len(viz.tokens())):
        viz.log_overlay(image, prefix=f"attention/token_{i}", token=i)

    # Per layer: hottest cell and how much prompt attention reaches the image.
    # Cell (7, 7) is the last image token, a frequent attention sink, and
    # layer 0 dominates the all-layer mean; mid layers localize best.
    for layer in range(viz.attn.shape[0]):
        heat = viz.heatmap(layer=layer)
        row, col = divmod(int(heat.argmax()), 8)
        share = float(heat.sum())
        print(f"  layer {layer:2d}: hottest ({row}, {col}), image share {share:.3f}")

    # Rollout drains into the <|im_start|> sink; show how little mass is left.
    print(f"Rollout image share: {float(viz.heatmap(rollout=True).sum()):.1e}")


if __name__ == "__main__":
    main()
