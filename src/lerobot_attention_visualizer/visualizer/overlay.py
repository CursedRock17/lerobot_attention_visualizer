"""Turn patch-grid attention into image-sized heatmaps and log them to rerun.

Shared by the SmolVLA vision-encoder rollout (policies/smolvlm.py) and the
SmolVLM prompt->image 8x8 map (policies/smolvlm_new.py, eval/validation.py).
"""

from __future__ import annotations

import math

import numpy as np
import rerun as rr
import torch
import torch.nn.functional as F


def rollout_to_patch_heatmap(rollout: torch.Tensor) -> torch.Tensor:
    """Reduce a (seq, seq) rollout into a (patch_grid_h, patch_grid_w) heatmap.

    SigLIP / Idefics3 vision tokens are a flat sequence of patches with no CLS
    token to query against, so per-patch importance is the mean attention each
    patch RECEIVES from all patches (column-mean over the rollout).
    """
    if rollout.ndim == 3:
        # Strip batch dim — we only ever pass batch size 1 through the policy.
        rollout = rollout[0]

    # Column-mean = average attention received by each patch across all queries.
    importance = rollout.mean(dim=0)  # (seq,)
    n = importance.numel()
    # SigLIP produces a square patch grid; infer the side length.
    side = int(math.isqrt(n))
    if side * side != n:
        raise ValueError(
            f"Patch count {n} is not a perfect square — vision encoder produced a "
            "non-square token grid. Pass patch_grid_hw explicitly if you hit this."
        )
    return importance.view(side, side)


def patch_heatmap_to_image(
    heatmap: torch.Tensor,
    target_hw: tuple[int, int],
    clip_percentile: float = 95.0,
) -> np.ndarray:
    """Upsample a (h_p, w_p) patch heatmap to `target_hw` and normalize to [0, 1].

    `clip_percentile` clips the top (100 - clip_percentile)% of values before
    normalizing. SigLIP's learned positional embeddings create consistent hot
    spots at edge patches; capping at the 95th percentile suppresses those
    structural artifacts so semantic content (e.g. the object being grasped)
    fills the color scale instead. For the SmolVLM 8x8 maps it likewise keeps
    a single sink cell from flattening the rest. Min-max scaling discards the
    raw attention scale, so compare raw maps, not overlays, across images.
    """
    # Add batch + channel dims for torch interpolate.
    h = heatmap.float()[None, None]  # (1, 1, H, W)
    # Bilinear upsample from patch grid to full image resolution.
    h = F.interpolate(h, size=target_hw, mode="bilinear", align_corners=False)[0, 0]
    # Percentile-clip then normalize so positional artifacts don't dominate.
    lo = h.min()
    # np.quantile, not torch.quantile: torch caps input at 2**24 elements and
    # full-resolution phone photos (e.g. 5712x4284 = 24.5M px) exceed that.
    hi = float(np.quantile(h.cpu().numpy(), clip_percentile / 100.0))
    h = (h - lo) / (hi - lo + 1e-8)
    h = h.clamp(0.0, 1.0)
    return h.cpu().numpy()


def log_attention_overlay(
    rerun_path: str,
    image: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.5,
) -> None:
    """Log raw image + attention heatmap + blended overlay under `rerun_path`.

    `image`   HWC uint8 in [0, 255]
    `heatmap` HW    float in [0, 1]
    """
    # Fail loudly on a mis-sized heatmap instead of logging a broken blend.
    assert image.dtype == np.uint8
    assert heatmap.shape == image.shape[:2]

    # Colormap: a simple "hot" ramp (black → red → yellow → white). Avoid
    # matplotlib to keep the dep list small.
    r = np.clip(heatmap * 3.0, 0, 1)
    g = np.clip(heatmap * 3.0 - 1.0, 0, 1)
    b = np.clip(heatmap * 3.0 - 2.0, 0, 1)
    heat_rgb = (np.stack([r, g, b], axis=-1) * 255).astype(np.uint8)

    # Alpha blend (50/50 by default) so image and heatmap are visible at once.
    blended = ((1 - alpha) * image + alpha * heat_rgb).astype(np.uint8)

    # Three rerun streams: raw, heatmap, blended overlay.
    rr.log(f"{rerun_path}/image", rr.Image(image))
    rr.log(f"{rerun_path}/attention", rr.Image(heat_rgb))
    rr.log(f"{rerun_path}/overlay", rr.Image(blended))
