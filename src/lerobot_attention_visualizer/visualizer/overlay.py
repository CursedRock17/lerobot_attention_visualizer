"""Heatmap math + rerun logging for attention-rollout overlays."""

from __future__ import annotations

import math

import numpy as np
import rerun as rr
import torch
import torch.nn.functional as F


def _best_patch_grid(n: int, aspect_hw: tuple[int, int] | None) -> tuple[int, int]:
    """Find the (h_patches, w_patches) factorization of `n` closest to `aspect_hw`.

    SigLIP produces a square grid only for square input images. Siglip2's
    native/NaFlex-style tiling preserves the input image's aspect ratio, so a
    640x480 (4:3) camera frame produces a non-square token grid -- there's no
    single correct side length to infer. We instead pick the integer
    factorization of `n` whose ratio is closest to the image's H:W ratio,
    which matches how row-major patch flattening lays tokens out for a
    standard (non-tiled) ViT-style patch embedding.
    """
    side = int(math.isqrt(n))
    if side * side == n:
        return side, side

    if aspect_hw is None:
        raise ValueError(
            f"Patch count {n} is not a perfect square and no aspect_hw was given "
            "to disambiguate the grid shape."
        )

    target_ratio = aspect_hw[0] / aspect_hw[1]
    best_hw = None
    best_diff = float("inf")
    for h in range(1, n + 1):
        if n % h:
            continue
        w = n // h
        diff = abs((h / w) - target_ratio)
        if diff < best_diff:
            best_diff = diff
            best_hw = (h, w)
    return best_hw


def rollout_to_patch_heatmap(
    rollout: torch.Tensor, *, aspect_hw: tuple[int, int] | None = None
) -> torch.Tensor:
    """Reduce a (seq, seq) rollout into a (patch_grid_h, patch_grid_w) heatmap.

    SigLIP / Idefics3 vision tokens are a flat sequence of patches with no CLS
    token. We therefore summarize per-patch importance as the total attention
    flowing OUT of each patch (row-sum over the rollout). This is the standard
    trick when the encoder has no class token to query against.

    `aspect_hw` is the (H, W) of the source camera image, used to resolve the
    patch grid shape when the patch count isn't a perfect square (see
    `_best_patch_grid`). Pass it whenever the source images aren't square.
    """
    if rollout.ndim == 3:
        # Strip batch dim — we only ever pass batch size 1 through the policy.
        rollout = rollout[0]

    # Column-mean = average attention received by each patch across all queries.
    importance = rollout.mean(dim=0)  # (seq,)
    n = importance.numel()
    h_patches, w_patches = _best_patch_grid(n, aspect_hw)
    return importance.view(h_patches, w_patches)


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
    fills the color scale instead.
    """
    # Add batch + channel dims for torch interpolate.
    h = heatmap.float()[None, None]  # (1, 1, H, W)
    # Bilinear upsample from patch grid to full image resolution.
    h = F.interpolate(h, size=target_hw, mode="bilinear", align_corners=False)[0, 0]
    # Percentile-clip then normalize so positional artifacts don't dominate.
    lo = h.min()
    hi = torch.quantile(h.reshape(-1), clip_percentile / 100.0)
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
    assert image.dtype == np.uint8
    assert heatmap.shape == image.shape[:2]

    # Colormap: a simple "hot" ramp (black → red → yellow → white). Avoid
    # matplotlib to keep the dep list small.
    r = np.clip(heatmap * 3.0, 0, 1)
    g = np.clip(heatmap * 3.0 - 1.0, 0, 1)
    b = np.clip(heatmap * 3.0 - 2.0, 0, 1)
    heat_rgb = (np.stack([r, g, b], axis=-1) * 255).astype(np.uint8)

    # 50/50 blend of image and heatmap so both are visible at once.
    blended = ((1 - alpha) * image + alpha * heat_rgb).astype(np.uint8)

    # Three rerun streams: raw, heatmap, blended overlay.
    rr.log(f"{rerun_path}/image", rr.Image(image))
    rr.log(f"{rerun_path}/attention", rr.Image(heat_rgb))
    rr.log(f"{rerun_path}/overlay", rr.Image(blended))
