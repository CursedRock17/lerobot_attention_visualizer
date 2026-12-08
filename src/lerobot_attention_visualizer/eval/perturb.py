"""Image perturbations for the noise sweep, shared by eval_noise.py and eval_verbal.py.

All take and return HWC uint8 RGB arrays and are deterministic given `seed`, so
the same item gets the same noise field / rectangle layout in every script.

Conditions (name -> (kind, level)):
  clean
  noise_0.1 / 0.2 / 0.4   Gaussian pixel noise, sigma on [0, 1] pixels, clipped
  blur_2 / 4 / 8          Gaussian blur, sigma in px at the 512x512 model
                          resolution, scaled per axis to the original size
                          (the processor stretches each axis to 512)
  occlusion_10 / 25 / 40  mid-grey rectangles covering that % of the image
                          area, never overlapping the target box
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

# Side length the processor stretches every image to; blur sigmas are quoted at it.
MODEL_RES = 512
# Fill value for occlusion rectangles.
OCC_GREY = 128

CONDITIONS: dict[str, tuple[str, float]] = {
    "clean": ("clean", 0.0),
    "noise_0.1": ("noise", 0.1),
    "noise_0.2": ("noise", 0.2),
    "noise_0.4": ("noise", 0.4),
    "blur_2": ("blur", 2.0),
    "blur_4": ("blur", 4.0),
    "blur_8": ("blur", 8.0),
    "occlusion_10": ("occlusion", 0.10),
    "occlusion_25": ("occlusion", 0.25),
    "occlusion_40": ("occlusion", 0.40),
}


def gaussian_noise(image: np.ndarray, sigma: float, seed: int) -> np.ndarray:
    """Add N(0, sigma) noise on [0, 1] pixels; the same field (scaled) for every sigma."""
    # Unit-variance field drawn from the seed only, so levels differ just in scale.
    field = np.random.default_rng(seed).standard_normal(image.shape).astype(np.float32)
    out = image.astype(np.float32) / 255.0 + sigma * field
    # Clip to the valid range and round back to uint8.
    return (np.clip(out, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def _kernel1d(sigma: float) -> torch.Tensor:
    """Normalized 1-D Gaussian kernel truncated at 3 sigma (radius at least 1)."""
    radius = max(1, math.ceil(3 * sigma))
    x = torch.arange(-radius, radius + 1, dtype=torch.float32)
    k = torch.exp(-(x**2) / (2 * sigma**2))
    return k / k.sum()


def gaussian_blur(image: np.ndarray, sigma_at_512: float) -> np.ndarray:
    """Separable Gaussian blur; sigma given at 512 px, scaled per axis (reflect padding)."""
    # Scale sigma per axis so the blur looks the same after the stretch to 512x512.
    h, w = image.shape[:2]
    sy, sx = sigma_at_512 * h / MODEL_RES, sigma_at_512 * w / MODEL_RES
    t = torch.from_numpy(image).permute(2, 0, 1)[None].float()  # (1, 3, H, W)
    kx, ky = _kernel1d(sx), _kernel1d(sy)
    px, py = kx.numel() // 2, ky.numel() // 2
    # Horizontal pass, then vertical pass; one depthwise kernel per channel.
    t = F.pad(t, (px, px, 0, 0), mode="reflect")
    t = F.conv2d(t, kx.view(1, 1, 1, -1).repeat(3, 1, 1, 1), groups=3)
    t = F.pad(t, (0, 0, py, py), mode="reflect")
    t = F.conv2d(t, ky.view(1, 1, -1, 1).repeat(3, 1, 1, 1), groups=3)
    return t[0].permute(1, 2, 0).round().clamp(0, 255).byte().numpy()


def occlusion_mask(
    hw: tuple[int, int], box, fraction: float, seed: int, tol: float = 0.02, max_tries: int = 5000
) -> np.ndarray:
    """Boolean mask of rectangles covering ~`fraction` of the image, outside `box`.

    Each rectangle lies entirely inside one of the four free bands around the
    box (left, right, above, below), chosen in proportion to band area. A
    rectangle is accepted only if total coverage stays <= fraction + tol.
    Stops once coverage >= fraction - tol (or after max_tries; then the
    achieved coverage is lower, and callers should record it).
    """
    # Box rounded outward to whole pixels and clipped to the image.
    h, w = hw
    x, y, bw, bh = box
    x0, y0 = max(0, math.floor(x)), max(0, math.floor(y))
    x1, y1 = min(w, math.ceil(x + bw)), min(h, math.ceil(y + bh))
    # Free bands as (left, top, right, bottom), pixel-exclusive on the right/bottom.
    bands = [b for b in [(0, 0, x0, h), (x1, 0, w, h), (0, 0, w, y0), (0, y1, w, h)]
             if b[2] - b[0] >= 2 and b[3] - b[1] >= 2]
    mask = np.zeros((h, w), dtype=bool)
    # Nothing to cover, or the box leaves no room around it.
    if fraction <= 0 or not bands:
        return mask
    rng = np.random.default_rng(seed)
    areas = np.array([(b[2] - b[0]) * (b[3] - b[1]) for b in bands], dtype=np.float64)
    total = h * w
    covered = 0
    for _ in range(max_tries):
        if covered / total >= fraction - tol:
            break
        # Pick a band by area, then a rectangle inside it, 15-60% of its width and height.
        bl, bt, br, bb = bands[rng.choice(len(bands), p=areas / areas.sum())]
        rw = max(2, int(rng.uniform(0.15, 0.6) * (br - bl)))
        rh = max(2, int(rng.uniform(0.15, 0.6) * (bb - bt)))
        rx = int(rng.integers(bl, br - rw + 1))
        ry = int(rng.integers(bt, bb - rh + 1))
        added = int((~mask[ry:ry + rh, rx:rx + rw]).sum())  # newly covered pixels
        # Reject rectangles that would overshoot the target coverage.
        if (covered + added) / total <= fraction + tol:
            mask[ry:ry + rh, rx:rx + rw] = True
            covered += added
    return mask


def apply_condition(image: np.ndarray, condition: str, box, seed: int) -> tuple[np.ndarray, dict]:
    """Perturb `image` for `condition`. Returns (image, info); info has achieved coverage for occlusion."""
    kind, level = CONDITIONS[condition]
    if kind == "clean":
        return image, {}
    if kind == "noise":
        return gaussian_noise(image, level, seed), {}
    if kind == "blur":
        return gaussian_blur(image, level), {}
    # Occlusion: grey out the mask and report how much was actually covered.
    mask = occlusion_mask(image.shape[:2], box, level, seed)
    out = image.copy()
    out[mask] = OCC_GREY
    return out, {"occlusion_achieved": float(mask.mean())}
