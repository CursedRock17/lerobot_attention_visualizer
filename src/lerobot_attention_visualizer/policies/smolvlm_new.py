from __future__ import annotations

import lerobot

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.nn.functional as F


def prompt_image_heatmap(
    attn: torch.Tensor,
    rows: torch.Tensor,
    cols: torch.Tensor,
    layer: int | None = None,
    token: int | None = None,
    rollout: bool = False,
) -> torch.Tensor:
    """Reduce decoder attention (L, H, T, T) to an 8x8 prompt->image heatmap.

    rows: prompt-token positions (queries). cols: the 64 image-token positions
    (keys). Returns float32 (8, 8), row-major like the pixel-shuffled grid.
    """
    # Average heads first; every option below works on (L, T, T).
    a = attn.float().mean(dim=1)

    if rollout:
        # Rollout: add residual, renormalize rows, chain layers in order.
        eye = torch.eye(a.shape[-1], dtype=a.dtype, device=a.device)
        mix = None
        for layer_attn in a:
            step = layer_attn + eye
            step = step / step.sum(dim=-1, keepdim=True)
            mix = step if mix is None else step @ mix
    else:
        # One chosen layer, or the mean over all layers.
        mix = a.mean(dim=0) if layer is None else a[layer]

    # Keep only prompt rows (queries) against image columns (keys).
    sub = mix[rows][:, cols]

    # One chosen prompt token, or the mean over all prompt tokens.
    heat = sub.mean(dim=0) if token is None else sub[token]

    # Image tokens are an 8x8 grid in row-major order.
    return heat.view(8, 8)


class SmolVLMAttention:
    pass
