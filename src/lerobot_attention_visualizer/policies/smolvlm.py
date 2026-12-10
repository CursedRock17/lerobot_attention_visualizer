from __future__ import annotations

import lerobot

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.nn.functional as F

from ..visualizer.overlay import log_attention_overlay, patch_heatmap_to_image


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

    The values are raw attention shares, so heat.sum() is the fraction of
    prompt attention that lands on the image. Check it before trusting a
    normalized overlay. With rollout=True on SmolVLM almost all mass drains
    into the <|im_start|> sink (image share ~1e-7), and `layer` is ignored.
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
    """Run SmolVLM on (image, prompt) and expose prompt->image attention.

    Usage:
        viz = SmolVLMAttention()
        viz.run(image, "Where is the red square?")   # HWC uint8 RGB
        heat = viz.heatmap()                          # (8, 8)
        viz.log_overlay(image)                        # rerun streams
    """

    def __init__(
        self,
        model_id: str = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct",
        device: str | None = None,
    ) -> None:
        # Heavy import kept local so importing the package stays cheap.
        from transformers import AutoModelForImageTextToText, AutoProcessor

        # GPU if present; bf16 on CUDA, fp32 on CPU (bf16 matmuls are slow).
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.bfloat16 if self.device.startswith("cuda") else torch.float32

        # One 512x512 view per image -> exactly 64 image tokens (8x8 grid).
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.processor.image_processor.do_image_splitting = False

        # Eager attention is the only backend that returns attention weights.
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_id, dtype=dtype, attn_implementation="eager"
        ).to(self.device).eval()

    def run(self, image: np.ndarray, prompt: str) -> None:
        """One forward pass; stores attention, image cols and prompt rows."""
        # Forget the previous run so a failure here can't leave a stale map.
        self.attn = None

        # Reject anything that is not an HWC uint8 RGB array up front.
        if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
            raise ValueError(
                f"expected HWC uint8 RGB image, got {image.dtype} {image.shape}"
            )
        # A blank prompt has no words to attend from.
        if not prompt.strip():
            raise ValueError("prompt has no tokens")
        from PIL import Image

        # One user turn: the image, then the prompt text, then "Assistant:".
        messages = [{"role": "user", "content": [
            {"type": "image"}, {"type": "text", "text": prompt}]}]
        text = self.processor.apply_chat_template(
            messages, add_generation_prompt=True
        )
        inputs = self.processor(
            text=text, images=[[Image.fromarray(image)]], return_tensors="pt"
        ).to(self.device)

        # Single prefill forward; ask the decoder for every layer's attention.
        with torch.inference_mode():
            out = self.model(**inputs, output_attentions=True)

        # Stack 32 layers of (1, H, T, T) into (L, H, T, T) on the CPU.
        self.attn = torch.stack([a[0] for a in out.attentions]).float().cpu()
        self.input_ids = inputs["input_ids"][0].cpu()

        # Image columns: the positions where image embeddings replaced <image>.
        image_id = self.model.config.image_token_id
        self.image_cols = (self.input_ids == image_id).nonzero().flatten()

        # Prompt rows: after the closing <fake_token_around_image>, before EOU.
        tok = self.processor.tokenizer
        eou = tok.convert_tokens_to_ids("<end_of_utterance>")
        start = int(self.image_cols[-1]) + 2
        later = (self.input_ids[start:] == eou).nonzero().flatten()
        end = start + int(later[0])
        self.prompt_rows = torch.arange(start, end)
        if self.prompt_rows.numel() == 0:
            raise ValueError("prompt has no tokens")

    def tokens(self) -> list[str]:
        """Prompt tokens as text pieces; "".join(tokens()) gives the prompt."""
        self._require_run()
        tok = self.processor.tokenizer
        pieces = tok.convert_ids_to_tokens(self.input_ids[self.prompt_rows])
        return [tok.convert_tokens_to_string([p]) for p in pieces]

    def heatmap(
        self,
        layer: int | None = None,
        token: int | None = None,
        rollout: bool = False,
    ) -> torch.Tensor:
        """8x8 prompt->image heatmap; see prompt_image_heatmap for options."""
        self._require_run()
        return prompt_image_heatmap(
            self.attn, self.prompt_rows, self.image_cols, layer, token, rollout
        )

    def log_overlay(
        self,
        image: np.ndarray,
        prefix: str = "attention",
        clip_percentile: float = 95.0,
        **heatmap_kwargs,
    ) -> None:
        """Log image / heatmap / overlay to rerun under `prefix`."""
        self._require_run()
        # The processor stretched to 512x512 (no pad), so stretch straight back.
        heat = patch_heatmap_to_image(
            self.heatmap(**heatmap_kwargs), image.shape[:2], clip_percentile
        )
        log_attention_overlay(prefix, image, heat)

    def _require_run(self) -> None:
        # Every reader needs the tensors that run() stores.
        if getattr(self, "attn", None) is None:
            raise RuntimeError("call run() first")
