"""Prompt-to-image attention for SmolVLM2-500M at inference time.

SmolVLMAttention runs the model once on (image, prompt) with eager attention
and no image splitting, so the image becomes 64 tokens on an 8x8 grid. It
keeps every decoder layer's attention and turns the prompt-token -> image-token
part of it into 8x8 heatmaps, which can be logged to rerun as overlays.

Typical usage:

    viz = SmolVLMAttention()
    viz.run(image, "Where is the red square?")
    heat = viz.heatmap(layer=14)
    viz.log_overlay(image, layer=14)
"""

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
    """Reduces decoder attention to an 8x8 prompt->image heatmap.

    The values are raw attention shares, so heat.sum() is the fraction of
    prompt attention that lands on the image. Check it before trusting a
    normalized overlay. With rollout=True on SmolVLM almost all mass drains
    into the <|im_start|> sink (image share ~1e-7).

    Args:
        attn: Decoder attention for every layer, shape (L, H, T, T).
        rows: Prompt-token positions (the queries).
        cols: The 64 image-token positions (the keys).
        layer: Layer to read; None averages all layers. Ignored with rollout.
        token: Index into rows (negatives count from the end); None averages
            all prompt tokens.
        rollout: Chain all layers with attention rollout instead of reading
            one layer or the layer mean.

    Returns:
        A float32 (8, 8) tensor, row-major like the pixel-shuffled image grid.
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
    """SmolVLM2-500M with access to its prompt->image attention.

    Call run() once per (image, prompt); heatmap(), tokens() and
    log_overlay() then read from that run.

    Attributes:
        device: Torch device the model runs on, e.g. "cuda" or "cpu".
        processor: Hugging Face processor (tokenizer + image processor).
        model: The SmolVLM model, loaded with eager attention.
        attn: Set by run(). Float32 attention on the CPU, shape (L, H, T, T).
        input_ids: Set by run(). Token ids of the full chat prompt, shape (T,).
        image_cols: Set by run(). Positions of the 64 image tokens.
        prompt_rows: Set by run(). Positions of the user's prompt tokens.
    """

    def __init__(
        self,
        model_id: str = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct",
        device: str | None = None,
    ) -> None:
        """Loads the processor and model.

        Args:
            model_id: Hugging Face Hub id of a SmolVLM checkpoint whose images
                become 64 tokens (8x8) without splitting.
            device: Torch device; None picks "cuda" if available, else "cpu".
                CUDA loads in bfloat16, CPU in float32.
        """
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
        """Runs one forward pass and stores its attention.

        Sets attn, input_ids, image_cols and prompt_rows. If this raises,
        the previous run's results are cleared, not kept.

        Args:
            image: HWC uint8 RGB array, any height and width.
            prompt: The user's text; it follows the image in one chat turn.

        Raises:
            ValueError: The image is not HWC uint8 RGB, or the prompt is blank.
        """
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
        """Returns the prompt tokens as text, one piece per prompt row.

        Index i here is the token=i accepted by heatmap() and log_overlay().
        Each token is decoded on its own, so a character split across tokens
        (e.g. some emoji) shows up as replacement characters.
        """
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
        """Returns an 8x8 prompt->image heatmap from the last run().

        Args:
            layer: Layer to read; None averages all layers. Ignored with
                rollout.
            token: Prompt-token index, as in tokens(); None averages them all.
            rollout: Chain all layers with attention rollout instead.

        Returns:
            A float32 (8, 8) tensor of raw attention shares; see
            prompt_image_heatmap for how to read them.
        """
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
        """Logs the image, heatmap and overlay to rerun under `prefix`.

        Needs an active rerun recording (rr.init) to show anything.

        Args:
            image: The HWC uint8 RGB image that was passed to run().
            prefix: Rerun entity path the three streams are logged under.
            clip_percentile: Heatmap values above this percentile are clipped
                before scaling to [0, 1], so one hot cell can't wash out
                the rest.
            **heatmap_kwargs: layer, token and rollout, passed to heatmap().
        """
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
