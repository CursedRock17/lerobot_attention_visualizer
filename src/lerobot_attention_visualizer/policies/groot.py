"""Groot attention capture — Eagle-2 VLM backbone wrapper.

Two adapters are provided:

GR00TAttention
    Wraps lerobot's `GrootPolicy` (Groot N1.5). Attribute path:
        policy._groot_model.backbone.eagle_model.vision_model
        policy._groot_model.action_head.model            (the cross-attn DiT)

GR00TN1d6Attention
    Wraps Isaac-GR00T's native `Gr00tPolicy` (Groot N1.6 / Gr00tN1d6).
    The native loader registers `Gr00tN1d6` with HuggingFace AutoModel;
    lerobot's `GrootPolicy.from_pretrained` cannot load N1.6 checkpoints.
    Attribute path:
        policy.model.backbone.eagle_model.vision_model
        policy.model.action_head.model

Both share the same Eagle-2 / SigLIP vision encoder and the same flow-matching
action head, so they share one base class `_EagleCrossAttention`.

# Two complementary signals

This adapter streams **two** overlays per camera:

`attention/<cam>/encoder/*`
    SigLIP vision-encoder self-attention rollout — "which patches the (usually
    frozen) image encoder finds salient to represent." Captured via
    `VisionAttentionCapture` + `snapshot_split` (Eagle batches all cameras into
    one `forward_eagle`, so Q/K emerge as `(N_cameras, n_patches, dim)` and we
    slice along dim 0).

`attention/<cam>/action/*`
    Action-head cross-attention — "which vision tokens the flow-matching
    denoiser actually looks at while producing the action." Captured via
    `CrossAttentionCapture` on the DiT's cross-attending blocks. This is the
    signal that changes when you fine-tune the action head, so it is the one to
    watch for grounding bugs. See `cross_attention.py` for the mechanism.

The vision tokens the action head attends to are NOT the 729 raw SigLIP patches:
Eagle pixel-shuffles them down (downsample 0.5 → 256 tokens, a 16×16 grid per
camera) before they enter the LLM sequence. We recover their columns from
`eagle_input_ids == image_token_index`, captured inside the patched
`forward_eagle`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.nn.functional as F

from ..visualizer.overlay import (
    _best_patch_grid,
    log_attention_overlay,
    patch_heatmap_to_image,
    rollout_to_patch_heatmap,
)
from .cross_attention import (
    CrossAttentionCapture,
    find_cross_attention_blocks,
    vision_importance_to_grids,
)
from .smolvla import VisionAttentionCapture

if TYPE_CHECKING:
    from lerobot.policies.groot.modeling_groot import GrootPolicy


class _EagleCrossAttention:
    """Shared base for the N1.5 and N1.6 Groot adapters.

    Subclasses resolve the two model-root-dependent attribute paths (the Eagle
    vision model and the action head live under `_groot_model` for N1.5 and under
    `model` for N1.6) and supply `camera_keys()`. Everything else — installing
    the encoder + cross-attention captures, patching `forward_eagle`, and logging
    both overlays — is shared here.
    """

    def __init__(
        self,
        policy,
        *,
        vision_model,
        model_root,
        last_layer_only: bool,
        cross_attention: bool,
    ):
        self.policy = policy
        self._model_root = model_root
        self._last_layer_only = last_layer_only
        self._cross_enabled = cross_attention

        self._capture = VisionAttentionCapture(vision_model)
        self._cross: CrossAttentionCapture | None = None
        self._orig_forward_eagle = None
        # Vision-token column mask over the VL key sequence, captured per forward.
        self._vision_mask = None

    def camera_keys(self) -> list[str]:
        raise NotImplementedError

    def _image_token_index(self) -> int:
        """The token id Eagle replaces with vision embeddings (input_ids == this)."""
        eagle_model = self._model_root.backbone.eagle_model
        idx = getattr(eagle_model, "image_token_index", None)
        if idx is None:
            idx = eagle_model.config.image_token_index
        return idx

    def __enter__(self) -> "_EagleCrossAttention":
        self._capture.__enter__()
        n_cameras = len(self.camera_keys())
        backbone = self._model_root.backbone
        orig = backbone.forward_eagle
        self._orig_forward_eagle = orig
        capture = self._capture

        img_tok = None
        if self._cross_enabled:
            cross_blocks = find_cross_attention_blocks(
                self._model_root.action_head.model.transformer_blocks
            )
            self._cross = CrossAttentionCapture(cross_blocks)
            self._cross.__enter__()
            img_tok = self._image_token_index()

        def _patched_forward_eagle(vl_input):
            result = orig(vl_input)
            # Q/K shape here: (N_cameras, n_patches, embed_dim). snapshot_split
            # slices dim 0 into one _LayerCache per camera for the encoder path.
            capture.snapshot_split(n_cameras)
            if self._cross is not None:
                # Vision tokens are the columns of the VL key sequence where the
                # eagle input id is the image placeholder. Order is camera-major.
                input_ids = vl_input["eagle_input_ids"]
                self._vision_mask = (input_ids[0] == img_tok).detach().cpu()
            return result

        backbone.forward_eagle = _patched_forward_eagle
        return self

    def __exit__(self, *exc) -> None:
        if self._orig_forward_eagle is not None:
            self._model_root.backbone.forward_eagle = self._orig_forward_eagle
            self._orig_forward_eagle = None
        self._capture.__exit__(*exc)
        if self._cross is not None:
            self._cross.__exit__(*exc)
            self._cross = None

    def log_overlay(
        self,
        obs: dict,
        *,
        prefix: str = "attention",
        clip_percentile: float = 95.0,
        suppress_outliers: bool = False,
        gamma: float = 1.0,
        colormap: str = "hot",
    ) -> None:
        """Stream the encoder overlay and the action cross-attention overlay.

        No-op if no forward happened since the last call. Each signal is dropped
        independently if its token count doesn't match the camera count, rather
        than misaligning overlays.

        `suppress_outliers` winsorizes SigLIP attention-sink spikes (mainly helps
        the encoder view) and `gamma` sets the display contrast (>1 = punchier,
        background suppressed) — see `patch_heatmap_to_image`. `colormap` picks the
        palette ("hot", "blue-green", "viridis"). All apply to both overlays.
        """
        camera_keys = self.camera_keys()
        n = len(camera_keys)

<<<<<<< HEAD
        for cam_key, rollout in zip(camera_keys, rollouts, strict=True):
            image = obs.get(cam_key)
            if not isinstance(image, np.ndarray) or image.dtype != np.uint8:
                continue
            patch_heat = rollout_to_patch_heatmap(rollout, aspect_hw=image.shape[:2])
            heat = patch_heatmap_to_image(
                patch_heat,
                target_hw=image.shape[:2],
                clip_percentile=clip_percentile,
            )
            log_attention_overlay(f"{prefix}/{cam_key}", image, heat)


class GR00TN1d6Attention:
    """High-level: Isaac-GR00T Gr00tPolicy (N1.6) wrapper for rerun attention streaming.
=======
        # --- Encoder self-attention (always on) ---
        rollouts = self._capture.drain_rollouts(last_layer_only=self._last_layer_only)
        if rollouts and len(rollouts) == n:
            for cam_key, rollout in zip(camera_keys, rollouts, strict=True):
                image = obs.get(cam_key)
                if not isinstance(image, np.ndarray) or image.dtype != np.uint8:
                    continue
                patch_heat = rollout_to_patch_heatmap(rollout)
                heat = patch_heatmap_to_image(
                    patch_heat,
                    target_hw=image.shape[:2],
                    clip_percentile=clip_percentile,
                    suppress_outliers=suppress_outliers,
                    gamma=gamma,
                )
                log_attention_overlay(f"{prefix}/{cam_key}/encoder", image, heat, colormap=colormap)

        # --- Action-head cross-attention (the action-driving signal) ---
        importance = self._cross.drain() if self._cross is not None else None
        if importance is not None and self._vision_mask is not None:
            grids = vision_importance_to_grids(importance, self._vision_mask, n)
            if len(grids) == n:
                for cam_key, grid in zip(camera_keys, grids, strict=True):
                    image = obs.get(cam_key)
                    if not isinstance(image, np.ndarray) or image.dtype != np.uint8:
                        continue
                    heat = patch_heatmap_to_image(
                        grid,
                        target_hw=image.shape[:2],
                        clip_percentile=clip_percentile,
                        suppress_outliers=suppress_outliers,
                        gamma=gamma,
                    )
                    log_attention_overlay(f"{prefix}/{cam_key}/action", image, heat, colormap=colormap)


class GR00TAttention(_EagleCrossAttention):
    """High-level: lerobot GrootPolicy (N1.5) wrapper streaming both overlays to rerun.

    Usage:
        viz = GR00TAttention(policy)
        with viz:
            action = policy.select_action(batch)
            viz.log_overlay(obs)

    Pass `cross_attention=False` to stream only the encoder overlay.
    """

    def __init__(
        self,
        policy: "GrootPolicy",
        *,
        last_layer_only: bool = False,
        cross_attention: bool = True,
    ):
        super().__init__(
            policy,
            vision_model=policy._groot_model.backbone.eagle_model.vision_model,
            model_root=policy._groot_model,
            last_layer_only=last_layer_only,
            cross_attention=cross_attention,
        )

    def camera_keys(self) -> list[str]:
        """Bare camera names in the order the policy feeds them to the encoder."""
        prefix = "observation.images."
        return [
            k[len(prefix):]
            for k in self.policy.config.image_features
            if k.startswith(prefix)
        ]


class GR00TN1d6Attention(_EagleCrossAttention):
    """High-level: Isaac-GR00T Gr00tPolicy (N1.6) wrapper streaming both overlays.
>>>>>>> 627abadcd86170571a3aa6f73d899ea148dd5a14

    Use this for checkpoints with `"model_type": "Gr00tN1d6"` loaded via:

        from gr00t.policy.gr00t_policy import Gr00tPolicy
        policy = Gr00tPolicy(
            model_path="nvidia/GR00T-N1.6-3B",
            embodiment_tag="new_embodiment",
            device="cuda",
        )
        viz = GR00TN1d6Attention(policy, camera_keys=["ego", "external"])
        with viz:
            action = policy.get_action(obs)
            viz.log_overlay(obs)

<<<<<<< HEAD
    camera_keys must match the bare names used in your obs dict
    (e.g. "ego", "external" — without the "observation.images." prefix).
    Prefer deriving this from the checkpoint itself
    (`policy.modality_configs["video"].modality_keys`) rather than typing it
    by hand — checkpoints disagree on both the names and the order, and a
    mismatched list here silently swaps which camera's heatmap lands on
    which image.

    # Backbone attribute path (verified against Isaac-GR00T commit
    # ead52833afbbf4243f8cd5e7664f48a94de03b19, the ref pinned in this repo's
    # docker/real/Dockerfile.blackwell)
    #
    # The Isaac-GR00T `Gr00tPolicy` stores the loaded model at `policy.model`
    # (not `policy._groot_model` as in lerobot's wrapper). Its `EagleBackbone`
    # has no `eagle_model` attribute and no `forward_eagle` method — those
    # belong to an older Eagle-2 backbone used by lerobot's GrootPolicy
    # (N1.5), not this one. For this pinned commit the actual structure is:
    #
    #     policy.model.backbone.model        Eagle3_VLForConditionalGeneration
    #     policy.model.backbone.model.vision_model   Siglip2VisionModel
    #     policy.model.backbone.forward(...)  the only forward method — runs
    #                                          the combined vision+language
    #                                          pass in one call
    #
    # q_proj/k_proj hooks are installed directly on vision_model's attention
    # submodules, so they fire regardless of which higher-level method calls
    # into the vision encoder -- only the attribute path to vision_model and
    # the method we patch (forward, not forward_eagle) needed to change.
=======
    camera_keys must match the bare names used in your obs dict (e.g. "ego",
    "external" — without the "observation.images." prefix).

    The Isaac-GR00T `Gr00tPolicy` stores the loaded model at `policy.model`
    (not `policy._groot_model`). Everything else is identical to N1.5.
>>>>>>> 627abadcd86170571a3aa6f73d899ea148dd5a14
    """

    def __init__(
        self,
        policy,
        *,
        camera_keys: list[str],
        last_layer_only: bool = False,
<<<<<<< HEAD
    ):
        self.policy = policy
        self._camera_keys = camera_keys
        self._last_layer_only = last_layer_only

        vision_model = policy.model.backbone.model.vision_model
        self._capture = VisionAttentionCapture(vision_model)
        self._orig_forward = None

    def camera_keys(self) -> list[str]:
        return self._camera_keys

    def __enter__(self) -> GR00TN1d6Attention:
        self._capture.__enter__()

        # NOTE: unlike lerobot's GrootPolicy (N1.5), Eagle3_VL's vision_model
        # is NOT called once with all cameras batched into one
        # (N_cameras, C, H, W) pixel_values tensor -- verified empirically
        # (q/k hooks fire with batch dim 1, once per camera, sequentially,
        # inside the single combined backbone.forward() call). So we hook
        # vision_model.forward directly and snapshot once per call (like
        # SmolVLAAttention does for embed_image), not backbone.forward +
        # snapshot_split -- snapshot_split slices a batch dim that's always
        # 1 here, silently producing empty tensors for every camera past
        # the first.
        vision_model = self.policy.model.backbone.model.vision_model
        orig = vision_model.forward
        self._orig_forward = orig
        capture = self._capture

        def _patched_forward(*args, **kwargs):
            result = orig(*args, **kwargs)
            capture.snapshot()
            return result

        vision_model.forward = _patched_forward
        return self

    def __exit__(self, *exc) -> None:
        if self._orig_forward is not None:
            self.policy.model.backbone.model.vision_model.forward = self._orig_forward
            self._orig_forward = None
        self._capture.__exit__(*exc)

    def log_overlay(
        self,
        obs: dict,
        *,
        prefix: str = "attention",
        clip_percentile: float = 95.0,
    ) -> None:
        """Compute rollouts from pending snapshots and stream to rerun.

        No-op if no forward happened since the last call.

        Siglip2's NaFlex-style processing concatenates ALL cameras' patches
        into a single packed sequence for one joint self-attention forward
        (verified empirically: vision_model.forward receives pixel_values as
        a list of per-camera tensors, but q/k end up batch-size-1 with a
        combined sequence length -- e.g. 648 = 2 cameras x 324 patches each,
        NOT one call per camera). So `drain_rollouts()` may return a single
        rollout covering every camera's patches concatenated, rather than
        one rollout per camera. We handle this generically: flatten
        whatever rollouts came back into one combined per-patch importance
        vector, then split it evenly across cameras -- this is a no-op split
        (and gives identical results) in the N-separate-rollouts case too,
        since all cameras share the same patch count.
        """
        rollouts = self._capture.drain_rollouts(last_layer_only=self._last_layer_only)
        if not rollouts:
            return

        n_cameras = len(self._camera_keys)
        importances = []
        for rollout in rollouts:
            if rollout.ndim == 3:
                rollout = rollout[0]
            importances.append(rollout.mean(dim=0))
        combined = torch.cat(importances, dim=0)

        if combined.numel() % n_cameras != 0:
            return
        per_camera = combined.numel() // n_cameras

        for i, cam_key in enumerate(self._camera_keys):
            image = obs.get(cam_key)
            if not isinstance(image, np.ndarray) or image.dtype != np.uint8:
                continue
            chunk = combined[i * per_camera : (i + 1) * per_camera]
            h_p, w_p = _best_patch_grid(per_camera, aspect_hw=image.shape[:2])
            patch_heat = chunk.view(h_p, w_p)
            heat = patch_heatmap_to_image(
                patch_heat,
                target_hw=image.shape[:2],
                clip_percentile=clip_percentile,
            )
            log_attention_overlay(f"{prefix}/{cam_key}", image, heat)


class GR00TN1d6ActionAttention:
    """Visualizes what the DIFFUSION ACTION HEAD cross-attends to in each
    camera image -- NOT what the vision encoder finds internally salient
    (that's what GR00TN1d6Attention shows). This is the causally-closer
    signal: it's the same attention the action-generating transformer
    actually uses when it decides what to do next.

    # Why this is a different (and arguably more accurate) signal

    GR00TN1d6Attention hooks Siglip2VisionModel's self-attention -- this
    tells you where the vision encoder concentrates its own internal
    representation. It does NOT tell you whether the action head actually
    *used* that region when producing the action; SmolVLAAttention's module
    docstring calls this out explicitly as "a proxy", and the same caveat
    applies here.

    Gr00tN1d6's actual action generator is a flow-matching diffusion
    transformer, `AlternateVLDiT` (gr00t/model/modules/dit.py). Verified
    against Isaac-GR00T commit ead52833afbbf4243f8cd5e7664f48a94de03b19:

        policy.model.action_head.model                     AlternateVLDiT
        policy.model.action_head.model.transformer_blocks   32 blocks (this ckpt)
        block.attn1                                         diffusers Attention
                                                              (to_q, to_k, to_v, to_out)

    Blocks alternate self-attention (odd idx) and cross-attention (even
    idx). Cross-attention blocks alternate further, attending to text
    tokens or image tokens depending on
    `idx % (2 * attend_text_every_n_blocks)`: text tokens when 0, image
    tokens otherwise. With the default attend_text_every_n_blocks=2 and 32
    layers, the image-attending blocks are idx in {2, 6, 10, 14, 18, 22,
    26, 30}.

    In those blocks, `attn1`'s query is the concatenated state+action token
    sequence (`sa_embs` in Gr00tN1d6ActionHead.get_action_with_features) and
    its key/value is `backbone_features` (the Eagle backbone's vision+
    language output), masked to only the image-token columns via
    `image_attention_mask`. This is quite literally "how much does each
    image patch influence the tokens that get decoded into the action" --
    the thing GR00TN1d6Attention can only proxy for.

    `get_action` runs the DiT once per flow-matching denoising step
    (`num_inference_timesteps`, commonly small, e.g. 4-10). `encoder_hidden_states`
    (the backbone features being attended to) is fixed for the whole loop --
    only the query (the action being iteratively refined) changes. Since
    to_q/to_k are plain forward hooks (no explicit snapshot call needed),
    the default behavior here is to just let each denoising step's hook
    overwrite the last -- so by the time get_action returns, the cache
    holds attention from the FINAL, most-refined denoising step only.

    # Requirements / caveats

    - Image tokens must form one contiguous run per camera inside the
      flattened multimodal sequence, in `camera_keys` order. Verified from
      the Eagle processor (processing_eagle3_vl.py): each image's patches
      are inserted as one contiguous `image_token * n_patches` block per
      placeholder, so this holds as long as camera_keys matches the order
      images were fed to the processor (use
      `policy.modality_configs["video"].modality_keys`, same rule as
      GR00TN1d6Attention).
    - Per-camera image-token count is derived at runtime as
      `total_image_tokens // n_cameras` -- NOT hardcoded. Don't assume it
      equals the vision encoder's raw patch count (e.g. 648 for 640x480 on
      this backbone); Eagle3_VL compresses that down before cross-attention
      (81 per camera, empirically, for the same 640x480 input) and that
      compression ratio isn't something to hardcode either.
    - This is new and has NOT been validated against a live production
      server -- test standalone before wiring into a running deployment.

    Usage:
        viz = GR00TN1d6ActionAttention(policy, camera_keys=[...])
        with viz:
            action = policy.get_action(obs)
            viz.log_overlay(obs)
    """

    def __init__(
        self,
        policy,
        *,
        camera_keys: list[str],
    ):
        self.policy = policy
        self._camera_keys = camera_keys

        dit = policy.model.action_head.model
        n_text_gap = dit.attend_text_every_n_blocks
        self._image_layer_idxs = [
            idx
            for idx in range(len(dit.transformer_blocks))
            if idx % 2 == 0 and idx % (2 * n_text_gap) != 0
        ]
        if not self._image_layer_idxs:
            raise ValueError(
                "No image-attending cross-attention blocks found -- check "
                "interleave_self_attention/attend_text_every_n_blocks on this checkpoint."
            )

        self._qk_cache: dict[int, dict[str, torch.Tensor]] = {}
        self._handles: list = []
        self._orig_get_action_with_features = None
        self._image_mask: torch.Tensor | None = None

    def _make_hook(self, idx: int, which: str):
        def _hook(_mod, _inp, out: torch.Tensor):
            self._qk_cache.setdefault(idx, {})[which] = out.detach()

        return _hook

    def __enter__(self) -> GR00TN1d6ActionAttention:
        dit = self.policy.model.action_head.model
        for idx in self._image_layer_idxs:
            attn = dit.transformer_blocks[idx].attn1
            self._handles.append(attn.to_q.register_forward_hook(self._make_hook(idx, "q")))
            self._handles.append(attn.to_k.register_forward_hook(self._make_hook(idx, "k")))

        # Capture backbone_output.image_mask -- needed to know which key
        # columns are image tokens vs. text. Not otherwise exposed on
        # get_action()'s return value.
        action_head = self.policy.model.action_head
        orig = action_head.get_action_with_features
        self._orig_get_action_with_features = orig

        def _patched(backbone_features, state_features, embodiment_id, backbone_output):
            self._image_mask = backbone_output.image_mask.detach()
            return orig(backbone_features, state_features, embodiment_id, backbone_output)

        action_head.get_action_with_features = _patched
        return self

    def __exit__(self, *exc) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
        if self._orig_get_action_with_features is not None:
            self.policy.model.action_head.get_action_with_features = (
                self._orig_get_action_with_features
            )
            self._orig_get_action_with_features = None

    def _layer_cross_attn(self, idx: int) -> torch.Tensor | None:
        """softmax(Q @ K^T / sqrt(d)) for one cached cross-attn layer, restricted
        to image-token key columns. Returns (T_query, n_image_tokens_total) or None.
        """
        cache = self._qk_cache.get(idx)
        if cache is None or "q" not in cache or "k" not in cache or self._image_mask is None:
            return None

        attn = self.policy.model.action_head.model.transformer_blocks[idx].attn1
        heads = attn.heads
        q = cache["q"][0]  # (T_query, inner_dim) -- batch size 1
        k = cache["k"][0]  # (T_key, inner_dim)
        head_dim = q.shape[-1] // heads

        q = q.view(-1, heads, head_dim).transpose(0, 1)  # (heads, T_query, head_dim)
        k = k.view(-1, heads, head_dim).transpose(0, 1)  # (heads, T_key, head_dim)

        image_cols = self._image_mask[0].nonzero(as_tuple=True)[0]
        k = k[:, image_cols, :]  # (heads, n_image_tokens_total, head_dim)

        scale = head_dim**-0.5
        logits = torch.matmul(q.float(), k.float().transpose(-1, -2)) * scale
        probs = F.softmax(logits, dim=-1)  # (heads, T_query, n_image_tokens_total)
        return probs.mean(dim=0)  # head-mean -> (T_query, n_image_tokens_total)

    def log_overlay(
        self,
        obs: dict,
        *,
        prefix: str = "action_attention",
        clip_percentile: float = 95.0,
    ) -> None:
        """Compute per-camera action-cross-attention heatmaps and stream to rerun.

        No-op if no forward happened since the last call (or image_mask
        capture failed for some reason).
        """
        if self._image_mask is None:
            return

        per_layer = [self._layer_cross_attn(idx) for idx in self._image_layer_idxs]
        per_layer = [p for p in per_layer if p is not None]
        if not per_layer:
            return

        # Average over the (few) image-attending layers, then over query
        # tokens (state+action rows) -- "how much does every image patch
        # matter, averaged across the tokens that become the action."
        combined = torch.stack(per_layer, dim=0).mean(dim=0)  # (T_query, n_image_tokens_total)
        importance = combined.mean(dim=0)  # (n_image_tokens_total,)

        n_cameras = len(self._camera_keys)
        if importance.numel() % n_cameras != 0:
            # Cameras don't all contribute the same number of image tokens
            # (e.g. mixed resolutions) -- bail rather than silently
            # misattribute cameras. Equal per-camera counts is the normal
            # case since all cameras get resized to the same NaFlex canvas.
            self._qk_cache.clear()
            self._image_mask = None
            return
        patches_per_camera = importance.numel() // n_cameras

        self._qk_cache.clear()
        self._image_mask = None

        for i, cam_key in enumerate(self._camera_keys):
            image = obs.get(cam_key)
            if not isinstance(image, np.ndarray) or image.dtype != np.uint8:
                continue
            cam_importance = importance[i * patches_per_camera : (i + 1) * patches_per_camera]
            h_p, w_p = _best_patch_grid(patches_per_camera, aspect_hw=image.shape[:2])
            patch_heat = cam_importance.view(h_p, w_p)
            heat = patch_heatmap_to_image(
                patch_heat,
                target_hw=image.shape[:2],
                clip_percentile=clip_percentile,
            )
            log_attention_overlay(f"{prefix}/{cam_key}", image, heat)
=======
        cross_attention: bool = True,
    ):
        super().__init__(
            policy,
            vision_model=policy.model.backbone.eagle_model.vision_model,
            model_root=policy.model,
            last_layer_only=last_layer_only,
            cross_attention=cross_attention,
        )
        self._camera_keys = camera_keys

    def camera_keys(self) -> list[str]:
        return self._camera_keys
>>>>>>> 627abadcd86170571a3aa6f73d899ea148dd5a14
