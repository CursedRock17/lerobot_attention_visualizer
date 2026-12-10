from importlib.metadata import PackageNotFoundError, version

from .policies.smolvlm_new import SmolVLMAttention
from .visualizer.overlay import (
    log_attention_overlay,
    patch_heatmap_to_image,
    rollout_to_patch_heatmap,
)

try:
    __version__ = version("lerobot-attention-visualizer")
except PackageNotFoundError:
    # Running from a source checkout without an installed dist (e.g. CI tests).
    __version__ = "0.0.0+unknown"

__all__ = [
    "SmolVLMAttention",
    "__version__",
    "log_attention_overlay",
    "patch_heatmap_to_image",
    "rollout_to_patch_heatmap",
]
