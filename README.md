# lerobot_attention_visualizer

lerobot_attention_visualizer shows where SmolVLM2-500M looks in an image while it reads your prompt. It runs the model once, captures the attention from each prompt word to the image, and overlays it on the image as a heatmap. Vision-language models like SmolVLM are the backbone of robot policies such as SmolVLA, so seeing what the model attends to is a direct way to check whether it grounds a prompt in the right part of the scene.

![SmolVLM prompt-to-image attention](docs/resources/smolvlm_attention.png)

SmolVLM runs with eager attention and no image splitting, so every image becomes one 512x512 view of 64 tokens on an 8x8 grid. A heatmap is the decoder's raw attention from prompt tokens to those 64 image tokens, and you can pick the layer and the prompt word it comes from. Middle layers (8-23) localize best, while layer 0 and the last image token act as attention sinks that swamp a plain average.

## Installation

### Prerequisites

- **Python ≥ 3.12**
- **An NVIDIA GPU** is recommended; CPU works but is slower.
- About 1 GB of disk for the model, downloaded from the Hugging Face Hub on first use (no login needed).

### Full Install

**From source with conda (recommended)**

```bash
git clone https://github.com/CursedRock17/lerobot_attention_visualizer.git
cd lerobot_attention_visualizer
conda create -n lav python=3.12 -y
conda activate lav
pip install -e ".[eval]"        # add ,dev for pytest
```

**From source with uv**

```bash
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -e ".[eval]"
```

## Getting Started

The simplest example takes one photo and a phrase, then saves the overlay and prints where the model looked:

```bash
python examples/attend_image.py --image photo.jpg --phrase "white water bottle"
```

To use the API directly:

```python
import numpy as np
import rerun as rr
from PIL import Image

from lerobot_attention_visualizer import SmolVLMAttention

image = np.array(Image.open("photo.jpg").convert("RGB"))  # HWC uint8 RGB

viz = SmolVLMAttention()                       # SmolVLM2-500M, eager attention
viz.run(image, "Where is the water bottle?")   # one forward pass
print(viz.tokens())                            # prompt tokens, by index
heat = viz.heatmap(layer=14, token=-1)         # (8, 8) map for one layer, one word

rr.init("smolvlm_attention", spawn=True)
viz.log_overlay(image, layer=14)               # image / heatmap / overlay -> rerun
```

- **More Examples:** [examples/](examples/) has a live phone-camera demo, the rerun example above, and every experiment from the ENEE439N report; [docs/ENEE439N.md](docs/ENEE439N.md) explains how to run and reproduce them.
- **Using in your Project:** the `SmolVLMAttention` docstrings in [policies/smolvlm.py](src/lerobot_attention_visualizer/policies/smolvlm.py) cover every option (layer, token, rollout) and what the values mean.

## Repository Layout

```
src/lerobot_attention_visualizer/
├── policies/smolvlm.py   # SmolVLMAttention: run the model, read the heatmaps
├── visualizer/overlay.py # 8x8 grid -> image-sized heatmap -> rerun streams
└── eval/                 # ENEE439N maps (A, C, D, D*), metrics, perturbations

examples/
├── attend_image.py               # one image + phrase -> overlay.png
├── live_demo.py                  # phone/browser demo
├── visualize_smolvlm_image.py    # one image -> rerun, per word and per layer
└── eval_*.py, validate_*.py, ... # ENEE439N report experiments

scripts/reproduce.sh      # runs every report experiment in order
tests/                    # fast unit tests; `-m slow` runs the real model
docs/ENEE439N.md          # install details, demos, reproduction guide
docs/resources/           # images used in this README
```
