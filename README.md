# lerobot_attention_visualizer

## ENEE439N final project

The course project (prompt-to-image attention in SmolVLM2-500M, the SmolVLA
backbone, evaluated on RefCOCO with validation, noise, and verbal-vs-attention
interventions) lives on this branch. Install steps, a live phone-camera demo
(`examples/live_demo.py`), a one-image command-line quick start
(`examples/attend_image.py`), a one-command reproduction of every report table
and figure (`scripts/reproduce.sh`), and expected runtimes are in
**[docs/ENEE439N.md](docs/ENEE439N.md)**.

```bash
pip install -e ".[eval]"
python examples/live_demo.py          # open the printed URL on your phone
bash scripts/reproduce.sh             # rerun every experiment in the report
```

Policy interoperability in the palm of your hand. The intent of `lerobot_attention_visualizer` is to provide users with gradient heatmaps during inference of SmolVLM runs. These heatmaps directly correlate final attention between the text prompt and the image at hand to provide more ifnormation inside the black box of vision language models (VLMs) to better evaluate the extent of how well a policy is being deployed.

Attention is overlayed onto the image during inference and can be done in real time deployment of VLMs to more factually debug these policy deployments.


**SmolVLM**: Attention rollout across SigLIP ViT layers, replayed from a
recorded dataset (no hardware required).

**SmolVLM prompt→image attention** on a static image (`examples/visualize_smolvlm_image.py`):

```python
viz = SmolVLMAttention()                       # SmolVLM2-500M, eager attention
viz.run(image, "Where is the red square?")     # image: HWC uint8 RGB
viz.log_overlay(image)                         # mean 8x8 heatmap -> rerun
viz.log_overlay(image, prefix="attention/red", token=3)  # one prompt word
```

TODO: When finished, we need to add our demo rollout



## Install

### Prerequisites
- **Python ≥ 3.12** 
- **lerobot v0.5.1+**. 

We'll use `conda` to manage our dependencies in the project.

```bash
conda create -n lav python=3.12 -y
conda activate lav
```

### PyPI

The quickest route — no git clone required

```bash
pip install 'lerobot-attention-visualizer[smolvla]'     # + SmolVLA
```

Both routes below install the same extras. Pick the ones matching the
policies you intend to visualize, plus any robot/camera extras for real
hardware:

| Use case               | Extra              |
| ---------------------- | ------------------ |
| SmolVLA                | `smolvla`          |



## Layout

```
src/lerobot_attention_visualizer/
├── visualizer/         # shared heatmap math + rerun streams
└── policies/           # per-policy adapters (smolvla, pi0, act)

examples/
├── visualize_smolvla_dataset.py  # SmolVLA offline replay from LeRobotDataset

docs/                   # tutorials (custom policies, etc.)
docs/resources/         # demo videos and screenshots
```
