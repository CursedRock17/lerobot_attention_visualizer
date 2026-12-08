# ENEE439N final project: prompt-to-image attention in SmolVLM

How to install the code, run it on your own image, and reproduce every table
and figure in the report. Everything was run on an NVIDIA DGX Spark (GB10,
aarch64, CUDA 13) in the conda env `lav`.

Model: `HuggingFaceTB/SmolVLM2-500M-Video-Instruct` (the backbone of SmolVLA),
eager attention, no image splitting (one 512x512 view = 64 image tokens on an
8x8 grid), maps from `src/lerobot_attention_visualizer/eval/maps.py`
(A = all prompt tokens, all layers; C = phrase tokens, layers 8-23;
D = C / generic-prompt map; D* = C/sum(C) - G/sum(G), chosen on dev data).

## 1. Install

```bash
conda create -n lav python=3.12 -y      # pyproject requires >=3.12; our tested env was 3.11.15
conda activate lav
pip install -e ".[eval,dev]"   # [eval] pins the versions the report was produced with
```

Tested versions: torch 2.10.0+cu130, torchvision 0.25.0+cu130, transformers
4.57.6, datasets 4.8.5, huggingface-hub 0.35.3, numpy 2.2.6, pillow 13.0.0,
pillow-heif 1.9.0, matplotlib 3.11.2, rerun-sdk 0.26.2, pytest 9.2.0. scipy is
not needed (all statistics are implemented in `eval/grounding.py`).

GPU torch on GB10 / CUDA 13:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
```

The "sm_121 not in supported list" warning on GB10 is harmless. If you get
`CUBLAS_STATUS_NOT_INITIALIZED`, a system CUDA in `LD_LIBRARY_PATH` is
shadowing torch's bundled cuBLAS: remove `/usr/local/cuda/lib64` from
`LD_LIBRARY_PATH` inside the env (we do this with a conda `activate.d` hook).

Model and data download: the first run downloads the model (~1 GB) from the
Hugging Face Hub to `~/.cache/huggingface`; no login is needed. RefCOCO /
RefCOCO+ come from the Hub datasets `lmms-lab-encoder/RefCOCO` and
`lmms-lab-encoder/RefCOCOplus` (val split), also downloaded on first use.

Unit tests (no model, a few seconds):

```bash
pytest tests -q -m "not slow"
```

## 2. Live demo: phone photo + prompt

```bash
python examples/live_demo.py            # prints http://<this machine's IP>:8000
```

Open the printed address on a phone (or laptop) on the same network, tap
**Take / choose photo**, type an object ("Monster Energy Can"), and press
**Where is it?**. The page shows the original next to maps A, D and D* with
the peak cell boxed, the image half each map points to, and the model's own
answer to "Is the &lt;object&gt; on the left or right side of the image?", which
is the report's main contrast, live. A query takes 0.3-2 s once the model has
loaded. Every query is saved (photo, overlay, result.json) under
`outputs/live_demo/<timestamp>/`.

- Phone: the photo button opens the camera directly; plain `http` is fine.
- Laptop webcam: browsers only allow the webcam on a secure page, so tunnel
  in and open `http://localhost:8000`: `ssh -L 8000:localhost:8000 <gb10>`,
  then **Use webcam** / **Snap**.
- Different port: `--port 8080`. Nothing to install beyond section 1.

## 3. Quick start: one image from the command line

```bash
python examples/attend_image.py --image photo.jpg --phrase "white water bottle" --ask
```

Accepts jpg / png / HEIC (EXIF rotation applied). Prints the peak cell
(row, col; row 0 = top) of A, D and D* and which image half it is in, and with
`--ask` the model's verbal left/right answer. Writes `overlay.png`
(original + A + D + D*, peak cell boxed) and `result.json` to
`outputs/attend_image/<timestamp>/` (or `--out`). About 15 s on GB10 including
model load.

## 4. Reproduce the report

One command runs every step in order and wires each run's output folder into
the steps that read it:

```bash
bash scripts/reproduce.sh                                   # full run, ~1 h on GB10
QUICK=1 bash scripts/reproduce.sh                           # 3-5 items per step, checks the chain (~6 min)
OOD_IMAGE=IMG_9421.HEIC bash scripts/reproduce.sh           # also the photo demo
```

It downloads the COCO annotations if they are missing and writes to
`outputs/<step>/<timestamp>/` (`ROOT=...` to change; outputs are git-ignored).

The individual steps are below. Each script writes to
`outputs/<name>/<timestamp>/`; inputs from earlier runs are **required
arguments** (shown as `<...>`, the timestamped folder that step created).

| # | command | runtime (GB10) | output |
|---|---|---|---|
| 1 | `python examples/eval_refcoco.py --seed 0` | ~2 min | `outputs/refcoco/<DEV>/` (dev set, 500 items) |
| 2 | `python examples/eval_refcoco.py --seed 1 --exclude-csv outputs/refcoco/<DEV>/per_item.csv` | ~2 min | `outputs/refcoco/<TEST>/` (held-out set, 500 items, no overlap with dev) |
| 3 | `python examples/validate_attention.py --heldout-csv outputs/refcoco/<TEST>/per_item.csv` | ~3 min | `outputs/validation/<VAL>/` (V0-V4) |
| 4 | `python examples/select_dstar.py --dev-csv outputs/refcoco/<DEV>/per_item.csv` | ~2 min | `outputs/dev_selection/<SEL>/` (picks D*; dev data only) |
| 5 | `python examples/validate_attention.py --dstar-addendum outputs/validation/<VAL>` | ~1 min | V1/V2 rows for D* in `<VAL>/addendum_dstar/` |
| 6 | COCO annotations, then `python examples/eval_noise.py --heldout-csv outputs/refcoco/<TEST>/per_item.csv` | ~15-20 min | `outputs/noise_1/<NOISE>/` (Part A noise/blur/occlusion, Part B clutter) |
| 7 | `python examples/eval_verbal.py --heldout-csv outputs/refcoco/<TEST>/per_item.csv` | ~10 min | `outputs/intervention_1/<VERB>/` (9-region verbal vs readout, failure sheets) |
| 8 | `python examples/followup_analysis.py --intervention outputs/intervention_1/<VERB>/per_item.csv --noise outputs/noise_1/<NOISE>/per_item.csv --partb outputs/noise_1/<NOISE>/part_b_per_item.csv --heldout-csv outputs/refcoco/<TEST>/per_item.csv` | ~2 min | `outputs/followup_1/<ts>/` |
| 9 | `python examples/eval_binary.py --heldout-csv outputs/refcoco/<TEST>/per_item.csv --noise-csv outputs/noise_1/<NOISE>/per_item.csv` | ~23 min | `outputs/binary_1/<ts>/` |
| 10 | `python examples/demo_ood.py --image IMG_9421.HEIC` | ~30 s | `outputs/ood_demo/<ts>/` |

COCO annotations for step 6 (Part B) and step 8 (the default path both scripts use):

```bash
mkdir -p ~/.cache/lav_coco && cd ~/.cache/lav_coco
wget http://images.cocodataset.org/annotations/annotations_trainval2014.zip
unzip annotations_trainval2014.zip      # -> annotations/instances_train2014.json
cd -
```

(or pass `--coco-ann /path/to/instances_train2014.json`).

Notes:
- Seeds are fixed in each script and logged in its `run_config.json` /
  `summary.json` (RefCOCO sampling seed 0 = dev, 1 = held-out; perturbation
  seed 1000 + item index; bootstrap seed 0, 2000 resamples).
- `select_dstar.py`, `eval_noise.py`, `eval_verbal.py` and `eval_binary.py` take
  `--limit N`, and `eval_refcoco.py` takes `--per-split N`, for a quick smoke run.
- `eval_binary.py` recomputes the maps and checks their peaks against the
  noise run given by `--noise-csv` (we got 0 mismatches out of 9000).
- `demo_ood.py` uses hand-drawn object boxes for IMG_9421 (in the script);
  for other photos use `attend_image.py`.

## 5. Report tables and figures

Drive folders are under `ENEE439n/Final/`.

| report item | script | output file(s) | Drive folder |
|---|---|---|---|
| RefCOCO pointing / energy, dev set (seed 0) | `eval_refcoco.py --seed 0` | `summary.json`, `per_item.csv`, contact sheets | `ref_coco_results_1` |
| RefCOCO held-out results (seed 1): A, B, C, D, center, random | `eval_refcoco.py --seed 1 --exclude-csv` | `summary.json`, `per_item.csv` | `ref_coco_results_2_heldout` |
| Validation V0-V4 (mapping, synthetic grid, two objects, flip, randomization) | `validate_attention.py` | `summary.md`, `figures/` | `validation_1` |
| D* rows in V1/V2 | `validate_attention.py --dstar-addendum` | `addendum_dstar/` | `validation_1` |
| D* selection on dev data | `select_dstar.py` | `selection.md`, `selection.json` | `dev_selection` |
| Noise / blur / occlusion sweep (Part A) and figure | `eval_noise.py` | `summary.md`, `figures/` | `noise_1` |
| Clutter split by same-category count (Part B) | `eval_noise.py` | `summary.md`, `part_b_per_item.csv` | `noise_1` |
| 9-region verbal intervention (Part C), failure sheets | `eval_verbal.py` | `summary.md`, `failure_cases/` | `intervention_1` |
| Box-intersect re-scoring, prompt ablations, trend test, occlusion split, 2 figures | `followup_analysis.py` | `summary.md`, `figures/` | `followup_1` |
| Binary left/right, 500 items x 6 conditions, both phrasings; `fig_binary_accuracy` | `eval_binary.py` | `summary.md`, `figures/fig_binary_accuracy.{png,pdf}` | `binary_1` |
| Out-of-distribution photo demo (Monster / Sprite / water bottle) | `demo_ood.py` | `sheets/`, `figures/*_3panel.png`, `summary.md` | `ood_demo` |
| Single-image example (white water bottle, IMG_9420) | `visualize_smolvlm_image.py` | overlays | `results` |
