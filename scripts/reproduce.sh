#!/usr/bin/env bash
# Reproduce every table and figure of the ENEE439N report, in order.
#
# Each step writes <ROOT>/<step>/<timestamp>/; this script passes the folder a
# step just created to the steps that read it, so no paths need editing.
# See docs/ENEE439N.md for what each step measures and the expected numbers.
#
# Usage (from the repo root, with the conda env active):
#   bash scripts/reproduce.sh                      # full run, ~1 h on a DGX Spark (GB10)
#   QUICK=1 bash scripts/reproduce.sh              # a few items per step (~6 min), checks the wiring only
#   ROOT=/tmp/repro bash scripts/reproduce.sh      # write somewhere other than outputs/
#   OOD_IMAGE=path/IMG_9421.HEIC bash scripts/reproduce.sh   # also run the photo demo (step 10)
#
# Seeds are fixed inside each script (RefCOCO sampling 0 = dev, 1 = held-out;
# perturbations 1000 + item index; bootstrap 0) and logged in its run_config.json.
set -euo pipefail

ROOT=${ROOT:-outputs}
QUICK=${QUICK:-0}
COCO_ANN=${COCO_ANN:-$HOME/.cache/lav_coco/annotations/instances_train2014.json}

# QUICK mode: tiny item counts. Numbers are meaningless; it only proves the chain runs.
if [[ $QUICK == 1 ]]; then
  REFCOCO_N=(--per-split 5 --dev 2); LIMIT=(--limit 3); ABLATION_N=(--ablation-n 3)
else
  REFCOCO_N=(); LIMIT=(); ABLATION_N=()
fi

step() { echo; echo "=== [$(date +%H:%M:%S)] $*"; }
# Newest run folder under <ROOT>/<step> (the one the previous command just wrote).
newest() { ls -td "$ROOT/$1"/*/ | head -1 | sed 's:/*$::'; }

step "0  COCO 2014 annotations (needed by steps 6 and 8)"
if [[ ! -f $COCO_ANN ]]; then
  dir=$(dirname "$(dirname "$COCO_ANN")")
  mkdir -p "$dir"
  wget -c -O "$dir/annotations_trainval2014.zip" http://images.cocodataset.org/annotations/annotations_trainval2014.zip
  unzip -o "$dir/annotations_trainval2014.zip" annotations/instances_train2014.json -d "$dir"
fi
echo "using $COCO_ANN"

step "1  RefCOCO dev sample (seed 0)"
python examples/eval_refcoco.py --seed 0 "${REFCOCO_N[@]}" --out "$ROOT/refcoco"
DEV=$(newest refcoco)

step "2  RefCOCO held-out sample (seed 1, no overlap with dev)"
python examples/eval_refcoco.py --seed 1 "${REFCOCO_N[@]}" --exclude-csv "$DEV/per_item.csv" --out "$ROOT/refcoco"
TEST=$(newest refcoco)

step "3  Validation suite V0-V4"
python examples/validate_attention.py --heldout-csv "$TEST/per_item.csv" --out "$ROOT/validation"
VAL=$(newest validation)

step "4  Select D* on dev data only"
python examples/select_dstar.py --dev-csv "$DEV/per_item.csv" "${LIMIT[@]}" --out "$ROOT/dev_selection"

step "5  V1/V2 rerun with D* (written into the validation folder)"
python examples/validate_attention.py --dstar-addendum "$VAL"

step "6  Noise / blur / occlusion sweep (Part A) and clutter split (Part B)"
python examples/eval_noise.py --heldout-csv "$TEST/per_item.csv" --coco-ann "$COCO_ANN" "${LIMIT[@]}" --out "$ROOT/noise_1"
NOISE=$(newest noise_1)

step "7  9-region verbal intervention (Part C)"
python examples/eval_verbal.py --heldout-csv "$TEST/per_item.csv" "${LIMIT[@]}" --out "$ROOT/intervention_1"
VERB=$(newest intervention_1)

step "8  Follow-up re-scoring, prompt ablations, trend test"
python examples/followup_analysis.py --intervention "$VERB/per_item.csv" --noise "$NOISE/per_item.csv" \
  --partb "$NOISE/part_b_per_item.csv" --heldout-csv "$TEST/per_item.csv" --coco-ann "$COCO_ANN" \
  "${ABLATION_N[@]}" --out "$ROOT/followup_1"

step "9  Binary left/right intervention (all held-out items x 6 conditions)"
python examples/eval_binary.py --heldout-csv "$TEST/per_item.csv" --noise-csv "$NOISE/per_item.csv" \
  "${LIMIT[@]}" --out "$ROOT/binary_1"

if [[ -n ${OOD_IMAGE:-} ]]; then
  step "10 Out-of-distribution photo demo"
  python examples/demo_ood.py --image "$OOD_IMAGE" --out "$ROOT/ood_demo"
else
  step "10 skipped (set OOD_IMAGE=path/to/IMG_9421.HEIC to run the photo demo)"
fi

echo
echo "done. dev=$DEV test=$TEST validation=$VAL noise=$NOISE verbal=$VERB"
