"""Follow-up analysis: mostly re-scoring of existing runs (no change to maps, D*, or the test set).

Inputs (read only; report run in brackets):
  --intervention  eval_verbal.py per_item.csv        Part C verbal + readouts  [intervention_1/20261207_021027]
  --noise         eval_noise.py per_item.csv         Part A pointing hits      [noise_1/20261207_015424]
  --partb         eval_noise.py part_b_per_item.csv  Part B same-category bins [noise_1/20261207_015424]
  --heldout-csv   eval_refcoco.py per_item.csv       seed-1 held-out items     [refcoco/20261207_011918]
  --coco-ann      COCO 2014 instances_train2014.json same-category boxes

  1  9-region accuracy under two rules applied identically to every method:
     box-center (truth = region of the box center) and box-intersect (correct
     if the named region overlaps the GT box). Adds an always-most-common-
     verbal-answer baseline and McNemar vs always-center.
  2  Prompt ablations on the first 200 clean held-out items (the only part
     that runs the model): 9 options in reversed order, and a binary
     left/right question vs a D / D* left/right readout.
  3  Cochran-Armitage trend test across same-category bins 2 / 3-4 / 5+.
  4  Occlusion check: D / D* pointing hit at occlusion_25 / 40 split by
     whether the occluders covered another same-category instance.
  5  Two report figures (PNG + PDF, single-column width).

Usage (scripts/reproduce.sh runs every step in order and fills in the paths)
-----
    conda activate lav
    python examples/followup_analysis.py --intervention outputs/intervention_1/<VERB>/per_item.csv \
        --noise outputs/noise_1/<NOISE>/per_item.csv --partb outputs/noise_1/<NOISE>/part_b_per_item.csv \
        --heldout-csv outputs/refcoco/<TEST>/per_item.csv
Writes outputs/followup_1/<timestamp>/.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from lerobot_attention_visualizer.eval import grounding as g
from lerobot_attention_visualizer.eval import verbal as vb
from lerobot_attention_visualizer.eval.heldout import load_items
from lerobot_attention_visualizer.eval.perturb import CONDITIONS as PERTURB, occlusion_mask

MODEL_ID = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
SEEDS = {"global": 0, "perturb_item_base": 1000, "bootstrap": 0}  # perturb base as in eval_noise / eval_verbal
CONDS = ["clean", "noise_0.2", "blur_4", "occlusion_25"]
METHODS = ["verbal", "Dstar", "D", "C", "always_center", "always_mode_verbal"]
NAMES = {"verbal": "verbal", "Dstar": "D*-readout", "D": "D-readout", "C": "C-readout",
         "always_center": "always-center", "always_mode_verbal": "always most common verbal answer"}
ABLATION_N = 200
MAX_NEW_TOKENS = 8
BIN_ORDER = ["2", "3-4", "5+"]
# Entity colors match the earlier plots (D aqua, D* yellow, C orange, center
# magenta); verbal takes slot 7 (violet). Both figure palettes validated with
# the dataviz validator in figure order; magenta/aqua is in the CVD 6-8 band
# for figure (i), so always-center bars also carry a hatch.
COLORS = {"verbal": "#6250d6", "Dstar": "#eda100", "D": "#1baf7a", "C": "#eb6834", "always_center": "#e87ba4",
          "center": "#e87ba4"}
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"


def ci(values) -> list[float]:
    """[mean, lo, hi] 95% bootstrap CI with the fixed bootstrap seed."""
    return list(g.bootstrap_ci(values, seed=SEEDS["bootstrap"]))


def pct(c) -> str:
    """Format a [mean, lo, hi] triple as 'mean% [lo%, hi%]'."""
    return f"{c[0]:.1%} [{c[1]:.1%}, {c[2]:.1%}]"


def read_csv(path: Path) -> list[dict]:
    """Read a CSV into dicts, turning "True"/"False" strings back into bools."""
    with open(path) as f:
        rows = list(csv.DictReader(f))
    # Other columns stay strings; callers convert numbers themselves.
    for r in rows:
        for k, v in r.items():
            if v in ("True", "False"):
                r[k] = v == "True"
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    """Write dict rows to CSV; the header comes from the first row's keys."""
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


# ---------------------------------------------------------------------------
# 1. Re-scoring the 9-region task
# ---------------------------------------------------------------------------
def rescore(interv: list[dict], items: dict[int, dict]) -> tuple[list[dict], dict]:
    """Score every Part C answer/readout under the box-center and box-intersect rules."""
    # Baseline: the most frequent parsed verbal answer in each condition.
    mode = {c: Counter(r["verbal_parsed"] for r in interv if r["condition"] == c and r["verbal_parsed"]).most_common(1)[0][0]
            for c in CONDS}
    rows = []
    for r in interv:
        # Recompute the truth from the dataset box and check it matches the stored run.
        it = items[int(r["idx"])]
        hw, box = it["image"].shape[:2], it["bbox"]
        gt = vb.box_region(box, hw)
        assert gt == r["gt_region"], f"ground-truth region mismatch for idx {r['idx']}"
        # The region each method named; an unparseable verbal answer is None (wrong under both rules).
        named = {"verbal": r["verbal_parsed"] or None, "Dstar": r["Dstar_region"], "D": r["D_region"],
                 "C": r["C_region"], "always_center": "center", "always_mode_verbal": mode[r["condition"]]}
        out = {"idx": r["idx"], "condition": r["condition"], "gt_region": gt,
               "regions_hit_by_box": vb.regions_hit_by_box(box, hw)}
        for m, reg in named.items():
            out[f"{m}_region"] = reg or ""
            out[f"{m}_center_rule"] = reg == gt
            out[f"{m}_intersect_rule"] = vb.region_intersects_box(reg, box, hw)
        # The stored Part C correctness must equal the box-center rule here.
        for m, col in [("verbal", "verbal_correct"), ("Dstar", "Dstar_readout_correct"), ("D", "D_readout_correct"),
                       ("C", "C_readout_correct"), ("always_center", "always_center_correct")]:
            assert out[f"{m}_center_rule"] == r[col], f"stored {col} disagrees for idx {r['idx']} {r['condition']}"
        rows.append(out)
    # Per condition: accuracy CIs under both rules, and paired McNemar tests of the maps vs baselines.
    res = {}
    for c in CONDS:
        rs = [x for x in rows if x["condition"] == c]
        res[c] = {"n": len(rs), "mode_verbal_answer": mode[c],
                  "mean_regions_hit_by_box": float(np.mean([x["regions_hit_by_box"] for x in rs])),
                  "acc": {rule: {m: ci([float(x[f"{m}_{rule}"]) for x in rs]) for m in METHODS}
                          for rule in ["center_rule", "intersect_rule"]},
                  "mcnemar": {}}
        for rule in ["center_rule", "intersect_rule"]:
            for a, b in [("D", "always_center"), ("Dstar", "always_center"), ("D", "verbal"), ("Dstar", "verbal")]:
                bw, cw, p = g.mcnemar_exact([x[f"{a}_{rule}"] for x in rs], [x[f"{b}_{rule}"] for x in rs])
                res[c]["mcnemar"][f"{rule}:{a}_vs_{b}"] = {"first_only": bw, "second_only": cw, "p": p}
    return rows, res


# ---------------------------------------------------------------------------
# 2. Prompt ablations (model)
# ---------------------------------------------------------------------------
def ablation(items: list[dict], interv_clean: dict[int, dict]) -> tuple[list[dict], dict, dict]:
    """Ask the reversed-order 9-region prompt and the binary left/right prompt on clean images."""
    # Model import kept local: only this section needs the GPU.
    from lerobot_attention_visualizer import SmolVLMAttention

    viz = SmolVLMAttention(MODEL_ID)
    rows, t_gen = [], []
    for it in items:
        hw, box = it["image"].shape[:2], it["bbox"]
        # The original-order answer and the D / D* peaks are reused from the clean Part C run.
        orig = interv_clean[it["idx"]]
        # Two generate() calls; record the mean time per call.
        t = time.perf_counter()
        rev_raw = vb.generate_answer(viz, it["image"], vb.VERBAL_TEMPLATE_REVERSED.format(phrase=it["phrase"]), MAX_NEW_TOKENS)
        bin_raw = vb.generate_answer(viz, it["image"], vb.BINARY_TEMPLATE.format(phrase=it["phrase"]), MAX_NEW_TOKENS)
        t_gen.append((time.perf_counter() - t) / 2)
        rev = vb.parse_region(rev_raw)
        side = vb.parse_left_right(bin_raw)
        # Binary truth = half holding the box center; map side = half holding the peak cell's center.
        cx = box[0] + box[2] / 2
        gt_side = vb.half_of_x(cx, hw[1])
        d_r, d_c = (int(v) for v in orig["D_peak"].split(","))
        s_r, s_c = (int(v) for v in orig["Dstar_peak"].split(","))
        d_side = vb.half_of_x((d_c + 0.5) * hw[1] / 8, hw[1])
        s_side = vb.half_of_x((s_c + 0.5) * hw[1] / 8, hw[1])
        rows.append({"idx": it["idx"], "phrase": it["phrase"], "gt_region": vb.box_region(box, hw),
                     "orig_raw": orig["verbal_raw"], "orig_parsed": orig["verbal_parsed"],
                     "orig_center_rule": orig["verbal_correct"],
                     "orig_intersect_rule": vb.region_intersects_box(orig["verbal_parsed"] or None, box, hw),
                     "reversed_raw": rev_raw, "reversed_parsed": rev or "",
                     "reversed_center_rule": rev == vb.box_region(box, hw),
                     "reversed_intersect_rule": vb.region_intersects_box(rev, box, hw),
                     "gt_side": gt_side, "binary_raw": bin_raw, "binary_parsed": side or "",
                     "binary_correct": side == gt_side, "D_side": d_side, "D_binary_correct": d_side == gt_side,
                     "Dstar_side": s_side, "Dstar_binary_correct": s_side == gt_side})
    # Summary: 9-region accuracy (orig vs reversed order) and binary accuracy vs the majority class.
    n = len(rows)
    left_share = sum(r["gt_side"] == "left" for r in rows) / n
    res = {
        "n": n,
        "nine": {k: ci([float(r[k]) for r in rows]) for k in
                 ["orig_center_rule", "reversed_center_rule", "orig_intersect_rule", "reversed_intersect_rule"]},
        "nine_unparseable": {"orig": ci([float(not r["orig_parsed"]) for r in rows]),
                             "reversed": ci([float(not r["reversed_parsed"]) for r in rows])},
        "answer_counts": {"orig": Counter(r["orig_parsed"] or "UNPARSEABLE" for r in rows),
                          "reversed": Counter(r["reversed_parsed"] or "UNPARSEABLE" for r in rows),
                          "truth": Counter(r["gt_region"] for r in rows)},
        "binary": {"verbal": ci([float(r["binary_correct"]) for r in rows]),
                   "D": ci([float(r["D_binary_correct"]) for r in rows]),
                   "Dstar": ci([float(r["Dstar_binary_correct"]) for r in rows]),
                   "majority_class_rate": max(left_share, 1 - left_share), "truth_left_share": left_share,
                   "verbal_unparseable": ci([float(not r["binary_parsed"]) for r in rows]),
                   "answer_counts": Counter(r["binary_parsed"] or "UNPARSEABLE" for r in rows)},
        "binary_mcnemar": {},
        "generate_ms_mean": float(np.mean(t_gen) * 1e3),
    }
    # Paired tests: map readout vs verbal on the binary task, reversed vs original order on 9 regions.
    for a in ["D", "Dstar"]:
        bw, cw, p = g.mcnemar_exact([r[f"{a}_binary_correct"] for r in rows], [r["binary_correct"] for r in rows])
        res["binary_mcnemar"][a] = {"map_only": bw, "verbal_only": cw, "p": p}
    bw, cw, p = g.mcnemar_exact([r["reversed_intersect_rule"] for r in rows], [r["orig_intersect_rule"] for r in rows])
    res["reversed_vs_orig_intersect_mcnemar"] = {"reversed_only": bw, "orig_only": cw, "p": p}
    # Answer flow: original answer -> reversed answer.
    flow = Counter((r["orig_parsed"] or "UNPARSEABLE", r["reversed_parsed"] or "UNPARSEABLE") for r in rows)
    return rows, res, {f"{a} -> {b}": n for (a, b), n in flow.most_common(10)}


# ---------------------------------------------------------------------------
# 3. Trend test
# ---------------------------------------------------------------------------
def trend(noise: list[dict], partb: list[dict]) -> dict:
    """Cochran-Armitage test: does clean pointing hit change with the number of same-category instances?"""
    # Item -> same-category bin ("2", "3-4", "5+"); only clean images are used.
    bins = {int(r["idx"]): r["bin"] for r in partb}
    clean = [r for r in noise if r["condition"] == "clean"]
    out = {"bin_counts": dict(Counter(bins.values()))}
    for v in ["D", "Dstar", "C", "center"]:
        # Hits and totals per bin, with ordered scores 0, 1, 2 for the three bins.
        succ = [sum(r[f"{v}_hit"] for r in clean if bins[int(r["idx"])] == b) for b in BIN_ORDER]
        tot = [sum(1 for r in clean if bins[int(r["idx"])] == b) for b in BIN_ORDER]
        ca = g.cochran_armitage(succ, tot, scores=[0, 1, 2])
        per_bin = {b: ci([float(r[f"{v}_hit"]) for r in clean if bins[int(r["idx"])] == b]) for b in BIN_ORDER}
        out[v] = {"successes": succ, "totals": tot, "z": ca["z"], "p": ca["p"], "per_bin": per_bin}
    return out


# ---------------------------------------------------------------------------
# 4. Occlusion vs other same-category instances
# ---------------------------------------------------------------------------
def occlusion_check(noise: list[dict], partb: list[dict], items: dict[int, dict], ann_path: Path):
    """Split occluded pointing hits by whether the occluders covered another same-category instance."""
    # Keep only the COCO annotations of our images; the full file is large, so drop it right after.
    coco = json.loads(ann_path.read_text())
    need = {int(r["image_id"]) for r in partb}
    by_image = defaultdict(list)
    for a in coco["annotations"]:
        if a["image_id"] in need:
            by_image[a["image_id"]].append(a)
    del coco
    pb = {int(r["idx"]): r for r in partb}
    by_key = {(int(r["idx"]), r["condition"]): r for r in noise}
    rows = []
    for cond in ["occlusion_25", "occlusion_40"]:
        frac = PERTURB[cond][1]
        for idx, it in items.items():
            # Only items the noise run scored (all of them, unless it ran with --limit).
            if (idx, cond) not in by_key:
                continue
            # Regenerate the run's occluder mask (same seed) and check its coverage matches the stored value.
            hw, box = it["image"].shape[:2], it["bbox"]
            mask = occlusion_mask(hw, box, frac, SEEDS["perturb_item_base"] + idx)
            stored = by_key[(idx, cond)]
            assert abs(mask.mean() - float(stored["occlusion_achieved"])) < 1e-9, f"mask mismatch idx {idx} {cond}"
            # Target = COCO annotation best matching the RefCOCO box; others = same category, non-crowd.
            anns = by_image[int(pb[idx]["image_id"])]
            target = max(anns, key=lambda a: _iou(a["bbox"], box))
            others = [a for a in anns if a["category_id"] == target["category_id"] and a is not target
                      and not a["iscrowd"]]
            # Fraction of each other instance's box (rounded outward, clipped) that the mask covers.
            covered = []
            for a in others:
                x, y, w, h = a["bbox"]
                x0, y0 = max(0, math.floor(x)), max(0, math.floor(y))
                x1, y1 = min(hw[1], math.ceil(x + w)), min(hw[0], math.ceil(y + h))
                area = max(1, (x1 - x0) * (y1 - y0))
                covered.append(float(mask[y0:y1, x0:x1].sum()) / area if x1 > x0 and y1 > y0 else 0.0)
            clean = by_key[(idx, "clean")]
            rows.append({"idx": idx, "condition": cond, "n_other_same_category": len(others),
                         "max_other_covered_frac": max(covered, default=0.0),
                         "covered_any_other": any(c > 0 for c in covered),
                         "covered_half_of_some_other": any(c >= 0.5 for c in covered),
                         "D_hit_clean": clean["D_hit"], "D_hit_occluded": stored["D_hit"],
                         "Dstar_hit_clean": clean["Dstar_hit"], "Dstar_hit_occluded": stored["Dstar_hit"]})
    # For each split, McNemar of occluded vs clean hit: gained = hit only when occluded, lost = the reverse.
    res = {}
    for cond in ["occlusion_25", "occlusion_40"]:
        for split in ["covered_any_other", "covered_half_of_some_other"]:
            for val in [True, False]:
                rs = [r for r in rows if r["condition"] == cond and r[split] == val]
                entry = {"n": len(rs)}
                for v in ["D", "Dstar"]:
                    if rs:
                        bw, cw, p = g.mcnemar_exact([r[f"{v}_hit_occluded"] for r in rs], [r[f"{v}_hit_clean"] for r in rs])
                    else:
                        bw = cw = 0
                        p = float("nan")
                    entry[v] = {"clean": ci([float(r[f"{v}_hit_clean"]) for r in rs]),
                                "occluded": ci([float(r[f"{v}_hit_occluded"]) for r in rs]),
                                "gained": bw, "lost": cw, "p": p}
                res[f"{cond}|{split}={val}"] = entry
    return rows, res


def _iou(a, b) -> float:
    """Intersection over union of two (x, y, w, h) boxes."""
    iw = max(0.0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


# ---------------------------------------------------------------------------
# 5. Figures
# ---------------------------------------------------------------------------
def _style(ax):
    """Shared axis look: light y grid, no top/right spines, muted ticks."""
    ax.set_facecolor(SURFACE)
    ax.grid(axis="y", color=GRID, lw=0.8, ls="-")
    ax.set_axisbelow(True)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=7)


def figure_bars(res: dict, path: Path) -> None:
    """Grouped bars of 9-region accuracy (box-intersect rule) per condition, with CIs; PNG + PDF."""
    # Headless backend: this runs on a server without a display.
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    methods = ["verbal", "Dstar", "D", "always_center"]
    labels = {"verbal": "verbal", "Dstar": "D*-readout", "D": "D-readout", "always_center": "always-center"}
    cond_lab = {"clean": "clean", "noise_0.2": "noise 0.2", "blur_4": "blur 4", "occlusion_25": "occl. 25%"}
    fig, ax = plt.subplots(figsize=(3.4, 2.5), dpi=300)
    fig.patch.set_facecolor(SURFACE)
    width = 0.19
    for j, m in enumerate(methods):
        xs = np.arange(len(CONDS)) + (j - 1.5) * (width + 0.012)  # small surface gap between bars
        vals = [res[c]["acc"]["intersect_rule"][m] for c in CONDS]
        y = [v[0] * 100 for v in vals]
        err = [[(v[0] - v[1]) * 100 for v in vals], [(v[2] - v[0]) * 100 for v in vals]]
        ax.bar(xs, y, width, color=COLORS[m], label=labels[m], hatch="////" if m == "always_center" else None,
               edgecolor=SURFACE if m != "always_center" else "#ffffff", linewidth=0.0, zorder=2)
        ax.errorbar(xs, y, yerr=err, fmt="none", ecolor=INK, elinewidth=0.6, capsize=1.5, zorder=3)
    ax.set_xticks(np.arange(len(CONDS)), [cond_lab[c] for c in CONDS], color=INK)
    ax.set_ylabel("9-region accuracy (%)\nbox-intersect rule", color=MUTED, fontsize=7)
    ax.set_ylim(0, 100)
    _style(ax)
    leg = ax.legend(fontsize=6.3, ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.13),
                    handlelength=1.2, columnspacing=0.8)
    for t in leg.get_texts():
        t.set_color(INK)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(path.with_suffix(f".{ext}"), facecolor=SURFACE)
    plt.close(fig)


def figure_partb(tr: dict, path: Path) -> None:
    """Pointing hit vs same-category bin, one line per map with CI band and trend p; PNG + PDF."""
    # Headless backend: this runs on a server without a display.
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    order = ["C", "D", "Dstar", "center"]  # legend order validated (no adjacent near-identical hues)
    labels = {"C": "C", "D": "D", "Dstar": "D*", "center": "center prior"}
    markers = {"C": "s", "D": "^", "Dstar": "D", "center": "v"}
    fig, ax = plt.subplots(figsize=(3.4, 2.4), dpi=300)
    fig.patch.set_facecolor(SURFACE)
    xs = np.arange(len(BIN_ORDER))
    ends = {}
    for v in order:
        vals = [tr[v]["per_bin"][b] for b in BIN_ORDER]
        mid = [x[0] * 100 for x in vals]
        ax.fill_between(xs, [x[1] * 100 for x in vals], [x[2] * 100 for x in vals], color=COLORS[v], alpha=0.10, lw=0)
        ax.plot(xs, mid, color=COLORS[v], lw=1.6, marker=markers[v], ms=4, mec=SURFACE, mew=0.8,
                label=f"{labels[v]} (trend p={tr[v]['p']:.2g})", zorder=3)
        ends[v] = mid[-1]
    # End-of-line labels, pushed up so they stay at least 6.5 percentage points apart.
    placed, gap = {}, 6.5
    for v in sorted(ends, key=ends.get):
        y = ends[v] if not placed else max(ends[v], max(placed.values()) + gap)
        placed[v] = y
    for v, y in placed.items():
        ax.text(xs[-1] + 0.08, y, f"{labels[v]} {ends[v]:.0f}%", va="center", fontsize=6.3, color=INK)
    # Bin sizes are the same for every map, so take them from D; extra x room for the end labels.
    n = [tr["D"]["totals"][i] for i in range(len(BIN_ORDER))]
    ax.set_xticks(xs, [f"{b}\n(n={k})" for b, k in zip(BIN_ORDER, n)], color=INK)
    ax.set_xlim(-0.15, len(BIN_ORDER) - 1 + 0.75)
    ax.set_ylim(0, 75)
    ax.set_xlabel("same-category instances in image", color=MUTED, fontsize=7)
    ax.set_ylabel("pointing hit (%)", color=MUTED, fontsize=7)
    _style(ax)
    leg = ax.legend(fontsize=5.8, ncol=2, frameon=False, loc="upper center", bbox_to_anchor=(0.45, 1.2),
                    handlelength=1.4, columnspacing=0.8)
    for t in leg.get_texts():
        t.set_color(INK)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(path.with_suffix(f".{ext}"), facecolor=SURFACE)
    plt.close(fig)


# ---------------------------------------------------------------------------
def main() -> None:
    """Run the four follow-up analyses, draw the two figures and write summary.md / summary.json."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--intervention", type=Path, required=True, help="per_item.csv of the eval_verbal.py run")
    ap.add_argument("--noise", type=Path, required=True, help="per_item.csv of the eval_noise.py run")
    ap.add_argument("--partb", type=Path, required=True, help="part_b_per_item.csv of the same eval_noise.py run")
    ap.add_argument("--heldout-csv", type=Path, required=True,
                    help="per_item.csv of the seed-1 held-out eval_refcoco.py run (read only)")
    ap.add_argument("--coco-ann", type=Path, default=Path.home() / ".cache/lav_coco/annotations/instances_train2014.json")
    ap.add_argument("--out", type=Path, default=Path("outputs/followup_1"))
    ap.add_argument("--ablation-n", type=int, default=ABLATION_N)
    args = ap.parse_args()
    torch.manual_seed(SEEDS["global"])
    np.random.seed(SEEDS["global"])

    # Timestamped output dir with the inputs and settings saved next to the results.
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = args.out / stamp
    (out / "figures").mkdir(parents=True, exist_ok=True)
    config = {"timestamp": stamp, "inputs": {k: str(getattr(args, k)) for k in
                                             ["intervention", "noise", "partb", "heldout_csv", "coco_ann"]},
              "seeds": SEEDS, "ablation_n": args.ablation_n, "model": MODEL_ID,
              "prompts": {"reversed": vb.VERBAL_TEMPLATE_REVERSED, "binary": vb.BINARY_TEMPLATE},
              "decoding": {"do_sample": False, "max_new_tokens": MAX_NEW_TOKENS}}
    (out / "run_config.json").write_text(json.dumps(config, indent=2))

    # Held-out items (images + dataset boxes) and the stored per-item results of earlier runs.
    item_list = load_items(args.heldout_csv)
    items = {it["idx"]: it for it in item_list}
    interv, noise, partb = read_csv(args.intervention), read_csv(args.noise), read_csv(args.partb)

    print("1) re-scoring")
    r1_rows, r1 = rescore(interv, items)
    write_csv(out / "rescored_9region_per_item.csv", r1_rows)
    print("2) prompt ablations")
    clean_by_idx = {int(r["idx"]): r for r in interv if r["condition"] == "clean"}
    r2_rows, r2, flow = ablation(item_list[: args.ablation_n], clean_by_idx)
    write_csv(out / "prompt_ablation_per_item.csv", r2_rows)
    print("3) trend")
    r3 = trend(noise, partb)
    print("4) occlusion")
    r4_rows, r4 = occlusion_check(noise, partb, items, args.coco_ann)
    write_csv(out / "occlusion_split_per_item.csv", r4_rows)
    figure_bars(r1, out / "figures" / "fig_9region_intersect")
    figure_partb(r3, out / "figures" / "fig_partb_trend")

    # ---- report
    L = ["# Follow-up analysis (re-scoring + prompt ablation)", "",
         f"Run {stamp}. Re-scores existing runs; maps, D*, and the seed-1 held-out test set are unchanged. "
         f"Only section 2 runs the model (`{MODEL_ID}`, greedy, max_new_tokens {MAX_NEW_TOKENS}). Seeds "
         f"`{json.dumps(SEEDS)}`; 95% bootstrap CIs. Inputs: `{args.intervention}`, `{args.noise}`, `{args.partb}`.", "",
         "## 1. 9-region accuracy under two scoring rules", "",
         "Box-center rule: correct if the named / read-out region is the one containing the box center (the "
         "original Part C rule; the stored correctness columns were checked to match it). Box-intersect rule: "
         "correct if the named / read-out region rectangle overlaps the ground-truth box. Both rules are applied "
         "identically to every method. Always-most-common = always say the most frequent verbal answer for that "
         "condition.", ""]
    for rule, title in [("center_rule", "Box-center rule"), ("intersect_rule", "Box-intersect rule")]:
        L += [f"### {title}", "", "| condition | " + " | ".join(NAMES[m] for m in METHODS) + " |",
              "|---|" + "---|" * len(METHODS)]
        for c in CONDS:
            L.append(f"| {c} | " + " | ".join(pct(r1[c]["acc"][rule][m]) for m in METHODS) + " |")
        L.append("")
    L += ["Most common verbal answer per condition: " + ", ".join(f"{c}: {r1[c]['mode_verbal_answer']}" for c in CONDS)
          + ". Under the intersect rule a uniform 9-way guess scores mean(regions overlapped by the box)/9: "
          + ", ".join(f"{c}: {r1[c]['mean_regions_hit_by_box'] / 9:.1%}" for c in CONDS) + ".", "",
          "### Exact McNemar (paired)", "",
          "| condition | rule | comparison | first right, second wrong | second right, first wrong | p |",
          "|---|---|---|---|---|---|"]
    for c in CONDS:
        for key, m in r1[c]["mcnemar"].items():
            rule, comp = key.split(":")
            a, b = comp.split("_vs_")
            L.append(f"| {c} | {rule.replace('_rule', '')} | {NAMES[a]} vs {NAMES[b]} | {m['first_only']} | "
                     f"{m['second_only']} | {m['p']:.2g} |")
    L += ["", "![9-region accuracy, box-intersect rule](figures/fig_9region_intersect.png)", "",
          f"## 2. Why does verbal fail? Prompt ablations (first {r2['n']} clean held-out items)", "",
          "### 9 options, original vs reversed order", "",
          "| prompt | box-center rule | box-intersect rule | unparseable |", "|---|---|---|---|",
          f"| original order | {pct(r2['nine']['orig_center_rule'])} | {pct(r2['nine']['orig_intersect_rule'])} | "
          f"{pct(r2['nine_unparseable']['orig'])} |",
          f"| reversed order | {pct(r2['nine']['reversed_center_rule'])} | {pct(r2['nine']['reversed_intersect_rule'])} | "
          f"{pct(r2['nine_unparseable']['reversed'])} |", "",
          f"Paired (intersect rule): reversed right & original wrong {r2['reversed_vs_orig_intersect_mcnemar']['reversed_only']}, "
          f"original right & reversed wrong {r2['reversed_vs_orig_intersect_mcnemar']['orig_only']}, "
          f"p = {r2['reversed_vs_orig_intersect_mcnemar']['p']:.2g}.", "",
          "| region | position in original list | position in reversed list | original answers | reversed answers | ground truth |",
          "|---|---|---|---|---|---|"]
    for i, reg in enumerate(vb.REGIONS):
        L.append(f"| {reg} | {i + 1} | {9 - i} | {r2['answer_counts']['orig'].get(reg, 0)} | "
                 f"{r2['answer_counts']['reversed'].get(reg, 0)} | {r2['answer_counts']['truth'].get(reg, 0)} |")
    L.append(f"| UNPARSEABLE | | | {r2['answer_counts']['orig'].get('UNPARSEABLE', 0)} | "
             f"{r2['answer_counts']['reversed'].get('UNPARSEABLE', 0)} | |")
    L += ["", "Most common answer changes (original -> reversed): " + ", ".join(f"`{k}` x{n}" for k, n in flow.items()), "",
          "### Binary left / right", "",
          f"Prompt: \"{vb.BINARY_TEMPLATE}\". Truth = half containing the box center "
          f"({r2['binary']['truth_left_share']:.1%} left). Map readout = half containing the center of the map's peak cell.", "",
          "| method | accuracy |", "|---|---|",
          f"| verbal (binary prompt) | {pct(r2['binary']['verbal'])} |",
          f"| D-readout | {pct(r2['binary']['D'])} |",
          f"| D*-readout | {pct(r2['binary']['Dstar'])} |",
          f"| majority class (always '{'left' if r2['binary']['truth_left_share'] >= 0.5 else 'right'}') | "
          f"{r2['binary']['majority_class_rate']:.1%} |", "",
          f"Verbal binary answers: {dict(r2['binary']['answer_counts'])}; unparseable {pct(r2['binary']['verbal_unparseable'])}. "
          + " ".join(f"McNemar {('D*' if a == 'Dstar' else a)}-readout vs verbal: {m['map_only']} map-only right, "
                     f"{m['verbal_only']} verbal-only right, p = {m['p']:.2g}."
                     for a, m in r2["binary_mcnemar"].items()), "",
          f"Generation: {r2['generate_ms_mean']:.0f} ms per call on average.", "",
          "## 3. Part B trend test (clean images)", "",
          f"Bin '1' is empty ({r3['bin_counts']}): RefCOCO deliberately selects images that contain at least one "
          "other object of the target's category, so every item has a same-category distractor. Cochran-Armitage "
          "test for a linear trend in pointing hit across the ordered bins 2 / 3-4 / 5+ (scores 0, 1, 2); "
          "negative z = hit rate falls as distractors increase.", "",
          "| map | 2 | 3-4 | 5+ | z | p |", "|---|---|---|---|---|---|"]
    for v, name in [("D", "D"), ("Dstar", "D*"), ("C", "C"), ("center", "center prior")]:
        t = r3[v]
        L.append(f"| {name} | " + " | ".join(pct(t["per_bin"][b]) for b in BIN_ORDER) + f" | {t['z']:+.2f} | {t['p']:.2g} |")
    L += ["", "![Part B trend](figures/fig_partb_trend.png)", "",
          "## 4. Occlusion removes competing content", "",
          "The occlusion rectangles are placed so they never overlap the target box, so they can only hide "
          "background and competing objects; the rise in D's pointing hit with occlusion (52.0% clean -> 59.4% at 25% "
          "-> 61.4% at 40%) therefore measures the effect of removing competing content, not robustness to clutter. "
          "Whether the gain comes specifically from hiding same-category distractors is checked below: items split by "
          "whether the regenerated occluder mask (identical to the run's, coverage verified per item) covered any "
          "pixel of, or at least half of, another same-category COCO instance's box.", "",
          "| condition | split | n | D clean | D occluded | D gained / lost (p) | D* clean | D* occluded | D* gained / lost (p) |",
          "|---|---|---|---|---|---|---|---|---|"]
    for key, e in r4.items():
        cond, split = key.split("|")
        if e["n"] == 0:
            L.append(f"| {cond} | {split} | 0 | | | | | | |")
            continue
        d, s = e["D"], e["Dstar"]
        L.append(f"| {cond} | {split} | {e['n']} | {pct(d['clean'])} | {pct(d['occluded'])} | "
                 f"{d['gained']} / {d['lost']} ({d['p']:.2g}) | {pct(s['clean'])} | {pct(s['occluded'])} | "
                 f"{s['gained']} / {s['lost']} ({s['p']:.2g}) |")
    (out / "summary.md").write_text("\n".join(L) + "\n")

    def _clean(o):
        """Recursively turn Counters into plain dicts so json.dumps writes them as objects."""
        if isinstance(o, Counter):
            return dict(o)
        if isinstance(o, dict):
            return {k: _clean(v) for k, v in o.items()}
        if isinstance(o, list):
            return [_clean(v) for v in o]
        return o

    (out / "summary.json").write_text(json.dumps(_clean({"config": config, "rescore": r1, "ablation": r2,
                                                          "ablation_flow": flow, "trend": r3, "occlusion": r4}), indent=2))
    print("\n".join(L))
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
