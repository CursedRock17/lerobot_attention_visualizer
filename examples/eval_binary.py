"""Binary left/right intervention on all seed-1 held-out items under clean and perturbed images.

For each of the 500 held-out RefCOCO items x {clean, noise_0.2, noise_0.4,
blur_4, blur_8, occlusion_25} (perturbations from eval/perturb.py with the same
per-item seeds as eval_noise.py / eval_verbal.py):

  verbal-1  "Is the {phrase} on the left or right side of the image? Answer left or right."
  verbal-2  "Is the {phrase} in the left half or the right half of this image? Answer with one word: left or right."
            (greedy, max_new_tokens 8; answer must name exactly one of left/right, else wrong)
  D / D* / C readout  half of the image containing the center of the map's peak 8x8 cell
  majority  always the more common true side

Truth = half containing the box center. Reports accuracy with 95% bootstrap
CIs, exact McNemar of D (and D*) vs each verbal phrasing, exact binomial test of
D (and D*) vs the majority rate, the same restricted to items whose box does
not straddle the vertical midline, and one single-column figure.

The maps are recomputed and their peaks checked against the stored noise_1
run for the same conditions.

Usage (scripts/reproduce.sh runs every step in order and fills in the paths)
-----
    conda activate lav
    python examples/eval_binary.py --heldout-csv outputs/refcoco/<TEST>/per_item.csv \
        --noise-csv outputs/noise_1/<NOISE>/per_item.csv       # 500 items x 6 conditions
    (add --limit 3 for a smoke run)
Writes outputs/binary_1/<timestamp>/.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from lerobot_attention_visualizer import SmolVLMAttention
from lerobot_attention_visualizer.eval import grounding as g
from lerobot_attention_visualizer.eval import verbal as vb
from lerobot_attention_visualizer.eval.heldout import load_items
from lerobot_attention_visualizer.eval.maps import DSTAR, GENERIC_PROMPT, MID_LAYERS, TEMPLATE, compute_maps
from lerobot_attention_visualizer.eval.perturb import apply_condition

MODEL_ID = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
SEEDS = {"global": 0, "perturb_item_base": 1000, "bootstrap": 0}  # perturb base as in eval_noise / eval_verbal
CONDS = ["clean", "noise_0.2", "noise_0.4", "blur_4", "blur_8", "occlusion_25"]
PROMPTS = {"verbal1": vb.BINARY_TEMPLATE, "verbal2": vb.BINARY_TEMPLATE_2}
MAPS = ["D", "Dstar", "C"]
METHODS = ["verbal1", "verbal2", "D", "Dstar", "C"]
NAMES = {"verbal1": "verbal (phrasing 1)", "verbal2": "verbal (phrasing 2)", "D": "D-readout",
         "Dstar": "D*-readout", "C": "C-readout"}
MAX_NEW_TOKENS = 8
# Legend order validated with the dataviz validator: violet, green, aqua, yellow
# (D and D* keep their colors from earlier figures); majority is a neutral
# reference line. Contrast WARN for aqua/yellow -> distinct markers + tables.
COLORS = {"verbal1": "#6250d6", "verbal2": "#008300", "D": "#1baf7a", "Dstar": "#eda100"}
MARKERS = {"verbal1": "o", "verbal2": "s", "D": "^", "Dstar": "D"}
INK, MUTED, GRID, SURFACE, REF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb", "#8a8984"


def ci(values) -> list[float]:
    """[mean, lo, hi] 95% bootstrap CI with the fixed bootstrap seed."""
    return list(g.bootstrap_ci(values, seed=SEEDS["bootstrap"]))


def pct(c) -> str:
    """Format a [mean, lo, hi] triple as 'mean% [lo%, hi%]'."""
    return f"{c[0]:.1%} [{c[1]:.1%}, {c[2]:.1%}]"


def side_of_peak(heat: torch.Tensor, width: int) -> str:
    """'left' or 'right': the image half holding the center of the map's peak cell."""
    _, c = g.peak_cell(heat)
    return vb.half_of_x((c + 0.5) * width / 8, width)


def summarize(rows: list[dict]) -> dict:
    """Accuracy CIs, McNemar map-vs-verbal and binomial-vs-majority tests for one set of rows."""
    n = len(rows)
    if n == 0:
        return {"n": 0}
    # Majority baseline: always answer the more common true side in this subset.
    left = sum(r["gt_side"] == "left" for r in rows) / n
    maj_rate = max(left, 1 - left)
    out = {"n": n, "truth_left_share": left, "majority_side": "left" if left >= 0.5 else "right",
           "majority_rate": maj_rate,
           "acc": {m: ci([float(r[f"{m}_correct"]) for r in rows]) for m in METHODS},
           "mcnemar": {}, "binomial_vs_majority": {}}
    # Paired McNemar of each map against each phrasing, plus "does it beat majority" for every method.
    for m in ["D", "Dstar"]:
        for v in ["verbal1", "verbal2"]:
            b, c, p = g.mcnemar_exact([r[f"{m}_correct"] for r in rows], [r[f"{v}_correct"] for r in rows])
            out["mcnemar"][f"{m}_vs_{v}"] = {"map_only": b, "verbal_only": c, "p": p}
        k = sum(r[f"{m}_correct"] for r in rows)
        out["binomial_vs_majority"][m] = {"k": k, "n": n, "p": g.binomial_test(k, n, maj_rate)}
    for v in ["verbal1", "verbal2"]:
        k = sum(r[f"{v}_correct"] for r in rows)
        out["binomial_vs_majority"][v] = {"k": k, "n": n, "p": g.binomial_test(k, n, maj_rate)}
        out[f"{v}_answers"] = dict(Counter(r[f"{v}_parsed"] or "UNPARSEABLE" for r in rows))
    return out


def figure(res: dict, path: Path) -> None:
    """Single-column plot of accuracy per condition (with CIs) for both phrasings, D and D*; PNG + PDF."""
    # Headless backend: this runs on a server without a display.
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lab = {"clean": "clean", "noise_0.2": "noise\n0.2", "noise_0.4": "noise\n0.4", "blur_4": "blur\n4",
           "blur_8": "blur\n8", "occlusion_25": "occl.\n25%"}
    fig, ax = plt.subplots(figsize=(3.4, 2.5), dpi=300)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    xs = np.arange(len(CONDS))
    # Majority rate drawn as a plain reference line behind the markers.
    maj = [res[c]["all"]["majority_rate"] * 100 for c in CONDS]
    ax.plot(xs, maj, color=REF, lw=1.2, label="majority class", zorder=1)
    order = ["verbal1", "verbal2", "D", "Dstar"]
    labels = {"verbal1": "verbal, phrasing 1", "verbal2": "verbal, phrasing 2", "D": "D-readout", "Dstar": "D*-readout"}
    for j, m in enumerate(order):
        # Spread the 4 methods around each x tick so their error bars do not overlap.
        off = (j - 1.5) * 0.14
        vals = [res[c]["all"]["acc"][m] for c in CONDS]
        y = [v[0] * 100 for v in vals]
        err = [[(v[0] - v[1]) * 100 for v in vals], [(v[2] - v[0]) * 100 for v in vals]]
        ax.errorbar(xs + off, y, yerr=err, fmt=MARKERS[m], color=COLORS[m], ms=3.6, mec=SURFACE, mew=0.6,
                    elinewidth=0.9, capsize=1.6, label=labels[m], zorder=3)
    # Axis styling: light grid, no top/right spines, legend above the plot.
    ax.set_xticks(xs, [lab[c] for c in CONDS], color=INK, fontsize=6.3)
    ax.set_ylim(40, 85)
    ax.set_ylabel("left / right accuracy (%)", color=MUTED, fontsize=7)
    ax.grid(axis="y", color=GRID, lw=0.8, ls="-")
    ax.set_axisbelow(True)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=6.5)
    leg = ax.legend(fontsize=5.8, ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.2),
                    handlelength=1.3, columnspacing=0.8)
    for t in leg.get_texts():
        t.set_color(INK)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(path.with_suffix(f".{ext}"), facecolor=SURFACE)
    plt.close(fig)


def main() -> None:
    """Score both verbal phrasings and the map readouts on every item x condition, then write the report."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--heldout-csv", type=Path, required=True,
                    help="per_item.csv of the seed-1 held-out eval_refcoco.py run (read only)")
    ap.add_argument("--noise-csv", type=Path, required=True,
                    help="per_item.csv of the eval_noise.py run; its D / D* / C peaks are compared with the recomputed ones")
    ap.add_argument("--out", type=Path, default=Path("outputs/binary_1"))
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    torch.manual_seed(SEEDS["global"])
    np.random.seed(SEEDS["global"])

    # Timestamped output dir with the full config saved next to the results.
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = args.out / stamp
    (out / "figures").mkdir(parents=True, exist_ok=True)
    config = {"timestamp": stamp, "model": MODEL_ID, "image_splitting": False,
              "mid_layers": [MID_LAYERS[0], MID_LAYERS[-1]], "map_template": TEMPLATE, "generic_prompt": GENERIC_PROMPT,
              "dstar": DSTAR, "prompts": PROMPTS, "decoding": {"do_sample": False, "max_new_tokens": MAX_NEW_TOKENS},
              "conditions": CONDS, "seeds": SEEDS, "test_set": str(args.heldout_csv),
              "torch": torch.__version__, "cuda": torch.version.cuda}
    (out / "run_config.json").write_text(json.dumps(config, indent=2))

    # Stored noise_1 rows keyed by (item, condition), used to check the recomputed peaks match.
    with open(args.noise_csv) as f:
        stored = {(int(r["idx"]), r["condition"]): r for r in csv.DictReader(f)}
    items = load_items(args.heldout_csv, args.limit)
    viz = SmolVLMAttention(MODEL_ID)
    rows, mismatches, t0 = [], 0, time.perf_counter()
    # Rows are written as they are produced, so a crash still leaves a usable per_item.csv.
    with open(out / "per_item.csv", "w", newline="") as f:
        writer = None
        for n_done, it in enumerate(items, 1):
            h, w = it["image"].shape[:2]
            box = it["bbox"]
            # Truth: the half holding the box center (perturbations do not move the box).
            gt = vb.half_of_x(box[0] + box[2] / 2, w)
            for cond in CONDS:
                img, _ = apply_condition(it["image"], cond, box, SEEDS["perturb_item_base"] + it["idx"])
                maps, _ = compute_maps(viz, img, it["phrase"])
                rec = {"idx": it["idx"], "split": it["split"], "row": it["row"], "phrase": it["phrase"],
                       "condition": cond, "img_w": w, "gt_side": gt,
                       "straddles_midline": vb.box_straddles_midline(box, w)}
                # Map readouts: side of each map's peak; count peaks that differ from the stored run.
                for m in MAPS:
                    peak = "%d,%d" % g.peak_cell(maps[m])
                    rec[f"{m}_peak"] = peak
                    rec[f"{m}_side"] = side_of_peak(maps[m], w)
                    rec[f"{m}_correct"] = rec[f"{m}_side"] == gt
                    if peak != stored[(it["idx"], cond)][f"{m}_peak"]:
                        mismatches += 1
                # Verbal answers: one greedy generate() per phrasing; unparseable counts as wrong.
                for v, tmpl in PROMPTS.items():
                    raw = vb.generate_answer(viz, img, tmpl.format(phrase=it["phrase"]), MAX_NEW_TOKENS)
                    parsed = vb.parse_left_right(raw)
                    rec[f"{v}_raw"] = raw
                    rec[f"{v}_parsed"] = parsed or ""
                    rec[f"{v}_correct"] = parsed == gt
                rows.append(rec)
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=list(rec))
                    writer.writeheader()
                writer.writerow(rec)
            # Progress line every 25 items.
            if n_done % 25 == 0 or n_done == len(items):
                print(f"  {n_done}/{len(items)} items  {time.perf_counter() - t0:.0f}s  peak mismatches vs noise_1: "
                      f"{mismatches}", flush=True)
    elapsed = time.perf_counter() - t0

    # Summaries per condition, on all items and on items whose box stays on one side of the midline.
    res = {c: {"all": summarize([r for r in rows if r["condition"] == c]),
               "unambiguous": summarize([r for r in rows if r["condition"] == c and not r["straddles_midline"]])}
           for c in CONDS}
    figure(res, out / "figures" / "fig_binary_accuracy")

    # ---- summary.md: Markdown tables built line by line in L
    L = ["# Binary left / right: verbal answer vs attention readout", "",
         f"Run {stamp} · `{MODEL_ID}` on {viz.device} · no image splitting · middle layers {MID_LAYERS[0]}-"
         f"{MID_LAYERS[-1]} · maps from `eval/maps.py` (D* = {DSTAR['definition']}) · seed-1 held-out RefCOCO "
         f"sample ({len(items)} items) x {len(CONDS)} conditions, per-item perturbation seeds as in noise_1 · seeds "
         f"`{json.dumps(SEEDS)}` · 95% bootstrap CIs · greedy, max_new_tokens {MAX_NEW_TOKENS} · {elapsed:.0f} s", "",
         f"Verbal phrasing 1: \"{PROMPTS['verbal1']}\"", "",
         f"Verbal phrasing 2: \"{PROMPTS['verbal2']}\"", "",
         "Truth = image half containing the box center. Readout = half containing the center of the map's peak "
         "8x8 cell. A verbal answer counts only if it names exactly one of left / right. Majority = always the "
         f"more common true side. Recomputed D / D* / C peaks vs the stored noise_1 run: {mismatches} mismatches "
         f"out of {len(rows) * len(MAPS)}.", ""]
    for subset, title in [("all", "All items"), ("unambiguous", "Unambiguous items only (box does not straddle the vertical midline)")]:
        L += [f"## {title}", "", "| condition | n | " + " | ".join(NAMES[m] for m in METHODS) + " | majority |",
              "|---|---|" + "---|" * len(METHODS) + "---|"]
        for c in CONDS:
            s = res[c][subset]
            L.append(f"| {c} | {s['n']} | " + " | ".join(pct(s["acc"][m]) for m in METHODS)
                     + f" | {s['majority_rate']:.1%} ({s['majority_side']}) |")
        L += ["", f"### Tests ({subset})", "",
              "| condition | D vs verbal-1 (D only / verbal only, p) | D vs verbal-2 | D* vs verbal-1 | D* vs verbal-2 | "
              "D vs majority (binomial p) | D* vs majority | verbal-1 vs majority | verbal-2 vs majority |",
              "|---|---|---|---|---|---|---|---|---|"]
        for c in CONDS:
            s = res[c][subset]
            mc = s["mcnemar"]
            bt = s["binomial_vs_majority"]
            cell = lambda k: f"{mc[k]['map_only']} / {mc[k]['verbal_only']}, p {mc[k]['p']:.2g}"
            L.append(f"| {c} | {cell('D_vs_verbal1')} | {cell('D_vs_verbal2')} | {cell('Dstar_vs_verbal1')} | "
                     f"{cell('Dstar_vs_verbal2')} | {bt['D']['p']:.2g} | {bt['Dstar']['p']:.2g} | "
                     f"{bt['verbal1']['p']:.2g} | {bt['verbal2']['p']:.2g} |")
        L.append("")
    L += ["## Verbal answer distribution (all items)", "",
          "| condition | phrasing 1: left / right / unparseable | phrasing 2: left / right / unparseable | truth: left share |",
          "|---|---|---|---|"]
    for c in CONDS:
        s = res[c]["all"]
        f1 = lambda a: f"{a.get('left', 0)} / {a.get('right', 0)} / {a.get('UNPARSEABLE', 0)}"
        L.append(f"| {c} | {f1(s['verbal1_answers'])} | {f1(s['verbal2_answers'])} | {s['truth_left_share']:.1%} |")
    L += ["", "![binary accuracy](figures/fig_binary_accuracy.png)"]
    (out / "summary.md").write_text("\n".join(L) + "\n")
    (out / "summary.json").write_text(json.dumps({"config": config, "results": res, "peak_mismatches_vs_noise_1": mismatches,
                                                  "elapsed_s": elapsed}, indent=2))
    print("\n".join(L))
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
