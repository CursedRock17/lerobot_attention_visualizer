"""Noise sweep (Part A) and same-category clutter split (Part B).

Test set: the items of the seed-1 held-out RefCOCO run (per_item.csv). Same
model, no image splitting, middle layers 8-23, maps from eval/maps.py.

Part A  For each item x condition in eval/perturb.py (clean; Gaussian noise
        0.1/0.2/0.4; blur sigma 2/4/8 px at 512; occlusion 10/25/40% outside the
        box), score A, C, D, D* (eval/maps.py "Dstar"), center and random maps: pointing hit and
        energy-in-box (95% bootstrap CIs), exact McNemar clean vs level for D and D*,
        and one line plot per perturbation type.
Part B  Count COCO 2014 instances of the target's category in each image
        (target matched to its COCO annotation by box IoU), bin 1 / 2 / 3-4 /
        5+, and report D* / D / C / center pointing hit per bin on clean images.

Usage (scripts/reproduce.sh runs every step in order and fills in the paths)
-----
    conda activate lav
    python examples/eval_noise.py --heldout-csv outputs/refcoco/<TEST>/per_item.csv              # all 500 items
    (add --limit 5 for a smoke run)

Outputs: outputs/noise_1/<timestamp>/ (per_item.csv, part_b_per_item.csv,
summary.md, summary.json, run_config.json, plots/*.png, conditions_example.png).
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from lerobot_attention_visualizer import SmolVLMAttention
from lerobot_attention_visualizer.eval import grounding as g
from lerobot_attention_visualizer.eval.heldout import load_items
from lerobot_attention_visualizer.eval.maps import GENERIC_PROMPT, MID_LAYERS, TEMPLATE, compute_maps
from lerobot_attention_visualizer.eval.perturb import CONDITIONS, apply_condition

MODEL_ID = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
# Per-item seeds are base + item idx, so every condition sees the same noise field / random map.
SEEDS = {"global": 0, "perturb_item_base": 1000, "random_map_item_base": 5000, "bootstrap": 0}
VARIANTS = ["A", "C", "D", "Dstar", "center", "random"]
PLOT_VARIANTS = ["A", "C", "D", "Dstar", "center"]
# Categorical slots 1-5 of the reference palette, in fixed order (validated:
# CVD + normal-vision PASS on the light surface; contrast WARN for slots 3-5 ->
# every line is direct-labeled, has its own marker shape, and the summary
# tables carry the numbers).
COLORS = {"A": "#2a78d6", "C": "#eb6834", "D": "#1baf7a", "Dstar": "#eda100", "center": "#e87ba4"}
MARKERS = {"A": "o", "C": "s", "D": "^", "Dstar": "D", "center": "v"}
LABELS = {"A": "A (all tokens, all layers)", "C": "C (phrase, layers 8-23)",
          "D": "D (C / generic)", "Dstar": "D* (C/sum C - G/sum G)", "center": "center prior"}
SHORT = {"A": "A", "C": "C", "D": "D", "Dstar": "D*", "center": "center"}
# Perturbation kind -> (plot title, x-axis label); one plot per kind.
TYPES = {"noise": ("Gaussian pixel noise", "sigma on [0,1] pixels"),
         "blur": ("Gaussian blur", "sigma (px at 512x512)"),
         "occlusion": ("Occlusion clutter (outside target box)", "% of image area covered")}
# Part B clutter bins: (label, min count, max count), inclusive.
BINS = [("1", 1, 1), ("2", 2, 2), ("3-4", 3, 4), ("5+", 5, 10**9)]


def ci(values) -> list[float]:
    """[mean, lo, hi] bootstrap 95% CI with the fixed bootstrap seed."""
    return list(g.bootstrap_ci(values, seed=SEEDS["bootstrap"]))


def pct(c) -> str:
    """Format a CI as percentages."""
    return f"{c[0]:.1%} [{c[1]:.1%}, {c[2]:.1%}]"


def num(c) -> str:
    """Format a CI as plain numbers, 3 decimals."""
    return f"{c[0]:.3f} [{c[1]:.3f}, {c[2]:.3f}]"


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and torch (CPU and CUDA) RNGs."""
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Part B: same-category instance counts from COCO annotations
# ---------------------------------------------------------------------------
def _iou(a, b) -> float:
    """Intersection over union of two (x, y, w, h) boxes."""
    ax0, ay0, ax1, ay1 = a[0], a[1], a[0] + a[2], a[1] + a[3]
    bx0, by0, bx1, by1 = b[0], b[1], b[0] + b[2], b[1] + b[3]
    iw, ih = max(0.0, min(ax1, bx1) - max(ax0, bx0)), max(0.0, min(ay1, by1) - max(ay0, by0))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def same_category_counts(items: list[dict], ann_path: Path) -> list[dict]:
    """Per item: matched COCO category and count of non-crowd instances of it in the image."""
    print(f"loading {ann_path} ...")
    coco = json.loads(ann_path.read_text())
    cats = {c["id"]: c["name"] for c in coco["categories"]}
    # Keep only annotations of our images (id from COCO_train2014_<id>_<k>.jpg),
    # then free the large JSON.
    needed = {int(it["file_name"].split("_")[2]) for it in items}
    by_image = defaultdict(list)
    for a in coco["annotations"]:
        if a["image_id"] in needed:
            by_image[a["image_id"]].append(a)
    del coco
    out = []
    for it in items:
        image_id = int(it["file_name"].split("_")[2])
        anns = by_image.get(image_id, [])
        # The target is the annotation whose box best overlaps the RefCOCO box;
        # below IoU 0.9 the match is not trusted and the item gets no bin.
        best = max(anns, key=lambda a: _iou(a["bbox"], it["bbox"]), default=None)
        iou = _iou(best["bbox"], it["bbox"]) if best else 0.0
        if best is None or iou < 0.9:
            out.append({"idx": it["idx"], "image_id": image_id, "match_iou": round(iou, 3),
                        "category": "", "same_category_count": "", "crowd_same_category": "", "bin": ""})
            continue
        # Count non-crowd instances of the target's category, target included;
        # crowd regions are recorded separately since they hold an unknown number.
        same = [a for a in anns if a["category_id"] == best["category_id"]]
        n = sum(not a["iscrowd"] for a in same)
        b = next(name for name, lo, hi in BINS if lo <= n <= hi)
        out.append({"idx": it["idx"], "image_id": image_id, "match_iou": round(iou, 3),
                    "category": cats[best["category_id"]], "same_category_count": n,
                    "crowd_same_category": sum(bool(a["iscrowd"]) for a in same), "bin": b})
    return out


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
def line_plot(kind: str, summary: dict, path: Path) -> None:
    """Pointing hit vs level for one perturbation kind, one line + CI band per map."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # x = level of each condition of this kind, clean at 0; occlusion shown in %.
    title, xlabel = TYPES[kind]
    conds = ["clean"] + [c for c, (k, _) in CONDITIONS.items() if k == kind]
    xs = [0.0] + [CONDITIONS[c][1] * (100 if kind == "occlusion" else 1) for c in conds[1:]]
    ink, muted, grid, surface = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
    fig, ax = plt.subplots(figsize=(7.2, 4.8), dpi=150)
    fig.patch.set_facecolor(surface)
    ax.set_facecolor(surface)
    # One line per map with a faint 95% CI band; remember the last y for its label.
    ends = {}
    for v in PLOT_VARIANTS:
        ys = [summary[c][v]["hit"] for c in conds]
        mid = [y[0] * 100 for y in ys]
        ax.fill_between(xs, [y[1] * 100 for y in ys], [y[2] * 100 for y in ys], color=COLORS[v], alpha=0.10, lw=0)
        ax.plot(xs, mid, color=COLORS[v], lw=2, solid_joinstyle="round", solid_capstyle="round",
                marker=MARKERS[v], ms=6, mec=surface, mew=1.5, label=LABELS[v], zorder=3)
        ends[v] = mid[-1]
    ymax = max(70, max(summary[c][v]["hit"][2] * 100 for c in conds for v in PLOT_VARIANTS) + 5)
    # End labels: keep >= 5% of the y-range apart; a thin leader line joins a
    # displaced label to its line end.
    gap, placed = ymax * 0.05, {}
    for v in sorted(ends, key=ends.get):
        y = ends[v]
        if placed:
            y = max(y, max(placed.values()) + gap)
        placed[v] = y
    x_lab = xs[-1] + 0.06 * xs[-1]
    for v, y in placed.items():
        ax.plot([xs[-1], x_lab], [ends[v], y], color=grid if abs(y - ends[v]) > 0.5 else surface, lw=1, zorder=1)
        ax.text(x_lab, y, f" {SHORT[v]}  {ends[v]:.0f}%", va="center", fontsize=9, color=ink)
    # Axes styling: extra right margin for the end labels, legend below the plot.
    ax.set_xticks(xs, ["clean"] + [f"{x:g}" for x in xs[1:]])
    ax.set_xlim(xs[0] - 0.03 * xs[-1], xs[-1] * 1.22)
    ax.set_ylim(0, ymax)
    ax.set_xlabel(xlabel, color=muted)
    ax.set_ylabel("pointing hit (%)", color=muted)
    ax.set_title(f"{title}: pointing hit vs level (n={summary['clean']['n']}, 95% CI bands)",
                 color=ink, fontsize=11, loc="left")
    ax.grid(axis="y", color=grid, lw=1, ls="-")
    ax.set_axisbelow(True)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color(grid)
    ax.tick_params(colors=muted)
    leg = ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, frameon=False, fontsize=8.5)
    for t in leg.get_texts():
        t.set_color(ink)
    fig.tight_layout()
    fig.savefig(path, facecolor=surface)
    plt.close(fig)


def conditions_example(item: dict, path: Path) -> None:
    """One item under every condition, to show the perturbation strengths."""
    tiles = []
    for c in CONDITIONS:
        img, _ = apply_condition(item["image"], c, item["bbox"], SEEDS["perturb_item_base"] + item["idx"])
        im = Image.fromarray(img)
        x, y, w, h = item["bbox"]
        ImageDraw.Draw(im).rectangle([x, y, x + w, y + h], outline=(0, 255, 0), width=3)
        im = im.resize((256, round(im.height * 256 / im.width)))
        tiles.append((c, im))
    # 5 x 2 grid of 256 px tiles, each with a 16 px title strip.
    th = max(t.height for _, t in tiles) + 16
    sheet = Image.new("RGB", (256 * 5, th * 2), "white")
    d = ImageDraw.Draw(sheet)
    for i, (c, t) in enumerate(tiles):
        x0, y0 = (i % 5) * 256, (i // 5) * th
        sheet.paste(t, (x0, y0 + 16))
        d.text((x0 + 4, y0 + 2), c, fill="black")
    sheet.save(path)


# ---------------------------------------------------------------------------
def main() -> None:
    """Run Part A over every item x condition, then Part B on the clean rows; write the report."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--heldout-csv", type=Path, required=True,
                    help="per_item.csv of the seed-1 held-out eval_refcoco.py run (read only)")
    ap.add_argument("--coco-ann", type=Path,
                    default=Path.home() / ".cache/lav_coco/annotations/instances_train2014.json")
    ap.add_argument("--out", type=Path, default=Path("outputs/noise_1"))
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    from lerobot_attention_visualizer.eval.maps import DSTAR

    seed_everything(SEEDS["global"])
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = args.out / stamp
    (out / "plots").mkdir(parents=True, exist_ok=True)
    # Save the full setup before running so a crashed run is still documented.
    config = {"timestamp": stamp, "model": MODEL_ID, "image_splitting": False,
              "mid_layers": [MID_LAYERS[0], MID_LAYERS[-1]], "template": TEMPLATE,
              "generic_prompt": GENERIC_PROMPT, "seeds": SEEDS,
              "seed_rule": "perturbation seed = perturb_item_base + idx and random-map seed = "
                           "random_map_item_base + idx, identical across conditions",
              "conditions": CONDITIONS, "dstar": DSTAR, "test_set": str(args.heldout_csv), "coco_annotations": str(args.coco_ann),
              "torch": torch.__version__, "cuda": torch.version.cuda}
    (out / "run_config.json").write_text(json.dumps(config, indent=2))
    print(f"seeds: {SEEDS}")

    items = load_items(args.heldout_csv, args.limit)
    print(f"{len(items)} items from {args.heldout_csv}")
    conditions_example(items[0], out / "conditions_example.png")
    viz = SmolVLMAttention(MODEL_ID)

    # ---- Part A
    # Rows are written as they come so a crash still leaves partial results.
    records = []
    t0 = time.perf_counter()
    with open(out / "per_item.csv", "w", newline="") as f:
        writer = None
        for n_done, it in enumerate(items, 1):
            hw = it["image"].shape[:2]
            # One random map per item, reused across conditions so its score is a fixed reference.
            rand_map = g.random_baseline(np.random.default_rng(SEEDS["random_map_item_base"] + it["idx"]))
            for cond in CONDITIONS:
                # Perturb, recompute every map (two forwards), score against the unchanged box.
                img, info = apply_condition(it["image"], cond, it["bbox"], SEEDS["perturb_item_base"] + it["idx"])
                maps, minfo = compute_maps(viz, img, it["phrase"])
                maps = {"A": maps["A"], "C": maps["C"], "D": maps["D"], "Dstar": maps["Dstar"],
                        "center": g.center_baseline(), "random": rand_map}
                rec = {"idx": it["idx"], "split": it["split"], "row": it["row"], "phrase": it["phrase"],
                       "condition": cond, "kind": CONDITIONS[cond][0], "level": CONDITIONS[cond][1],
                       "occlusion_achieved": info.get("occlusion_achieved", ""),
                       "box_frac": g.box_area_fraction(it["bbox"], hw), "phrase_ok": minfo["phrase_ok"]}
                for v, m in maps.items():
                    r, c = g.peak_cell(m)
                    rec[f"{v}_hit"] = g.pointing_hit(m, it["bbox"], hw)
                    rec[f"{v}_energy"] = g.energy_in_box(m, it["bbox"], hw)
                    rec[f"{v}_peak"] = f"{r},{c}"
                records.append(rec)
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=list(rec))
                    writer.writeheader()
                writer.writerow(rec)
            if n_done % 25 == 0 or n_done == len(items):
                el = time.perf_counter() - t0
                print(f"  {n_done}/{len(items)} items  {el:.0f}s", flush=True)
    elapsed_a = time.perf_counter() - t0

    # Per condition: CIs for every map; for occlusion also how much area was really covered.
    by_cond = defaultdict(list)
    for r in records:
        by_cond[r["condition"]].append(r)
    summary = {}
    for cond, rs in by_cond.items():
        summary[cond] = {"n": len(rs), "box_frac": ci([r["box_frac"] for r in rs])}
        for v in VARIANTS:
            summary[cond][v] = {"hit": ci([float(r[f"{v}_hit"]) for r in rs]),
                                "energy": ci([r[f"{v}_energy"] for r in rs])}
        if CONDITIONS[cond][0] == "occlusion":
            ach = [r["occlusion_achieved"] for r in rs]
            summary[cond]["occlusion_achieved_mean"] = float(np.mean(ach))
            summary[cond]["occlusion_short_by_gt_2pts"] = int(sum(a < CONDITIONS[cond][1] - 0.02 for a in ach))
    # Paired test per level: same items clean vs perturbed, for D and D*.
    mcnemar = {}
    for v in ["D", "Dstar"]:
        clean_v = {r["idx"]: r[f"{v}_hit"] for r in by_cond["clean"]}
        ids = sorted(clean_v)
        for cond, rs in by_cond.items():
            if cond == "clean":
                continue
            lvl = {r["idx"]: r[f"{v}_hit"] for r in rs}
            b, c, p = g.mcnemar_exact([clean_v[i] for i in ids], [lvl[i] for i in ids])
            mcnemar.setdefault(v, {})[cond] = {"clean_only_hits": b, "level_only_hits": c, "p": p}
    for kind in TYPES:
        line_plot(kind, summary, out / "plots" / f"pointing_hit_{kind}.png")

    # ---- Part B
    counts = same_category_counts(items, args.coco_ann)
    with open(out / "part_b_per_item.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(counts[0]))
        w.writeheader()
        w.writerows(counts)
    # Part B reuses the clean Part A hits; no extra forward passes.
    clean = {r["idx"]: r for r in by_cond["clean"]}
    part_b = {}
    for name, _, _ in BINS:
        ids = [c["idx"] for c in counts if c["bin"] == name]
        part_b[name] = {"n": len(ids), **{v: ci([float(clean[i][f"{v}_hit"]) for i in ids])
                                          for v in ["Dstar", "D", "C", "center"]}}
    unmatched = sum(c["bin"] == "" for c in counts)

    # ---- report
    # summary.md: Part A tables, McNemar table, plots, then the Part B table.
    L = ["# Noise sweep (Part A) and same-category clutter (Part B)", "",
         f"Run {stamp} · `{MODEL_ID}` on {viz.device} · no image splitting · middle layers "
         f"{MID_LAYERS[0]}-{MID_LAYERS[-1]} · maps from `eval/maps.py` · test set = seed-1 held-out RefCOCO "
         f"sample ({len(items)} items, `{args.heldout_csv}`) · seeds `{json.dumps(SEEDS)}` (per-item seeds shared "
         f"across conditions) · 95% bootstrap CIs · Part A: {len(CONDITIONS) * len(items) * 2} forward passes "
         f"in {elapsed_a:.0f} s", "",
         "Pointing hit = peak 8x8 cell center inside the box. Energy-in-box = share of the upsampled map inside "
         "the box; a flat map scores the box-area share (mean shown per condition). The box is never perturbed; "
         "occlusion rectangles never overlap it.", "",
         "## Part A: pointing hit", "",
         "| condition | " + " | ".join(SHORT.get(v, v) for v in VARIANTS) + " |", "|---|" + "---|" * len(VARIANTS)]
    for cond in CONDITIONS:
        L.append(f"| {cond} | " + " | ".join(pct(summary[cond][v]["hit"]) for v in VARIANTS) + " |")
    L += ["", "## Part A: energy-in-box", "",
          "| condition | flat-map level | " + " | ".join(SHORT.get(v, v) for v in VARIANTS) + " |",
          "|---|---|" + "---|" * len(VARIANTS)]
    for cond in CONDITIONS:
        L.append(f"| {cond} | {summary[cond]['box_frac'][0]:.3f} | "
                 + " | ".join(num(summary[cond][v]["energy"]) for v in VARIANTS) + " |")
    L += ["", "## Part A: clean vs each level, exact McNemar on pointing hit (same items)", "",
          "| level | D: hit only clean | D: hit only at level | D p | D*: hit only clean | D*: hit only at level | D* p |",
          "|---|---|---|---|---|---|---|"]
    for cond in mcnemar["D"]:
        m, ms = mcnemar["D"][cond], mcnemar["Dstar"][cond]
        L.append(f"| {cond} | {m['clean_only_hits']} | {m['level_only_hits']} | {m['p']:.2g} | "
                 f"{ms['clean_only_hits']} | {ms['level_only_hits']} | {ms['p']:.2g} |")
    occ = [c for c in CONDITIONS if CONDITIONS[c][0] == "occlusion"]
    L += ["", "Occlusion coverage achieved (mean): " + ", ".join(
        f"{c}: {summary[c]['occlusion_achieved_mean']:.1%} ({summary[c]['occlusion_short_by_gt_2pts']} items "
        f">2 pts short, box too large)" for c in occ), "",
          "![noise](plots/pointing_hit_noise.png)", "", "![blur](plots/pointing_hit_blur.png)", "",
          "![occlusion](plots/pointing_hit_occlusion.png)", "",
          "![one item under every condition](conditions_example.png)", "",
          "## Part B: pointing hit by number of same-category COCO instances (clean images)", "",
          "| same-category instances | n | D* | D | C | center |", "|---|---|---|---|---|---|"]
    for name, _, _ in BINS:
        pb = part_b[name]
        L.append(f"| {name} | {pb['n']} | {pct(pb['Dstar'])} | {pct(pb['D'])} | {pct(pb['C'])} | {pct(pb['center'])} |")
    L += ["", f"Target matched to its COCO 2014 annotation by box IoU >= 0.9 ({len(items) - unmatched}/"
              f"{len(items)} matched); count = non-crowd instances of that category in the image, target "
              f"included."]
    (out / "summary.md").write_text("\n".join(L) + "\n")
    (out / "summary.json").write_text(json.dumps(
        {"config": config, "part_a": summary, "mcnemar_D_clean_vs_level": mcnemar, "part_b": part_b,
         "part_b_unmatched": unmatched, "elapsed_part_a_s": elapsed_a}, indent=2))
    print("\n".join(L))
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
