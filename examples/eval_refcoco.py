"""Score SmolVLM prompt->image attention against RefCOCO / RefCOCO+ boxes.

For each sampled (image, referring phrase, box) it prompts
"Where is the {phrase}?", reduces the decoder attention to 8x8 maps four ways
(A-D) plus two baselines, and scores each map against the human-labeled box:

  A       all prompt tokens, all 32 layers   (SmolVLMAttention.heatmap() default)
  B       phrase tokens, all layers
  C       phrase tokens, middle layers 8-23
  D       C / attention under a generic prompt (relative attention)
  center  Gaussian at the image center
  random  uniform random map

Metrics: pointing hit (peak cell center inside the box) and energy-in-box
(share of heat inside the box; chance = box area fraction). D* (key "Dstar",
see eval/maps.py) is also scored and written to per_item.csv, but is not in
the summary tables.

Seed 0 is the dev sample; seed 1 with --exclude-csv <seed-0 per_item.csv> is
the held-out sample (no image shared with dev).

Usage
-----
    conda activate lav
    python examples/eval_refcoco.py                 # 250 + 250 items, 50 dev sheets
    python examples/eval_refcoco.py --per-split 5   # quick smoke run

Outputs go to outputs/refcoco/<timestamp>/: per_item.csv, summary.json,
summary.md, dev/NNN.jpg.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from lerobot_attention_visualizer import SmolVLMAttention
from lerobot_attention_visualizer.eval import grounding as g
from lerobot_attention_visualizer.eval.maps import MID_LAYERS, TEMPLATE, compute_maps
from lerobot_attention_visualizer.visualizer.overlay import patch_heatmap_to_image

# HF repos for the two datasets; both use the "val" split.
SPLITS = {"refcoco": "lmms-lab-encoder/RefCOCO", "refcoco+": "lmms-lab-encoder/RefCOCOplus"}
VARIANTS = ["A", "B", "C", "D", "center", "random"]
# Paired McNemar tests in the summary: (first, second) map names.
PAIRS = [("D", "A"), ("D", "C"), ("C", "B"), ("A", "center"), ("B", "center"), ("C", "center"), ("D", "center")]


def sample_split(
    name: str, repo: str, n: int, seed: int, exclude: set[str] = frozenset()
) -> tuple[list[dict], int]:
    """n rows from the val split: distinct images, boxes >= one 8x8 cell.

    `exclude` holds image keys (file_name minus the _<k>.jpg suffix) that must
    not be sampled, e.g. every image used by an earlier run.
    """
    from datasets import load_dataset

    # Walk the rows in a seeded random order; read metadata first so images are
    # only decoded for rows that pass the cheap checks.
    ds = load_dataset(repo, split="val")
    meta = ds.select_columns(["file_name", "bbox", "answer"])
    order = np.random.default_rng(seed).permutation(len(ds))
    picked, seen, skipped_small = [], set(), 0
    for i in order:
        row = meta[int(i)]
        # file_name is COCO_train2014_<id>_<k>.jpg; one object per image.
        image_key = row["file_name"].rsplit("_", 1)[0]
        phrase = (row["answer"] or [""])[0].strip()
        if image_key in seen or image_key in exclude or not phrase:
            continue
        # A box smaller than one grid cell can't be resolved by an 8x8 map.
        full = ds[int(i)]
        img = full["image"]
        w, h = img.size
        if g.box_area_fraction(row["bbox"], (h, w)) < 1 / 64:
            skipped_small += 1
            continue
        seen.add(image_key)
        picked.append({"split": name, "row": int(i), "file_name": row["file_name"],
                       "phrase": phrase, "bbox": list(row["bbox"]), "image": img})
        if len(picked) == n:
            break
    print(f"{name}: sampled {len(picked)} items, skipped {skipped_small} boxes smaller than one cell")
    return picked, skipped_small


def score_item(viz: SmolVLMAttention, item: dict, rng: np.random.Generator) -> tuple[dict, dict]:
    """Return (maps, record) for one item."""
    image = np.array(item["image"].convert("RGB"))
    hw = image.shape[:2]

    # A uses every prompt token; B-D and D* only the phrase tokens; D and D*
    # also run the generic prompt on the same image. Shared definition: eval/maps.py.
    # The raw generic map is an ingredient, not a scored variant, so drop it.
    maps, info = compute_maps(viz, image, item["phrase"])
    maps.pop("generic")
    rows, phrase_ok = info["phrase_rows"], info["phrase_ok"]
    maps["center"] = g.center_baseline()
    maps["random"] = g.random_baseline(rng)

    # One CSV row: item metadata, then hit / energy / peak cell for every map.
    record = {"split": item["split"], "row": item["row"], "file_name": item["file_name"],
              "phrase": item["phrase"], "phrase_tokens": int(rows.numel()), "phrase_ok": phrase_ok,
              "img_h": hw[0], "img_w": hw[1], "bbox": json.dumps([round(v, 1) for v in item["bbox"]]),
              "box_frac": g.box_area_fraction(item["bbox"], hw)}
    for v, m in maps.items():
        r, c = g.peak_cell(m)
        record[f"{v}_hit"] = g.pointing_hit(m, item["bbox"], hw)
        record[f"{v}_energy"] = g.energy_in_box(m, item["bbox"], hw)
        record[f"{v}_peak"] = f"{r},{c}"
    return maps, record


def contact_sheet(item: dict, maps: dict, record: dict, path: Path) -> None:
    """Image with GT box, then overlays for A-D, each tagged hit/miss."""
    # Shrink to 320 px wide and scale the box to match.
    img = item["image"].convert("RGB")
    scale = 320 / img.width
    small = np.array(img.resize((320, max(1, round(img.height * scale)))))
    x, y, w, h = (v * scale for v in item["bbox"])
    panels = []
    base = Image.fromarray(small)
    ImageDraw.Draw(base).rectangle([x, y, x + w, y + h], outline=(0, 255, 0), width=3)
    panels.append(("GT: " + item["phrase"][:40], base))
    for v in ["A", "B", "C", "D"]:
        # Upsample the 8x8 map and color it with a black-red-yellow-white ramp.
        heat = patch_heatmap_to_image(maps[v], small.shape[:2])
        r, gch, b = (np.clip(heat * 3 - k, 0, 1) for k in (0, 1, 2))
        hr = (np.stack([r, gch, b], -1) * 255).astype(np.uint8)
        im = Image.fromarray((0.5 * small + 0.5 * hr).astype(np.uint8))
        ImageDraw.Draw(im).rectangle([x, y, x + w, y + h], outline=(0, 255, 0), width=2)
        tag = "HIT" if record[f"{v}_hit"] else "miss"
        panels.append((f"{v}: {tag}  energy {record[f'{v}_energy']:.2f}", im))
    # Lay the panels out in one row under an 18 px title strip.
    pw, ph = panels[0][1].size
    sheet = Image.new("RGB", (pw * len(panels), ph + 18), "white")
    draw = ImageDraw.Draw(sheet)
    for i, (title, im) in enumerate(panels):
        sheet.paste(im, (i * pw, 18))
        draw.text((i * pw + 4, 3), title, fill="black")
    sheet.save(path, quality=90)


def summarize(records: list[dict], out: Path, meta: dict) -> None:
    """Write summary.json / summary.md: per-split CI tables plus paired tests."""
    # Report all items together and each dataset on its own.
    groups = {"all": records}
    for s in SPLITS:
        groups[s] = [r for r in records if r["split"] == s]
    summary = {"meta": meta, "groups": {}, "paired_hit_tests": {}}
    lines = ["# SmolVLM prompt->image attention on RefCOCO / RefCOCO+ (val)", "",
             f"Run: {meta['timestamp']} · model `{meta['model']}` · {len(records)} items · "
             f"template `{TEMPLATE}` · mid layers {MID_LAYERS[0]}-{MID_LAYERS[-1]}", ""]
    for gname, rs in groups.items():
        if not rs:
            continue
        # Mean box area is the energy-in-box score of a flat map.
        chance = g.bootstrap_ci([r["box_frac"] for r in rs])
        summary["groups"][gname] = {"n": len(rs), "box_frac_mean": chance[0], "variants": {}}
        lines += [f"## {gname} (n={len(rs)}; mean box area = {chance[0]:.1%} of image = energy chance level)", "",
                  "| variant | pointing hit [95% CI] | energy-in-box [95% CI] |", "|---|---|---|"]
        for v in VARIANTS:
            hit = g.bootstrap_ci([float(r[f"{v}_hit"]) for r in rs])
            en = g.bootstrap_ci([r[f"{v}_energy"] for r in rs])
            summary["groups"][gname]["variants"][v] = {"hit": hit, "energy": en}
            lines.append(f"| {v} | {hit[0]:.1%} [{hit[1]:.1%}, {hit[2]:.1%}] | "
                         f"{en[0]:.3f} [{en[1]:.3f}, {en[2]:.3f}] |")
        lines.append("")
    # Same items under both maps, so compare hits pairwise rather than by CI overlap.
    lines += ["## Paired pointing-hit comparisons (all items, exact McNemar)", "",
              "| comparison | first wins | second wins | p |", "|---|---|---|---|"]
    for a, b in PAIRS:
        bw, cw, p = g.mcnemar_exact([r[f"{a}_hit"] for r in records], [r[f"{b}_hit"] for r in records])
        summary["paired_hit_tests"][f"{a}_vs_{b}"] = {"first_wins": bw, "second_wins": cw, "p": p}
        lines.append(f"| {a} vs {b} | {bw} | {cw} | {p:.2g} |")
    bad = sum(not r["phrase_ok"] for r in records)
    lines += ["", f"Phrase-token lookup fell back to all prompt tokens on {bad} item(s).",
              f"Skipped boxes smaller than one 8x8 cell: {meta['skipped_note']}"]
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> None:
    """Sample items, score every map on each, write CSV, contact sheets and summary."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-split", type=int, default=250)
    ap.add_argument("--dev", type=int, default=50, help="contact sheets for the first N items")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("outputs/refcoco"))
    ap.add_argument("--exclude-csv", type=Path, nargs="*", default=[],
                    help="per_item.csv files from earlier runs; their images are never sampled")
    args = ap.parse_args()

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = args.out / stamp
    (out / "dev").mkdir(parents=True, exist_ok=True)

    # Images used by earlier runs (e.g. the dev sample) are kept out of this one.
    exclude = set()
    for path in args.exclude_csv:
        with open(path) as f:
            exclude |= {r["file_name"].rsplit("_", 1)[0] for r in csv.DictReader(f)}
    if exclude:
        print(f"excluding {len(exclude)} images from {len(args.exclude_csv)} earlier run(s)")

    items, skipped = [], {}
    for name, repo in SPLITS.items():
        picked, skipped[name] = sample_split(name, repo, args.per_split, args.seed, exclude)
        items += picked
    # Interleave splits so the dev set mixes RefCOCO and RefCOCO+.
    items = [it for pair in zip(items[: args.per_split], items[args.per_split:]) for it in pair] + \
        items[2 * min(args.per_split, len(items) // 2):]

    # The rng only feeds the random baseline map.
    viz = SmolVLMAttention()
    rng = np.random.default_rng(args.seed)
    records, t0 = [], time.perf_counter()
    with open(out / "per_item.csv", "w", newline="") as f:
        # Write each row as it is scored so a crash still leaves partial results;
        # the header comes from the first record's keys.
        writer = None
        for i, item in enumerate(items):
            maps, rec = score_item(viz, item, rng)
            rec = {"idx": i, **rec}
            records.append(rec)
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=list(rec))
                writer.writeheader()
            writer.writerow(rec)
            if i < args.dev:
                contact_sheet(item, maps, rec, out / "dev" / f"{i:03d}.jpg")
            # Progress line every 25 items.
            if (i + 1) % 25 == 0 or i + 1 == len(items):
                el = time.perf_counter() - t0
                print(f"  {i + 1}/{len(items)} items  {el:.0f}s  ({el / (i + 1):.2f}s/item)", flush=True)

    meta = {"timestamp": stamp, "model": "HuggingFaceTB/SmolVLM2-500M-Video-Instruct",
            "device": viz.device, "seed": args.seed, "per_split": args.per_split,
            "excluded_images": len(exclude),
            "skipped_note": ", ".join(f"{k}: {v}" for k, v in skipped.items())}
    summarize(records, out, meta)
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
