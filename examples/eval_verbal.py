"""Intervention (Part C): SmolVLM's verbal 3x3 answer vs reading the location off attention.

Test set: the seed-1 held-out RefCOCO items. Conditions: clean and the middle
level of each perturbation (noise 0.2, blur 4, occlusion 25%), with images
built by eval/perturb.py using the same per-item seeds as eval_noise.py, so the
images are identical to Part A's.

Per item x condition:
  verbal      greedy answer (max_new_tokens 8) to VERBAL_TEMPLATE, parsed to one
              of 9 regions; unparseable counts as wrong.
  D*-readout  3x3 region containing the center of D*'s peak 8x8 cell (primary
              attention readout; D* = eval/maps.py "Dstar", chosen on dev data).
  D-readout   same for the original D (comparison).
  C-readout   same for C.
  always-center baseline.
  Ground truth = 3x3 region containing the box center.

Reports accuracy (95% bootstrap CIs), exact McNemar D*-readout (and D, C) vs
verbal, the unparseable rate, verbal accuracy split by D*'s (and D's) pointing hit, compute per
method, and 8 failure-case contact sheets.

Usage (scripts/reproduce.sh runs every step in order and fills in the paths)
-----
    conda activate lav
    python examples/eval_verbal.py --heldout-csv outputs/refcoco/<TEST>/per_item.csv             # 500 items x 4 conditions
    (add --limit 3 for a smoke run)

Outputs: outputs/intervention_1/<timestamp>/.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from lerobot_attention_visualizer import SmolVLMAttention
from lerobot_attention_visualizer.eval import grounding as g
from lerobot_attention_visualizer.eval.heldout import load_items
from lerobot_attention_visualizer.eval.maps import GENERIC_PROMPT, MID_LAYERS, TEMPLATE, compute_maps
from lerobot_attention_visualizer.eval.perturb import apply_condition
from lerobot_attention_visualizer.eval.verbal import (
    REGIONS,
    VERBAL_TEMPLATE,
    box_region,
    generate_answer,
    parse_region,
    peak_region,
)
from lerobot_attention_visualizer.visualizer.overlay import patch_heatmap_to_image

MODEL_ID = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
# perturb_item_base must match eval_noise.py so the perturbed images are identical.
SEEDS = {"global": 0, "perturb_item_base": 1000, "bootstrap": 0, "bootstrap_diff": 1}
CONDITIONS = ["clean", "noise_0.2", "blur_4", "occlusion_25"]
METHODS = ["verbal", "Dstar_readout", "D_readout", "C_readout", "always_center"]
MAX_NEW_TOKENS = 8
N_SHEETS_EACH = 4


def ci(values) -> list[float]:
    """[mean, lo, hi] 95% bootstrap CI with the fixed bootstrap seed."""
    return list(g.bootstrap_ci(values, seed=SEEDS["bootstrap"]))


def pct(c) -> str:
    """Format a [mean, lo, hi] triple as 'mean% [lo%, hi%]'."""
    return f"{c[0]:.1%} [{c[1]:.1%}, {c[2]:.1%}]"


def diff_ci(a, b, n_boot: int = 2000) -> list[float]:
    """Bootstrap CI of mean(a) - mean(b) for two independent groups."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.size == 0 or b.size == 0:
        return [float("nan")] * 3
    rng = np.random.default_rng(SEEDS["bootstrap_diff"])
    # Resample each group separately (they are different items), n_boot times.
    d = a[rng.integers(0, a.size, (n_boot, a.size))].mean(1) - b[rng.integers(0, b.size, (n_boot, b.size))].mean(1)
    lo, hi = np.quantile(d, [0.025, 0.975])
    return [float(a.mean() - b.mean()), float(lo), float(hi)]


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and torch (CPU and CUDA) RNGs."""
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def failure_sheet(img: np.ndarray, rec: dict, d_map: torch.Tensor, path: Path) -> None:
    """Image + box + 3x3 grid | D* overlay with peak cell; caption with both answers."""
    h, w = img.shape[:2]
    x, y, bw, bh = json.loads(rec["bbox"])

    def decorate(im: Image.Image) -> Image.Image:
        """Draw the white 3x3 region grid and the green target box."""
        d = ImageDraw.Draw(im)
        for k in (1, 2):
            d.line([k * w / 3, 0, k * w / 3, h], fill=(255, 255, 255), width=2)
            d.line([0, k * h / 3, w, k * h / 3], fill=(255, 255, 255), width=2)
        d.rectangle([x, y, x + bw, y + bh], outline=(0, 255, 0), width=4)
        return im

    left = decorate(Image.fromarray(img))
    # D* is a difference map (negative where the generic prompt attends more);
    # display only its positive part so the colour scale is not washed out.
    heat = patch_heatmap_to_image(d_map.clamp_min(0), (h, w))
    # Simple black->red->yellow->white ramp, blended 50/50 with the image.
    r_, g_, b_ = (np.clip(heat * 3 - k, 0, 1) for k in (0, 1, 2))
    right = Image.fromarray((0.5 * img + 0.5 * (np.stack([r_, g_, b_], -1) * 255)).astype(np.uint8))
    # Cyan outline on D*'s peak 8x8 cell (the cell the readout uses).
    pr, pc = g.peak_cell(d_map)
    ImageDraw.Draw(right).rectangle([pc * w / 8, pr * h / 8, (pc + 1) * w / 8, (pr + 1) * h / 8],
                                    outline=(0, 255, 255), width=4)
    right = decorate(right)
    # Both panels at 360 px wide, side by side, with a text caption below.
    pw = 360
    left = left.resize((pw, round(h * pw / w)))
    right = right.resize((pw, round(h * pw / w)))
    lines = [
        f"[{rec['condition']}] '{rec['phrase'][:60]}'   truth: {rec['gt_region']}",
        f"verbal: '{rec['verbal_raw'][:40]}' -> {rec['verbal_parsed'] or 'UNPARSEABLE'} "
        f"({'right' if rec['verbal_correct'] else 'WRONG'})",
        f"D* (positive part shown) readout: {rec['Dstar_region']} ({'right' if rec['Dstar_readout_correct'] else 'WRONG'}), "
        f"D* pointing hit: {rec['Dstar_hit']}   (orig. D readout: {rec['D_region']})",
    ]
    sheet = Image.new("RGB", (2 * pw, left.height + 16 * len(lines) + 8), "white")
    sheet.paste(left, (0, 0))
    sheet.paste(right, (pw, 0))
    d = ImageDraw.Draw(sheet)
    for i, t in enumerate(lines):
        d.text((6, left.height + 4 + 16 * i), t, fill="black")
    sheet.save(path)


def main() -> None:
    """Run verbal answers and attention readouts on every item x condition, then write the report."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--heldout-csv", type=Path, required=True,
                    help="per_item.csv of the seed-1 held-out eval_refcoco.py run (read only)")
    ap.add_argument("--out", type=Path, default=Path("outputs/intervention_1"))
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    # Seed, make a timestamped output dir, and record the full config next to the results.
    seed_everything(SEEDS["global"])
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = args.out / stamp
    (out / "failure_cases").mkdir(parents=True, exist_ok=True)
    config = {"timestamp": stamp, "model": MODEL_ID, "image_splitting": False,
              "mid_layers": [MID_LAYERS[0], MID_LAYERS[-1]], "map_template": TEMPLATE,
              "generic_prompt": GENERIC_PROMPT, "verbal_prompt": VERBAL_TEMPLATE,
              "decoding": {"do_sample": False, "max_new_tokens": MAX_NEW_TOKENS}, "regions": REGIONS,
              "conditions": CONDITIONS, "seeds": SEEDS,
              "seed_rule": "perturbation seed = perturb_item_base + idx (same as eval_noise.py)",
              "test_set": str(args.heldout_csv), "torch": torch.__version__, "cuda": torch.version.cuda}
    (out / "run_config.json").write_text(json.dumps(config, indent=2))
    print(f"seeds: {SEEDS}")

    items = load_items(args.heldout_csv, args.limit)
    viz = SmolVLMAttention(MODEL_ID)
    t_maps, t_gen = [], []
    # kept: (failure kind, is_clean) -> up to N_SHEETS_EACH (image, record, D* map) for contact sheets.
    records, kept = [], {}
    torch.cuda.reset_peak_memory_stats()
    # Rows are written as they are produced, so a crash still leaves a usable per_item.csv.
    with open(out / "per_item.csv", "w", newline="") as f:
        writer = None
        for n_done, it in enumerate(items, 1):
            hw = it["image"].shape[:2]
            for cond in CONDITIONS:
                img, _ = apply_condition(it["image"], cond, it["bbox"], SEEDS["perturb_item_base"] + it["idx"])
                # Time the map forwards and the verbal generate() separately; sync so GPU work is counted.
                torch.cuda.synchronize()
                t = time.perf_counter()
                maps, _ = compute_maps(viz, img, it["phrase"])
                torch.cuda.synchronize()
                t_maps.append(time.perf_counter() - t)
                t = time.perf_counter()
                raw = generate_answer(viz, img, VERBAL_TEMPLATE.format(phrase=it["phrase"]), MAX_NEW_TOKENS)
                torch.cuda.synchronize()
                t_gen.append(time.perf_counter() - t)

                # Score verbal answer and each map's readout against the region of the box center.
                gt = box_region(it["bbox"], hw)
                parsed = parse_region(raw)
                rec = {"idx": it["idx"], "split": it["split"], "row": it["row"], "phrase": it["phrase"],
                       "condition": cond, "bbox": json.dumps([round(v, 1) for v in it["bbox"]]),
                       "gt_region": gt, "verbal_raw": raw, "verbal_parsed": parsed or "",
                       "verbal_parseable": parsed is not None, "verbal_correct": parsed == gt,
                       "Dstar_region": peak_region(maps["Dstar"], hw),
                       "D_region": peak_region(maps["D"], hw), "C_region": peak_region(maps["C"], hw),
                       "Dstar_peak": "%d,%d" % g.peak_cell(maps["Dstar"]),
                       "Dstar_hit": g.pointing_hit(maps["Dstar"], it["bbox"], hw),
                       "D_peak": "%d,%d" % g.peak_cell(maps["D"]), "D_hit": g.pointing_hit(maps["D"], it["bbox"], hw)}
                rec["Dstar_readout_correct"] = rec["Dstar_region"] == gt
                rec["D_readout_correct"] = rec["D_region"] == gt
                rec["C_readout_correct"] = rec["C_region"] == gt
                rec["always_center_correct"] = gt == "center"
                records.append(rec)
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=list(rec))
                    writer.writeheader()
                writer.writerow(rec)
                # Candidate failure cases (clean first; others fill in if needed).
                kind = ("Dstar_right_verbal_wrong" if rec["Dstar_readout_correct"] and not rec["verbal_correct"] else
                        "Dstar_wrong_verbal_right" if rec["verbal_correct"] and not rec["Dstar_readout_correct"]
                        else None)
                if kind:
                    pool = kept.setdefault((kind, cond == "clean"), [])
                    if len(pool) < N_SHEETS_EACH:
                        pool.append((img, rec, maps["Dstar"]))
            # Progress line every 25 items.
            if n_done % 25 == 0 or n_done == len(items):
                print(f"  {n_done}/{len(items)} items  maps {np.mean(t_maps) * 1e3:.0f} ms  "
                      f"generate {np.mean(t_gen) * 1e3:.0f} ms", flush=True)

    # ---- failure-case sheets: 4 of each kind, clean preferred
    n_sheet = 0
    for kind in ["Dstar_right_verbal_wrong", "Dstar_wrong_verbal_right"]:
        pool = kept.get((kind, True), []) + kept.get((kind, False), [])
        for img, rec, dmap in pool[:N_SHEETS_EACH]:
            n_sheet += 1
            failure_sheet(img, rec, dmap, out / "failure_cases" / f"{n_sheet:02d}_{kind}_{rec['condition']}_idx{rec['idx']}.png")

    # ---- summary: per condition, accuracy CIs, McNemar vs verbal, and verbal accuracy split by map hit
    by_cond = defaultdict(list)
    for r in records:
        by_cond[r["condition"]].append(r)
    res = {}
    for cond, rs in by_cond.items():
        acc = {"verbal": ci([float(r["verbal_correct"]) for r in rs]),
               "Dstar_readout": ci([float(r["Dstar_readout_correct"]) for r in rs]),
               "D_readout": ci([float(r["D_readout_correct"]) for r in rs]),
               "C_readout": ci([float(r["C_readout_correct"]) for r in rs]),
               "always_center": ci([float(r["always_center_correct"]) for r in rs])}
        res[cond] = {"n": len(rs), "accuracy": acc,
                     "unparseable": ci([float(not r["verbal_parseable"]) for r in rs])}
        # Paired test on the same items: b = map right / verbal wrong, c = the reverse.
        for m in ["Dstar", "D", "C"]:
            b, c, p = g.mcnemar_exact([r[f"{m}_readout_correct"] for r in rs], [r["verbal_correct"] for r in rs])
            res[cond][f"mcnemar_{m}_vs_verbal"] = {"map_only": b, "verbal_only": c, "p": p}
        # Is the model more often verbally right when its attention peak lands inside the box?
        for m in ["Dstar", "D"]:
            hit = [float(r["verbal_correct"]) for r in rs if r[f"{m}_hit"]]
            miss = [float(r["verbal_correct"]) for r in rs if not r[f"{m}_hit"]]
            res[cond][f"split_by_{m}_hit"] = {"hit": {"n": len(hit), "acc": ci(hit)},
                                              "miss": {"n": len(miss), "acc": ci(miss)},
                                              "diff_hit_minus_miss": diff_ci(hit, miss)}
        res[cond].update({
                     "verbal_answer_counts": dict(Counter(r["verbal_parsed"] or "UNPARSEABLE" for r in rs)),
                     "gt_region_counts": dict(Counter(r["gt_region"] for r in rs))})
    compute = {"maps_D_ms_mean": float(np.mean(t_maps) * 1e3), "maps_D_ms_p50": float(np.median(t_maps) * 1e3),
               "verbal_generate_ms_mean": float(np.mean(t_gen) * 1e3),
               "verbal_generate_ms_p50": float(np.median(t_gen) * 1e3),
               "peak_gpu_mem_gib": torch.cuda.max_memory_allocated() / 2**30,
               "n_calls_each": len(t_maps)}
    raw_examples = Counter(r["verbal_raw"] for r in records if not r["verbal_parseable"]).most_common(8)

    # ---- summary.md: Markdown tables built line by line in L
    L = ["# Intervention: verbal 3x3 answer vs attention readout", "",
         f"Run {stamp} · `{MODEL_ID}` on {viz.device} · no image splitting · middle layers "
         f"{MID_LAYERS[0]}-{MID_LAYERS[-1]} · maps from `eval/maps.py` · test set = seed-1 held-out RefCOCO "
         f"sample ({len(items)} items) · seeds `{json.dumps(SEEDS)}` · 95% bootstrap CIs", "",
         f"Verbal prompt: \"{VERBAL_TEMPLATE}\" (greedy, max_new_tokens {MAX_NEW_TOKENS}; unparseable = wrong). "
         "Ground truth = 3x3 region containing the box center. D*/D/C readout = 3x3 region containing the "
         "center of the map's peak 8x8 cell. D* (= C/sum C - G/sum G, chosen on dev data only) is the primary "
         "attention readout; D and C are shown for comparison.", "",
         "## Accuracy", "",
         "| condition | verbal | D*-readout | D-readout | C-readout | always-center | verbal unparseable |",
         "|---|---|---|---|---|---|---|"]
    for cond in CONDITIONS:
        a = res[cond]["accuracy"]
        L.append(f"| {cond} | {pct(a['verbal'])} | {pct(a['Dstar_readout'])} | {pct(a['D_readout'])} | "
                 f"{pct(a['C_readout'])} | {pct(a['always_center'])} | {pct(res[cond]['unparseable'])} |")
    L += ["", "Chance for a uniform guess over 9 regions = 11.1%; always-center scores the share of targets "
              "whose box center is in the center region.", "",
          "## Exact McNemar vs verbal (paired, same items)", "",
          "| condition | readout | readout right, verbal wrong | verbal right, readout wrong | p |",
          "|---|---|---|---|---|"]
    for cond in CONDITIONS:
        for m, name in [("Dstar", "D*"), ("D", "D"), ("C", "C")]:
            mm = res[cond][f"mcnemar_{m}_vs_verbal"]
            L.append(f"| {cond} | {name} | {mm['map_only']} | {mm['verbal_only']} | {mm['p']:.2g} |")
    L += ["", "## Does attention predict when the verbal answer is wrong?", "",
          "| condition | split by | verbal acc. when map's pointing hit | n | verbal acc. when pointing miss | n | "
          "difference [95% CI] |", "|---|---|---|---|---|---|---|"]
    for cond in CONDITIONS:
        for m, name in [("Dstar", "D*"), ("D", "D")]:
            sp = res[cond][f"split_by_{m}_hit"]
            h, mi, d = sp["hit"], sp["miss"], sp["diff_hit_minus_miss"]
            L.append(f"| {cond} | {name} | {pct(h['acc'])} | {h['n']} | {pct(mi['acc'])} | {mi['n']} | "
                     f"{d[0]:+.1%} [{d[1]:+.1%}, {d[2]:+.1%}] |")
    L += ["", "## Verbal answer distribution (parsed) vs ground-truth regions", "",
          "| region | " + " | ".join(f"{c} verbal" for c in CONDITIONS) + " | ground truth |",
          "|---|" + "---|" * (len(CONDITIONS) + 1)]
    for reg in REGIONS + ["UNPARSEABLE"]:
        L.append(f"| {reg} | " + " | ".join(str(res[c]["verbal_answer_counts"].get(reg, 0)) for c in CONDITIONS)
                 + f" | {res['clean']['gt_region_counts'].get(reg, '') if reg != 'UNPARSEABLE' else ''} |")
    L += ["", "Most common unparseable raw answers: " + (", ".join(f"`{t}` x{n}" for t, n in raw_examples) or "none"),
          "", "## Compute (GB10, bf16, eager attention, per item x condition)", "",
          "| method | what runs | mean ms | median ms |", "|---|---|---|---|",
          f"| D* / D / C readout | 2 forward passes (prompt + generic), output_attentions, no generation | "
          f"{compute['maps_D_ms_mean']:.0f} | {compute['maps_D_ms_p50']:.0f} |",
          f"| verbal | 1 generate() call, greedy, <= {MAX_NEW_TOKENS} new tokens | "
          f"{compute['verbal_generate_ms_mean']:.0f} | {compute['verbal_generate_ms_p50']:.0f} |", "",
          f"Peak GPU memory {compute['peak_gpu_mem_gib']:.2f} GiB; {compute['n_calls_each']} calls of each. "
          "D*, D and C all come from the same two forwards (no extra cost).", "",
          "## Failure cases", ""]
    for p in sorted((out / "failure_cases").glob("*.png")):
        L.append(f"![{p.stem}](failure_cases/{p.name})")
    (out / "summary.md").write_text("\n".join(L) + "\n")
    (out / "summary.json").write_text(json.dumps({"config": config, "results": res, "compute": compute,
                                                  "unparseable_examples": raw_examples}, indent=2))
    print("\n".join(L))
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
