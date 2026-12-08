"""Validation suite: is the SmolVLM prompt->image attention visualizer correct?

Runs five checks on the same model and map definitions as eval_refcoco.py
(SmolVLM2-500M, no image splitting, 8x8 grid, middle layers 8-23, variants A
and D from eval/maps.py):

  V0  token audit: 64 contiguous image tokens; prompt / phrase spans; the 8x8
      reshape is row-major (perturb one cell, see which token moves).
  V1  position sweep: one red square at each of the 64 cells x 3 jitters.
  V2  prompt switch: red square + blue circle; does the peak follow the text?
  V3  flip equivariance on 100 held-out RefCOCO items.
  V4  model randomization (Adebayo et al. 2018): re-init the decoder layers,
      rerun V1 with D; hit rate should collapse toward chance.

PASS / FAIL criteria are fixed in CRITERIA below before anything runs.

Usage (scripts/reproduce.sh runs every step in order and fills in the paths)
-----
    conda activate lav
    python examples/validate_attention.py --heldout-csv outputs/refcoco/<TEST>/per_item.csv

Writes outputs/validation/<timestamp>/: summary.md, summary.json,
run_config.json, v0_audit.json, v1/v2/v3/v4 per-trial CSVs, figures/*.png.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from lerobot_attention_visualizer import SmolVLMAttention
from lerobot_attention_visualizer.eval import grounding as g
from lerobot_attention_visualizer.eval import validation as val
from lerobot_attention_visualizer.eval.maps import (
    GENERIC_PROMPT,
    MID_LAYERS,
    TEMPLATE,
    compute_maps,
    generic_map,
)

MODEL_ID = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
SEEDS = {"global": 0, "v0_perturb": 7, "v1_jitter": 101, "v2_layout": 202, "v4_reinit": 404, "bootstrap": 0}
JITTER_PX = 8  # |jitter| <= 8 px, so the square's center never leaves its cell
REPEATS = 3
V2_IMAGES = 100
V3_ITEMS = 100
VARIANTS = ["A", "D"]
CHANCE_EXACT = 1 / 64
# Written down before any results; main() turns each into a PASS / FAIL check.
CRITERIA = {
    "V0": "every forward has 64 contiguous image tokens, and in the perturbation test the "
          "row-major hypothesis gets >= 48/64 top-1 matches and more than 2x any alternative "
          "(transpose, vflip, hflip)",
    "V1": "for D, the 95% CI of the mean signed offset (drow and dcol) lies inside (-0.5, 0.5) "
          "cells, and the exact-hit rate exceeds every mis-wiring signature rate",
    "V2": "for D, the peak lands on the NAMED object more often than on the OTHER object "
          "(95% CIs do not overlap)",
    "V3": "mean Pearson r between hflip(map(img)) and map(hflip(img)) is higher than the "
          "no-flip control r between map(img) and map(hflip(img)) (95% CIs do not overlap)",
    "V4": "with re-initialized decoder layers, D's exact-hit rate 95% CI upper bound <= 5% "
          "(chance = 1/64 = 1.6%)",
}


def ci(values) -> list[float]:
    """[mean, lo, hi] bootstrap 95% CI with the fixed bootstrap seed."""
    return list(g.bootstrap_ci(values, seed=SEEDS["bootstrap"]))


def fmt(c, pct=True) -> str:
    """Format a CI as percentages, or as plain numbers (signed if any part is negative)."""
    if pct:
        return f"{c[0]:.1%} [{c[1]:.1%}, {c[2]:.1%}]"
    return f"{c[0]:+.3f} [{c[1]:+.3f}, {c[2]:+.3f}]" if c[0] < 0 or c[1] < 0 else f"{c[0]:.3f} [{c[1]:.3f}, {c[2]:.3f}]"


def write_csv(path: Path, rows: list[dict]) -> None:
    """Write dict rows to CSV, header from the first row's keys."""
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and torch (CPU and CUDA) RNGs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# V0 token audit
# ---------------------------------------------------------------------------
def v0_token_audit(viz: SmolVLMAttention, examples: list[tuple[str, np.ndarray, str]]) -> dict:
    """V0: dump token spans for each (name, image, phrase) and test the 8x8 reshape order."""
    # Record where the image, prompt and phrase tokens sit so a human can read
    # the spans and confirm the bookkeeping picks the right positions.
    out = {"examples": []}
    tok = viz.processor.tokenizer
    for name, image, phrase in examples:
        maps, info = compute_maps(viz, image, phrase)
        cols, prows, frows = info["image_cols"], info["prompt_rows"], info["phrase_rows"]
        ids = info["input_ids"]
        ex = {
            "name": name,
            "prompt": info["prompt"],
            "n_image_tokens": int(cols.numel()),
            "image_tokens_contiguous": bool((cols.diff() == 1).all()),
            "image_token_span": [int(cols[0]), int(cols[-1])],
            "tokens_before_image": tok.convert_ids_to_tokens(ids[int(cols[0]) - 2:int(cols[0])].tolist()),
            "token_after_image": tok.convert_ids_to_tokens(ids[int(cols[-1]) + 1:int(cols[-1]) + 2].tolist()),
            "prompt_row_span": [int(prows[0]), int(prows[-1])],
            "prompt_tokens": info["pieces"],
            "phrase": phrase,
            "phrase_row_span": [int(frows[0]), int(frows[-1])],
            "phrase_tokens": tok.convert_tokens_to_string(
                tok.convert_ids_to_tokens(ids[frows].tolist())),
            "seq_len": int(ids.numel()),
        }
        print(f"  V0 {name}: image tokens {ex['image_token_span']} (n={ex['n_image_tokens']}, "
              f"contiguous={ex['image_tokens_contiguous']}), prompt rows {ex['prompt_row_span']} "
              f"{ex['prompt_tokens']}, phrase rows {ex['phrase_row_span']} -> {ex['phrase_tokens']!r}")
        out["examples"].append(ex)

    # Row-major check: put noise in one cell of a grey image and see which of
    # the 64 image-token embeddings changes most. Compare against mis-wirings.
    model, proc = viz.model, viz.processor

    def feats(img):
        """The 64 image-token embeddings (vision encoder + connector), shape (64, D)."""
        inp = proc(text="<image>", images=[[Image.fromarray(img)]], return_tensors="pt").to(viz.device)
        with torch.inference_mode():
            f = model.model.get_image_features(inp["pixel_values"].to(model.dtype), inp.get("pixel_attention_mask"))
        return f.reshape(64, -1).float()

    base_img = np.full((val.SIZE, val.SIZE, 3), 128, np.uint8)
    base = feats(base_img)
    rng = np.random.default_rng(SEEDS["v0_perturb"])
    # Candidate cell -> token index wirings; only row-major should match.
    hyp = {"row_major": lambda r, c: r * 8 + c, "transpose": lambda r, c: c * 8 + r,
           "vflip": lambda r, c: (7 - r) * 8 + c, "hflip": lambda r, c: r * 8 + (7 - c)}
    counts = {k: 0 for k in hyp}
    ranks = []
    for k in range(64):
        # Fill cell (r, c) (a 64x64 pixel block) with noise; find the token that moved most.
        r, c = divmod(k, 8)
        p = base_img.copy()
        p[r * 64:(r + 1) * 64, c * 64:(c + 1) * 64] = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
        d = (feats(p) - base).norm(dim=-1)
        top = int(d.argmax())
        for name, f in hyp.items():
            counts[name] += top == f(r, c)
        ranks.append(int((d > d[r * 8 + c]).sum()))  # 0 = expected token is the top change
    out["perturbation_top1_matches"] = counts
    out["row_major_expected_token_rank_max"] = max(ranks)
    out["row_major_expected_token_rank_mean"] = float(np.mean(ranks))
    print(f"  V0 perturbation top-1 matches per hypothesis: {counts}; "
          f"row-major expected-token rank max {max(ranks)} (0 = best of 64)")
    return out


# ---------------------------------------------------------------------------
# V1 position sweep (also reused by V4)
# ---------------------------------------------------------------------------
def v1_trials_spec() -> list[dict]:
    """The 192 V1 layouts (64 cells x REPEATS jitters), fixed by the V1 seed."""
    return val.v1_spec(SEEDS["v1_jitter"], JITTER_PX, REPEATS)


def run_position_sweep(viz: SmolVLMAttention, spec: list[dict], variants: list[str], keep_maps: int = 0):
    """One red square per layout; per-trial peak errors and mis-wiring signatures per variant."""
    rows, kept = [], []
    for i, s in enumerate(spec):
        img = val.scene([("red_square", s["true"], s["jitter"])])
        maps, _ = compute_maps(viz, img, "red square")
        row = {"trial": i, "rep": s["rep"], "true_row": s["true"][0], "true_col": s["true"][1],
               "jitter_drow_px": s["jitter"][0], "jitter_dcol_px": s["jitter"][1]}
        for v in variants:
            # Signatures are blank where a mis-wiring maps the cell onto itself.
            peak = g.peak_cell(maps[v])
            e = val.cell_errors(peak, s["true"])
            sig = val.bug_signatures(peak, s["true"])
            row.update({f"{v}_peak_row": peak[0], f"{v}_peak_col": peak[1], f"{v}_exact": e["exact"],
                        f"{v}_within1": e["within1"], f"{v}_abs_err": e["abs_err"],
                        f"{v}_drow": e["drow"], f"{v}_dcol": e["dcol"],
                        **{f"{v}_sig_{k}": ("" if b is None else b) for k, b in sig.items()}})
        rows.append(row)
        # Keep maps for the example figures: a corner cell and an off-center cell.
        if i < keep_maps or s["true"] in [(0, 0), (5, 2)] and s["rep"] == 0:
            kept.append((s, img, maps))
    return rows, kept


def summarize_sweep(rows: list[dict], variants: list[str]) -> dict:
    """Bootstrap CIs of hit rates, errors and signature rates per variant."""
    res = {}
    for v in variants:
        r = {"exact": ci([float(x[f"{v}_exact"]) for x in rows]),
             "within1": ci([float(x[f"{v}_within1"]) for x in rows]),
             "abs_err": ci([x[f"{v}_abs_err"] for x in rows]),
             "drow": ci([x[f"{v}_drow"] for x in rows]),
             "dcol": ci([x[f"{v}_dcol"] for x in rows])}
        # Signature rate only over trials where that mis-wiring differs from the truth.
        for k in ["transpose", "vflip", "hflip"]:
            vals = [float(x[f"{v}_sig_{k}"]) for x in rows if x[f"{v}_sig_{k}"] != ""]
            r[f"sig_{k}"] = ci(vals)
        res[v] = r
    return res


def sweep_table(res: dict, variants: list[str]) -> list[str]:
    """Markdown table rows for a position sweep, ending with a chance row."""
    lines = ["| variant | exact-cell hit | within-1-cell hit | mean abs error (cells) | "
             "mean signed drow | mean signed dcol | transpose sig. | vflip sig. | hflip sig. |",
             "|---|---|---|---|---|---|---|---|---|"]
    for v in variants:
        r = res[v]
        lines.append(f"| {v} | {fmt(r['exact'])} | {fmt(r['within1'])} | {fmt(r['abs_err'], False)} | "
                     f"{fmt(r['drow'], False)} | {fmt(r['dcol'], False)} | {fmt(r['sig_transpose'])} | "
                     f"{fmt(r['sig_vflip'])} | {fmt(r['sig_hflip'])} |")
    lines.append(f"| chance | {CHANCE_EXACT:.1%} | {val.within1_chance():.1%} | | 0 | 0 | | | |")
    return lines


# ---------------------------------------------------------------------------
# V2 prompt switch
# ---------------------------------------------------------------------------
def v2_prompt_switch(viz: SmolVLMAttention, variants: list[str] = VARIANTS):
    """V2: two objects per image, prompt for each in turn; does the peak follow the named one?"""
    rng = np.random.default_rng(SEEDS["v2_layout"])
    rows, kept = [], []
    objects = {"red square": "red_square", "blue circle": "blue_circle"}
    for i in range(V2_IMAGES):
        # Two distinct cells at least 2 apart, so "named" and "other" never touch.
        while True:
            a, b = (tuple(int(x) for x in divmod(int(k), 8)) for k in rng.choice(64, 2, replace=False))
            if val.chebyshev(a, b) >= 2:
                break
        ja = tuple(int(x) for x in rng.integers(-JITTER_PX, JITTER_PX + 1, 2))
        jb = tuple(int(x) for x in rng.integers(-JITTER_PX, JITTER_PX + 1, 2))
        cells = {"red square": a, "blue circle": b}
        img = val.scene([("red_square", a, ja), ("blue_circle", b, jb)])
        gen = generic_map(viz, img)  # depends only on the image; shared by both prompts
        row = {"image": i, "square_row": a[0], "square_col": a[1], "circle_row": b[0], "circle_col": b[1]}
        per_prompt = {}
        for phrase in objects:
            maps, _ = compute_maps(viz, img, phrase, generic=gen)
            per_prompt[phrase] = maps
            other = "blue circle" if phrase == "red square" else "red square"
            key = phrase.split()[1]  # square / circle
            for v in variants:
                peak = g.peak_cell(maps[v])
                row[f"{v}_{key}_prompt_peak"] = f"{peak[0]},{peak[1]}"
                row[f"{v}_{key}_on_named"] = peak == cells[phrase]
                row[f"{v}_{key}_on_named_within1"] = val.chebyshev(peak, cells[phrase]) <= 1
                row[f"{v}_{key}_on_other"] = peak == cells[other]
        # Did switching the prompt move the peak at all?
        for v in variants:
            row[f"{v}_moved"] = row[f"{v}_square_prompt_peak"] != row[f"{v}_circle_prompt_peak"]
        rows.append(row)
        if i < 2:
            kept.append((cells, img, per_prompt))
    # Pool both prompts of every image (2 * V2_IMAGES trials per rate).
    res = {}
    for v in variants:
        named = [float(r[f"{v}_{k}_on_named"]) for r in rows for k in ("square", "circle")]
        named1 = [float(r[f"{v}_{k}_on_named_within1"]) for r in rows for k in ("square", "circle")]
        other = [float(r[f"{v}_{k}_on_other"]) for r in rows for k in ("square", "circle")]
        res[v] = {"on_named": ci(named), "on_named_within1": ci(named1), "on_other": ci(other),
                  "moved": ci([float(r[f"{v}_moved"]) for r in rows]),
                  "both_correct": ci([float(r[f"{v}_square_on_named"] and r[f"{v}_circle_on_named"]) for r in rows])}
    return rows, res, kept


# ---------------------------------------------------------------------------
# V3 flip equivariance
# ---------------------------------------------------------------------------
def v3_flip(viz: SmolVLMAttention, heldout_csv: Path):
    """V3: D on an image vs D on its mirror image (phrase left/right swapped)."""
    from datasets import load_dataset

    repos = {"refcoco": "lmms-lab-encoder/RefCOCO", "refcoco+": "lmms-lab-encoder/RefCOCOplus"}
    with open(heldout_csv) as f:
        items = list(csv.DictReader(f))[:V3_ITEMS]
    ds = {s: load_dataset(r, split="val") for s, r in repos.items()}
    rows, kept = [], []
    for it in items:
        rec = ds[it["split"]][int(it["row"])]
        img = np.array(rec["image"].convert("RGB"))
        h, w = img.shape[:2]
        box = list(rec["bbox"])
        phrase = it["phrase"]
        # Mirror the image, the box, and the words left/right so the phrase
        # still names the same object.
        flipped = np.ascontiguousarray(img[:, ::-1])
        fphrase, swapped = val.swap_left_right(phrase)
        fbox = val.hflip_box(box, w)
        m0, _ = compute_maps(viz, img, phrase)
        m1, _ = compute_maps(viz, flipped, fphrase)
        d0, d1 = m0["D"], m1["D"]
        # Equivariant: hflip(D(img)) should match D(flip img). Control: the same
        # pair without re-flipping. hit_original_stored cross-checks the held-out run.
        row = {"idx": it["idx"], "split": it["split"], "row": it["row"], "phrase": phrase,
               "flipped_phrase": fphrase, "left_right_swapped": swapped,
               "pearson_equivariant": val.pearson(d0.flip(-1), d1),
               "pearson_control_noflip": val.pearson(d0, d1),
               "hit_original": g.pointing_hit(d0, box, (h, w)),
               "hit_original_stored": it["D_hit"] == "True",
               "hit_flipped": g.pointing_hit(d1, fbox, (h, w))}
        rows.append(row)
        if len(kept) < 2:
            kept.append((img, flipped, box, fbox, phrase, fphrase, d0, d1, row))
    res = {"pearson_equivariant": ci([r["pearson_equivariant"] for r in rows]),
           "pearson_control_noflip": ci([r["pearson_control_noflip"] for r in rows]),
           "pearson_equivariant_no_lr_words": ci([r["pearson_equivariant"] for r in rows if not r["left_right_swapped"]]),
           "hit_original": ci([float(r["hit_original"]) for r in rows]),
           "hit_flipped": ci([float(r["hit_flipped"]) for r in rows]),
           "n_left_right_swapped": sum(r["left_right_swapped"] for r in rows),
           "original_hit_matches_stored_run": sum(r["hit_original"] == r["hit_original_stored"] for r in rows)}
    return rows, res, kept


# ---------------------------------------------------------------------------
# V4 model randomization
# ---------------------------------------------------------------------------
def randomize_decoder_layers(viz: SmolVLMAttention) -> dict:
    """Re-init every decoder layer (attention, MLP, norms). Vision encoder,
    connector, token embeddings, final norm and LM head are left trained."""
    torch.manual_seed(SEEDS["v4_reinit"])
    std = viz.model.config.text_config.initializer_range
    layers = viz.model.model.text_model.layers
    before = sum(float(p.float().norm()) for p in layers.parameters())
    # Matrices ~ N(0, init std); 1-D params (the norm weights) reset to 1.
    with torch.no_grad():
        for p in layers.parameters():
            if p.ndim >= 2:
                p.normal_(0.0, std)
            else:
                p.fill_(1.0)
    after = sum(float(p.float().norm()) for p in layers.parameters())
    return {"n_layers": len(layers), "init_std": std, "param_norm_sum_before": before,
            "param_norm_sum_after": after}


# ---------------------------------------------------------------------------
# Figures and report
# ---------------------------------------------------------------------------
def v1_sheet(s, img, maps) -> Image.Image:
    """V1 example figure: the scene with its true cell, then each variant's overlay."""
    base = Image.fromarray(img)
    val.draw_cell(base, s["true"], (0, 255, 0), 3)
    panels = [(f"true cell {s['true']}", base)]
    for v in VARIANTS:
        peak = g.peak_cell(maps[v])
        im = val.overlay(img, maps[v], peak)
        val.draw_cell(im, s["true"], (0, 255, 0), 2)
        panels.append((f"{v}: peak {peak} {'HIT' if peak == s['true'] else 'miss'}", im))
    return val.sheet(panels)


def v2_sheet(cells, img, per_prompt) -> Image.Image:
    """V2 example figure: the scene, then D under each prompt with the named cell boxed."""
    panels = [("square " + str(cells["red square"]) + " circle " + str(cells["blue circle"]), Image.fromarray(img))]
    for phrase, maps in per_prompt.items():
        peak = g.peak_cell(maps["D"])
        im = val.overlay(img, maps["D"], peak)
        val.draw_cell(im, cells[phrase], (0, 255, 0), 2)
        panels.append((f"D '{phrase}': peak {peak}", im))
    return val.sheet(panels)


def v3_sheet(img, flipped, box, fbox, phrase, fphrase, d0, d1, row) -> Image.Image:
    """V3 example figure: D(img), D(flipped img) and hflip(D(img)), each with its box."""
    from PIL import ImageDraw

    def boxed(im, b):
        """Draw an (x, y, w, h) box in green on `im` and return it."""
        x, y, w, h = b
        ImageDraw.Draw(im).rectangle([x, y, x + w, y + h], outline=(0, 255, 0), width=4)
        return im

    return val.sheet([
        (f"D(img): '{phrase[:28]}'", boxed(val.overlay(img, d0, g.peak_cell(d0)), box)),
        (f"D(flip img): '{fphrase[:24]}'", boxed(val.overlay(flipped, d1, g.peak_cell(d1)), fbox)),
        (f"hflip(D(img)) r={row['pearson_equivariant']:.2f}",
         boxed(val.overlay(flipped, d0.flip(-1), g.peak_cell(d0.flip(-1))), fbox)),
    ])


def verdict(ok: bool) -> str:
    """Bold PASS / FAIL for the markdown report."""
    return "**PASS**" if ok else "**FAIL**"


def dstar_addendum(out: Path) -> None:
    """Re-run V1 and V2 with A, D and D* (eval/maps.py "Dstar"); same seeds and criteria."""
    variants = ["A", "D", "Dstar"]
    seed_everything(SEEDS["global"])
    (out / "figures").mkdir(parents=True, exist_ok=True)
    # Fresh model and the same seeds, so A and D rows should match the main run.
    viz = SmolVLMAttention(MODEL_ID)
    t0 = time.perf_counter()
    v1_rows, v1_kept = run_position_sweep(viz, v1_trials_spec(), variants)
    write_csv(out / "v1_trials_dstar.csv", v1_rows)
    v1 = summarize_sweep(v1_rows, variants)
    trials = [{"true": (r["true_row"], r["true_col"]), "peak": (r["Dstar_peak_row"], r["Dstar_peak_col"])}
              for r in v1_rows]
    val.grid_figure(trials, "V1 D*: green = exact hits (0-3 of 3); red line = true center -> peak").save(
        out / "figures/v1_grid_Dstar.png")
    v2_rows, v2, _ = v2_prompt_switch(viz, variants)
    write_csv(out / "v2_trials_dstar.csv", v2_rows)
    elapsed = time.perf_counter() - t0
    # Same V1 / V2 criteria as main(), applied to D*.
    ok_v1 = (all(-0.5 < v1["Dstar"][k][1] and v1["Dstar"][k][2] < 0.5 for k in ("drow", "dcol"))
             and all(v1["Dstar"]["exact"][0] > v1["Dstar"][f"sig_{k}"][0] for k in ("transpose", "vflip", "hflip")))
    ok_v2 = v2["Dstar"]["on_named"][1] > v2["Dstar"]["on_other"][2]
    L = ["", "## Addendum: V1 and V2 with D*", "",
         f"Added after the dev-only selection of D* = C/sum(C) - G/sum(G) (`eval/maps.py`, "
         f"`examples/select_dstar.py` run 20261207_014813; V1 images were part of that dev set). Same model, "
         f"seeds `{json.dumps(SEEDS)}`, layouts and criteria as above; A and D rows recomputed alongside "
         f"({elapsed:.0f} s).", "",
         f"| test | criterion | verdict for D* |", "|---|---|---|",
         f"| V1 | {CRITERIA['V1'].replace('for D,', 'for D*,')} | {verdict(ok_v1)} |",
         f"| V2 | {CRITERIA['V2'].replace('for D,', 'for D*,')} | {verdict(ok_v2)} |", "",
         "### V1 Position sweep (192 images)", ""]
    L += sweep_table(v1, variants)
    L += ["", "![V1 D* peak vs true](figures/v1_grid_Dstar.png)", "", "### V2 Prompt switch (100 images)", "",
          "| variant | peak on named object (exact cell) | on named (within 1 cell) | peak on the OTHER object | "
          "peak moved between prompts | both prompts correct |", "|---|---|---|---|---|---|"]
    for v in variants:
        r = v2[v]
        L.append(f"| {v} | {fmt(r['on_named'])} | {fmt(r['on_named_within1'])} | {fmt(r['on_other'])} | "
                 f"{fmt(r['moved'])} | {fmt(r['both_correct'])} |")
    (out / "summary_addendum_dstar.md").write_text("\n".join(L) + "\n")
    (out / "addendum_dstar.json").write_text(json.dumps(
        {"V1": v1, "V2": v2, "verdicts": {"V1": ok_v1, "V2": ok_v2}, "seeds": SEEDS, "elapsed_s": elapsed}, indent=2))
    print("\n".join(L))
    print(f"\nWrote {out}")


def main() -> None:
    """Run V0-V4 (or only the D* addendum), then write verdicts, tables and figures."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("outputs/validation"))
    ap.add_argument("--heldout-csv", type=Path, default=None,
                    help="per_item.csv of the seed-1 held-out eval_refcoco.py run; V3 uses its "
                         "first items (read only). Required unless --dstar-addendum is given.")
    ap.add_argument("--dstar-addendum", type=Path, default=None,
                    help="only re-run V1 and V2 with A, D, D* and write the addendum into this folder")
    args = ap.parse_args()
    if args.dstar_addendum is not None:
        dstar_addendum(args.dstar_addendum)
        return
    if args.heldout_csv is None:
        ap.error("--heldout-csv is required (unless --dstar-addendum is given)")

    seed_everything(SEEDS["global"])
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = args.out / stamp
    (out / "figures").mkdir(parents=True, exist_ok=True)
    # Save the full setup before running so a crashed run is still documented.
    config = {"timestamp": stamp, "model": MODEL_ID, "image_splitting": False, "grid": "8x8",
              "mid_layers": [MID_LAYERS[0], MID_LAYERS[-1]], "template": TEMPLATE,
              "generic_prompt": GENERIC_PROMPT, "variants": VARIANTS, "seeds": SEEDS,
              "jitter_px": JITTER_PX, "repeats": REPEATS, "v2_images": V2_IMAGES, "v3_items": V3_ITEMS,
              "v3_source": str(args.heldout_csv), "criteria": CRITERIA,
              "torch": torch.__version__, "cuda": torch.version.cuda}
    (out / "run_config.json").write_text(json.dumps(config, indent=2))
    print(f"seeds: {SEEDS}")
    t0 = time.perf_counter()

    viz = SmolVLMAttention(MODEL_ID)
    config["device"] = viz.device

    # Count every forward and check its image tokens (compute_maps asserts this).
    n_forwards = {"n": 0}
    orig_run = viz.run

    def counted_run(image, prompt):
        orig_run(image, prompt)
        n_forwards["n"] += 1
    viz.run = counted_run

    # ---- V0
    print("V0 token audit")
    # Audit one synthetic image and the first held-out RefCOCO item.
    from datasets import load_dataset
    with open(args.heldout_csv) as f:
        first = next(csv.DictReader(f))
    rc = load_dataset("lmms-lab-encoder/RefCOCO" if first["split"] == "refcoco" else "lmms-lab-encoder/RefCOCOplus",
                      split="val")[int(first["row"])]
    v0 = v0_token_audit(viz, [
        ("synthetic red square at (2,5)", val.scene([("red_square", (2, 5), (0, 0))]), "red square"),
        (f"RefCOCO {first['split']} row {first['row']}", np.array(rc["image"].convert("RGB")), first["phrase"]),
    ])
    (out / "v0_audit.json").write_text(json.dumps(v0, indent=2))

    # ---- V1
    print("V1 position sweep")
    spec = v1_trials_spec()
    v1_rows, v1_kept = run_position_sweep(viz, spec, VARIANTS)
    write_csv(out / "v1_trials.csv", v1_rows)
    v1 = summarize_sweep(v1_rows, VARIANTS)
    # Grid figures: per-cell hit count and a line from each miss to its peak.
    trials_d = [{"true": (r["true_row"], r["true_col"]), "peak": (r["D_peak_row"], r["D_peak_col"])} for r in v1_rows]
    trials_a = [{"true": (r["true_row"], r["true_col"]), "peak": (r["A_peak_row"], r["A_peak_col"])} for r in v1_rows]
    val.grid_figure(trials_d, "V1 D: green = exact hits (0-3 of 3); red line = true center -> peak").save(out / "figures/v1_grid_D.png")
    val.grid_figure(trials_a, "V1 A: green = exact hits (0-3 of 3); red line = true center -> peak").save(out / "figures/v1_grid_A.png")
    for j, (s, img, maps) in enumerate(v1_kept[:2]):
        v1_sheet(s, img, maps).save(out / f"figures/v1_example_{j + 1}.png")

    # ---- V2
    print("V2 prompt switch")
    v2_rows, v2, v2_kept = v2_prompt_switch(viz)
    write_csv(out / "v2_trials.csv", v2_rows)
    for j, (cells, img, per_prompt) in enumerate(v2_kept):
        v2_sheet(cells, img, per_prompt).save(out / f"figures/v2_example_{j + 1}.png")

    # ---- V3
    print("V3 flip equivariance")
    v3_rows, v3, v3_kept = v3_flip(viz, args.heldout_csv)
    write_csv(out / "v3_items.csv", v3_rows)
    for j, k in enumerate(v3_kept):
        v3_sheet(*k).save(out / f"figures/v3_example_{j + 1}.png")
    forwards_trained = n_forwards["n"]

    # ---- V4 (last: it destroys the loaded model's decoder)
    print("V4 model randomization")
    # Same 192 layouts as V1, so V1 vs V4 differ only in the decoder weights.
    v4_info = randomize_decoder_layers(viz)
    v4_rows, _ = run_position_sweep(viz, spec, VARIANTS)
    write_csv(out / "v4_trials.csv", v4_rows)
    v4 = summarize_sweep(v4_rows, VARIANTS)
    trials_r = [{"true": (r["true_row"], r["true_col"]), "peak": (r["D_peak_row"], r["D_peak_col"])} for r in v4_rows]
    val.grid_figure(trials_r, "V4 D, decoder re-initialized: green = exact hits").save(out / "figures/v4_grid_D.png")

    # ---- verdicts (criteria fixed in CRITERIA above)
    # CI checks: [1] is the lower bound, [2] the upper bound.
    c0 = v0["perturbation_top1_matches"]
    alt_max = max(c0[k] for k in ("transpose", "vflip", "hflip"))
    ok = {
        "V0": all(e["n_image_tokens"] == 64 and e["image_tokens_contiguous"] for e in v0["examples"])
              and c0["row_major"] >= 48 and c0["row_major"] > 2 * alt_max,
        "V1": all(-0.5 < v1["D"][k][1] and v1["D"][k][2] < 0.5 for k in ("drow", "dcol"))
              and all(v1["D"]["exact"][0] > v1["D"][f"sig_{k}"][0] for k in ("transpose", "vflip", "hflip")),
        "V2": v2["D"]["on_named"][1] > v2["D"]["on_other"][2],
        "V3": v3["pearson_equivariant"][1] > v3["pearson_control_noflip"][2],
        "V4": v4["D"]["exact"][2] <= 0.05,
    }
    elapsed = time.perf_counter() - t0

    # ---- report
    # summary.md: verdict table first, then one section per test.
    L = [f"# Validation suite: SmolVLM prompt->image attention visualizer", "",
         f"Run {stamp} · `{MODEL_ID}` on {viz.device} · no image splitting (one 512x512 view, 8x8 grid) · "
         f"middle layers {MID_LAYERS[0]}-{MID_LAYERS[-1]} · variants A and D from `eval/maps.py` (identical to "
         f"`eval_refcoco.py`) · 95% bootstrap CIs (2,000 resamples) · seeds `{json.dumps(SEEDS)}` · "
         f"{forwards_trained} trained-model forwards, every one asserted to have 64 contiguous image tokens · "
         f"{elapsed:.0f} s total", "",
         "| test | criterion (fixed before the run) | verdict |", "|---|---|---|"]
    L += [f"| {k} | {CRITERIA[k]} | {verdict(ok[k])} |" for k in CRITERIA]

    L += ["", "## V0 Token audit", ""]
    L += ["| example | image tokens (n, contiguous, span) | tokens around image | prompt rows | phrase rows -> text |",
          "|---|---|---|---|---|"]
    for e in v0["examples"]:
        L.append(f"| {e['name']} | {e['n_image_tokens']}, {e['image_tokens_contiguous']}, {e['image_token_span']} | "
                 f"{' '.join(e['tokens_before_image'])} … {' '.join(e['token_after_image'])} | "
                 f"{e['prompt_row_span']} `{''.join(e['prompt_tokens'])}` | {e['phrase_row_span']} -> `{e['phrase_tokens']}` |")
    L += ["", "Row-major check: noise in one 64x64 cell of a grey 512x512 image; which of the 64 image-token "
          "embeddings (vision encoder + connector) changes most. Top-1 matches out of 64 cells per hypothesis:", "",
          "| row-major (k = row*8+col, row 0 = top) | transpose | vertical flip | horizontal flip | "
          "row-major: worst rank of expected token (0 = top of 64) |", "|---|---|---|---|---|",
          f"| {c0['row_major']}/64 | {c0['transpose']}/64 | {c0['vflip']}/64 | {c0['hflip']}/64 | "
          f"{v0['row_major_expected_token_rank_max']} |"]

    L += ["", "## V1 Position sweep (192 images: one 64x64 red square per cell x 3 jitters <= 8 px, "
          "prompt \"Where is the red square?\")", ""]
    L += sweep_table(v1, VARIANTS)
    L += ["", "Signed offset = peak - true (cells; +drow = peak below, +dcol = peak right of the square). "
          "Signature columns: share of trials whose peak equals where the square would be under a mis-wired "
          "grid (transposed / flipped), over cells where that differs from the truth.", "",
          "![V1 D peak vs true](figures/v1_grid_D.png) ![V1 A peak vs true](figures/v1_grid_A.png)", "",
          "![V1 example 1](figures/v1_example_1.png)", "", "![V1 example 2](figures/v1_example_2.png)"]

    L += ["", f"## V2 Prompt switch ({V2_IMAGES} images: red square + blue circle, >= 2 cells apart, "
          "both prompts on each image)", "",
          "| variant | peak on named object (exact cell) | on named (within 1 cell) | peak on the OTHER object | "
          "peak moved between prompts | both prompts correct |", "|---|---|---|---|---|---|"]
    for v in VARIANTS:
        r = v2[v]
        L.append(f"| {v} | {fmt(r['on_named'])} | {fmt(r['on_named_within1'])} | {fmt(r['on_other'])} | "
                 f"{fmt(r['moved'])} | {fmt(r['both_correct'])} |")
    L += ["", "![V2 example 1](figures/v2_example_1.png)", "", "![V2 example 2](figures/v2_example_2.png)"]

    L += ["", f"## V3 Flip equivariance ({V3_ITEMS} held-out RefCOCO items, variant D)", "",
          "| measure | value [95% CI] |", "|---|---|",
          f"| Pearson r, hflip(D(img)) vs D(hflip(img)) | {fmt(v3['pearson_equivariant'], False)} |",
          f"| same, items without left/right words | {fmt(v3['pearson_equivariant_no_lr_words'], False)} |",
          f"| control: Pearson r, D(img) vs D(hflip(img)) (no re-flip) | {fmt(v3['pearson_control_noflip'], False)} |",
          f"| pointing hit, original image | {fmt(v3['hit_original'])} |",
          f"| pointing hit, flipped image + flipped box | {fmt(v3['hit_flipped'])} |", "",
          f"{v3['n_left_right_swapped']} of {V3_ITEMS} phrases contained left/right; on the flipped image those "
          f"words were swapped so the phrase still names the same object. Original-image hits agree with the "
          f"stored held-out run on {v3['original_hit_matches_stored_run']}/{V3_ITEMS} items.", "",
          "![V3 example 1](figures/v3_example_1.png)", "", "![V3 example 2](figures/v3_example_2.png)"]

    L += ["", "## V4 Model randomization (decoder layers re-initialized, V1 rerun)", "",
          f"Re-initialized all {v4_info['n_layers']} decoder layers (weights ~ N(0, {v4_info['init_std']}), norms = 1, "
          f"seed {SEEDS['v4_reinit']}); vision encoder, connector, token embeddings, final norm and LM head kept "
          f"trained. Sum of layer parameter norms {v4_info['param_norm_sum_before']:.0f} -> "
          f"{v4_info['param_norm_sum_after']:.0f}.", ""]
    L += ["| model | variant | exact-cell hit | within-1-cell hit | mean abs error (cells) |", "|---|---|---|---|---|"]
    for name, res in [("trained", v1), ("decoder re-initialized", v4)]:
        for v in VARIANTS:
            L.append(f"| {name} | {v} | {fmt(res[v]['exact'])} | {fmt(res[v]['within1'])} | "
                     f"{fmt(res[v]['abs_err'], False)} |")
    L += [f"| chance | | {CHANCE_EXACT:.1%} | {val.within1_chance():.1%} | |", "",
          "![V4 D peak vs true](figures/v4_grid_D.png)"]

    (out / "summary.md").write_text("\n".join(L) + "\n")
    (out / "summary.json").write_text(json.dumps(
        {"config": config, "verdicts": ok, "V0": v0, "V1": v1, "V2": v2, "V3": v3, "V4": v4,
         "V4_reinit": v4_info, "trained_forwards": forwards_trained, "elapsed_s": elapsed}, indent=2))
    print("\n".join(L))
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
