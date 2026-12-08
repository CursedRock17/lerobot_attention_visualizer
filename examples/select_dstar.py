"""Pick D* (a stabilized relative-attention map) on DEV data only.

Dev data:
  - the seed-0 RefCOCO sample (--dev-csv; in the report, run outputs/refcoco/20261207_011242)
  - the 192 V1 synthetic images (red square at every cell x 3 jitters)
The seed-1 held-out sample is NOT touched.

Candidates (all from C = phrase-token map, layers 8-23, and G = generic-prompt
map, both from eval/maps.py; no extra forward passes):
  D_s(lam) = C / (G + lam * mean(G)),  lam in {0.1, 0.3, 1, 3}
  D_diff   = C / sum(C) - G / sum(G)
Reference rows (not selectable): C, and the original D = C / G.

Selection score = mean of (RefCOCO seed-0 pointing hit, V1 exact-cell hit).
Ties go to the earlier candidate in CANDIDATES order.

Usage (scripts/reproduce.sh runs every step in order and fills in the paths)
-----
    conda activate lav
    python examples/select_dstar.py --dev-csv outputs/refcoco/<DEV>/per_item.csv
Writes outputs/dev_selection/<timestamp>/.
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

from lerobot_attention_visualizer import SmolVLMAttention
from lerobot_attention_visualizer.eval import grounding as g
from lerobot_attention_visualizer.eval import validation as val
from lerobot_attention_visualizer.eval.heldout import load_items
from lerobot_attention_visualizer.eval.maps import MID_LAYERS, TEMPLATE, GENERIC_PROMPT, compute_maps, damped_relative, diff_map

MODEL_ID = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
SEEDS = {"global": 0, "v1_jitter": 101, "bootstrap": 0}  # v1_jitter as in validate_attention.py
LAMBDAS = [0.1, 0.3, 1.0, 3.0]
# Order matters: on a score tie the earlier candidate wins.
CANDIDATES = [f"D_s(lam={l:g})" for l in LAMBDAS] + ["D_diff"]
REFERENCES = ["C", "D (original)"]


def candidate_maps(c: torch.Tensor, gen: torch.Tensor) -> dict[str, torch.Tensor]:
    """Reference and candidate maps built from one C map and one generic map G."""
    m = {"C": c, "D (original)": c / (gen + 1e-8)}
    for lam in LAMBDAS:
        m[f"D_s(lam={lam:g})"] = damped_relative(c, gen, lam)
    m["D_diff"] = diff_map(c, gen)
    return m


def main() -> None:
    """Score every candidate on the dev data, pick D*, write the selection report."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev-csv", type=Path, required=True,
                    help="per_item.csv of the seed-0 (dev) eval_refcoco.py run")
    ap.add_argument("--out", type=Path, default=Path("outputs/dev_selection"))
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    torch.manual_seed(SEEDS["global"])
    np.random.seed(SEEDS["global"])

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = args.out / stamp
    out.mkdir(parents=True, exist_ok=True)
    viz = SmolVLMAttention(MODEL_ID)
    names = REFERENCES + CANDIDATES
    t0 = time.perf_counter()

    # ---- RefCOCO seed-0 (dev)
    # Same items as the dev eval_refcoco.py run; score each map by pointing hit.
    items = load_items(args.dev_csv, args.limit)
    ref_rows = []
    for it in items:
        hw = it["image"].shape[:2]
        maps, _ = compute_maps(viz, it["image"], it["phrase"])
        row = {"idx": it["idx"], "split": it["split"], "row": it["row"], "phrase": it["phrase"]}
        for n, m in candidate_maps(maps["C"], maps["generic"]).items():
            row[f"{n}|hit"] = g.pointing_hit(m, it["bbox"], hw)
        ref_rows.append(row)

    # ---- V1 synthetic (dev)
    # One red square per image at a known cell; check whether each map peaks there.
    spec = val.v1_spec(SEEDS["v1_jitter"])
    if args.limit:
        spec = spec[: args.limit]
    v1_rows = []
    for i, s in enumerate(spec):
        img = val.scene([("red_square", s["true"], s["jitter"])])
        maps, _ = compute_maps(viz, img, "red square")
        row = {"trial": i, "true_row": s["true"][0], "true_col": s["true"][1]}
        for n, m in candidate_maps(maps["C"], maps["generic"]).items():
            peak = g.peak_cell(m)
            row[f"{n}|exact"] = peak == s["true"]
            row[f"{n}|within1"] = val.chebyshev(peak, s["true"]) <= 1
        v1_rows.append(row)
    elapsed = time.perf_counter() - t0

    # Keep the per-item results so the choice can be audited later.
    for path, rows in [(out / "dev_refcoco_seed0_per_item.csv", ref_rows), (out / "dev_v1_per_trial.csv", v1_rows)]:
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

    # Mean + bootstrap CI per map; score = mean of RefCOCO hit and V1 exact hit.
    table = []
    for n in names:
        rc = g.bootstrap_ci([float(r[f"{n}|hit"]) for r in ref_rows], seed=SEEDS["bootstrap"])
        ex = g.bootstrap_ci([float(r[f"{n}|exact"]) for r in v1_rows], seed=SEEDS["bootstrap"])
        w1 = g.bootstrap_ci([float(r[f"{n}|within1"]) for r in v1_rows], seed=SEEDS["bootstrap"])
        table.append({"map": n, "selectable": n in CANDIDATES, "refcoco_seed0_hit": rc, "v1_exact": ex,
                      "v1_within1": w1, "score": (rc[0] + ex[0]) / 2})
    best = max((t for t in table if t["selectable"]), key=lambda t: t["score"])  # first max wins ties
    # Record the winner in a form eval/maps.py can rebuild (kind + lambda).
    chosen = {"name": best["map"]}
    if best["map"].startswith("D_s"):
        chosen.update({"kind": "damped_relative", "lam": float(best["map"].split("=")[1].rstrip(")"))})
    else:
        chosen.update({"kind": "diff", "lam": None})

    def pct(c):
        """Format a (mean, lo, hi) CI as percentages."""
        return f"{c[0]:.1%} [{c[1]:.1%}, {c[2]:.1%}]"

    # Markdown report (also printed) plus a JSON copy of the table and the choice.
    L = ["# D* selection on dev data", "",
         f"Run {stamp} · `{MODEL_ID}` on {viz.device} · dev = seed-0 RefCOCO sample ({len(ref_rows)} items, "
         f"`{args.dev_csv}`) + V1 synthetic images ({len(v1_rows)}, seed {SEEDS['v1_jitter']}) · the seed-1 "
         f"held-out sample was not used · C and G from `eval/maps.py` (template `{TEMPLATE}`, generic "
         f"`{GENERIC_PROMPT}`, layers {MID_LAYERS[0]}-{MID_LAYERS[-1]}) · {elapsed:.0f} s", "",
         "Score = mean(RefCOCO seed-0 pointing hit, V1 exact-cell hit). Only the D_s / D_diff rows are "
         "selectable; C and the original D are reference rows. 95% bootstrap CIs.", "",
         "| map | selectable | RefCOCO seed-0 pointing hit | V1 exact-cell hit | V1 within-1 hit | score |",
         "|---|---|---|---|---|---|"]
    for t in table:
        mark = " **<- D***" if t["map"] == best["map"] else ""
        L.append(f"| {t['map']}{mark} | {'yes' if t['selectable'] else 'ref'} | {pct(t['refcoco_seed0_hit'])} | "
                 f"{pct(t['v1_exact'])} | {pct(t['v1_within1'])} | {t['score']:.3f} |")
    L += ["", f"**Locked D\\* = {best['map']}** (score {best['score']:.3f})."]
    (out / "selection.md").write_text("\n".join(L) + "\n")
    (out / "selection.json").write_text(json.dumps({"table": table, "chosen": chosen, "seeds": SEEDS,
                                                    "dev_csv": str(args.dev_csv), "elapsed_s": elapsed}, indent=2))
    print("\n".join(L))
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
