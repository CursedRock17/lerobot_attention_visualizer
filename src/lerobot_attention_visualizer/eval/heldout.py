"""Load evaluation items (image, phrase, box) listed in a RefCOCO per_item.csv."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

# CSV "split" value -> Hugging Face dataset that holds its images and boxes.
REPOS = {"refcoco": "lmms-lab-encoder/RefCOCO", "refcoco+": "lmms-lab-encoder/RefCOCOplus"}


def load_items(per_item_csv: Path, limit: int | None = None) -> list[dict]:
    """Rows of an eval_refcoco.py per_item.csv, joined with their HF image and box.

    Each item: idx, split, row, file_name, phrase, bbox [x, y, w, h], image (HWC uint8).
    Boxes come from the dataset itself, not the rounded CSV copy.
    """
    # Heavy import kept local so importing the package stays cheap.
    from datasets import load_dataset

    with open(per_item_csv) as f:
        rows = list(csv.DictReader(f))
    if limit is not None:
        rows = rows[:limit]
    # Load each val split once; CSV rows index into them by position.
    ds = {s: load_dataset(r, split="val") for s, r in REPOS.items()}
    items = []
    for r in rows:
        rec = ds[r["split"]][int(r["row"])]
        # A file-name mismatch means the dataset changed since the CSV was written.
        if rec["file_name"] != r["file_name"]:
            raise ValueError(f"row mismatch for {r['split']} {r['row']}: {rec['file_name']} != {r['file_name']}")
        items.append({"idx": int(r["idx"]), "split": r["split"], "row": int(r["row"]),
                      "file_name": r["file_name"], "phrase": r["phrase"], "bbox": list(rec["bbox"]),
                      "image": np.array(rec["image"].convert("RGB"))})
    return items
