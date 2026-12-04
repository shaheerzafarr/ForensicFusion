"""Inspect dataset statistics and check for leakage.

    # a prepared manifest
    python -m ai_image_detector.scripts.dataset_stats --manifest outputs/univfd/data/manifest.csv
    # a raw folder in the train/validation/test layout (no hashing, quick look)
    python -m ai_image_detector.scripts.dataset_stats --folder dataset
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd

from ..utils.common import write_json
from ..utils.dataset_utils import (
    FAKE, LABEL_NAMES, REAL, SPLITS, collect_split_folders, generator_overlap, load_manifest,
)


def describe(frame: pd.DataFrame) -> dict[str, Any]:
    stats: dict[str, Any] = {"total": int(len(frame)), "splits": {}}
    for split in SPLITS:
        part = frame[frame["split"] == split]
        if part.empty:
            continue
        entry: dict[str, Any] = {
            "n": int(len(part)),
            "real": int((part["label"] == REAL).sum()),
            "ai_generated": int((part["label"] == FAKE).sum()),
            "ai_share": float((part["label"] == FAKE).mean()),
            "by_source": {f"{LABEL_NAMES[int(l)]}/{g}": int(n)
                          for (l, g), n in part.groupby(["label", "generator"]).size().items()},
        }
        if "width" in part and part["width"].notna().any():
            short = part[["width", "height"]].min(axis=1)
            entry["short_side"] = {q: float(short.quantile(p)) for q, p in
                                   (("min", 0.0), ("p05", 0.05), ("median", 0.5), ("p95", 0.95), ("max", 1.0))}
            entry["formats"] = {str(k): int(v) for k, v in part["format"].value_counts().items()}
            # format/size differing by class is a shortcut the model could learn
            entry["format_by_class"] = {LABEL_NAMES[int(l)]: {str(k): int(v) for k, v in g["format"].value_counts().items()}
                                        for l, g in part.groupby("label")}
            entry["median_short_side_by_class"] = {LABEL_NAMES[int(l)]: float(g[["width", "height"]].min(axis=1).median())
                                                   for l, g in part.groupby("label")}
        stats["splits"][split] = entry
    stats["generators"] = generator_overlap(frame)
    if "sha256" in frame:
        spread = frame.groupby("sha256")["split"].nunique()
        stats["identical_files_across_splits"] = int((spread > 1).sum())
        stats["identical_files_within_splits"] = int(frame.duplicated(["split", "sha256"]).sum())
    return stats


def print_summary(frame: pd.DataFrame) -> None:
    table = (frame.assign(cls=frame["label"].map(LABEL_NAMES))
             .pivot_table(index=["cls", "generator"], columns="split", values="path", aggfunc="count", fill_value=0)
             .reindex(columns=[s for s in SPLITS if s in set(frame["split"])]))
    with pd.option_context("display.max_rows", 500, "display.width", 160):
        print(table)
    print()
    for split in SPLITS:
        part = frame[frame["split"] == split]
        if not part.empty:
            print(f"{split:<11} {len(part):>8} images  real {int((part['label'] == REAL).sum()):>7}  "
                  f"ai {int((part['label'] == FAKE).sum()):>7}")
    overlap = generator_overlap(frame)
    print("\nTest generators unseen in training:", ", ".join(overlap["test_unseen_generators"]) or "none")
    print("Test generators also in training:  ", ", ".join(overlap["test_seen_generators"]) or "none")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--manifest")
    group.add_argument("--folder")
    parser.add_argument("--json", default=None, help="also write the statistics to this JSON file")
    parser.add_argument("--extensions", nargs="+", default=[".jpg", ".jpeg", ".png", ".webp"])
    args = parser.parse_args(argv)
    if args.manifest:
        frame = load_manifest(args.manifest)
    else:
        frame = collect_split_folders(Path(args.folder), {e.lower() for e in args.extensions})
        if frame.empty:
            raise SystemExit(f"No images found below {args.folder}")
    print_summary(frame)
    stats = describe(frame)
    for key in ("identical_files_across_splits", "identical_files_within_splits"):
        if key in stats:
            print(f"{key}: {stats[key]}")
    if args.json:
        write_json(args.json, stats)


if __name__ == "__main__":
    main()
