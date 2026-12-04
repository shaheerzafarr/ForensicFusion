"""Build the leakage-safe manifest from the configured data sources.

    python -m ai_image_detector.scripts.prepare_dataset --config ai_image_detector/configs/config.yaml

Steps: collect files -> cap per source -> verify every image decodes (corrupt,
truncated and tiny files are listed and excluded) -> SHA-256 + perceptual hash
-> group exact / near duplicates -> generator-separated, group-aware split ->
drop remaining cross-split duplicates -> write manifest + report.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from ..utils.common import load_config, setup_logging, write_json
from ..utils.dataset_utils import build_manifest, generator_overlap
from .dataset_stats import describe, print_summary

LOGGER = logging.getLogger("ai_image_detector")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="ai_image_detector/configs/config.yaml")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--force", action="store_true", help="overwrite an existing manifest")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.set)
    manifest_path = Path(cfg["data"]["manifest"])
    setup_logging(log_file=manifest_path.parent / "prepare_dataset.log")
    if manifest_path.is_file() and not args.force:
        raise SystemExit(f"{manifest_path} exists. Use --force to rebuild it (this changes the splits).")

    manifest, extras = build_manifest(cfg, int(cfg["seed"]))
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(manifest_path, index=False)
    extras["bad_files"].to_csv(manifest_path.parent / "rejected_files.csv", index=False)
    report = {"cleaning": extras["report"], "generators": generator_overlap(manifest), "statistics": describe(manifest)}
    write_json(manifest_path.parent / "dataset_report.json", report)
    print_summary(manifest)
    LOGGER.info("Cleaning: %s", extras["report"])
    LOGGER.info("Manifest: %s (%d images)", manifest_path, len(manifest))


if __name__ == "__main__":
    main()
