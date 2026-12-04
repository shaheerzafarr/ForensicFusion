"""Extract a deterministic per-source random subset of ArtiFact to fast local disk.

    python -m ai_image_detector.scripts.extract_artifact_subset \
        --source /content/drive/MyDrive/ForensicFusion/artifact-dataset.zip --dest /content/dataset

ArtiFact has ~2.5M images, but the default config uses at most
``data.max_images_per_source`` (5,000) per source. Extracting only those images
(~150k files) is far faster than unzipping everything and fits on Colab's disk.

* ``--source`` may be one or more ``.zip`` files or an already-unzipped folder.
* Every ``metadata.csv`` is extracted; a source is the folder holding one.
* Selection uses a fixed seed, so re-running after a runtime reset recreates
  exactly the same files (and the saved manifest stays valid).
* Use with ``only_existing_files: true`` on the ArtiFact source (config_colab.yaml).
"""

from __future__ import annotations

import argparse
import posixpath
import random
import shutil
import zipfile
from collections import defaultdict
from pathlib import Path

from tqdm.auto import tqdm

from ..utils.common import load_config

EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp")


def _group_by_source(names: list[str]) -> dict[str, list[str]]:
    """Map each metadata.csv folder ('' for the archive root) to the image paths below it."""
    folders = {posixpath.dirname(n) for n in names if posixpath.basename(n) == "metadata.csv"}
    groups: dict[str, list[str]] = defaultdict(list)
    for name in names:
        if not name.lower().endswith(EXTENSIONS):
            continue
        parent = posixpath.dirname(name)
        while True:                          # nearest ancestor that holds a metadata.csv
            if parent in folders:
                groups[parent].append(name)
                break
            if not parent:
                break
            parent = posixpath.dirname(parent)
    return groups


def select(names: list[str], per_source: int | None, seed: int) -> tuple[list[str], dict[str, int]]:
    groups = _group_by_source(names)
    if not groups:
        raise RuntimeError("No metadata.csv with images found. Is this the ArtiFact dataset?")
    chosen = [n for n in names if posixpath.basename(n) == "metadata.csv"]
    counts = {}
    for folder in sorted(groups):
        files = sorted(groups[folder])
        if per_source and len(files) > per_source:
            files = random.Random(f"{seed}:{folder}").sample(files, per_source)
        chosen.extend(files)
        counts[folder or "."] = len(files)
    return chosen, counts


def extract_zip(archive: Path, dest: Path, per_source: int | None, seed: int) -> dict[str, int]:
    with zipfile.ZipFile(archive) as zf:
        names = [n for n in zf.namelist() if not n.endswith("/")]
        chosen, counts = select(names, per_source, seed)
        todo = [n for n in chosen if not (dest / n).is_file()]   # resumable
        for name in tqdm(todo, desc=f"Extracting {archive.name}", mininterval=2):
            zf.extract(name, dest)
    return counts


def copy_folder(folder: Path, dest: Path, per_source: int | None, seed: int) -> dict[str, int]:
    names = [p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()]
    chosen, counts = select(names, per_source, seed)
    for name in tqdm(chosen, desc=f"Copying from {folder}", mininterval=2):
        target = dest / name
        if not target.is_file():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(folder / name, target)
    return counts


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", nargs="+", required=True, help="ArtiFact .zip file(s) or folder")
    parser.add_argument("--dest", default="/content/dataset")
    parser.add_argument("--config", default="ai_image_detector/configs/config_colab.yaml")
    parser.add_argument("--per-source", type=int, default=None,
                        help="images per source (default: data.max_images_per_source from the config; 0 = all)")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    per_source = args.per_source if args.per_source is not None else cfg["data"].get("max_images_per_source")
    dest = Path(args.dest)
    dest.mkdir(parents=True, exist_ok=True)
    total: dict[str, int] = {}
    for source in map(Path, args.source):
        if source.is_dir():
            counts = copy_folder(source, dest, per_source or None, int(cfg["seed"]))
        elif zipfile.is_zipfile(source):
            counts = extract_zip(source, dest, per_source or None, int(cfg["seed"]))
        else:
            raise SystemExit(f"{source} is neither a folder nor a zip file")
        total.update(counts)
    for folder, n in sorted(total.items()):
        print(f"{folder:<45} {n:>7}")
    print(f"{len(total)} sources, {sum(total.values())} images -> {dest}")


if __name__ == "__main__":
    main()
