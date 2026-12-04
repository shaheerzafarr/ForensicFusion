"""Pack a per-source random subset of ArtiFact into one zip (run on Kaggle).

    python -m ai_image_detector.scripts.export_artifact_subset \
        --root /kaggle/input/artifact-dataset --out /kaggle/working/artifact_subset.zip

The full ArtiFact dataset is far too large to download into Colab. Run this
once in a CPU Kaggle notebook with the "artifact-dataset" input attached; the
zip lands in the notebook's Output, and Colab downloads it with
``kaggle kernels output`` (see notebooks/train_colab.ipynb).

* At most ``--per-source`` images per (source, class), chosen with a fixed seed.
* The cap is lowered automatically until the zip fits ``--max-gb`` (Kaggle
  keeps at most 20 GB of output).
* Every source's metadata.csv is included; rows whose image was not exported are
  ignored later via ``only_existing_files: true`` (config_colab.yaml).
* Images are stored as-is (no re-encoding, no resizing): forensic traces survive.
"""

from __future__ import annotations

import argparse
import os
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tqdm.auto import tqdm

from ..utils.dataset_utils import cap_per_source, collect_artifact, find_metadata_files

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def plan(root: Path, per_source: int, max_bytes: float, seed: int, workers: int):
    frame = collect_artifact(root, EXTENSIONS)
    frame = cap_per_source(frame, per_source, seed)
    with ThreadPoolExecutor(workers) as pool:       # /kaggle/input is network storage: stat in parallel
        sizes = list(tqdm(pool.map(lambda p: os.path.getsize(p) if os.path.isfile(p) else -1, frame["path"]),
                          total=len(frame), desc="Sizing", mininterval=5))
    frame = frame.assign(size=sizes)
    frame = frame[frame["size"] >= 0]
    cap = per_source
    while frame["size"].sum() > max_bytes and cap > 1:
        cap = max(1, min(cap - 1, int(cap * 0.9)))
        frame = cap_per_source(frame, cap, seed)      # a smaller cap keeps a subset of the same images
    return frame, cap


def write_zip(frame, root: Path, out: Path, workers: int) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".partial")
    metas = find_metadata_files(root)
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as zf:
        for meta in metas:
            zf.write(meta, meta.relative_to(root).as_posix())
        paths = list(frame["path"])
        with ThreadPoolExecutor(workers) as pool:   # read in parallel, write sequentially (in order)
            for path, data in tqdm(zip(paths, pool.map(lambda p: Path(p).read_bytes(), paths)),
                                   total=len(paths), desc="Zipping", mininterval=5):
                zf.writestr(Path(path).relative_to(root).as_posix(), data)
    tmp.replace(out)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", required=True, help="ArtiFact root (folder whose sub-folders hold metadata.csv)")
    parser.add_argument("--out", default="/kaggle/working/artifact_subset.zip")
    parser.add_argument("--per-source", type=int, default=5000)
    parser.add_argument("--max-gb", type=float, default=18.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args(argv)

    root = Path(args.root)
    frame, cap = plan(root, args.per_source, args.max_gb * 1e9, args.seed, args.workers)
    print(f"{len(frame)} images, {frame['size'].sum() / 1e9:.1f} GB, at most {cap} per source and class")
    print(frame.groupby(["generator", "label"]).size().to_string())
    write_zip(frame, root, Path(args.out), args.workers)
    print(f"Wrote {args.out} ({Path(args.out).stat().st_size / 1e9:.1f} GB)")


if __name__ == "__main__":
    main()
