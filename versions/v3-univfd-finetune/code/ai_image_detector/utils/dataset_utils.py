"""Dataset collection, cleaning, leakage-safe splitting and the PyTorch dataset.

Everything is reduced to one manifest CSV with the columns

    path, label, generator, split, origin, width, height, format, sha256, dhash, group

where ``label`` is 0 = real and 1 = AI-generated (UnivFD's convention) and
``generator`` is the generator name for fakes or the source name for reals.
"""

from __future__ import annotations

import hashlib
import logging
import os
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np
import pandas as pd
import torch
from PIL import Image, UnidentifiedImageError
from torch.utils.data import Dataset
from tqdm.auto import tqdm

from .preprocessing import load_rgb

LOGGER = logging.getLogger("ai_image_detector")

REAL, FAKE = 0, 1
LABEL_NAMES = {REAL: "real", FAKE: "ai_generated"}
SPLITS = ("train", "validation", "test")
_LABEL_ALIASES = {
    "real": REAL, "0": REAL, "authentic": REAL, "original": REAL,
    "ai_generated": FAKE, "ai-generated": FAKE, "fake": FAKE, "1": FAKE, "generated": FAKE, "synthetic": FAKE,
}
_SPLIT_ALIASES = {"train": "train", "training": "train", "val": "validation", "valid": "validation",
                  "validation": "validation", "test": "test", "testing": "test"}

MANIFEST_COLUMNS = ["path", "label", "generator", "split", "origin", "width", "height",
                    "format", "sha256", "dhash", "group"]


def parse_label(value: Any) -> int:
    key = str(value).strip().lower()
    if key not in _LABEL_ALIASES:
        raise ValueError(f"Unrecognised label {value!r}; use 'real' or 'ai_generated'")
    return _LABEL_ALIASES[key]


# ---------------------------------------------------------------------------
# 1. Collecting candidate files
# ---------------------------------------------------------------------------

def _iter_images(folder: Path, extensions: set[str]) -> Iterable[Path]:
    for dirpath, _, filenames in os.walk(folder):
        for name in filenames:
            if Path(name).suffix.lower() in extensions:
                yield Path(dirpath) / name


def collect_split_folders(root: Path, extensions: set[str]) -> pd.DataFrame:
    """``root/{train,validation,test}/{real,ai_generated}/[generator/]...``"""
    rows = []
    if not root.is_dir():
        raise FileNotFoundError(f"split_folders root does not exist: {root}")
    for split_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        split = _SPLIT_ALIASES.get(split_dir.name.lower())
        if split is None:
            LOGGER.warning("Ignoring unexpected folder %s (expected train/validation/test)", split_dir)
            continue
        for class_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
            try:
                label = parse_label(class_dir.name)
            except ValueError:
                LOGGER.warning("Ignoring unexpected class folder %s", class_dir)
                continue
            for path in _iter_images(class_dir, extensions):
                relative = path.relative_to(class_dir).parts
                generator = relative[0] if len(relative) > 1 else f"unspecified_{LABEL_NAMES[label]}"
                rows.append((str(path), label, generator.lower(), split))
    return pd.DataFrame(rows, columns=["path", "label", "generator", "split"]).assign(origin=f"split_folders:{root}")


def collect_directory(root: Path, label: Any, generator: str, split: str | None,
                      extensions: set[str]) -> pd.DataFrame:
    if not root.is_dir():
        raise FileNotFoundError(f"directory source does not exist: {root}")
    if split is not None and _SPLIT_ALIASES.get(str(split).lower()) is None:
        raise ValueError(f"Invalid split {split!r} for directory source {root}")
    paths = [str(p) for p in _iter_images(root, extensions)]
    return pd.DataFrame({
        "path": paths,
        "label": parse_label(label),
        "generator": str(generator).lower(),
        "split": _SPLIT_ALIASES[str(split).lower()] if split else None,
        "origin": f"directory:{root}",
    })


def _existing_files(folder: Path) -> set[str]:
    return {os.path.normcase(os.path.join(dirpath, name))
            for dirpath, _, names in os.walk(folder) for name in names}


def collect_artifact(root: Path, extensions: set[str], only_existing: bool = False) -> pd.DataFrame:
    """ArtiFact: one folder per source with ``metadata.csv`` (image_path, target, ...).

    target == 0 is real, anything else is fake. The generator is the folder name.
    ``only_existing`` drops rows whose image file is absent, e.g. when only a
    subset was extracted with ``scripts/extract_artifact_subset.py``.
    """
    metadata_files = find_metadata_files(root)
    if not metadata_files:
        raise FileNotFoundError(f"No metadata.csv found below {root}. Is this the ArtiFact dataset?")
    frames = []
    for meta in metadata_files:
        existing = _existing_files(meta.parent) if only_existing else None
        source = meta.parent.name.lower()
        frame = pd.read_csv(meta, low_memory=False)
        columns = {c.lower().strip(): c for c in frame.columns}
        path_col = next((columns[c] for c in ("image_path", "path", "filename", "file") if c in columns), None)
        target_col = next((columns[c] for c in ("target", "label") if c in columns), None)
        if path_col is None or target_col is None:
            LOGGER.warning("Skipping %s: missing image_path/target columns (%s)", meta, list(frame.columns))
            continue
        raw = frame[path_col].astype(str).str.replace("\\", "/", regex=False)
        resolved = _resolve_artifact_paths(raw, meta.parent, root, existing)
        targets = pd.to_numeric(frame[target_col], errors="coerce")
        keep = targets.notna() & resolved.str.lower().str.endswith(tuple(extensions))
        if existing is not None:
            keep &= resolved.map(lambda p: os.path.normcase(p) in existing)
        frames.append(pd.DataFrame({
            "path": resolved[keep].values,
            "label": np.where(targets[keep].values == 0, REAL, FAKE),
            "generator": source,
            "split": None,
            "origin": f"artifact:{source}",
        }))
        LOGGER.info("ArtiFact %-24s %8d images", source, int(keep.sum()))
    if not frames:
        raise RuntimeError(f"No usable ArtiFact metadata below {root}")
    return pd.concat(frames, ignore_index=True)


def find_metadata_files(root: Path, max_depth: int = 4) -> list[Path]:
    """metadata.csv files at the shallowest depth below ``root`` that has any.

    A recursive ``**`` glob would walk all ~2.5M ArtiFact images, which takes a
    very long time on network storage such as Kaggle's /kaggle/input.
    """
    for depth in range(max_depth + 1):
        found = sorted(root.glob("/".join(["*"] * depth + ["metadata.csv"])))
        if found:
            return found
    return []


def _resolve_artifact_paths(raw: pd.Series, folder: Path, root: Path,
                            existing: set[str] | None = None) -> pd.Series:
    """ArtiFact paths are relative either to their own folder or to the dataset root.

    The variant that resolves for most of a sample of rows is used for all rows.
    With a known file set (subset extraction) a large random sample is checked,
    because most metadata rows then point at files that were not extracted.
    """
    candidates: list[Callable[[str], Path]] = [
        lambda p: folder / p,
        lambda p: root / p,
        lambda p: folder.joinpath(*Path(p).parts[1:]) if Path(p).parts[:1] == (folder.name,) else folder / p,
    ]
    if existing is None:
        sample = raw.head(32).tolist()
        scores = [sum(builder(p).is_file() for p in sample) for builder in candidates]
    else:
        sample = raw.sample(n=min(len(raw), 20000), random_state=0).tolist()
        scores = [sum(os.path.normcase(str(builder(p))) in existing for p in sample) for builder in candidates]
    best = candidates[int(np.argmax(scores))]
    if max(scores) == 0:
        LOGGER.warning("Could not resolve sample paths for %s; using folder-relative paths", folder)
    return raw.map(lambda p: str(best(p)))


def collect_sources(cfg: dict[str, Any]) -> pd.DataFrame:
    data_cfg = cfg["data"]
    extensions = {e.lower() for e in data_cfg["image_extensions"]}
    frames = []
    for source in data_cfg["sources"]:
        if not source.get("enabled", True):
            continue
        kind = source["type"]
        root = Path(source["root"])
        if kind == "artifact":
            frames.append(collect_artifact(root, extensions, bool(source.get("only_existing_files", False))))
        elif kind == "split_folders":
            frames.append(collect_split_folders(root, extensions))
        elif kind == "directory":
            frames.append(collect_directory(root, source["label"], source["generator"], source.get("split"), extensions))
        else:
            raise ValueError(f"Unknown data source type {kind!r}")
    if not frames:
        raise ValueError("No enabled data sources in config.data.sources")
    frame = pd.concat(frames, ignore_index=True)
    frame["label"] = frame["label"].astype(int)
    before = len(frame)
    frame = frame.drop_duplicates("path").reset_index(drop=True)
    if len(frame) < before:
        LOGGER.info("Dropped %d rows listing the same file path twice", before - len(frame))
    return frame


def cap_per_source(frame: pd.DataFrame, cap: int | None, seed: int) -> pd.DataFrame:
    """Uniformly sample at most ``cap`` images per (generator, label, fixed split)."""
    if not cap:
        return frame
    shuffled = frame.sample(frac=1.0, random_state=seed)
    key = shuffled["generator"] + "|" + shuffled["label"].astype(str) + "|" + shuffled["split"].fillna("-")
    return shuffled.groupby(key, sort=False).head(cap).reset_index(drop=True)


# ---------------------------------------------------------------------------
# 2. Integrity check + hashing
# ---------------------------------------------------------------------------

def dhash64(image: Image.Image) -> int:
    """64-bit difference hash: robust to rescaling and mild compression."""
    small = np.asarray(image.convert("L").resize((9, 8), Image.BILINEAR), dtype=np.int16)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return int(np.packbits(bits).view(">u8")[0])


def inspect_image(path: str, min_side: int) -> dict[str, Any]:
    """Return metadata or an ``error``. Detects truncated / undecodable files."""
    try:
        with open(path, "rb") as handle:
            payload = handle.read()
        sha = hashlib.sha256(payload).hexdigest()
        with Image.open(path) as image:
            image.verify()                      # structural check
        with Image.open(path) as image:
            fmt = image.format
            width, height = image.size
            image.draft("RGB", (max(64, width // 8), max(64, height // 8)))  # fast JPEG decode
            image.load()                        # raises on truncated data
            digest = dhash64(image)
        if min(width, height) < min_side:
            return {"path": path, "error": f"too small ({width}x{height})"}
        return {"path": path, "width": width, "height": height, "format": fmt, "sha256": sha, "dhash": digest}
    except (OSError, UnidentifiedImageError, ValueError, Image.DecompressionBombError) as exc:
        return {"path": path, "error": f"{type(exc).__name__}: {exc}"}


def inspect_images(paths: list[str], min_side: int, workers: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    results = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for result in tqdm(pool.map(lambda p: inspect_image(p, min_side), paths, chunksize=64),
                           total=len(paths), desc="Checking images"):
            results.append(result)
    frame = pd.DataFrame(results)
    if "error" not in frame:
        frame["error"] = None
    bad = frame[frame["error"].notna()][["path", "error"]].reset_index(drop=True)
    good = frame[frame["error"].isna()].drop(columns=["error"]).reset_index(drop=True)
    good["width"] = good["width"].astype(int)
    good["height"] = good["height"].astype(int)
    return good, bad


# ---------------------------------------------------------------------------
# 3. Duplicate grouping
# ---------------------------------------------------------------------------

def _popcount(values: np.ndarray) -> np.ndarray:
    as_bytes = np.ascontiguousarray(values, dtype=np.uint64).view(np.uint8).reshape(-1, 8)
    return np.unpackbits(as_bytes, axis=1).sum(axis=1)


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = np.arange(n)

    def find(self, x: int) -> int:
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:
            self.parent[x], x = root, self.parent[x]
        return int(root)

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def duplicate_groups(sha: list[str], dhash: list[int], max_hamming: int,
                     max_bucket: int) -> tuple[np.ndarray, dict[str, int]]:
    """Group images that are byte-identical or perceptually near-identical.

    Near-duplicates use multi-index hashing: the 64-bit dHash is split into
    ``max_hamming + 1`` chunks; by the pigeonhole principle two hashes within
    ``max_hamming`` bits share at least one identical chunk, so only images in
    the same chunk bucket are compared.
    """
    n = len(sha)
    uf = _UnionFind(n)
    first_by_sha: dict[str, int] = {}
    for i, digest in enumerate(sha):
        if digest in first_by_sha:
            uf.union(first_by_sha[digest], i)
        else:
            first_by_sha[digest] = i

    stats = {"near_pairs": 0, "skipped_buckets": 0}
    if max_hamming >= 0:
        hashes = np.asarray(dhash, dtype=np.uint64)
        chunks = max_hamming + 1
        bounds = np.linspace(0, 64, chunks + 1).astype(int)
        # flat / featureless images all hash to ~0 or ~all-ones; never match them
        popcount = _popcount(hashes)
        informative = (popcount > 4) & (popcount < 60)
        for c in range(chunks):
            lo, hi = bounds[c], bounds[c + 1]
            mask = np.uint64((1 << (hi - lo)) - 1)
            keys = (hashes >> np.uint64(lo)) & mask
            buckets: dict[int, list[int]] = defaultdict(list)
            for i in np.flatnonzero(informative):
                buckets[int(keys[i])].append(int(i))
            for members in buckets.values():
                if len(members) < 2:
                    continue
                if len(members) > max_bucket:
                    stats["skipped_buckets"] += 1
                    continue
                m = np.asarray(members)
                sub = hashes[m]
                for j in range(len(m) - 1):
                    dist = _popcount(np.bitwise_xor(sub[j], sub[j + 1:]))
                    for k in np.flatnonzero(dist <= max_hamming):
                        uf.union(int(m[j]), int(m[j + 1 + k]))
                        stats["near_pairs"] += 1
    groups = np.array([uf.find(i) for i in range(n)])
    return groups, stats


# ---------------------------------------------------------------------------
# 4. Leakage-safe split assignment
# ---------------------------------------------------------------------------

def assign_splits(frame: pd.DataFrame, cfg: dict[str, Any], seed: int) -> tuple[pd.DataFrame, dict[str, int]]:
    """Assign splits so no duplicate group spans two splits.

    * sources in ``validation_only_sources`` / ``test_only_sources`` go entirely
      to that split (generator-separated evaluation);
    * rows with a fixed split (split_folders / directory sources) keep it;
    * everything else is split by duplicate *group* with the configured ratios,
      stratified by (generator, label).

    If a group still spans several splits (e.g. a user-provided test image also
    sits in the training folder), only the copies in the most protected split
    are kept, with priority test > validation > train.
    """
    split_cfg = cfg["data"]["split"]
    val_only = {s.lower() for s in split_cfg.get("validation_only_sources", [])}
    test_only = {s.lower() for s in split_cfg.get("test_only_sources", [])}
    if val_only & test_only:
        raise ValueError(f"Sources listed as both validation-only and test-only: {sorted(val_only & test_only)}")
    ratios = np.array([split_cfg["ratios"][s] for s in SPLITS], dtype=float)
    if not np.isclose(ratios.sum(), 1.0):
        raise ValueError(f"split ratios must sum to 1, got {ratios.sum()}")

    frame = frame.copy()
    fixed = frame["split"].notna()
    frame.loc[~fixed & frame["generator"].isin(val_only), "split"] = "validation"
    frame.loc[~fixed & frame["generator"].isin(test_only), "split"] = "test"

    # A group touching a held-out generator inherits that split, so e.g. an
    # inpainted fake and its real source photo never straddle train and test.
    priority = {"test": 3, "validation": 2, "train": 1}
    pinned = frame[frame["split"].notna()]
    group_split = pinned.assign(p=pinned["split"].map(priority)).groupby("group")["p"].max()
    inverse = {v: k for k, v in priority.items()}
    free = frame["split"].isna()
    inherited = frame.loc[free, "group"].map(group_split).dropna()
    frame.loc[inherited.index, "split"] = inherited.map(inverse)

    rng = np.random.default_rng(seed)
    free = frame["split"].isna()
    for _, block in frame[free].groupby(["generator", "label"], sort=True):
        groups = block["group"].unique()
        rng.shuffle(groups)
        sizes = block.groupby("group").size().reindex(groups).to_numpy()
        cumulative = np.cumsum(sizes) / sizes.sum()
        edges = np.cumsum(ratios)
        assignment = np.searchsorted(edges, cumulative - 1e-12, side="left")
        assignment = np.minimum(assignment, len(SPLITS) - 1)
        mapping = dict(zip(groups, (SPLITS[a] for a in assignment)))
        frame.loc[block.index, "split"] = block["group"].map(mapping)

    # Final leakage guard across all rows.
    frame["_p"] = frame["split"].map(priority)
    top = frame.groupby("group")["_p"].transform("max")
    leaking = frame["_p"] < top
    stats = {"dropped_cross_split_duplicates": int(leaking.sum())}
    frame = frame[~leaking].drop(columns="_p").reset_index(drop=True)
    return frame, stats


def remove_exact_duplicates(frame: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Keep one file per SHA-256 within each split (after split assignment)."""
    before = len(frame)
    frame = frame.drop_duplicates(["split", "sha256"]).reset_index(drop=True)
    return frame, before - len(frame)


def build_manifest(cfg: dict[str, Any], seed: int) -> tuple[pd.DataFrame, dict[str, Any]]:
    data_cfg = cfg["data"]
    clean_cfg = data_cfg["cleaning"]
    report: dict[str, Any] = {}

    collected = collect_sources(cfg)
    report["collected"] = int(len(collected))
    collected = cap_per_source(collected, data_cfg.get("max_images_per_source"), seed)
    report["after_cap"] = int(len(collected))

    inspected, bad = inspect_images(collected["path"].tolist(), int(clean_cfg["min_side"]), int(clean_cfg["workers"]))
    report["unreadable_or_too_small"] = int(len(bad))
    frame = collected.merge(inspected, on="path", how="inner")

    groups, dup_stats = duplicate_groups(
        frame["sha256"].tolist(), frame["dhash"].tolist(),
        int(clean_cfg["near_duplicate_hamming"]), int(clean_cfg["max_bucket_size"]),
    )
    frame["group"] = groups
    report.update(dup_stats)
    report["duplicate_groups_with_multiple_images"] = int((pd.Series(groups).value_counts() > 1).sum())
    cross_label = frame.groupby("group")["label"].nunique()
    report["groups_with_both_labels"] = int((cross_label > 1).sum())

    frame, split_stats = assign_splits(frame, cfg, seed)
    report.update(split_stats)
    if clean_cfg.get("remove_exact_duplicates", True):
        frame, removed = remove_exact_duplicates(frame)
        report["removed_exact_duplicates_within_split"] = removed

    frame["dhash"] = frame["dhash"].map(lambda h: f"{int(h):016x}")
    frame = frame[MANIFEST_COLUMNS].sort_values(["split", "label", "generator", "path"]).reset_index(drop=True)
    verify_no_leakage(frame)
    return frame, {"report": report, "bad_files": bad}


# ---------------------------------------------------------------------------
# 5. Manifest I/O, leakage checks, statistics
# ---------------------------------------------------------------------------

def load_manifest(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Manifest not found: {path}. Run: python -m ai_image_detector.scripts.prepare_dataset")
    frame = pd.read_csv(path, dtype={"sha256": str, "dhash": str, "generator": str})
    missing = {"path", "label", "generator", "split"} - set(frame.columns)
    if missing:
        raise ValueError(f"Manifest {path} is missing columns {sorted(missing)}")
    bad_splits = set(frame["split"].unique()) - set(SPLITS)
    if bad_splits:
        raise ValueError(f"Manifest has unknown splits {bad_splits}")
    return frame


def verify_no_leakage(frame: pd.DataFrame) -> None:
    """Raise if any file content or duplicate group appears in more than one split."""
    for column in ("sha256", "group"):
        if column in frame:
            spread = frame.groupby(column)["split"].nunique()
            if (spread > 1).any():
                raise RuntimeError(f"Leakage: {int((spread > 1).sum())} {column} values span multiple splits")


def generator_overlap(frame: pd.DataFrame) -> dict[str, list[str]]:
    """Which fake generators of each evaluation split were also seen in training."""
    train = set(frame[(frame["split"] == "train") & (frame["label"] == FAKE)]["generator"])
    result = {}
    for split in ("validation", "test"):
        gens = set(frame[(frame["split"] == split) & (frame["label"] == FAKE)]["generator"])
        result[f"{split}_seen_generators"] = sorted(gens & train)
        result[f"{split}_unseen_generators"] = sorted(gens - train)
    return result


def seen_sources(frame: pd.DataFrame) -> set[str]:
    return set(frame.loc[frame["split"] == "train", "generator"])


def sample_weights(frame: pd.DataFrame, mode: str) -> np.ndarray:
    """Per-sample loss weights with mean 1.

    ``class``: both classes contribute equally.
    ``class_source``: classes contribute equally, and within a class every
    source/generator contributes equally.
    """
    n = len(frame)
    if mode == "none":
        return np.ones(n, dtype=np.float32)
    labels = frame["label"].to_numpy()
    weights = np.zeros(n, dtype=np.float64)
    for label in (REAL, FAKE):
        mask = labels == label
        if not mask.any():
            continue
        if mode == "class":
            weights[mask] = 1.0 / mask.sum()
        elif mode == "class_source":
            gens = frame.loc[mask, "generator"]
            counts = gens.map(gens.value_counts()).to_numpy()
            weights[mask] = 1.0 / (counts * gens.nunique())
        else:
            raise ValueError(f"Unknown balance mode {mode!r}")
    weights *= n / weights.sum()
    return weights.astype(np.float32)


# ---------------------------------------------------------------------------
# 6. PyTorch dataset
# ---------------------------------------------------------------------------

class ManifestDataset(Dataset):
    """Loads manifest rows. Unreadable files return ``None`` and are dropped by
    :func:`collate_skip_none`, so one bad file never kills a long run."""

    def __init__(self, frame: pd.DataFrame, transform: Callable[[Image.Image], Any],
                 perturbation: Callable[[Image.Image], Image.Image] | None = None,
                 weights: np.ndarray | None = None) -> None:
        self.paths = frame["path"].astype(str).tolist()
        self.labels = frame["label"].astype(int).to_numpy()
        self.weights = np.ones(len(frame), np.float32) if weights is None else weights.astype(np.float32)
        self.transform = transform
        self.perturbation = perturbation

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> dict[str, Any] | None:
        try:
            image = load_rgb(self.paths[index])
            if self.perturbation is not None:
                image = self.perturbation(image)
            inputs = self.transform(image)
        except (OSError, ValueError, UnidentifiedImageError) as exc:
            LOGGER.warning("Skipping unreadable image %s: %s", self.paths[index], exc)
            return None
        return {
            "inputs": inputs,
            "label": torch.tensor(self.labels[index], dtype=torch.float32),
            "weight": torch.tensor(self.weights[index], dtype=torch.float32),
            "index": torch.tensor(index, dtype=torch.long),
        }


def collate_skip_none(batch: list[dict[str, Any] | None]) -> dict[str, Any] | None:
    batch = [item for item in batch if item is not None]
    if not batch:
        return None
    return torch.utils.data.default_collate(batch)


def make_loader(dataset: Dataset, batch_size: int, shuffle: bool, cfg: dict[str, Any],
                seed: int, drop_last: bool = False) -> torch.utils.data.DataLoader:
    from .common import seed_worker

    workers = int(cfg["loader"]["num_workers"])
    generator = torch.Generator()
    generator.manual_seed(seed)
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=bool(cfg["loader"].get("pin_memory", True)) and torch.cuda.is_available(),
        persistent_workers=workers > 0,
        prefetch_factor=4 if workers > 0 else None,
        collate_fn=collate_skip_none,
        worker_init_fn=seed_worker,
        generator=generator,
        drop_last=drop_last,
    )
