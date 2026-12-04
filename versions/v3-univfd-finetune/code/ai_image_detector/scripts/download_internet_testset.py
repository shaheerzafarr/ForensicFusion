"""Download a small labelled test set of real and AI-generated images from the internet.

Two presets:

``artifact-style`` (default): images of **the kind the model was trained on**.
    The same real-photo collections and the same generation of generators as
    ArtiFact, prepared the way ArtiFact images are: centre-cropped to a square,
    resized to 200x200 and saved as JPEG (quality 95). Every image is checked
    against the dHash of all 166,301 images in the v3 data manifest and dropped
    if it is a near-duplicate (Hamming distance <= 3) of any of them, so no test
    image was used for training, validation or the earlier test.

    * Real (100): COCO 20, ImageNet 20, FFHQ 20, CelebA-HQ 15, AFHQ 15,
      LSUN 10 (all of them ArtiFact real sources).
    * AI (100), 20 each: Stable Diffusion 1.5, StyleGAN2 and BigGAN
      (generators seen in training), GLIDE and VQ-Diffusion (ArtiFact
      generators held out of training, used only in its test split).

``modern``: 100 Unsplash photos (via Lorem Picsum, longer side 1024 px) and 25
    images each from FLUX, DALL-E 3, Midjourney and Stable Diffusion 3
    (Hugging Face dataset ``Rapidata/700k_Human_Preference_Dataset_FLUX_SD3_MJ_DALLE3``),
    at their native size. None of these is like the training data.

    python -m ai_image_detector.scripts.download_internet_testset --out ../runs/2026-12-04_artifact-style-test
    python -m ai_image_detector.scripts.download_internet_testset --preset modern --out <folder>

Writes ``<out>/images/...`` and ``<out>/manifest.csv``. Re-running skips files
that already exist, so an interrupted download can be resumed.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import random
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

USER_AGENT = "ForensicFusion-testset/1.0"
VIEWER = "https://datasets-server.huggingface.co"
TRAINING_MANIFEST = Path(__file__).resolve().parents[3] / "runs" / "2026-12-03_colab-t4" / "data" / "manifest.csv.gz"

FIELDS = ["path", "label", "class", "source", "generator", "seen_in_training", "width", "height",
          "original_width", "original_height", "format", "bytes", "sha256", "dhash",
          "nearest_artifact_distance", "url", "origin", "credit"]


# ---------------------------------------------------------------------------
# Network
# ---------------------------------------------------------------------------

def http_get(url: str, retries: int = 6) -> bytes:
    for attempt in range(retries):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(request, timeout=120) as response:
                return response.read()
        except urllib.error.HTTPError as exc:
            if attempt == retries - 1 or exc.code not in (429, 500, 502, 503, 504):
                raise
            # rate limited: honour Retry-After, otherwise back off for longer each time
            wait = int(exc.headers.get("Retry-After") or 0) or 30 * (attempt + 1)
            print(f"  HTTP {exc.code}, waiting {wait} s")
            time.sleep(min(wait, 300))
        except Exception:  # noqa: BLE001 - other network errors are retried
            if attempt == retries - 1:
                raise
            time.sleep(2 * (attempt + 1))
    raise RuntimeError("unreachable")


_PAGES: dict[tuple, tuple[list[dict], int]] = {}


def viewer_rows(dataset: str, split: str, offset: int, length: int = 100,
                config: str = "default") -> tuple[list[dict], int]:
    """One page of rows from the Hugging Face dataset viewer (cached for the run)."""
    key = (dataset, config, split, offset, length)
    if key not in _PAGES:
        query = urllib.parse.urlencode({"dataset": dataset, "config": config, "split": split,
                                        "offset": offset, "length": length})
        data = json.loads(http_get(f"{VIEWER}/rows?{query}"))
        _PAGES[key] = ([r["row"] for r in data["rows"]], int(data["num_rows_total"]))
    return _PAGES[key]


# ---------------------------------------------------------------------------
# Images, hashes and the leakage check
# ---------------------------------------------------------------------------

def dhash64(image: Image.Image) -> int:
    """Same 64-bit difference hash as ``utils.dataset_utils.dhash64`` (used to build the v3 split)."""
    small = np.asarray(image.convert("L").resize((9, 8), Image.BILINEAR), dtype=np.int16)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return int(np.packbits(bits).view(">u8")[0])


def _min_hamming(pool: np.ndarray, value: int) -> int:
    if not len(pool):
        return 64
    xor = np.bitwise_xor(pool, np.uint64(value))
    return int(np.unpackbits(xor.view(np.uint8).reshape(-1, 8), axis=1).sum(axis=1).min())


class LeakageIndex:
    """dHashes of every image in the v3 data manifest (train, validation and test)."""

    def __init__(self, manifest: Path) -> None:
        with gzip.open(manifest, "rt", encoding="utf-8") as handle:
            hashes = [int(row["dhash"], 16) for row in csv.DictReader(handle) if row["dhash"]]
        self.hashes = np.array(hashes, dtype=np.uint64)
        self.accepted: list[int] = []       # images already in this test set

    def training_distance(self, value: int) -> int:
        return _min_hamming(self.hashes, value)

    def is_duplicate(self, value: int, max_distance: int = 3) -> bool:
        return (self.training_distance(value) <= max_distance
                or _min_hamming(np.array(self.accepted, dtype=np.uint64), value) <= max_distance)


def to_artifact_format(data: bytes, size: int, quality: int) -> tuple[Image.Image, bytes, tuple[int, int]]:
    """Centre square crop, resize to size x size, JPEG: the format of ArtiFact images."""
    with Image.open(io.BytesIO(data)) as image:
        image = image.convert("RGB")
        original = image.size
        side = min(image.size)
        left, top = (image.width - side) // 2, (image.height - side) // 2
        image = image.crop((left, top, left + side, top + side)).resize((size, size), Image.LANCZOS)
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=quality)
    return image, buffer.getvalue(), original


def describe(data: bytes) -> dict:
    with Image.open(io.BytesIO(data)) as image:
        image.verify()
    with Image.open(io.BytesIO(data)) as image:
        return {"width": image.width, "height": image.height, "format": image.format, "bytes": len(data),
                "sha256": hashlib.sha256(data).hexdigest(), "dhash": f"{dhash64(image):016x}"}


# ---------------------------------------------------------------------------
# Preset 1: ArtiFact-style images
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Source:
    name: str                   # ArtiFact name of the source / generator
    label: int                  # 0 real, 1 AI-generated
    count: int
    dataset: str
    split: str
    seen: str                   # "yes" if this source / generator is in the v3 training split
    where: tuple[str, int] | None = None   # keep only rows whose column equals the value
    description: str = ""


TINY_GENIMAGE = "TheKernel01/Tiny-GenImage"   # generator ids: 2 BigGAN, 3 GLIDE, 6 SD1.5, 7 VQDM
ARTIFACT_STYLE = [
    Source("coco", 0, 20, "bitmind/MS-COCO", "train", "yes", description="MS-COCO photo"),
    Source("imagenet", 0, 20, "evanarlian/imagenet_1k_resized_256", "train", "yes", description="ImageNet photo"),
    Source("ffhq", 0, 20, "bitmind/ffhq-256", "train", "yes", description="FFHQ face photo"),
    Source("celebahq", 0, 15, "bitmind/celeb-a-hq", "train", "yes", description="CelebA-HQ face photo"),
    Source("afhq", 0, 15, "bitmind/AFHQ", "train", "yes", description="AFHQ animal photo"),
    Source("lsun", 0, 10, "pcuenq/lsun-bedrooms", "train", "yes", description="LSUN bedroom photo"),
    Source("stable_diffusion", 1, 20, TINY_GENIMAGE, "validation", "yes", where=("generator", 6),
           description="Stable Diffusion 1.5 (GenImage)"),
    Source("stylegan2", 1, 20, "javi22/this-person-does-not-exist-10k", "train", "yes",
           description="StyleGAN2 face (thispersondoesnotexist.com)"),
    Source("big_gan", 1, 20, TINY_GENIMAGE, "validation", "yes", where=("generator", 2),
           description="BigGAN (GenImage)"),
    Source("glide", 1, 20, TINY_GENIMAGE, "validation", "no", where=("generator", 3),
           description="GLIDE (GenImage)"),
    Source("vq_diffusion", 1, 20, TINY_GENIMAGE, "validation", "no", where=("generator", 7),
           description="VQ-Diffusion (GenImage)"),
]


def collect_artifact_style(out: Path, rng: random.Random, index: LeakageIndex, size: int,
                           quality: int) -> list[dict]:
    records = []
    skipped = {"near_duplicate": 0, "unreadable": 0}
    for source in ARTIFACT_STYLE:
        cls = "real" if source.label == 0 else "ai_generated"
        total = viewer_rows(source.dataset, source.split, 0, 1)[1]
        offsets = rng.sample(range(0, max(1, total - 100), 100), k=min(60, max(1, total // 100)))
        taken = 0
        for offset in offsets:
            if taken == source.count:
                break
            rows, _ = viewer_rows(source.dataset, source.split, offset)
            order = list(range(len(rows)))
            rng.shuffle(order)
            per_page = 0
            for i in order:
                if taken == source.count or per_page == 4:     # spread picks over several pages
                    break
                row = rows[i]
                if source.where and row.get(source.where[0]) != source.where[1]:
                    continue
                row_id = offset + i
                url = row["image"]["src"]
                local = Path("images") / cls / source.name / f"{source.name}_{row_id:07d}.jpg"
                target = out / local
                try:
                    original = (int(row["image"].get("width") or 0), int(row["image"].get("height") or 0))
                    if target.exists():
                        data = target.read_bytes()
                    else:
                        image, data, original = to_artifact_format(http_get(url), size, quality)
                        if index.is_duplicate(dhash64(image)):
                            skipped["near_duplicate"] += 1
                            print(f"  skip {source.name} row {row_id}: near-duplicate of a known image")
                            continue
                        target.parent.mkdir(parents=True, exist_ok=True)
                        target.write_bytes(data)
                    meta = describe(data)
                except Exception as exc:  # noqa: BLE001
                    skipped["unreadable"] += 1
                    print(f"  skip {source.name} row {row_id}: {exc}")
                    continue
                value = int(meta["dhash"], 16)
                index.accepted.append(value)
                taken += 1
                per_page += 1
                records.append({"path": local.as_posix(), "label": source.label, "class": cls,
                                "source": source.dataset, "generator": source.name, "seen_in_training": source.seen,
                                **meta, "original_width": original[0], "original_height": original[1],
                                "nearest_artifact_distance": index.training_distance(value),
                                "url": url.split("?")[0],
                                "origin": f"hf://datasets/{source.dataset} split={source.split} row={row_id}",
                                "credit": source.description})
                print(f"  {cls:<12} {source.name:<16} {taken:>3}/{source.count}  row {row_id}")
        if taken < source.count:
            raise RuntimeError(f"only {taken} of {source.count} images found for {source.name}")
    print(f"skipped: {skipped}")
    return records


# ---------------------------------------------------------------------------
# Preset 2: modern generators and full-size photos
# ---------------------------------------------------------------------------

RAPIDATA = "Rapidata/700k_Human_Preference_Dataset_FLUX_SD3_MJ_DALLE3"
RAPIDATA_SPLITS = [f"train_{i:04d}" for i in range(1, 27)]
MODERN_GENERATORS = {"flux": "flux", "dalle-3": "dalle3", "mj": "midjourney", "stable_diffusion": "sd3"}


def _save_raw(url: str, target: Path) -> dict:
    if not target.exists():
        data = http_get(url)
        describe(data)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    return describe(target.read_bytes())


def collect_modern_ai(per_generator: int, rng: random.Random, out: Path) -> list[dict]:
    wanted = {name: per_generator for name in MODERN_GENERATORS}
    seen_paths: set[str] = set()
    seen_prompts: set[str] = set()
    records: list[dict] = []
    totals: dict[str, int] = {}
    attempts = 0
    while any(wanted.values()):
        attempts += 1
        if attempts > 200:
            raise RuntimeError(f"could not find enough images, still missing {wanted}")
        split = rng.choice(RAPIDATA_SPLITS)
        if split not in totals:
            totals[split] = viewer_rows(RAPIDATA, split, 0, 1)[1]
        offset = rng.randrange(0, max(1, totals[split] - 100))
        rows = list(viewer_rows(RAPIDATA, split, offset)[0])
        rng.shuffle(rows)
        for row in rows:
            for side in ("1", "2"):
                model, image_path = row[f"model{side}"], row[f"image{side}_path"]
                generator = MODERN_GENERATORS.get(model)
                # one image per prompt, so no two images show the same scene
                if not generator or not wanted[model] or image_path in seen_paths or row["prompt"] in seen_prompts:
                    continue
                seen_paths.add(image_path)
                seen_prompts.add(row["prompt"])
                url = row[f"image{side}"]["src"]
                local = Path("images") / "ai_generated" / generator / f"{generator}_{Path(image_path).stem}.jpg"
                try:
                    meta = _save_raw(url, out / local)
                except Exception as exc:  # noqa: BLE001
                    print(f"  skip {image_path}: {exc}")
                    continue
                wanted[model] -= 1
                records.append({"path": local.as_posix(), "label": 1, "class": "ai_generated",
                                "source": "rapidata", "generator": generator, "seen_in_training": "no", **meta,
                                "original_width": meta["width"], "original_height": meta["height"],
                                "nearest_artifact_distance": "", "url": url.split("?")[0],
                                "origin": f"hf://datasets/{RAPIDATA}/{image_path}",
                                "credit": f"prompt: {row['prompt'][:200]}"})
                print(f"  ai {generator:<10} {len(records):>3}  {image_path}")
                break       # at most one image per comparison row
    return records


def collect_modern_real(count: int, long_side: int, rng: random.Random, out: Path) -> list[dict]:
    catalogue: list[dict] = []
    for page in range(1, 20):
        items = json.loads(http_get(f"https://picsum.photos/v2/list?page={page}&limit=100"))
        if not items:
            break
        catalogue.extend(items)
    records = []
    for i, item in enumerate(sorted(rng.sample(catalogue, count), key=lambda x: int(x["id"])), 1):
        w, h = int(item["width"]), int(item["height"])
        scale = min(1.0, long_side / max(w, h))
        url = f"https://picsum.photos/id/{item['id']}/{max(1, round(w * scale))}/{max(1, round(h * scale))}.jpg"
        local = Path("images") / "real" / "unsplash" / f"unsplash_{int(item['id']):04d}.jpg"
        meta = _save_raw(url, out / local)
        records.append({"path": local.as_posix(), "label": 0, "class": "real", "source": "unsplash",
                        "generator": "unsplash", "seen_in_training": "no", **meta,
                        "original_width": w, "original_height": h, "nearest_artifact_distance": "",
                        "url": url, "origin": item["url"], "credit": f"photo: {item['author']}"})
        print(f"  real {i:>3}  id={item['id']}  {item['author']}")
    return records


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", required=True)
    parser.add_argument("--preset", choices=["artifact-style", "modern"], default="artifact-style")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--size", type=int, default=200, help="artifact-style: output side in pixels")
    parser.add_argument("--jpeg-quality", type=int, default=95, help="artifact-style: JPEG quality")
    parser.add_argument("--training-manifest", default=str(TRAINING_MANIFEST),
                        help="artifact-style: manifest whose images must not reappear in the test set")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")   # author names on a Windows console
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if args.preset == "artifact-style":
        index = LeakageIndex(Path(args.training_manifest))
        print(f"leakage index: {len(index.hashes):,} hashes from {args.training_manifest}")
        records = collect_artifact_style(out, random.Random(args.seed), index, args.size, args.jpeg_quality)
    else:
        records = collect_modern_ai(25, random.Random(args.seed), out)
        records += collect_modern_real(100, 1024, random.Random(args.seed + 1), out)

    with open(out / "manifest.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(sorted(records, key=lambda r: r["path"]))
    real = sum(r["label"] == 0 for r in records)
    print(f"wrote {real} real + {len(records) - real} AI images; manifest: {out / 'manifest.csv'}")


if __name__ == "__main__":
    main()
