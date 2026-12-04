from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from ai_image_detector.utils.dataset_utils import (
    assign_splits, collect_split_folders, dhash64, duplicate_groups, inspect_image, sample_weights,
    verify_no_leakage,
)
from ai_image_detector.utils.preprocessing import Perturbation, jpeg_compress

from .conftest import make_image


def test_corrupt_and_truncated_images_are_rejected(tmp_path):
    good = tmp_path / "good.png"
    make_image(good, "real", 0)
    truncated = tmp_path / "truncated.jpg"
    Image.open(good).save(truncated, quality=90)
    truncated.write_bytes(truncated.read_bytes()[:500])
    garbage = tmp_path / "garbage.webp"
    garbage.write_bytes(b"not an image")
    assert "error" not in inspect_image(str(good), 32)
    assert "error" in inspect_image(str(truncated), 32)
    assert "error" in inspect_image(str(garbage), 32)
    assert "too small" in inspect_image(str(good), 1000)["error"]


def test_near_duplicates_are_grouped(tmp_path):
    a = tmp_path / "a.png"
    make_image(a, "fake", 1)
    image = Image.open(a).convert("RGB")
    b_img = jpeg_compress(image.resize((200, 200)), 70)          # re-encoded, rescaled copy
    c = tmp_path / "c.png"
    make_image(c, "fake", 99)
    hashes = [dhash64(image), dhash64(b_img), dhash64(Image.open(c))]
    groups, stats = duplicate_groups(["x", "y", "z"], hashes, max_hamming=3, max_bucket=100)
    assert groups[0] == groups[1]
    assert groups[2] != groups[0]
    exact, _ = duplicate_groups(["same", "same", "other"], [1, 2, 3], max_hamming=-1, max_bucket=100)
    assert exact[0] == exact[1] != exact[2]


def _frame(n_per_gen: int = 30) -> pd.DataFrame:
    rows = []
    for gen, label in (("coco", 0), ("lsun", 0), ("sd", 1), ("biggan", 1), ("glide", 1), ("metfaces", 0)):
        for i in range(n_per_gen):
            rows.append({"path": f"{gen}/{i}.png", "label": label, "generator": gen, "split": None})
    frame = pd.DataFrame(rows)
    frame["group"] = np.arange(len(frame))
    return frame


def test_generator_separated_split_and_no_leakage():
    frame = _frame()
    # a near-duplicate pair straddling a free source and a test-only source
    frame.loc[frame["path"] == "coco/0.png", "group"] = int(frame.loc[frame["path"] == "glide/0.png", "group"].iloc[0])
    cfg = {"data": {"split": {"ratios": {"train": 0.8, "validation": 0.1, "test": 0.1},
                              "validation_only_sources": ["biggan"], "test_only_sources": ["glide", "metfaces"]}}}
    out, _ = assign_splits(frame, cfg, seed=0)
    assert set(out.loc[out["generator"] == "glide", "split"]) == {"test"}
    assert set(out.loc[out["generator"] == "metfaces", "split"]) == {"test"}
    assert set(out.loc[out["generator"] == "biggan", "split"]) == {"validation"}
    assert set(out.loc[out["generator"] == "sd", "split"]) == {"train", "validation", "test"}
    assert out.loc[out["path"] == "coco/0.png", "split"].iloc[0] == "test"   # follows its duplicate
    verify_no_leakage(out)


def test_leakage_guard_raises():
    frame = pd.DataFrame({"sha256": ["a", "a"], "split": ["train", "test"], "group": [0, 1]})
    with pytest.raises(RuntimeError):
        verify_no_leakage(frame)


def test_class_source_weights_balance_classes_and_sources():
    frame = pd.DataFrame({"label": [0] * 90 + [1] * 10 + [1] * 30,
                          "generator": ["coco"] * 90 + ["sd"] * 10 + ["gan"] * 30})
    w = sample_weights(frame, "class_source")
    assert np.isclose(w.mean(), 1.0)
    assert np.isclose(w[frame["label"] == 0].sum(), w[frame["label"] == 1].sum())
    assert np.isclose(w[frame["generator"] == "sd"].sum(), w[frame["generator"] == "gan"].sum())


def test_split_folder_layout(tmp_path):
    for split in ("train", "validation", "test"):
        make_image(tmp_path / split / "real" / "r.jpg", "real", 1)
        make_image(tmp_path / split / "ai_generated" / "flux" / "f.webp", "fake", 2)
        make_image(tmp_path / split / "ai_generated" / "g.png", "fake", 3)
    frame = collect_split_folders(tmp_path, {".jpg", ".png", ".webp"})
    assert len(frame) == 9
    assert set(frame["generator"]) == {"unspecified_real", "flux", "unspecified_ai_generated"}


def test_perturbations_keep_rgb(tmp_path):
    path = tmp_path / "x.png"
    make_image(path, "real", 4)
    image = Image.open(path).convert("RGB")
    for pert in (Perturbation("j", "jpeg", 50), Perturbation("r", "resize", 0.5), Perturbation("b", "blur", 1.0),
                 Perturbation("n", "noise", 5.0), Perturbation("s", "resolution", 512)):
        out = pert(image)
        assert out.mode == "RGB"
    assert Perturbation("r", "resize", 0.5)(image).size == (128, 128)
    noisy1, noisy2 = Perturbation("n", "noise", 5.0)(image), Perturbation("n", "noise", 5.0)(image)
    assert np.array_equal(np.asarray(noisy1), np.asarray(noisy2))   # deterministic across models


def test_artifact_subset_extraction_and_loading(tmp_path):
    import zipfile

    from ai_image_detector.scripts.extract_artifact_subset import extract_zip
    from ai_image_detector.utils.common import load_config
    from ai_image_detector.utils.dataset_utils import collect_artifact

    src = tmp_path / "src" / "artifact"
    for source, target, n in (("coco", 0, 12), ("glide", 1, 9)):
        rows = ["image_path,target,category"]
        for i in range(n):
            make_image(src / source / "images" / f"{i}.jpg", "real" if target == 0 else "fake", i, (64, 64))
            rows.append(f"images/{i}.jpg,{target},x")
        (src / source / "metadata.csv").write_text("\n".join(rows))
    archive = tmp_path / "artifact.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        for path in src.rglob("*"):
            zf.write(path, path.relative_to(src.parent).as_posix())

    dest = tmp_path / "dest"
    counts = extract_zip(archive, dest, per_source=5, seed=42)
    assert counts == {"artifact/coco": 5, "artifact/glide": 5}
    again = extract_zip(archive, tmp_path / "dest2", per_source=5, seed=42)   # deterministic
    assert sorted(p.name for p in (dest / "artifact/coco/images").iterdir()) == \
        sorted(p.name for p in (tmp_path / "dest2/artifact/coco/images").iterdir())
    assert again == counts

    frame = collect_artifact(dest, {".jpg"}, only_existing=True)
    assert len(frame) == 10
    assert set(frame["generator"]) == {"coco", "glide"}
    assert all(Path(p).is_file() for p in frame["path"])
    assert dict(frame.groupby("generator")["label"].first()) == {"coco": 0, "glide": 1}

    # config inheritance: config_colab.yaml overrides config.yaml
    cfg = load_config(Path(__file__).resolve().parents[1] / "configs" / "config_colab.yaml")
    assert cfg["loader"]["num_workers"] == 2
    assert cfg["data"]["sources"][0]["only_existing_files"] is True
    assert cfg["training"]["stage2"]["train_last_n_blocks"] == 2       # inherited


def test_artifact_export_roundtrip(tmp_path):
    import zipfile

    from ai_image_detector.scripts.export_artifact_subset import main as export_main
    from ai_image_detector.scripts.extract_artifact_subset import extract_zip
    from ai_image_detector.utils.dataset_utils import collect_artifact

    root = tmp_path / "artifact"
    for source, target, n in (("coco", 0, 12), ("glide", 1, 9)):
        rows = ["image_path,target,category"]
        for i in range(n):
            make_image(root / source / "images" / f"{i}.jpg", "real" if target == 0 else "fake", i, (64, 64))
            rows.append(f"images/{i}.jpg,{target},x")
        (root / source / "metadata.csv").write_text("\n".join(rows))

    out = tmp_path / "out" / "subset.zip"
    export_main(["--root", str(root), "--out", str(out), "--per-source", "5", "--workers", "4"])
    names = zipfile.ZipFile(out).namelist()
    assert {"coco/metadata.csv", "glide/metadata.csv"} <= set(names)
    assert sum(n.endswith(".jpg") for n in names) == 10

    dest = tmp_path / "dest"
    extract_zip(out, dest, per_source=None, seed=0)
    frame = collect_artifact(dest, {".jpg"}, only_existing=True)
    assert len(frame) == 10 and dict(frame.groupby("generator")["label"].first()) == {"coco": 0, "glide": 1}

    # a size limit lowers the per-source cap instead of failing
    small = tmp_path / "small.zip"
    quarter = sum(p.stat().st_size for p in root.rglob("*.jpg")) / 4    # < the 10 images selected above
    export_main(["--root", str(root), "--out", str(small), "--per-source", "5", "--workers", "4",
                 "--max-gb", str(quarter / 1e9)])
    assert sum(n.endswith(".jpg") for n in zipfile.ZipFile(small).namelist()) < 10


def test_multi_crop_views_cover_large_images_only():
    from ai_image_detector.utils.preprocessing import multi_crop_views

    small = Image.new("RGB", (300, 260))
    assert [name for name, _ in multi_crop_views(small, 224)] == ["center"]

    large = Image.new("RGB", (941, 1672))
    views = multi_crop_views(large, 224, grid=3)
    names = [name for name, _ in views]
    assert names[0] == "whole" and min(views[0][1].size) == 224
    tiles = views[1:]
    assert len(tiles) == 9 and all(v.size == (224, 224) for _, v in tiles)
    assert "tile_0_0" in names and "tile_717_1448" in names          # corners are covered

    wide = Image.new("RGB", (500, 340))                              # 2 x 2 grid is enough
    assert len(multi_crop_views(wide, 224, grid=3)) == 1 + 3 * 2
