"""End-to-end smoke test: prepare -> train (stages 1+2) -> evaluate -> predict, on CPU,
with a tiny random CLIP standing in for ViT-L/14."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from ai_image_detector.evaluation import evaluate
from ai_image_detector.inference import predict
from ai_image_detector.scripts import prepare_dataset
from ai_image_detector.training import train

from .conftest import make_image

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "config.yaml"


def _write_config(tmp_path: Path, head_file: Path) -> Path:
    cfg = yaml.safe_load(CONFIG.read_text())
    data = tmp_path / "data"
    seed = 0
    for gen, kind, n in (("coco", "real", 24), ("sd15", "fake", 12), ("gan", "fake", 12),
                         ("vqgan", "fake", 8), ("landscape", "real", 8)):
        for i in range(n):
            seed += 1
            make_image(data / gen / f"{i}.png", kind, seed, size=(240 + i, 230))
    # the same picture copied into two sources -> must not straddle splits
    (data / "landscape" / "dup.png").write_bytes((data / "coco" / "0.png").read_bytes())
    cfg["output_dir"] = str(tmp_path / "out")
    cfg["model"]["head_weights"] = str(head_file)
    cfg["model"]["head_weights_sha256"] = None
    cfg["data"]["manifest"] = str(tmp_path / "out" / "manifest.csv")
    cfg["data"]["sources"] = [
        {"type": "directory", "root": str(data / g), "label": lab, "generator": g, "split": None}
        for g, lab in (("coco", "real"), ("sd15", "ai_generated"), ("gan", "ai_generated"),
                       ("vqgan", "ai_generated"), ("landscape", "real"))
    ]
    cfg["data"]["split"] = {"ratios": {"train": 0.6, "validation": 0.2, "test": 0.2},
                            "validation_only_sources": [], "test_only_sources": ["vqgan", "landscape"]}
    cfg["data"]["cleaning"]["workers"] = 2
    cfg["loader"].update(batch_size=4, eval_batch_size=8, num_workers=0, pin_memory=False)
    cfg["training"]["stage1"].update(epochs=3, augmented_views=2, batch_size=8)
    cfg["training"]["stage2"].update(epochs=1, train_last_n_blocks=1)
    cfg["evaluation"]["robustness"] = {"jpeg_quality": [50], "resize_scale": [0.5], "blur_sigma": [],
                                       "noise_std": [5.0], "resolution_shorter_side": []}
    cfg["evaluation"]["robustness_max_samples"] = 16
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


def test_full_pipeline(tmp_path, tiny_clip, head_file, capsys):
    config = _write_config(tmp_path, head_file)
    prepare_dataset.main(["--config", str(config)])
    manifest = tmp_path / "out" / "manifest.csv"
    assert manifest.is_file()
    import pandas as pd

    frame = pd.read_csv(manifest)
    assert set(frame.loc[frame["generator"] == "vqgan", "split"]) == {"test"}
    assert frame.groupby("sha256")["split"].nunique().max() == 1

    summary = train.main(["--config", str(config), "--device", "cpu"])
    final = Path(summary["final_checkpoint"])
    assert final.is_file()
    assert summary["selected_stage"] in {"stage1", "stage2"}
    assert 0 < summary["calibration"]["temperature"]

    # resuming a finished run must not retrain
    again = train.main(["--config", str(config), "--device", "cpu", "--resume"])
    assert again["stage_scores"] == summary["stage_scores"]

    report = evaluate.main(["--config", str(config), "--device", "cpu", "--models", "official",
                            f"finetuned={final}", "--fit-on-validation"])
    assert set(report["models"]) == {"official_univfd", "finetuned"}
    assert "vqgan" in report["dataset"]["unseen_generators"]
    assert "jpeg_q50" in report["models"]["finetuned"]["robustness"]["results"]
    md = (tmp_path / "out" / "evaluation" / "test" / "report.md").read_text(encoding="utf-8")
    assert "Per AI generator" in md and "Robustness" in md

    image = next((tmp_path / "data" / "sd15").glob("*.png"))
    capsys.readouterr()
    predict.main([str(image), "--config", str(config), "--checkpoint", str(final), "--device", "cpu"])
    output = json.loads(capsys.readouterr().out)
    assert output["prediction"] in {"AI-generated", "Real"}
    assert abs(output["ai_probability"] + output["real_probability"] - 1) < 1e-3
    assert output["confidence"] in {"high", "medium", "low"}
    assert output["model_version"] == summary["model_version"]
    assert output["views"] == {"mode": "single_crop", "count": 1}       # small image: calibrated single view

    big = tmp_path / "big.png"
    make_image(big, "fake", 123, size=(700, 500))
    capsys.readouterr()
    predict.main([str(big), "--config", str(config), "--checkpoint", str(final), "--device", "cpu"])
    multi = json.loads(capsys.readouterr().out)
    assert multi["views"]["mode"] == "multi_crop" and multi["views"]["count"] == 1 + 3 * 3
    assert 0 <= multi["ai_probability"] <= 1
    capsys.readouterr()
    predict.main([str(big), "--config", str(config), "--checkpoint", str(final), "--device", "cpu", "--single-crop"])
    assert json.loads(capsys.readouterr().out)["views"]["count"] == 1


def test_time_budget_stops_training_but_still_saves_a_model(tmp_path, tiny_clip, head_file):
    import torch

    config = _write_config(tmp_path, head_file)
    prepare_dataset.main(["--config", str(config)])
    tiny = "training.time_budget_hours=0.000001"

    # an image stage always finishes its first epoch, then stops before an epoch that would not fit
    summary = train.main(["--config", str(config), "--device", "cpu", "--stages", "2",
                          "--set", "training.stage2.epochs=3", "--set", tiny])
    assert Path(summary["final_checkpoint"]).is_file()
    latest = torch.load(tmp_path / "out" / "checkpoints" / "stage2_latest.pt", weights_only=False)
    assert latest["training_state"]["epoch"] == 1
    assert latest["training_state"]["epoch_seconds"] > 0

    # once the budget is used up, later stages are skipped and the earlier stage is kept
    summary = train.main(["--config", str(config), "--device", "cpu", "--stages", "1,2", "--set", tiny])
    assert summary["selected_stage"] == "stage1"
    assert set(summary["stage_scores"]) == {"stage1"}
