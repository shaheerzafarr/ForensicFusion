"""Predict whether images are real photographs or AI-generated.

    python -m ai_image_detector.inference.predict photo.jpg
    python -m ai_image_detector.inference.predict --checkpoint outputs/univfd/checkpoints/univfd_finetuned.pt \
        images/*.png --threshold 0.6

Prints one JSON object per image (a JSON list for several images).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

import torch

from ..models import Detector, load_detector
from ..utils.common import autocast_dtype, get_device, load_config, setup_logging
from ..utils.preprocessing import load_rgb, multi_crop_views

LOGGER = logging.getLogger("ai_image_detector")
DISCLAIMER = ("Statistical estimate from a detector calibrated on its validation data. "
              "Not proof of origin; unseen generators, editing and re-compression can change the result.")


def confidence_label(ai_probability: float, threshold: float, bands: dict[str, float]) -> str:
    """How far the calibrated probability is from the uncertain region.

    ``high`` when the probability of the predicted class is at least
    ``bands['high']``, ``medium`` above ``bands['medium']``, otherwise ``low``.
    Near the decision threshold the answer is always ``low``.
    """
    predicted_ai = ai_probability >= threshold
    p_predicted = ai_probability if predicted_ai else 1 - ai_probability
    if abs(ai_probability - threshold) < 0.05:
        return "low"
    if p_predicted >= bands.get("high", 0.9):
        return "high"
    if p_predicted >= bands.get("medium", 0.7):
        return "medium"
    return "low"


class Predictor:
    def __init__(self, cfg: dict[str, Any], checkpoint: str | None, device: str | None = None,
                 threshold: float | None = None, multi_crop: bool | None = None) -> None:
        self.cfg = cfg
        self.device = get_device(device)
        spec = f"model={checkpoint}" if checkpoint else "official"
        self.detector: Detector = load_detector(spec, cfg, self.device)
        if threshold is not None:
            if not 0.0 < threshold < 1.0:
                raise ValueError("threshold must be in (0, 1)")
            self.detector.threshold = threshold
        self.amp = autocast_dtype(self.device, bool(cfg["training"].get("mixed_precision", True)))
        inference_cfg = cfg.get("inference", {})
        self.bands = inference_cfg.get("confidence_bands", {"high": 0.9, "medium": 0.7})
        multi = inference_cfg.get("multi_crop", {})
        self.multi_crop = bool(multi.get("enabled", True)) if multi_crop is None else multi_crop
        self.grid = int(multi.get("grid", 3))
        self.crop = int(cfg["preprocessing"]["crop_size"])

    @torch.inference_mode()
    def _view_logits(self, image) -> tuple[list[str], torch.Tensor]:
        views = multi_crop_views(image, self.crop, self.grid) if self.multi_crop else [("center", image)]
        inputs = [self.detector.transform(v) for _, v in views]
        if isinstance(inputs[0], dict):     # legacy model: its transform always resizes the whole image
            views, inputs = views[:1], inputs[:1]
            batch = {k: v.unsqueeze(0) for k, v in inputs[0].items()}
        else:
            batch = torch.stack(inputs)
        return [name for name, _ in views], self.detector.logits(batch, self.device, self.amp)

    def predict(self, path: str | Path) -> dict[str, Any]:
        path = Path(path)
        try:
            image = load_rgb(str(path))
        except (OSError, ValueError) as exc:
            return {"image": str(path), "error": f"could not read image: {exc}"}
        names, logits = self._view_logits(image)
        threshold = self.detector.threshold
        details: dict[str, Any] | None = None
        if len(names) == 1:
            logit = logits[0]
        else:
            # Equal weight for the whole-image view and the mean over native-resolution tiles:
            # one sees the global look at training scale, the others fine detail everywhere.
            whole, tiles = logits[0], logits[1:]
            logit = 0.5 * whole + 0.5 * tiles.mean()
            tile_probs = self.detector.probability(tiles)
            whole_prob = float(self.detector.probability(whole.reshape(1))[0])
            flagged = int((tile_probs >= threshold).sum())
            fraction = flagged / len(tiles)
            agree = (whole_prob >= threshold) == (fraction >= 0.5) and not 0.25 < fraction < 0.75
            details = {
                "mode": "multi_crop",
                "count": len(names),
                "whole_image_ai_probability": round(whole_prob, 4),
                "tiles_ai_probability_mean": round(float(tile_probs.mean()), 4),
                "tiles_flagged_ai": f"{flagged}/{len(tiles)}",
                "tiles_ai_probability_range": [round(float(tile_probs.min()), 4), round(float(tile_probs.max()), 4)],
                "views_agree": bool(agree),
            }
        ai_probability = float(self.detector.probability(logit.reshape(1))[0])
        confidence = confidence_label(ai_probability, threshold, self.bands)
        if details is not None and not details["views_agree"]:
            confidence = "low"              # parts of the image point different ways
        result = {
            "image": str(path),
            "prediction": "AI-generated" if ai_probability >= threshold else "Real",
            "ai_probability": round(ai_probability, 4),
            "real_probability": round(1 - ai_probability, 4),
            "confidence": confidence,
            "threshold": round(threshold, 4),
            "calibrated": self.detector.temperature != 1.0,
            "model_version": self.detector.model_version,
            "views": details or {"mode": "single_crop", "count": 1},
            "note": DISCLAIMER,
        }
        return result


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Real vs AI-generated image prediction")
    parser.add_argument("images", nargs="+", help="image file(s)")
    parser.add_argument("--config", default="ai_image_detector/configs/config.yaml")
    parser.add_argument("--checkpoint", default=None,
                        help="fine-tuned checkpoint; omitted = official UnivFD weights (uncalibrated)")
    parser.add_argument("--threshold", type=float, default=None,
                        help="override the calibrated decision threshold on the AI probability")
    parser.add_argument("--single-crop", action="store_true",
                        help="score only the centre 224x224 square (as in training/evaluation) "
                             "instead of multi-crop views of large images")
    parser.add_argument("--device", default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> list[dict[str, Any]]:
    args = parse_args(argv)
    setup_logging(logging.WARNING)
    cfg = load_config(args.config)
    predictor = Predictor(cfg, args.checkpoint, args.device, args.threshold,
                          multi_crop=False if args.single_crop else None)
    results = []
    with torch.inference_mode():
        for image in args.images:
            results.append(predictor.predict(image))
    json.dump(results[0] if len(results) == 1 else results, sys.stdout, indent=2)
    sys.stdout.write("\n")
    return results


if __name__ == "__main__":
    main()
