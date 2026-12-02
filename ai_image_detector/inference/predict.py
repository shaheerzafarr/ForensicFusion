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
from ..utils.preprocessing import load_rgb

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
                 threshold: float | None = None) -> None:
        self.cfg = cfg
        self.device = get_device(device)
        spec = f"model={checkpoint}" if checkpoint else "official"
        self.detector: Detector = load_detector(spec, cfg, self.device)
        if threshold is not None:
            if not 0.0 < threshold < 1.0:
                raise ValueError("threshold must be in (0, 1)")
            self.detector.threshold = threshold
        self.amp = autocast_dtype(self.device, bool(cfg["training"].get("mixed_precision", True)))
        self.bands = cfg.get("inference", {}).get("confidence_bands", {"high": 0.9, "medium": 0.7})

    def predict(self, path: str | Path) -> dict[str, Any]:
        path = Path(path)
        try:
            image = load_rgb(str(path))
        except (OSError, ValueError) as exc:
            return {"image": str(path), "error": f"could not read image: {exc}"}
        inputs = self.detector.transform(image)
        inputs = {k: v.unsqueeze(0) for k, v in inputs.items()} if isinstance(inputs, dict) else inputs.unsqueeze(0)
        logit = self.detector.logits(inputs, self.device, self.amp)
        ai_probability = float(self.detector.probability(logit)[0])
        threshold = self.detector.threshold
        return {
            "image": str(path),
            "prediction": "AI-generated" if ai_probability >= threshold else "Real",
            "ai_probability": round(ai_probability, 4),
            "real_probability": round(1 - ai_probability, 4),
            "confidence": confidence_label(ai_probability, threshold, self.bands),
            "threshold": round(threshold, 4),
            "calibrated": self.detector.temperature != 1.0,
            "model_version": self.detector.model_version,
            "note": DISCLAIMER,
        }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Real vs AI-generated image prediction")
    parser.add_argument("images", nargs="+", help="image file(s)")
    parser.add_argument("--config", default="ai_image_detector/configs/config.yaml")
    parser.add_argument("--checkpoint", default=None,
                        help="fine-tuned checkpoint; omitted = official UnivFD weights (uncalibrated)")
    parser.add_argument("--threshold", type=float, default=None,
                        help="override the calibrated decision threshold on the AI probability")
    parser.add_argument("--device", default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> list[dict[str, Any]]:
    args = parse_args(argv)
    setup_logging(logging.WARNING)
    cfg = load_config(args.config)
    predictor = Predictor(cfg, args.checkpoint, args.device, args.threshold)
    results = []
    with torch.inference_mode():
        for image in args.images:
            results.append(predictor.predict(image))
    json.dump(results[0] if len(results) == 1 else results, sys.stdout, indent=2)
    sys.stdout.write("\n")
    return results


if __name__ == "__main__":
    main()
