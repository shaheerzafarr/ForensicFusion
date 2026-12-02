"""Model construction and a uniform ``Detector`` wrapper used by evaluation and inference."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import torch
from torch import nn

from ..utils.checkpoint_utils import read_checkpoint
from ..utils.preprocessing import build_clip_transform
from .hybrid_detector import HybridDetector
from .univfd import UnivFD, load_partial_state

LOGGER = logging.getLogger("ai_image_detector")


def build_model(cfg: dict[str, Any], model_type: str | None = None, load_official_head: bool = True,
                clip_config: Any | None = None) -> UnivFD | HybridDetector:
    model_cfg = cfg["model"]
    model_type = model_type or model_cfg["type"]
    univfd = UnivFD(model_cfg["clip_name"], clip_config=clip_config)
    if load_official_head:
        univfd.load_official_head(model_cfg["head_weights"], model_cfg.get("head_weights_sha256"))
    if model_type == "univfd":
        return univfd
    if model_type == "hybrid":
        hybrid_cfg = model_cfg.get("hybrid", {})
        return HybridDetector(univfd, int(hybrid_cfg.get("npr_channels", 64)), float(hybrid_cfg.get("dropout", 0.1)))
    raise ValueError(f"Unknown model type {model_type!r}")


@dataclass
class Detector:
    """A model plus everything needed to turn an image into a calibrated probability."""

    name: str
    model: nn.Module
    transform: Callable
    model_version: str
    temperature: float = 1.0
    threshold: float = 0.5
    notes: list[str] = field(default_factory=list)

    @torch.no_grad()
    def logits(self, inputs: Any, device: torch.device, amp_dtype: torch.dtype | None = None) -> torch.Tensor:
        inputs = _to_device(inputs, device)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            return self.model(inputs).float()

    def probability(self, logits: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(logits / self.temperature)


def _to_device(inputs: Any, device: torch.device) -> Any:
    if isinstance(inputs, dict):
        return {k: v.to(device, non_blocking=True) for k, v in inputs.items()}
    return inputs.to(device, non_blocking=True)


def load_detector(spec: str, cfg: dict[str, Any], device: torch.device) -> Detector:
    """``official`` | ``finetuned=<ckpt>`` | ``<name>=<ckpt>`` | ``legacy=<model.pt>``."""
    name, _, path = spec.partition("=")
    if name == "official" and not path:
        model = build_model(cfg, "univfd", load_official_head=True)
        detector = Detector("official_univfd", model, build_clip_transform(cfg, training=False),
                            "univfd-official-fc_weights",
                            notes=["Official UnivFD: CLIP ViT-L/14 + fc_weights.pth (trained on ProGAN/LSUN only)."])
    elif name == "legacy":
        from .legacy_fusion import LegacyTransform, load_legacy_checkpoint

        model = load_legacy_checkpoint(path)
        detector = Detector("legacy_forensic_fusion", model, LegacyTransform(), f"legacy-{Path(path).stem}",
                            notes=["Legacy ForensicFusion hybrid. It was trained on a random split of all 33 "
                                   "ArtiFact sources, so on ArtiFact data none of its 'unseen' generators are "
                                   "truly unseen and test images may overlap its training set."])
    else:
        if not path:
            raise ValueError(f"Model spec {spec!r} must be 'official', 'legacy=<path>' or '<name>=<checkpoint>'")
        payload = read_checkpoint(path)
        model = build_model(payload["config"], payload["model_type"], load_official_head=False)
        load_partial_state(model, payload["state"], full=bool(payload["full_state"]))
        calibration = payload.get("calibration", {})
        detector = Detector(name, model, build_clip_transform(payload["config"], training=False),
                            payload["model_version"],
                            temperature=float(calibration.get("temperature", 1.0)),
                            threshold=float(calibration.get("threshold", 0.5)))
    detector.model.to(device).eval()
    return detector
