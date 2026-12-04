"""Checkpoint format.

Fine-tuned checkpoints store only the tensors that were trained (head, last
blocks, ...) unless the whole network was fine-tuned. The frozen remainder is
re-created from the pretrained CLIP weights on load, which keeps a stage-2
checkpoint around 100 MB instead of 1.2 GB. Loading verifies every key and
shape (see ``models.univfd.load_partial_state``).
"""

from __future__ import annotations

import hashlib
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

LOGGER = logging.getLogger("ai_image_detector")
FORMAT = "ai_image_detector/v1"


def state_fingerprint(state: dict[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for key in sorted(state):
        tensor = state[key].detach().cpu().contiguous()
        digest.update(key.encode())
        digest.update(tensor.to(torch.float32).numpy().tobytes() if tensor.is_floating_point()
                      else tensor.numpy().tobytes())
    return digest.hexdigest()[:8]


def make_model_version(model_type: str, stage: str, state: dict[str, torch.Tensor]) -> str:
    date = datetime.now(timezone.utc).strftime("%Y%m%d")
    return f"{model_type}-{stage}-{date}-{state_fingerprint(state)}"


def save_checkpoint(path: str | Path, *, model_type: str, clip_name: str, state: dict[str, torch.Tensor],
                    full_state: bool, stage: str, config: dict[str, Any], metrics: dict[str, Any] | None = None,
                    calibration: dict[str, Any] | None = None, model_version: str | None = None,
                    training_state: dict[str, Any] | None = None) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    version = model_version or make_model_version(model_type, stage, state)
    payload = {
        "format": FORMAT,
        "model_type": model_type,
        "clip_name": clip_name,
        "state": state,
        "full_state": full_state,
        "stage": stage,
        "model_version": version,
        "config": config,
        "metrics": metrics or {},
        "calibration": calibration or {},
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    if training_state is not None:
        payload["training_state"] = training_state
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)          # atomic: an interrupted save never corrupts the previous file
    return version


def read_checkpoint(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or payload.get("format") != FORMAT:
        raise ValueError(f"{path} is not an ai_image_detector checkpoint (format {payload.get('format')!r}). "
                         "Legacy ForensicFusion checkpoints are loaded with the 'legacy=' model spec.")
    return payload


def update_calibration(path: str | Path, calibration: dict[str, Any], metrics: dict[str, Any] | None = None) -> None:
    payload = read_checkpoint(path)
    payload["calibration"] = calibration
    if metrics:
        payload["metrics"] = {**payload.get("metrics", {}), **metrics}
    tmp = Path(path).with_suffix(".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)
