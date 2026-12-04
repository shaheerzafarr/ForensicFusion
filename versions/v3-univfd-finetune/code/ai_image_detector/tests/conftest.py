from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image, ImageFilter

TINY_CLIP = dict(hidden_size=32, intermediate_size=64, num_hidden_layers=4, num_attention_heads=4,
                 image_size=224, patch_size=32, projection_dim=768, hidden_act="quick_gelu")


@pytest.fixture
def tiny_clip(monkeypatch):
    """Replace the 1.7 GB CLIP download with a tiny random CLIP of the same interface."""
    from ai_image_detector.models import univfd

    original = univfd._build_clip_vision
    monkeypatch.setattr(univfd, "_build_clip_vision", lambda name, config: original(None, config or TINY_CLIP))
    return TINY_CLIP


@pytest.fixture
def head_file(tmp_path) -> Path:
    path = tmp_path / "fc_weights.pth"
    torch.manual_seed(0)
    torch.save({"weight": torch.randn(1, 768) * 0.02, "bias": torch.zeros(1)}, path)
    return path


def make_image(path: Path, kind: str, seed: int, size: tuple[int, int] = (256, 256)) -> None:
    """'real' = textured noise, 'fake' = smooth gradients: trivially separable synthetic data."""
    rng = np.random.default_rng(seed)
    w, h = size
    if kind == "real":
        array = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
        image = Image.fromarray(array)
    else:
        coarse = rng.integers(0, 256, (6, 6, 3), dtype=np.uint8)   # distinct layout per image
        image = Image.fromarray(coarse).resize((w, h), Image.BICUBIC).filter(ImageFilter.GaussianBlur(2))
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)
