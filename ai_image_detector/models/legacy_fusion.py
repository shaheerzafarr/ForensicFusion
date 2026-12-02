"""Rebuild of the earlier ForensicFusion hybrid (repo commit 350643e, ``train.py``),
so the checkpoint ``model.pt`` can be evaluated as an external baseline.

Architecture recovered from the checkpoint tensors and the original code:
DINOv2-small + ConvNeXt V2-Tiny + high-pass CNN + FFT-magnitude CNN, each
projected to 256-d, fused by a 2-layer pre-norm Transformer with a CLS token,
2-way softmax head (index 1 = fake) and a 33-way generator head.

Evaluation-only. The preprocessing reproduces the original validation path
exactly: Resize((224, 224)) + ImageNet normalisation for RGB; high-pass and FFT
images computed on the 224x224 bilinear resize, normalised with mean=std=0.5.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageFilter
from torch import nn
from torchvision import transforms

LOGGER = logging.getLogger("ai_image_detector")

DINO_NAME = "facebook/dinov2-small"
CONVNEXT_NAME = "facebook/convnextv2-tiny-1k-224"
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class _ForensicCNN(nn.Module):
    def __init__(self, output_dim: int) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.GELU(),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.GELU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.GELU(), nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.GELU(), nn.AdaptiveAvgPool2d(1),
        )
        self.projection = nn.Linear(256, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.projection(self.network(x).flatten(1))


class _Projection(nn.Module):
    def __init__(self, input_dim: int, output_dim: int) -> None:
        super().__init__()
        self.network = nn.Sequential(nn.Linear(input_dim, output_dim), nn.LayerNorm(output_dim),
                                     nn.GELU(), nn.Dropout(0.10))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


class _Fusion(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        layer = nn.TransformerEncoderLayer(d_model=dim, nhead=4, dim_feedforward=dim * 4, dropout=0.10,
                                           activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        cls = self.cls_token.expand(tokens.shape[0], -1, -1)
        return self.encoder(torch.cat([cls, tokens], dim=1))[:, 0]


class _HFWrapper(nn.Module):
    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model


class LegacyForensicFusion(nn.Module):
    def __init__(self, num_generators: int = 33, dim: int = 256) -> None:
        super().__init__()
        from transformers import AutoConfig, ConvNextV2Model, Dinov2Model

        # Architectures from config only: every weight comes from model.pt.
        self.dino = _HFWrapper(Dinov2Model(AutoConfig.from_pretrained(DINO_NAME)))
        self.convnext = _HFWrapper(ConvNextV2Model(AutoConfig.from_pretrained(CONVNEXT_NAME)))
        self.highpass_network = _ForensicCNN(dim)
        self.frequency_network = _ForensicCNN(dim)
        self.dino_projection = _Projection(self.dino.model.config.hidden_size, dim)
        self.conv_projection = _Projection(self.convnext.model.config.hidden_sizes[-1], dim)
        self.fusion = _Fusion(dim)
        self.classifier = nn.Sequential(nn.Linear(dim, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(0.3),
                                        nn.Linear(256, 2))
        self.generator_classifier = nn.Linear(dim, num_generators)

    def forward(self, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
        """Returns a logit for P(fake): log softmax[1] - log softmax[0]."""
        rgb = inputs["rgb"]
        dino = self.dino.model(pixel_values=rgb).pooler_output
        conv = self.convnext.model(pixel_values=rgb).pooler_output
        tokens = torch.stack([
            self.dino_projection(dino),
            self.conv_projection(conv),
            self.highpass_network(inputs["highpass"]),
            self.frequency_network(inputs["frequency"]),
        ], dim=1)
        logits = self.classifier(self.fusion(tokens))
        return logits[:, 1] - logits[:, 0]   # sigmoid of this == softmax(logits)[:, 1]


# transformers 5 renamed DINOv2 attention parameters; model.pt was saved with 4.x names.
_DINO_RENAMES = (
    (".attention.attention.query.", ".attention.q_proj."),
    (".attention.attention.key.", ".attention.k_proj."),
    (".attention.attention.value.", ".attention.v_proj."),
    (".attention.output.dense.", ".attention.o_proj."),
)


def _adapt_key_names(state: dict[str, torch.Tensor], expected: set[str]) -> dict[str, torch.Tensor]:
    """Translate between transformers 4.x and 5.x DINOv2 key names, in whichever
    direction the installed version needs. Pure renaming: tensors are untouched."""
    if set(state) == expected:
        return state
    forward = list(_DINO_RENAMES)
    backward = [(new, old) for old, new in _DINO_RENAMES]
    for mapping in (forward, backward):
        renamed = {}
        for key, value in state.items():
            if key.startswith("dino."):
                for old, new in mapping:
                    key = key.replace(old, new)
            renamed[key] = value
        if set(renamed) == expected:
            LOGGER.info("Translated DINOv2 parameter names for the installed transformers version")
            return renamed
    return state   # let the strict load report the mismatch


def load_legacy_checkpoint(path: str | Path) -> LegacyForensicFusion:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    state = checkpoint["model"] if isinstance(checkpoint, dict) and "model" in checkpoint else checkpoint
    num_generators = int(state["generator_classifier.weight"].shape[0])
    model = LegacyForensicFusion(num_generators=num_generators)
    state = _adapt_key_names(state, set(model.state_dict()))
    model.load_state_dict(state, strict=True)
    meta = {k: checkpoint[k] for k in ("epoch", "global_step", "best_auc") if isinstance(checkpoint, dict) and k in checkpoint}
    LOGGER.info("Loaded legacy ForensicFusion checkpoint %s %s", path, meta)
    return model.eval()


# ---------------------------------------------------------------------------
# Original preprocessing
# ---------------------------------------------------------------------------

def _highpass(image: Image.Image) -> Image.Image:
    blurred = np.asarray(image.filter(ImageFilter.GaussianBlur(radius=2)), dtype=np.float32)
    residual = np.abs(np.asarray(image, dtype=np.float32) - blurred)
    residual = residual / (residual.max() + 1e-8) * 255
    return Image.fromarray(residual.astype(np.uint8))


def _frequency(image: Image.Image) -> Image.Image:
    array = np.asarray(image, dtype=np.float32)
    gray = 0.299 * array[:, :, 0] + 0.587 * array[:, :, 1] + 0.114 * array[:, :, 2]
    magnitude = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(gray))))
    magnitude -= magnitude.min()
    magnitude = magnitude / (magnitude.max() + 1e-8) * 255
    return Image.fromarray(magnitude.astype(np.uint8)).convert("RGB")


class LegacyTransform:
    def __init__(self, image_size: int = 224) -> None:
        self.size = image_size
        self.rgb = transforms.Compose([transforms.Resize((image_size, image_size)), transforms.ToTensor(),
                                       transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
        self.forensic = transforms.Compose([transforms.ToTensor(), transforms.Normalize([0.5] * 3, [0.5] * 3)])

    def __call__(self, image: Image.Image) -> dict[str, Any]:
        small = image if image.size == (self.size, self.size) else image.resize((self.size, self.size), Image.BILINEAR)
        return {"rgb": self.rgb(small), "highpass": self.forensic(_highpass(small)),
                "frequency": self.forensic(_frequency(small))}
