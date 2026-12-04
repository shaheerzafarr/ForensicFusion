"""UnivFD (Ojha, Li & Lee, CVPR 2023): frozen CLIP ViT-L/14 image embedding + linear head.

Official implementation (models/clip_models.py)::

    self.model, self.preprocess = clip.load("ViT-L/14", device="cpu")
    self.fc = nn.Linear(768, 1)
    def forward(self, x): return self.fc(self.model.encode_image(x))

Here the backbone is the Hugging Face port of the same OpenAI checkpoint
(``openai/clip-vit-large-patch14``). ``CLIPVisionModelWithProjection.image_embeds``
computes exactly CLIP's ``encode_image``:
``visual_projection(post_layernorm(last_hidden_state[:, 0]))`` with QuickGELU,
pre-layernorm and the 768-d projection, so the official ``fc_weights.pth``
applies unchanged. The only architectural addition is the ability to unfreeze
the last N transformer blocks for staged fine-tuning.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

import torch
from torch import nn

from ..utils.common import sha256_file

LOGGER = logging.getLogger("ai_image_detector")

OFFICIAL_HEAD_URL = (
    "https://github.com/Yuheng-Li/UniversalFakeDetect/raw/main/pretrained_weights/fc_weights.pth"
)
OFFICIAL_HEAD_SHA256 = "477100745713bcc957beb2b40859536859b6483fd6301b3b9293151b194c7847"


def _build_clip_vision(clip_name: str | None, clip_config: Any | None) -> nn.Module:
    from transformers import CLIPVisionConfig, CLIPVisionModelWithProjection

    if clip_config is not None:  # used by unit tests with a tiny random model
        config = clip_config if isinstance(clip_config, CLIPVisionConfig) else CLIPVisionConfig(**clip_config)
        return CLIPVisionModelWithProjection(config)
    # transformers >= 5 enables "hub kernels" by default: layers are swapped for code downloaded at load
    # time, and loading fails if the optional `kernels` package is missing. Keep the plain PyTorch layers
    # so results are reproducible and work offline (respects an explicit USE_HUB_KERNELS setting).
    os.environ.setdefault("USE_HUB_KERNELS", "NO")
    model = CLIPVisionModelWithProjection.from_pretrained(clip_name)
    if model.config.hidden_act != "quick_gelu":
        raise RuntimeError(f"{clip_name} uses {model.config.hidden_act}; OpenAI CLIP / UnivFD requires quick_gelu")
    return model


class UnivFD(nn.Module):
    """CLIP image encoder + ``Linear(768, 1)``. Output is one logit; 1 = AI-generated."""

    def __init__(self, clip_name: str | None = "openai/clip-vit-large-patch14",
                 clip_config: Any | None = None) -> None:
        super().__init__()
        self.clip_name = clip_name
        self.backbone = _build_clip_vision(clip_name, clip_config)
        self.feature_dim = int(self.backbone.config.projection_dim)
        self.fc = nn.Linear(self.feature_dim, 1)
        nn.init.normal_(self.fc.weight, 0.0, 0.02)   # UnivFD init_gain; overwritten by official head
        nn.init.zeros_(self.fc.bias)
        self.set_trainable_blocks(0)

    # -- forward -----------------------------------------------------------
    @property
    def blocks(self) -> nn.ModuleList:
        return self.backbone.vision_model.encoder.layers

    def encode(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return self.backbone(pixel_values=pixel_values).image_embeds

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return self.fc(self.encode(pixel_values)).squeeze(1)

    # -- weights -----------------------------------------------------------
    def load_official_head(self, path: str | Path, expected_sha256: str | None = OFFICIAL_HEAD_SHA256) -> None:
        """Strictly load UnivFD's ``fc_weights.pth`` (keys ``weight`` (1,768), ``bias`` (1,))."""
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(
                f"UnivFD head weights not found at {path}. "
                "Run: python -m ai_image_detector.scripts.download_weights"
            )
        if expected_sha256:
            actual = sha256_file(path)
            if actual != expected_sha256:
                raise ValueError(f"{path} SHA-256 {actual} does not match the official file {expected_sha256}")
        state = torch.load(path, map_location="cpu", weights_only=True)
        expected = {"weight": tuple(self.fc.weight.shape), "bias": tuple(self.fc.bias.shape)}
        found = {k: tuple(v.shape) for k, v in state.items()}
        if found != expected:
            raise ValueError(f"Head weights have keys/shapes {found}, expected {expected}")
        self.fc.load_state_dict(state, strict=True)
        LOGGER.info("Loaded official UnivFD head from %s", path)

    # -- freezing / optimisation --------------------------------------------
    def set_trainable_blocks(self, n_blocks: int) -> None:
        """0 = head only (UnivFD); n = last n blocks + post-LN + projection + head; -1 = everything."""
        total = len(self.blocks)
        if n_blocks < 0 or n_blocks > total:
            n_blocks = total
        for p in self.backbone.parameters():
            p.requires_grad = False
        if n_blocks == total:
            for p in self.backbone.parameters():
                p.requires_grad = True
        elif n_blocks > 0:
            for block in self.blocks[total - n_blocks:]:
                for p in block.parameters():
                    p.requires_grad = True
            for module in (self.backbone.vision_model.post_layernorm, self.backbone.visual_projection):
                for p in module.parameters():
                    p.requires_grad = True
        for p in self.fc.parameters():
            p.requires_grad = True
        self.trainable_blocks = n_blocks
        n_train = sum(p.numel() for p in self.parameters() if p.requires_grad)
        LOGGER.info("Trainable: last %d/%d blocks, %.1fM parameters", n_blocks, total, n_train / 1e6)

    def _depth(self, name: str) -> int:
        """Layer depth used for layer-wise LR decay (embeddings = 0, block i = i + 1, top = L + 1)."""
        total = len(self.blocks)
        if name.startswith("fc."):
            return total + 2
        if ".encoder.layers." in name:
            return int(name.split(".encoder.layers.")[1].split(".")[0]) + 1
        if "post_layernorm" in name or "visual_projection" in name:
            return total + 1
        return 0

    def param_groups(self, head_lr: float, backbone_lr: float, layer_decay: float,
                     weight_decay: float) -> list[dict[str, Any]]:
        """AdamW groups: head at ``head_lr``; backbone at ``backbone_lr * decay**(top - depth)``.
        No weight decay on biases, norms and embeddings."""
        total = len(self.blocks)
        groups: dict[tuple[float, float], list[nn.Parameter]] = {}
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            depth = self._depth(name)
            if name.startswith("fc."):
                lr = head_lr
            else:
                lr = backbone_lr * layer_decay ** (total + 1 - depth)
            no_decay = param.ndim < 2 or "embedding" in name or "norm" in name
            groups.setdefault((lr, 0.0 if no_decay else weight_decay), []).append(param)
        return [{"params": params, "lr": lr, "weight_decay": wd} for (lr, wd), params in groups.items()]

    def trainable_state_dict(self) -> dict[str, torch.Tensor]:
        return {k: v.detach().cpu() for k, v in self.named_parameters() if v.requires_grad}


def load_partial_state(model: nn.Module, state: dict[str, torch.Tensor], full: bool) -> None:
    """Load a checkpoint state, failing loudly on any unknown key or shape mismatch.

    ``full=False`` checkpoints only store fine-tuned tensors; the rest comes from
    the pretrained backbone, so missing keys are expected - unexpected ones are not.
    """
    own = model.state_dict()
    unexpected = sorted(set(state) - set(own))
    mismatched = sorted(k for k in state if k in own and tuple(state[k].shape) != tuple(own[k].shape))
    if unexpected or mismatched:
        raise RuntimeError(f"Checkpoint incompatible with model. unexpected={unexpected[:10]} "
                           f"shape_mismatch={mismatched[:10]}")
    result = model.load_state_dict(state, strict=full)
    if full and (result.missing_keys or result.unexpected_keys):
        raise RuntimeError(f"Strict load failed: {result}")

