"""Experimental: UnivFD + NPR-style pixel-forensic branch.

NPR (Tan et al., CVPR 2024, "Rethinking the Up-Sampling Operations in CNN-based
Generative Network for Generalizable Deepfake Detection") observes that the
up-sampling layers of generators leave correlations between neighbouring pixels.
The Neighbouring Pixel Relationship residual is

    npr(x) = x - up_nearest(down_nearest(x, 1/2), 2)

and a small CNN trained on it from scratch generalises surprisingly well.

Design choice: the fused logit is ``univfd_logit + npr_logit`` with the last
NPR layer zero-initialised. At step 0 the hybrid is therefore *exactly* the
UnivFD model it wraps, and the branch can only add information the semantic
CLIP feature lacks. Use it only if the comparison report shows a gain on unseen
generators (see README, "Hybrid branch").
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from .univfd import UnivFD


def npr_residual(x: torch.Tensor) -> torch.Tensor:
    down = F.interpolate(x, scale_factor=0.5, mode="nearest")
    up = F.interpolate(down, size=x.shape[-2:], mode="nearest")
    return x - up


def _block(cin: int, cout: int, stride: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )


class NPRBranch(nn.Module):
    """Shallow CNN on the NPR residual. Early stride is kept small on purpose:
    aggressive down-sampling would average away the pixel-level artefacts."""

    def __init__(self, channels: int = 64, dropout: float = 0.1) -> None:
        super().__init__()
        c = channels
        self.features = nn.Sequential(
            _block(3, c, 1),
            _block(c, c * 2, 2),
            _block(c * 2, c * 4, 2),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(1),
        )
        self.dropout = nn.Dropout(dropout)
        self.out = nn.Linear(c * 4, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.feature_dim = c * 4

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        # x4 scaling as in NPR: residual magnitudes are small after normalisation
        return self.out(self.dropout(self.features(npr_residual(pixel_values) * 4.0))).squeeze(1)


class HybridDetector(nn.Module):
    def __init__(self, univfd: UnivFD, channels: int = 64, dropout: float = 0.1) -> None:
        super().__init__()
        self.univfd = univfd
        self.npr = NPRBranch(channels, dropout)

    @property
    def blocks(self) -> nn.ModuleList:
        return self.univfd.blocks

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return self.univfd(pixel_values) + self.npr(pixel_values)

    def set_trainable_blocks(self, n_blocks: int) -> None:
        self.univfd.set_trainable_blocks(n_blocks)
        for p in self.npr.parameters():
            p.requires_grad = True

    def param_groups(self, head_lr: float, backbone_lr: float, layer_decay: float,
                     weight_decay: float) -> list[dict[str, Any]]:
        groups = self.univfd.param_groups(head_lr, backbone_lr, layer_decay, weight_decay)
        decay = [p for n, p in self.npr.named_parameters() if p.ndim >= 2]
        no_decay = [p for n, p in self.npr.named_parameters() if p.ndim < 2]
        # the branch is trained from scratch, so it gets the (higher) head LR
        groups.append({"params": decay, "lr": head_lr, "weight_decay": weight_decay})
        groups.append({"params": no_decay, "lr": head_lr, "weight_decay": 0.0})
        return groups

    def trainable_state_dict(self) -> dict[str, torch.Tensor]:
        state = {f"univfd.{k}": v for k, v in self.univfd.trainable_state_dict().items()}
        # BatchNorm running statistics are buffers, not parameters: save the whole branch
        state.update({f"npr.{k}": v.detach().cpu() for k, v in self.npr.state_dict().items()})
        return state
