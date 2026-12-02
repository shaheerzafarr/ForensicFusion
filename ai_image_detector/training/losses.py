"""Loss functions."""

from __future__ import annotations

import torch
from torch.nn import functional as F


def weighted_bce(logits: torch.Tensor, labels: torch.Tensor, weights: torch.Tensor | None = None,
                 label_smoothing: float = 0.0) -> torch.Tensor:
    """Binary cross-entropy on logits with optional per-sample weights.

    Per-sample weights implement class / class-and-source balancing (see
    ``dataset_utils.sample_weights``) without resampling, so every image is
    still seen once per epoch.
    """
    targets = labels.float()
    if label_smoothing > 0:
        targets = targets * (1 - label_smoothing) + 0.5 * label_smoothing
    loss = F.binary_cross_entropy_with_logits(logits.float(), targets, reduction="none")
    if weights is not None:
        loss = loss * weights.float()
    return loss.mean()
