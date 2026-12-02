"""Running a model over a loader and scoring the result."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm

from ..evaluation.metrics import binary_metrics


@torch.no_grad()
def collect_logits(forward: Callable[[Any], torch.Tensor], loader: torch.utils.data.DataLoader,
                   device: torch.device, amp_dtype: torch.dtype | None, n_items: int,
                   desc: str = "Evaluating") -> tuple[np.ndarray, np.ndarray]:
    """Return ``(logits, valid)`` aligned with dataset order; unreadable images are ``valid=False``."""
    logits = np.full(n_items, np.nan, dtype=np.float32)
    for batch in tqdm(loader, desc=desc, leave=False):
        if batch is None:
            continue
        inputs = batch["inputs"]
        inputs = ({k: v.to(device, non_blocking=True) for k, v in inputs.items()} if isinstance(inputs, dict)
                  else inputs.to(device, non_blocking=True))
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            out = forward(inputs)
        logits[batch["index"].numpy()] = out.float().cpu().numpy()
    return logits, ~np.isnan(logits)


def score_validation(frame: pd.DataFrame, logits: np.ndarray, seen_generators: set[str],
                     selection_metric: str) -> dict[str, Any]:
    """Overall validation metrics plus the subset restricted to generators unseen in training."""
    labels = frame["label"].to_numpy()
    probs = 1 / (1 + np.exp(-logits.astype(np.float64)))
    metrics = binary_metrics(labels, probs, 0.5)
    unseen = (labels == 0) | ~frame["generator"].isin(seen_generators).to_numpy()
    if (labels[unseen] == 1).any() and (labels[unseen] == 0).any():
        sub = binary_metrics(labels[unseen], probs[unseen], 0.5)
        metrics["unseen_roc_auc"] = sub["roc_auc"]
        metrics["unseen_average_precision"] = sub["average_precision"]
    if selection_metric not in metrics:
        raise KeyError(f"selection_metric {selection_metric!r} not available; choose from {sorted(metrics)}")
    metrics["selection_score"] = float(metrics[selection_metric])
    return metrics
