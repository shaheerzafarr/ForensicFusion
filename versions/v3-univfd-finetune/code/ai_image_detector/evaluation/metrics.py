"""Classification metrics, threshold selection and temperature-scaling calibration.

Convention: label 1 = AI-generated (positive class), 0 = real.
"False positive" therefore means a *real photograph flagged as AI-generated*.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve


def _safe_div(a: float, b: float) -> float:
    return float(a / b) if b else float("nan")


def binary_metrics(labels: np.ndarray, probs: np.ndarray, threshold: float = 0.5) -> dict[str, Any]:
    labels = np.asarray(labels).astype(int)
    probs = np.asarray(probs, dtype=np.float64)
    pred = (probs >= threshold).astype(int)
    tp = int(((pred == 1) & (labels == 1)).sum())
    tn = int(((pred == 0) & (labels == 0)).sum())
    fp = int(((pred == 1) & (labels == 0)).sum())
    fn = int(((pred == 0) & (labels == 1)).sum())
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    both = len(np.unique(labels)) == 2
    tpr, tnr = recall, _safe_div(tn, tn + fp)
    return {
        "n": int(len(labels)),
        "n_real": int((labels == 0).sum()),
        "n_ai": int((labels == 1).sum()),
        "threshold": float(threshold),
        "accuracy": _safe_div(tp + tn, len(labels)),
        "balanced_accuracy": float(np.nanmean([tpr, tnr])) if both else float("nan"),
        "precision": precision,
        "recall": recall,
        "f1": _safe_div(2 * precision * recall, precision + recall) if tp else 0.0,
        "false_positive_rate": _safe_div(fp, fp + tn),
        "false_negative_rate": _safe_div(fn, fn + tp),
        "roc_auc": float(roc_auc_score(labels, probs)) if both else float("nan"),
        "average_precision": float(average_precision_score(labels, probs)) if both else float("nan"),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def calibration_metrics(labels: np.ndarray, probs: np.ndarray, bins: int = 15) -> dict[str, float]:
    labels = np.asarray(labels, dtype=np.float64)
    probs = np.clip(np.asarray(probs, dtype=np.float64), 1e-7, 1 - 1e-7)
    nll = float(-np.mean(labels * np.log(probs) + (1 - labels) * np.log(1 - probs)))
    brier = float(np.mean((probs - labels) ** 2))
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (probs > lo) & (probs <= hi)
        if mask.any():
            ece += mask.mean() * abs(probs[mask].mean() - labels[mask].mean())
    return {"nll": nll, "brier": brier, "ece": float(ece)}


def fit_temperature(logits: np.ndarray, labels: np.ndarray, max_iter: int = 200) -> float:
    """Temperature scaling (Guo et al., 2017): minimise validation NLL of sigmoid(logit / T)."""
    x = torch.as_tensor(logits, dtype=torch.float64)
    y = torch.as_tensor(labels, dtype=torch.float64)
    log_t = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS([log_t], lr=0.1, max_iter=max_iter, line_search_fn="strong_wolfe")

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(x / log_t.exp(), y)
        loss.backward()
        return loss

    optimizer.step(closure)
    temperature = float(log_t.exp().item())
    if not math.isfinite(temperature) or temperature <= 0:
        return 1.0
    return float(np.clip(temperature, 0.05, 50.0))


def select_threshold(labels: np.ndarray, probs: np.ndarray, rule: str, target_fpr: float = 0.05,
                     fixed: float = 0.5) -> float:
    labels = np.asarray(labels).astype(int)
    probs = np.asarray(probs, dtype=np.float64)
    if rule == "fixed" or len(np.unique(labels)) < 2:
        return float(fixed)
    fpr, tpr, thresholds = roc_curve(labels, probs)
    thresholds = np.clip(thresholds, 0.0, 1.0)
    if rule == "youden":
        return float(thresholds[int(np.argmax(tpr - fpr))])
    if rule == "target_fpr":
        ok = np.flatnonzero(fpr <= target_fpr)
        return float(thresholds[ok[np.argmax(tpr[ok])]])  # highest recall within the FPR budget
    if rule == "f1":
        candidates = np.unique(probs)
        if len(candidates) > 2000:
            candidates = np.quantile(probs, np.linspace(0, 1, 2001))
        scores = [binary_metrics(labels, probs, t)["f1"] for t in candidates]
        return float(candidates[int(np.nanargmax(scores))])
    raise ValueError(f"Unknown threshold rule {rule!r}")


def calibrate(logits: np.ndarray, labels: np.ndarray, cfg: dict[str, Any]) -> dict[str, Any]:
    """Fit temperature + decision threshold on validation data."""
    cal_cfg = cfg["calibration"]
    temperature = fit_temperature(logits, labels) if cal_cfg.get("temperature_scaling", True) else 1.0
    probs = 1 / (1 + np.exp(-np.asarray(logits) / temperature))
    threshold = select_threshold(labels, probs, cal_cfg["threshold_rule"], float(cal_cfg.get("target_fpr", 0.05)),
                                 float(cal_cfg.get("fixed_threshold", 0.5)))
    raw_probs = 1 / (1 + np.exp(-np.asarray(logits)))
    return {
        "temperature": temperature,
        "threshold": threshold,
        "threshold_rule": cal_cfg["threshold_rule"],
        "target_fpr": cal_cfg.get("target_fpr"),
        "fitted_on_samples": int(len(labels)),
        "before": calibration_metrics(labels, raw_probs),
        "after": calibration_metrics(labels, probs),
    }


def grouped_metrics(frame, probs: np.ndarray, threshold: float) -> dict[str, Any]:
    """Per-generator detection metrics.

    For each AI generator: recall at the threshold, and ROC-AUC / AP of that
    generator's images against *all* real images of the same evaluation set
    (the standard per-generator protocol). For each real source: false-positive
    rate, i.e. how often genuine photos of that kind are flagged.
    """
    labels = frame["label"].to_numpy()
    generators = frame["generator"].to_numpy()
    real_mask = labels == 0
    out: dict[str, Any] = {"ai_generators": {}, "real_sources": {}}
    for gen in sorted(set(generators[labels == 1])):
        mask = (generators == gen) & (labels == 1)
        subset = real_mask | mask
        entry = {"n": int(mask.sum()), "recall": float((probs[mask] >= threshold).mean())}
        if real_mask.any():
            entry["roc_auc_vs_all_real"] = float(roc_auc_score(labels[subset], probs[subset]))
            entry["ap_vs_all_real"] = float(average_precision_score(labels[subset], probs[subset]))
        out["ai_generators"][gen] = entry
    for src in sorted(set(generators[real_mask])):
        mask = (generators == src) & real_mask
        out["real_sources"][src] = {"n": int(mask.sum()),
                                    "false_positive_rate": float((probs[mask] >= threshold).mean())}
    return out
