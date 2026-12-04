from __future__ import annotations

import numpy as np

from ai_image_detector.evaluation.metrics import binary_metrics, fit_temperature, select_threshold
from ai_image_detector.inference.predict import confidence_label


def test_binary_metrics_counts():
    labels = np.array([0, 0, 0, 1, 1, 1])
    probs = np.array([0.1, 0.6, 0.2, 0.9, 0.4, 0.8])
    m = binary_metrics(labels, probs, 0.5)
    assert m["confusion_matrix"] == {"tn": 2, "fp": 1, "fn": 1, "tp": 2}
    assert np.isclose(m["false_positive_rate"], 1 / 3)
    assert np.isclose(m["precision"], 2 / 3)
    assert np.isclose(m["recall"], 2 / 3)
    assert np.isclose(m["roc_auc"], 8 / 9)


def test_target_fpr_threshold_respects_budget():
    rng = np.random.default_rng(0)
    labels = np.r_[np.zeros(2000), np.ones(2000)].astype(int)
    probs = np.r_[rng.beta(2, 5, 2000), rng.beta(5, 2, 2000)]
    t = select_threshold(labels, probs, "target_fpr", target_fpr=0.05)
    assert binary_metrics(labels, probs, t)["false_positive_rate"] <= 0.05 + 1e-9


def test_temperature_scaling_recovers_overconfidence():
    rng = np.random.default_rng(1)
    true_logits = rng.normal(0, 2, 20000)
    labels = (rng.random(20000) < 1 / (1 + np.exp(-true_logits))).astype(int)
    t = fit_temperature(true_logits * 3.0, labels)          # 3x overconfident model
    assert 2.6 < t < 3.4


def test_confidence_bands():
    bands = {"high": 0.9, "medium": 0.7}
    assert confidence_label(0.97, 0.5, bands) == "high"
    assert confidence_label(0.03, 0.5, bands) == "high"
    assert confidence_label(0.75, 0.5, bands) == "medium"
    assert confidence_label(0.52, 0.5, bands) == "low"
