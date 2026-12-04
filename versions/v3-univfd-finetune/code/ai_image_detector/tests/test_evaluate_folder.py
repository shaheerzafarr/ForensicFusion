from __future__ import annotations

import numpy as np

from ai_image_detector.evaluation.evaluate_folder import Table, evaluate, render_markdown


def _rows(model: str = "finetuned", mode: str = "multi_crop") -> list[dict]:
    rng = np.random.default_rng(0)
    rows = []
    for i in range(40):
        label = int(i >= 20)
        prob = float(np.clip(rng.normal(0.35 + 0.3 * label, 0.1), 0.01, 0.99))
        rows.append({"path": f"img{i}.jpg", "label": label, "generator": ["a", "b"][i % 2] if label else "",
                     "model": model, "mode": mode, "ai_probability": prob, "threshold": 0.5,
                     "correct": (prob >= 0.5) == bool(label), "confidence": ["low", "medium", "high"][i % 3],
                     "views_agree": bool(i % 2) if mode == "multi_crop" else None,
                     "seen_in_training": ("yes" if i % 4 < 2 else "no") if label else ""})
    return rows


def test_evaluate_reports_overall_per_generator_and_intervals():
    report = evaluate(Table(_rows()))
    overall = report["overall"]
    assert overall["n_real"] == overall["n_ai"] == 20
    assert set(report["per_generator"]) == {"a", "b"}
    assert sum(g["n"] for g in report["per_generator"].values()) == 20
    lo, hi = overall["ci95"]["accuracy"]
    assert lo <= overall["accuracy"] <= hi
    assert report["real"]["n"] == 20
    assert sum(c["n"] for c in report["by_confidence"].values()) == 40
    assert set(report["by_view_agreement"]) == {"True", "False"}
    assert set(report["by_generator_seen_in_training"]) == {"yes", "no"}
    assert sum(g["n"] for g in report["by_generator_seen_in_training"].values()) == 20


def test_markdown_lists_every_model_and_mode():
    reports = {"finetuned": {m: evaluate(Table(_rows(mode=m))) for m in ("multi_crop", "single_crop")}}
    meta = {"n_real": 20, "n_ai": 20, "date": "2026-12-04", "device": "cpu", "seconds": 1.0}
    text = render_markdown(meta, reports)
    assert "| finetuned | multi_crop |" in text or "v3 fine-tuned" in text
    assert text.count("single_crop") >= 4
    assert "| not seen in training | 10 |" in text
