"""Evaluate detectors on a labelled folder of images described by a manifest CSV.

Built for the internet test set made by ``scripts/download_internet_testset.py``,
but any CSV with ``path`` (relative to the CSV), ``label`` (0 real, 1 AI) and
optionally ``generator`` / ``source`` columns works.

Every image is scored through the same ``Predictor`` the command-line tool uses,
in two modes:

* ``multi_crop``: the default inference (whole image shrunk to 224 px plus
  up to 3x3 native-resolution tiles, for images with a shorter side >= 336 px);
* ``single_crop``: one 224x224 centre square, as in training and calibration.

Thresholds are never fitted on this data: each model uses its own threshold
(the fine-tuned model its validation-calibrated 0.483, official UnivFD 0.5).
The report adds 95% bootstrap confidence intervals, because 200 images give
wide error bars.

    python -m ai_image_detector.evaluation.evaluate_folder \\
        --manifest ../runs/2026-12-04_internet-test/manifest.csv \\
        --models model=../models/univfd_finetuned.pt official \\
        --output-dir ../runs/2026-12-04_internet-test/evaluation
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import roc_auc_score, roc_curve

from ..inference.predict import Predictor
from ..utils.common import load_config, setup_logging
from .metrics import binary_metrics, calibration_metrics

LOGGER = logging.getLogger("ai_image_detector")
MODES = ("multi_crop", "single_crop")


class Table:
    """Minimal column view over a list of row dicts (pandas is not required)."""

    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def col(self, key: str) -> np.ndarray:
        return np.array([r[key] for r in self.rows])

    def where(self, **match: Any) -> "Table":
        return Table([r for r in self.rows if all(r[k] == v for k, v in match.items())])

    def groups(self, key: str) -> dict[Any, "Table"]:
        out: dict[Any, list] = {}
        for r in self.rows:
            out.setdefault(r.get(key, ""), []).append(r)
        return {k: Table(v) for k, v in sorted(out.items())}
MODEL_NAMES = {"official": "Official UnivFD"}


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def score(predictor: Predictor, frame: list[dict[str, str]], root: Path, model: str) -> list[dict[str, Any]]:
    rows = []
    start = time.time()
    for i, item in enumerate(frame, 1):
        path = root / item["path"]
        for mode in MODES:
            predictor.multi_crop = mode == "multi_crop"
            result = predictor.predict(path)
            if "error" in result:
                raise RuntimeError(result["error"])
            views = result["views"]
            rows.append({
                "path": item["path"], "label": int(item["label"]), "generator": item.get("generator", ""),
                "source": item.get("source", ""), "width": item.get("width"), "height": item.get("height"),
                "model": model, "mode": mode,
                "ai_probability": result["ai_probability"], "threshold": result["threshold"],
                "prediction": result["prediction"], "correct": (result["ai_probability"] >= result["threshold"])
                == bool(int(item["label"])), "confidence": result["confidence"], "views": views["count"],
                "whole_image_ai_probability": views.get("whole_image_ai_probability"),
                "tiles_ai_probability_mean": views.get("tiles_ai_probability_mean"),
                "tiles_flagged_ai": views.get("tiles_flagged_ai"),
                "views_agree": views.get("views_agree"),
            })
        if i % 20 == 0 or i == len(frame):
            LOGGER.warning("%s: %d/%d images (%.0f s)", model, i, len(frame), time.time() - start)
    return rows


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def bootstrap_ci(labels: np.ndarray, probs: np.ndarray, threshold: float, n: int = 2000,
                 seed: int = 0) -> dict[str, list[float]]:
    """95% percentile intervals, resampling real and AI images separately (stratified)."""
    rng = np.random.default_rng(seed)
    real, ai = np.flatnonzero(labels == 0), np.flatnonzero(labels == 1)
    keys = ("accuracy", "balanced_accuracy", "roc_auc", "f1", "recall", "false_positive_rate")
    draws: dict[str, list[float]] = {k: [] for k in keys}
    for _ in range(n):
        idx = np.concatenate([rng.choice(real, len(real)), rng.choice(ai, len(ai))])
        m = binary_metrics(labels[idx], probs[idx], threshold)
        for k in keys:
            draws[k].append(m[k])
    return {k: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))] for k, v in draws.items()}


def evaluate(frame: Table) -> dict[str, Any]:
    labels = frame.col("label").astype(int)
    probs = frame.col("ai_probability").astype(float)
    threshold = float(frame.rows[0]["threshold"])
    report: dict[str, Any] = {"overall": binary_metrics(labels, probs, threshold)}
    report["overall"]["ci95"] = bootstrap_ci(labels, probs, threshold)
    report["calibration"] = calibration_metrics(labels, probs)

    real_probs = probs[labels == 0]
    per_generator = {}
    for generator, group in frame.where(label=1).groups("generator").items():
        g_probs = group.col("ai_probability").astype(float)
        both = np.concatenate([real_probs, g_probs])
        both_labels = np.concatenate([np.zeros(len(real_probs)), np.ones(len(g_probs))])
        per_generator[generator] = {
            "n": int(len(group)),
            "recall": float((g_probs >= threshold).mean()),
            "roc_auc_vs_all_real": float(roc_auc_score(both_labels, both)),
            "median_ai_probability": float(np.median(g_probs)),
        }
    report["per_generator"] = per_generator
    report["real"] = {
        "n": int((labels == 0).sum()),
        "specificity": float((real_probs < threshold).mean()),
        "median_ai_probability": float(np.median(real_probs)),
    }
    # AI images from generators seen / not seen in training, each against all real images
    by_seen = {}
    for seen, group in frame.where(label=1).groups("seen_in_training").items():
        if seen not in ("yes", "no"):
            continue
        g_probs = group.col("ai_probability").astype(float)
        sub_labels = np.concatenate([np.zeros(len(real_probs)), np.ones(len(g_probs))])
        by_seen[seen] = {"n": len(group), "recall": float((g_probs >= threshold).mean()),
                         "roc_auc_vs_all_real": float(roc_auc_score(sub_labels, np.concatenate([real_probs, g_probs])))}
    if by_seen:
        report["by_generator_seen_in_training"] = by_seen

    confidence = {}
    for level in ("high", "medium", "low"):
        group = frame.where(confidence=level)
        confidence[level] = {"n": len(group),
                             "accuracy": float(group.col("correct").mean()) if len(group) else float("nan")}
    report["by_confidence"] = confidence
    multi = Table([r for r in frame.rows if r["views_agree"] is not None])
    if len(multi):
        report["by_view_agreement"] = {
            str(k): {"n": len(g), "accuracy": float(g.col("correct").mean())}
            for k, g in multi.groups("views_agree").items()}

    # Diagnostics only (fitted on this test data, so optimistic): how much a different
    # threshold would help, and the recall at the 5% false-positive target used in calibration.
    fpr, tpr, thresholds = roc_curve(labels, probs)
    best = int(np.argmax(tpr - fpr))
    at5 = int(np.searchsorted(fpr, 0.05, side="right") - 1)
    report["threshold_diagnostics"] = {
        "best_balanced_accuracy_threshold": float(thresholds[best]),
        "best_balanced_accuracy": float((tpr[best] + 1 - fpr[best]) / 2),
        "recall_at_5pct_fpr": float(tpr[at5]),
    }
    return report


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

REAL_COLOR, AI_COLOR = "#257de0", "#f47230"      # categorical slots 1 and 2 (validated pair)
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def _style(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def figures(predictions: Table, reports: dict[str, Any], primary: str, out: Path) -> list[str]:
    import matplotlib
    import matplotlib.ticker
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out.mkdir(parents=True, exist_ok=True)
    written = []
    frame = predictions.where(model=primary, mode="multi_crop")
    threshold = float(frame.rows[0]["threshold"])
    labels, probs = frame.col("label").astype(int), frame.col("ai_probability").astype(float)

    # 1. Distribution of AI probability per class
    fig, ax = plt.subplots(figsize=(7.5, 3.6), dpi=150)
    bins = np.linspace(0, 1, 21)
    ax.hist([probs[labels == 0], probs[labels == 1]], bins=bins, color=[REAL_COLOR, AI_COLOR], rwidth=0.9,
            label=[f"Real, n = {(labels == 0).sum()}", f"AI-generated, n = {(labels == 1).sum()}"])
    ax.axvline(threshold, color=TEXT, linewidth=1.5, linestyle="--")
    ax.text(threshold + 0.01, ax.get_ylim()[1] * 0.92, f"threshold {threshold:.3f}", color=TEXT, fontsize=9)
    ax.set_xlabel("Calibrated AI probability", color=TEXT, fontsize=10)
    ax.set_ylabel("Images", color=TEXT, fontsize=10)
    ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax.set_title("v3 fine-tuned, default inference: AI probability by true class", color=TEXT, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=9, labelcolor=TEXT)
    _style(ax)
    fig.tight_layout()
    fig.savefig(out / "probability_histogram.png")
    plt.close(fig)
    written.append("probability_histogram.png")

    # 2. ROC curves: each model, default multi-crop
    fig, ax = plt.subplots(figsize=(4.8, 4.6), dpi=150)
    for model, color in ((primary, AI_COLOR), *[(m, REAL_COLOR) for m in reports if m != primary]):
        sub = predictions.where(model=model, mode="multi_crop")
        fpr, tpr, _ = roc_curve(sub.col("label").astype(int), sub.col("ai_probability").astype(float))
        auc = reports[model]["multi_crop"]["overall"]["roc_auc"]
        ax.plot(fpr, tpr, color=color, linewidth=2, label=f"{MODEL_NAMES.get(model, 'v3 fine-tuned')} (AUC {auc:.3f})")
    ax.plot([0, 1], [0, 1], color=MUTED, linewidth=1, linestyle=":")
    ax.set_xlabel("False-positive rate (real flagged as AI)", color=TEXT, fontsize=10)
    ax.set_ylabel("Recall (AI caught)", color=TEXT, fontsize=10)
    ax.set_title("ROC curves (default inference)", color=TEXT, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=9, loc="lower right", labelcolor=TEXT)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.01)
    _style(ax)
    fig.tight_layout()
    fig.savefig(out / "roc_curve.png")
    plt.close(fig)
    written.append("roc_curve.png")

    # 3. Share classified correctly per group (single series, values labelled)
    report = reports[primary]["multi_crop"]
    names = ["Real photos"] + [f"{g}" for g in report["per_generator"]]
    values = [report["real"]["specificity"]] + [v["recall"] for v in report["per_generator"].values()]
    colors = [REAL_COLOR] + [AI_COLOR] * len(report["per_generator"])
    fig, ax = plt.subplots(figsize=(7.5, 3.2), dpi=150)
    bars = ax.barh(names[::-1], values[::-1], color=colors[::-1], height=0.6)
    for bar, value in zip(bars, values[::-1]):
        ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height() / 2, f"{value:.0%}",
                va="center", fontsize=9, color=TEXT)
    ax.set_xlim(0, 1.08)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel("Share classified correctly at the calibrated threshold", color=TEXT, fontsize=10)
    ax.set_title("v3 fine-tuned, default inference: correct per group", color=TEXT, fontsize=11, loc="left")
    _style(ax)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(out / "per_group_correct.png")
    plt.close(fig)
    written.append("per_group_correct.png")
    return written


# ---------------------------------------------------------------------------
# Markdown report
# ---------------------------------------------------------------------------

def _pct(x: float) -> str:
    return "n/a" if x != x else f"{100 * x:.1f}%"


def _ci(ci: list[float], pct: bool = True) -> str:
    return f"{_pct(ci[0])}–{_pct(ci[1])}" if pct else f"{ci[0]:.3f}–{ci[1]:.3f}"


def render_markdown(meta: dict[str, Any], reports: dict[str, Any]) -> str:
    lines = [f"# Evaluation: {meta.get('title', 'labelled image folder')}", "",
             f"{meta['n_real']} real / {meta['n_ai']} AI-generated images · run {meta['date']} on {meta['device']} "
             f"· {meta['seconds']:.0f} s", ""]
    if meta.get("modes_identical"):
        lines += ["Every image is smaller than the multi-crop minimum (shorter side 336 px), so multi-crop "
                  "and single-crop inference both score one centre view and give identical results.", ""]
    lines += ["| Model | Mode | Accuracy | Balanced acc. | ROC-AUC | AP | Precision | Recall | F1 | FPR |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for model, by_mode in reports.items():
        for mode, r in by_mode.items():
            o = r["overall"]
            lines.append(f"| {MODEL_NAMES.get(model, model)} | {mode} | {_pct(o['accuracy'])} | "
                         f"{_pct(o['balanced_accuracy'])} | {o['roc_auc']:.3f} | {o['average_precision']:.3f} | "
                         f"{_pct(o['precision'])} | {_pct(o['recall'])} | {_pct(o['f1'])} | "
                         f"{_pct(o['false_positive_rate'])} |")
    lines += ["", "## 95% bootstrap intervals", "",
              "| Model | Mode | Accuracy | ROC-AUC | Recall | FPR |", "|---|---|---|---|---|---|"]
    for model, by_mode in reports.items():
        for mode, r in by_mode.items():
            c = r["overall"]["ci95"]
            lines.append(f"| {MODEL_NAMES.get(model, model)} | {mode} | {_ci(c['accuracy'])} | "
                         f"{_ci(c['roc_auc'], False)} | {_ci(c['recall'])} | {_ci(c['false_positive_rate'])} |")
    lines += ["", "## Confusion matrices", "", "| Model | Mode | TN | FP | FN | TP | Threshold |",
              "|---|---|---|---|---|---|---|"]
    for model, by_mode in reports.items():
        for mode, r in by_mode.items():
            cm = r["overall"]["confusion_matrix"]
            lines.append(f"| {MODEL_NAMES.get(model, model)} | {mode} | {cm['tn']} | {cm['fp']} | {cm['fn']} | "
                         f"{cm['tp']} | {r['overall']['threshold']:.4f} |")
    lines += ["", "## Per generator (recall / ROC-AUC against all real photos)", ""]
    header = "| Generator | n | " + " | ".join(f"{MODEL_NAMES.get(m, m)} {mode}" for m in reports for mode in MODES) + " |"
    lines += [header, "|---|---|" + "---|" * (len(reports) * len(MODES))]
    first = next(iter(reports.values()))["multi_crop"]
    for g in first["per_generator"]:
        cells = [f"{_pct(reports[m][mode]['per_generator'][g]['recall'])} / "
                 f"{reports[m][mode]['per_generator'][g]['roc_auc_vs_all_real']:.3f}" for m in reports for mode in MODES]
        lines.append(f"| {g} | {first['per_generator'][g]['n']} | " + " | ".join(cells) + " |")
    cells = [f"{_pct(reports[m][mode]['real']['specificity'])} kept as real" for m in reports for mode in MODES]
    lines.append(f"| real images | {first['real']['n']} | " + " | ".join(cells) + " |")
    if "by_generator_seen_in_training" in first:
        lines += ["", "## AI generators seen vs not seen in training (recall / ROC-AUC against all real)", "",
                  "| Generators | n | " + " | ".join(f"{MODEL_NAMES.get(m, m)} {mode}" for m in reports for mode in MODES)
                  + " |", "|---|---|" + "---|" * (len(reports) * len(MODES))]
        for seen, title in (("yes", "seen in training"), ("no", "not seen in training")):
            if seen not in first["by_generator_seen_in_training"]:
                continue
            cells = [f"{_pct(reports[m][mode]['by_generator_seen_in_training'][seen]['recall'])} / "
                     f"{reports[m][mode]['by_generator_seen_in_training'][seen]['roc_auc_vs_all_real']:.3f}"
                     for m in reports for mode in MODES]
            lines.append(f"| {title} | {first['by_generator_seen_in_training'][seen]['n']} | "
                         + " | ".join(cells) + " |")
    lines += ["", "## Calibration and confidence", "",
              "| Model | Mode | NLL | Brier | ECE | High conf. (n, acc.) | Medium | Low |", "|---|---|---|---|---|---|---|---|"]
    for model, by_mode in reports.items():
        for mode, r in by_mode.items():
            c, b = r["calibration"], r["by_confidence"]
            lines.append(f"| {MODEL_NAMES.get(model, model)} | {mode} | {c['nll']:.3f} | {c['brier']:.3f} | "
                         f"{c['ece']:.3f} | " + " | ".join(f"{b[k]['n']}, {_pct(b[k]['accuracy'])}"
                                                           for k in ("high", "medium", "low")) + " |")
    lines += ["", "## Threshold diagnostics (fitted on this test set: optimistic, not for deployment)", "",
              "| Model | Mode | Best threshold | Balanced acc. there | Recall at 5% FPR |", "|---|---|---|---|---|"]
    for model, by_mode in reports.items():
        for mode, r in by_mode.items():
            d = r["threshold_diagnostics"]
            lines.append(f"| {MODEL_NAMES.get(model, model)} | {mode} | {d['best_balanced_accuracy_threshold']:.3f} | "
                         f"{_pct(d['best_balanced_accuracy'])} | {_pct(d['recall_at_5pct_fpr'])} |")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate detectors on a labelled image folder")
    parser.add_argument("--manifest", required=True, help="CSV with path, label[, generator, source]")
    parser.add_argument("--models", nargs="+", default=["official"],
                        help="'official' and/or 'model=<checkpoint.pt>'; the first is the primary model")
    parser.add_argument("--config", default="ai_image_detector/configs/config.yaml")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default=None)
    parser.add_argument("--from-predictions", action="store_true",
                        help="re-render the report from <output-dir>/predictions.csv without scoring again")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    setup_logging(logging.WARNING)
    cfg = load_config(args.config)
    manifest = Path(args.manifest)
    with open(manifest, newline="", encoding="utf-8") as handle:
        frame = list(csv.DictReader(handle))
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    start = time.time()
    scored, versions, device = [], {}, "n/a"
    if args.from_predictions:
        previous = json.loads((out / "report.json").read_text(encoding="utf-8"))["meta"]
        versions, device = previous["model_versions"], previous["device"]
        scoring_seconds = previous["seconds"]     # keep the original scoring time, not the re-render time
        with open(out / "predictions.csv", newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                row["label"] = int(row["label"])
                row["ai_probability"], row["threshold"] = float(row["ai_probability"]), float(row["threshold"])
                row["correct"] = row["correct"] == "True"
                row["views_agree"] = None if row["views_agree"] == "" else row["views_agree"] == "True"
                scored.append(row)
    for spec in [] if args.from_predictions else args.models:
        checkpoint = spec.split("=", 1)[1] if spec.startswith("model=") else None
        predictor = Predictor(cfg, checkpoint, args.device)
        name = "finetuned" if checkpoint else "official"
        versions[name] = predictor.detector.model_version
        device = str(predictor.device)
        with torch.inference_mode():
            scored.extend(score(predictor, frame, manifest.parent, name))
        del predictor
    seen = {row["path"]: row.get("seen_in_training", "") for row in frame}
    for row in scored:
        row.setdefault("seen_in_training", seen.get(row["path"], ""))
    with open(out / "predictions.csv", "w", newline="", encoding="utf-8") as handle:  # noqa: SIM115
        writer = csv.DictWriter(handle, fieldnames=list(scored[0]))
        writer.writeheader()
        writer.writerows(scored)
    predictions = Table(scored)

    models = list(dict.fromkeys(r["model"] for r in scored))
    reports = {model: {mode: evaluate(predictions.where(model=model, mode=mode)) for mode in MODES}
               for model in models}
    for model in reports:
        MODEL_NAMES.setdefault(model, "v3 fine-tuned")
    meta = {"date": time.strftime("%Y-%m-%d"), "device": device,
            "seconds": scoring_seconds if args.from_predictions else time.time() - start, "manifest": str(manifest), "model_versions": versions,
            "n_real": sum(r["label"] == "0" for r in frame), "n_ai": sum(r["label"] == "1" for r in frame),
            "torch": torch.__version__, "title": manifest.parent.name,
            "modes_identical": all(str(r["views"]) == "1" for r in scored)}
    primary = models[0]
    meta["figures"] = figures(predictions, reports, primary, out / "figures")
    (out / "report.json").write_text(json.dumps({"meta": meta, "models": reports}, indent=2), encoding="utf-8")
    (out / "report.md").write_text(render_markdown(meta, reports), encoding="utf-8")
    print(render_markdown(meta, reports))
    return reports


if __name__ == "__main__":
    main()
