"""Evaluate one or more detectors on a manifest split and write a comparison report.

    python -m ai_image_detector.evaluation.evaluate \
        --models official finetuned=outputs/univfd/checkpoints/univfd_finetuned.pt legacy=model.pt

Model specs: ``official`` (UnivFD release), ``<name>=<checkpoint>`` (this
project), ``legacy=<path>`` (earlier ForensicFusion model).

For every model the report contains overall metrics, metrics restricted to
generators unseen during training, per-generator AUC / recall, per real-source
false-positive rate, metrics by native resolution, robustness to JPEG / resize /
blur / noise / re-sampling, and calibration error.
"""

from __future__ import annotations

import argparse
import gc
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from ..models import Detector, load_detector
from ..training.validate import collect_logits
from ..utils.common import autocast_dtype, get_device, load_config, seed_everything, setup_logging, write_json
from ..utils.dataset_utils import (
    ManifestDataset, generator_overlap, load_manifest, make_loader, seen_sources, verify_no_leakage,
)
from ..utils.preprocessing import robustness_suite
from .metrics import binary_metrics, calibrate, calibration_metrics, grouped_metrics

LOGGER = logging.getLogger("ai_image_detector")


def _sigmoid(x: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    return 1 / (1 + np.exp(-x.astype(np.float64) / temperature))


def _run(detector: Detector, frame: pd.DataFrame, cfg: dict[str, Any], device: torch.device,
         amp: torch.dtype | None, perturbation=None, desc: str = "") -> tuple[np.ndarray, np.ndarray]:
    dataset = ManifestDataset(frame, detector.transform, perturbation=perturbation)
    loader = make_loader(dataset, int(cfg["loader"]["eval_batch_size"]), False, cfg, int(cfg["seed"]))
    return collect_logits(detector.model, loader, device, amp, len(frame), desc=desc)


def _stratified_subset(frame: pd.DataFrame, limit: int | None, seed: int) -> pd.DataFrame:
    if not limit or len(frame) <= limit:
        return frame.reset_index(drop=True)
    return (frame.groupby(["label", "generator"], group_keys=False)
            .sample(frac=limit / len(frame), random_state=seed).reset_index(drop=True))


def resolution_breakdown(frame: pd.DataFrame, probs: np.ndarray, threshold: float, bins: list[int]) -> dict[str, Any]:
    if "width" not in frame or frame["width"].isna().all():
        return {}
    short = np.minimum(frame["width"].to_numpy(), frame["height"].to_numpy())
    edges = [0, *bins, np.inf]
    labels = frame["label"].to_numpy()
    out = {}
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (short >= lo) & (short < hi)
        if mask.sum() == 0:
            continue
        name = f"short_side_{int(lo)}-{'inf' if hi == np.inf else int(hi) - 1}"
        out[name] = binary_metrics(labels[mask], probs[mask], threshold)
    return out


def evaluate_detector(detector: Detector, test_df: pd.DataFrame, val_df: pd.DataFrame | None,
                      seen: set[str], cfg: dict[str, Any], device: torch.device, robustness: bool,
                      out_dir: Path) -> dict[str, Any]:
    amp = autocast_dtype(device, bool(cfg["training"].get("mixed_precision", True)))
    result: dict[str, Any] = {"model_version": detector.model_version, "notes": detector.notes}

    # -- calibration: stored in the checkpoint, or fitted on validation ----------------
    if val_df is not None:
        logits, valid = _run(detector, val_df, cfg, device, amp, desc=f"{detector.name} validation")
        cal = calibrate(logits[valid], val_df["label"].to_numpy()[valid], cfg)
        detector.temperature, detector.threshold = cal["temperature"], cal["threshold"]
        result["calibration"] = {**cal, "source": "fitted on validation split"}
    else:
        result["calibration"] = {"temperature": detector.temperature, "threshold": detector.threshold,
                                 "source": "stored in checkpoint" if detector.temperature != 1.0 or
                                 detector.threshold != 0.5 else "default (uncalibrated, threshold 0.5)"}

    # -- clean test set ---------------------------------------------------------------
    logits, valid = _run(detector, test_df, cfg, device, amp, desc=f"{detector.name} test")
    frame = test_df[valid].reset_index(drop=True)
    logits = logits[valid]
    labels = frame["label"].to_numpy()
    probs = _sigmoid(logits, detector.temperature)
    thr = detector.threshold
    result["unreadable_images"] = int((~valid).sum())
    result["overall"] = binary_metrics(labels, probs, thr)
    result["overall_at_0.5_uncalibrated"] = binary_metrics(labels, _sigmoid(logits), 0.5)

    unseen_mask = (labels == 0) | ~frame["generator"].isin(seen).to_numpy()
    seen_mask = (labels == 0) | frame["generator"].isin(seen).to_numpy()
    for name, mask in (("unseen_generators", unseen_mask), ("seen_generators", seen_mask)):
        if (labels[mask] == 1).any():
            result[name] = binary_metrics(labels[mask], probs[mask], thr)
    result["per_generator"] = grouped_metrics(frame, probs, thr)
    for gen, entry in result["per_generator"]["ai_generators"].items():
        entry["seen_in_training"] = gen in seen
    for src, entry in result["per_generator"]["real_sources"].items():
        entry["seen_in_training"] = src in seen
    result["by_resolution"] = resolution_breakdown(frame, probs, thr, cfg["evaluation"].get("resolution_bins", []))
    result["calibration_on_test"] = calibration_metrics(labels, probs)

    pd.DataFrame({"path": frame["path"], "label": labels, "generator": frame["generator"],
                  "logit": logits, "ai_probability": probs, "predicted": (probs >= thr).astype(int)}
                 ).to_csv(out_dir / f"predictions_{detector.name}.csv", index=False)

    # -- robustness ---------------------------------------------------------------------
    if robustness:
        subset = _stratified_subset(frame, cfg["evaluation"].get("robustness_max_samples"), int(cfg["seed"]))
        sub_labels = subset["label"].to_numpy()
        rob: dict[str, Any] = {}
        base_logits, base_valid = _run(detector, subset, cfg, device, amp, desc=f"{detector.name} clean subset")
        rob["clean"] = binary_metrics(sub_labels[base_valid], _sigmoid(base_logits[base_valid], detector.temperature), thr)
        for pert in robustness_suite(cfg):
            pl, pv = _run(detector, subset, cfg, device, amp, perturbation=pert, desc=f"{detector.name} {pert.name}")
            rob[pert.name] = binary_metrics(sub_labels[pv], _sigmoid(pl[pv], detector.temperature), thr)
        result["robustness"] = {"n_images": int(len(subset)), "results": rob}
    return result


# ---------------------------------------------------------------------------
# Markdown report
# ---------------------------------------------------------------------------

def _f(value: Any, pct: bool = False) -> str:
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "-"
    return f"{100 * value:.1f}%" if pct else f"{value:.4f}"


def render_markdown(report: dict[str, Any]) -> str:
    models = report["models"]
    names = list(models)
    lines = [f"# Evaluation report - split `{report['split']}`", ""]
    ds = report["dataset"]
    lines += [f"- Images: {ds['n']} ({ds['n_real']} real / {ds['n_ai']} AI-generated)",
              f"- AI generators **unseen** in training: {', '.join(ds['unseen_generators']) or 'none'}",
              f"- AI generators seen in training: {', '.join(ds['seen_generators']) or 'none'}",
              f"- Real sources unseen in training: {', '.join(ds['unseen_real_sources']) or 'none'}", ""]
    for name in names:
        for note in models[name].get("notes", []):
            lines.append(f"> **{name}**: {note}")
    lines.append("")

    lines += ["## Summary", "",
              "Positive class = AI-generated. FPR = share of real photographs flagged as AI-generated. "
              "Threshold-dependent metrics use each model's calibrated threshold.", "",
              "| Model | Version | ROC-AUC | ROC-AUC unseen | AP | Accuracy | Precision | Recall | F1 | FPR | Threshold |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    for name in names:
        r = models[name]
        o = r["overall"]
        u = r.get("unseen_generators", {})
        lines.append(f"| {name} | `{r['model_version']}` | {_f(o['roc_auc'])} | {_f(u.get('roc_auc'))} | "
                     f"{_f(o['average_precision'])} | {_f(o['accuracy'], True)} | {_f(o['precision'], True)} | "
                     f"{_f(o['recall'], True)} | {_f(o['f1'], True)} | {_f(o['false_positive_rate'], True)} | "
                     f"{o['threshold']:.3f} |")
    lines.append("")

    lines += ["## Confusion matrices", "", "| Model | TN (real ok) | FP (real flagged) | FN (AI missed) | TP (AI caught) |",
              "|---|---|---|---|---|"]
    for name in names:
        cm = models[name]["overall"]["confusion_matrix"]
        lines.append(f"| {name} | {cm['tn']} | {cm['fp']} | {cm['fn']} | {cm['tp']} |")
    lines.append("")

    gens = sorted({g for n in names for g in models[n]["per_generator"]["ai_generators"]})
    lines += ["## Per AI generator", "", "ROC-AUC against all real test images / recall at the threshold.", "",
              "| Generator | Seen in training | " + " | ".join(names) + " |",
              "|---|---|" + "---|" * len(names)]
    for gen in gens:
        cells, seen = [], "-"
        for name in names:
            entry = models[name]["per_generator"]["ai_generators"].get(gen)
            if entry is None:
                cells.append("-")
                continue
            seen = "yes" if entry["seen_in_training"] else "**no**"
            cells.append(f"{_f(entry.get('roc_auc_vs_all_real'))} / {_f(entry['recall'], True)}")
        lines.append(f"| {gen} | {seen} | " + " | ".join(cells) + " |")
    lines.append("")

    sources = sorted({s for n in names for s in models[n]["per_generator"]["real_sources"]})
    lines += ["## False positives per real source", "", "| Real source | Seen in training | " + " | ".join(names) + " |",
              "|---|---|" + "---|" * len(names)]
    for src in sources:
        cells, seen = [], "-"
        for name in names:
            entry = models[name]["per_generator"]["real_sources"].get(src)
            if entry is None:
                cells.append("-")
                continue
            seen = "yes" if entry["seen_in_training"] else "**no**"
            cells.append(_f(entry["false_positive_rate"], True))
        lines.append(f"| {src} | {seen} | " + " | ".join(cells) + " |")
    lines.append("")

    if any("robustness" in models[n] for n in names):
        perts = list(next(models[n]["robustness"]["results"] for n in names if "robustness" in models[n]))
        lines += ["## Robustness", "",
                  "Same stratified subset for every model and perturbation. Cells: ROC-AUC / recall / FPR.", "",
                  "| Perturbation | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
        for pert in perts:
            cells = []
            for name in names:
                entry = models[name].get("robustness", {}).get("results", {}).get(pert)
                cells.append("-" if entry is None else
                             f"{_f(entry['roc_auc'])} / {_f(entry['recall'], True)} / {_f(entry['false_positive_rate'], True)}")
            lines.append(f"| {pert} | " + " | ".join(cells) + " |")
        lines.append("")

    bins = sorted({b for n in names for b in models[n].get("by_resolution", {})},
                  key=lambda s: int(s.split("_")[2].split("-")[0]))
    if bins:
        lines += ["## By native resolution (shorter side)", "", "Cells: ROC-AUC / accuracy / n.", "",
                  "| Bin | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
        for b in bins:
            cells = []
            for name in names:
                e = models[name].get("by_resolution", {}).get(b)
                cells.append("-" if e is None else f"{_f(e['roc_auc'])} / {_f(e['accuracy'], True)} / {e['n']}")
            lines.append(f"| {b} | " + " | ".join(cells) + " |")
        lines.append("")

    lines += ["## Calibration", "", "| Model | Temperature | Threshold | Source | ECE (test) | Brier (test) |",
              "|---|---|---|---|---|---|"]
    for name in names:
        c, t = models[name]["calibration"], models[name]["calibration_on_test"]
        lines.append(f"| {name} | {c['temperature']:.3f} | {c['threshold']:.3f} | {c['source']} | "
                     f"{_f(t['ece'])} | {_f(t['brier'])} |")
    lines.append("")

    if len(names) > 1 and "comparison" in report:
        lines += ["## Comparison against the first model", ""]
        for row in report["comparison"]:
            lines.append(f"- **{row['model']}** vs {row['baseline']}: ROC-AUC on unseen generators "
                         f"{_f(row['unseen_auc_baseline'])} → {_f(row['unseen_auc'])} "
                         f"(Δ {row['unseen_auc_delta']:+.4f}); FPR {_f(row['fpr_baseline'], True)} → {_f(row['fpr'], True)}.")
        lines.append("")
    lines += ["## Caveats", "",
              "- Probabilities are calibrated on the validation split. A score of 0.94 is the model's estimate under "
              "that data distribution, not proof that an image is AI-generated.",
              "- Performance on generators absent from this report (new releases, heavy editing, screenshots) is unknown.",
              "- Differences of a few thousandths of AUC on small test sets are within noise.", ""]
    return "\n".join(lines)


def comparison_rows(models: dict[str, Any]) -> list[dict[str, Any]]:
    names = list(models)
    base = names[0]
    rows = []
    for name in names[1:]:
        b, m = models[base], models[name]
        bu = b.get("unseen_generators", b["overall"])["roc_auc"]
        mu = m.get("unseen_generators", m["overall"])["roc_auc"]
        rows.append({"model": name, "baseline": base, "unseen_auc": mu, "unseen_auc_baseline": bu,
                     "unseen_auc_delta": mu - bu, "fpr": m["overall"]["false_positive_rate"],
                     "fpr_baseline": b["overall"]["false_positive_rate"]})
    return rows


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate detectors and write a comparison report")
    parser.add_argument("--config", default="ai_image_detector/configs/config.yaml")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--models", nargs="+", default=["official"],
                        help="official | <name>=<checkpoint> | legacy=<model.pt>")
    parser.add_argument("--split", default="test", choices=["validation", "test"])
    parser.add_argument("--fit-on-validation", action="store_true",
                        help="refit temperature + threshold of every model on the validation split "
                             "(fair comparison for models without stored calibration)")
    parser.add_argument("--no-robustness", action="store_true")
    parser.add_argument("--limit", type=int, default=None, help="stratified sub-sample of the split")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--device", default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    cfg = load_config(args.config, args.set)
    out_dir = Path(args.output_dir or Path(cfg["output_dir"]) / "evaluation" / args.split)
    out_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(log_file=out_dir / "evaluate.log")
    seed_everything(int(cfg["seed"]))
    device = get_device(args.device)

    manifest = load_manifest(cfg["data"]["manifest"])
    verify_no_leakage(manifest)
    seen = seen_sources(manifest)
    test_df = _stratified_subset(manifest[manifest["split"] == args.split], args.limit, int(cfg["seed"]))
    val_df = None
    if args.fit_on_validation:
        if args.split == "validation":
            raise ValueError("--fit-on-validation cannot be used when evaluating the validation split")
        val_df = manifest[manifest["split"] == "validation"].reset_index(drop=True)

    overlap = generator_overlap(manifest)
    real_sources = set(test_df.loc[test_df["label"] == 0, "generator"])
    report: dict[str, Any] = {
        "split": args.split,
        "dataset": {
            "n": int(len(test_df)), "n_real": int((test_df["label"] == 0).sum()),
            "n_ai": int((test_df["label"] == 1).sum()),
            "unseen_generators": overlap[f"{args.split}_unseen_generators"],
            "seen_generators": overlap[f"{args.split}_seen_generators"],
            "unseen_real_sources": sorted(real_sources - seen),
        },
        "models": {},
    }
    for spec in args.models:
        detector = load_detector(spec, cfg, device)
        LOGGER.info("Evaluating %s (%s)", detector.name, detector.model_version)
        report["models"][detector.name] = evaluate_detector(detector, test_df, val_df, seen, cfg, device,
                                                            not args.no_robustness, out_dir)
        del detector
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    if len(report["models"]) > 1:
        report["comparison"] = comparison_rows(report["models"])
    write_json(out_dir / "report.json", report)
    (out_dir / "report.md").write_text(render_markdown(report), encoding="utf-8")
    LOGGER.info("Report written to %s", out_dir / "report.md")
    return report


if __name__ == "__main__":
    main()
