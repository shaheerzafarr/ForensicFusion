"""Staged UnivFD fine-tuning.

Stage 1  CLIP frozen, train the linear head (initialised from the official
         UnivFD head). With ``cache_features`` CLIP runs once per image/view and
         the head trains on cached 768-d embeddings in seconds per epoch.
Stage 2  Unfreeze the last N transformer blocks (+ post-LN, projection) with
         layer-wise LR decay; head keeps a higher LR.
Stage 3  Optional full fine-tuning; kept only if validation improves on the
         previous stage by ``stage3.min_improvement``.

Every stage selects its best epoch by a validation metric. Validation contains
generators held out from training, so the selection rewards generalisation.
The final checkpoint is calibrated (temperature + threshold) on validation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.optim.lr_scheduler import LambdaLR
from tqdm.auto import tqdm

from ..evaluation.metrics import calibrate
from ..models import build_model
from ..models.univfd import UnivFD, load_partial_state
from ..utils.checkpoint_utils import read_checkpoint, save_checkpoint
from ..utils.common import autocast_dtype, get_device, load_config, seed_everything, setup_logging, write_json
from ..utils.dataset_utils import (
    FAKE, REAL, ManifestDataset, generator_overlap, load_manifest, make_loader, sample_weights, seen_sources,
    verify_no_leakage,
)
from ..utils.preprocessing import build_clip_transform
from .losses import weighted_bce
from .validate import collect_logits, score_validation

LOGGER = logging.getLogger("ai_image_detector")


class RunLogger:
    """history.jsonl always; TensorBoard when installed."""

    def __init__(self, log_dir: Path) -> None:
        log_dir.mkdir(parents=True, exist_ok=True)
        self.path = log_dir / "history.jsonl"
        try:
            from torch.utils.tensorboard import SummaryWriter

            self.tb = SummaryWriter(str(log_dir / "tensorboard"))
        except Exception as exc:  # tensorboard is optional
            LOGGER.warning("TensorBoard unavailable (%s); logging to %s only", exc, self.path)
            self.tb = None

    def log(self, stage: str, step: int, values: dict[str, Any]) -> None:
        scalars = {k: v for k, v in values.items() if isinstance(v, (int, float)) and math.isfinite(v)}
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"stage": stage, "step": step, "time": time.time(), **scalars}) + "\n")
        if self.tb is not None:
            for key, value in scalars.items():
                self.tb.add_scalar(f"{stage}/{key}", value, step)

    def close(self) -> None:
        if self.tb is not None:
            self.tb.close()


def cosine_with_warmup(optimizer: torch.optim.Optimizer, total_steps: int, warmup_steps: int) -> LambdaLR:
    def factor(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))

    return LambdaLR(optimizer, factor)


class Trainer:
    def __init__(self, cfg: dict[str, Any], device: torch.device, limit_train: int | None = None,
                 limit_val: int | None = None, clip_config: Any | None = None) -> None:
        self.cfg = cfg
        self.seed = int(cfg["seed"])
        self.device = device
        self.amp_dtype = autocast_dtype(device, bool(cfg["training"].get("mixed_precision", True)))
        self.out = Path(cfg["output_dir"])
        self.ckpt_dir = self.out / "checkpoints"
        self.feature_dir = self.out / "features"
        for d in (self.ckpt_dir, self.feature_dir):
            d.mkdir(parents=True, exist_ok=True)
        self.progress_path = self.out / "progress.json"
        self.progress: dict[str, Any] = (json.loads(self.progress_path.read_text())
                                         if self.progress_path.is_file() else {"stages": {}})
        self.run_log = RunLogger(self.out / "logs")

        manifest = load_manifest(cfg["data"]["manifest"])
        verify_no_leakage(manifest)
        self.train_df = self._limit(manifest[manifest["split"] == "train"], limit_train)
        self.val_df = self._limit(manifest[manifest["split"] == "validation"], limit_val)
        for name, frame in (("train", self.train_df), ("validation", self.val_df)):
            if frame["label"].nunique() < 2:
                raise ValueError(f"The {name} split needs both real and AI-generated images")
        self.seen = seen_sources(manifest)
        overlap = generator_overlap(manifest)
        LOGGER.info("Train: %d images (%d real / %d AI) | validation: %d", len(self.train_df),
                    (self.train_df["label"] == REAL).sum(), (self.train_df["label"] == FAKE).sum(), len(self.val_df))
        LOGGER.info("Validation generators unseen in training: %s", overlap["validation_unseen_generators"])
        LOGGER.info("Test generators unseen in training: %s", overlap["test_unseen_generators"])
        self.train_weights = sample_weights(self.train_df, cfg["training"]["balance"])

        self.model_type = cfg["model"]["type"]
        self.model = build_model(cfg, clip_config=clip_config).to(device)
        self.univfd: UnivFD = self.model if isinstance(self.model, UnivFD) else self.model.univfd
        self.selection_metric = cfg["training"]["selection_metric"]
        self._val_loader = None
        budget = cfg["training"].get("time_budget_hours")
        self.deadline = time.monotonic() + float(budget) * 3600 if budget else None

    def _fits_in_budget(self, seconds: float) -> bool:
        """True if work estimated to take ``seconds`` can finish before the time budget runs out."""
        return self.deadline is None or time.monotonic() + seconds <= self.deadline

    def _limit(self, frame: pd.DataFrame, limit: int | None) -> pd.DataFrame:
        frame = frame.reset_index(drop=True)
        if limit and len(frame) > limit:
            # keep both classes when sub-sampling for smoke tests
            frame = frame.groupby("label", group_keys=False).sample(frac=limit / len(frame), random_state=self.seed)
        return frame.reset_index(drop=True)

    def _save_progress(self) -> None:
        write_json(self.progress_path, self.progress)

    # ------------------------------------------------------------------ validation
    def val_loader(self) -> torch.utils.data.DataLoader:
        if self._val_loader is None:
            dataset = ManifestDataset(self.val_df, build_clip_transform(self.cfg, training=False))
            self._val_loader = make_loader(dataset, int(self.cfg["loader"]["eval_batch_size"]), False,
                                           self.cfg, self.seed)
        return self._val_loader

    def validate_model(self) -> tuple[dict[str, Any], np.ndarray]:
        self.model.eval()
        logits, valid = collect_logits(self.model, self.val_loader(), self.device, self.amp_dtype,
                                       len(self.val_df), desc="Validation")
        metrics = score_validation(self.val_df[valid], logits[valid], self.seen, self.selection_metric)
        return metrics, logits

    def _checkpoint(self, path: Path, stage: str, metrics: dict[str, Any], full: bool,
                    training_state: dict[str, Any] | None = None) -> str:
        state = self.model.state_dict() if full else self.model.trainable_state_dict()
        state = {k: v.detach().cpu() for k, v in state.items()}
        return save_checkpoint(path, model_type=self.model_type, clip_name=self.cfg["model"]["clip_name"],
                               state=state, full_state=full, stage=stage, config=self.cfg,
                               metrics=_scalars(metrics), training_state=training_state)

    def _load_into_model(self, path: str | Path) -> dict[str, Any]:
        payload = read_checkpoint(path)
        load_partial_state(self.model, payload["state"], full=bool(payload["full_state"]))
        return payload

    # ------------------------------------------------------------------ stage 1
    def _cache_path(self, split: str, frame: pd.DataFrame, training: bool, views: int) -> Path:
        key = json.dumps({
            "clip": self.cfg["model"]["clip_name"],
            "paths": hashlib.sha256("\n".join(frame["path"]).encode()).hexdigest(),
            "views": views, "training": training, "seed": self.seed,
            "pre": self.cfg["preprocessing"], "aug": self.cfg["augmentation"] if training else None,
        }, sort_keys=True)
        return self.feature_dir / f"{split}_{hashlib.sha256(key.encode()).hexdigest()[:16]}.pt"

    @torch.no_grad()
    def extract_features(self, split: str, frame: pd.DataFrame, training: bool, views: int
                         ) -> tuple[torch.Tensor, torch.Tensor]:
        path = self._cache_path(split, frame, training, views)
        if path.is_file():
            LOGGER.info("Using cached %s features %s", split, path)
            data = torch.load(path, map_location="cpu", weights_only=True)
            return data["features"], data["valid"]
        dataset = ManifestDataset(frame, build_clip_transform(self.cfg, training=training))
        features = torch.full((views, len(frame), self.univfd.feature_dim), float("nan"), dtype=torch.float16)
        self.model.eval()
        for view in range(views):
            # a different loader seed gives a different random augmentation per view
            loader = make_loader(dataset, int(self.cfg["loader"]["eval_batch_size"]), False, self.cfg,
                                 self.seed + 1000 * view)
            for batch in tqdm(loader, desc=f"CLIP features {split} view {view + 1}/{views}"):
                if batch is None:
                    continue
                x = batch["inputs"].to(self.device, non_blocking=True)
                with torch.autocast(device_type=self.device.type, dtype=self.amp_dtype,
                                    enabled=self.amp_dtype is not None):
                    emb = self.univfd.encode(x)
                features[view, batch["index"]] = emb.float().cpu().half()
        valid = ~torch.isnan(features).any(dim=-1)
        torch.save({"features": features, "valid": valid}, path)
        return features, valid

    def run_stage1_cached(self) -> dict[str, Any]:
        scfg = self.cfg["training"]["stage1"]
        self.model.set_trainable_blocks(0)
        views = int(scfg.get("augmented_views", 1))
        train_feats, train_valid = self.extract_features("train", self.train_df, True, views)
        val_feats, val_valid = self.extract_features("validation", self.val_df, False, 1)

        weights = torch.as_tensor(self.train_weights)
        labels = torch.as_tensor(self.train_df["label"].to_numpy(), dtype=torch.float32)
        mask = train_valid.reshape(-1)
        x_train = train_feats.reshape(-1, train_feats.shape[-1])[mask].float().to(self.device)
        y_train = labels.repeat(views)[mask].to(self.device)
        w_train = weights.repeat(views)[mask].to(self.device)
        v_mask = val_valid[0].numpy()
        x_val = val_feats[0][val_valid[0]].float().to(self.device)
        val_frame = self.val_df[v_mask]

        fc = self.univfd.fc
        optimizer = torch.optim.AdamW(fc.parameters(), lr=float(scfg["learning_rate"]),
                                      weight_decay=float(scfg["weight_decay"]))
        batch_size = int(scfg["batch_size"])
        steps_per_epoch = math.ceil(len(x_train) / batch_size)
        epochs = int(scfg["epochs"])
        scheduler = cosine_with_warmup(optimizer, steps_per_epoch * epochs,
                                       int(scfg.get("warmup_epochs", 0)) * steps_per_epoch)

        def evaluate() -> dict[str, Any]:
            with torch.no_grad():
                logits = fc(x_val).squeeze(1).cpu().numpy()
            return score_validation(val_frame, logits, self.seen, self.selection_metric)

        best_path = self.ckpt_dir / "stage1_best.pt"
        official = evaluate()
        self.progress["official_validation"] = _scalars(official)
        LOGGER.info("Official UnivFD head on validation: %s", _fmt(official))
        self.run_log.log("stage1", 0, {f"val_{k}": v for k, v in official.items()})
        best, patience = official["selection_score"], 0
        self._checkpoint(best_path, "stage1", official, full=False)   # epoch 0 = official head

        generator = torch.Generator(device="cpu").manual_seed(self.seed)
        for epoch in range(1, epochs + 1):
            fc.train()
            order = torch.randperm(len(x_train), generator=generator).to(self.device)
            total = 0.0
            for i in range(steps_per_epoch):
                idx = order[i * batch_size:(i + 1) * batch_size]
                loss = weighted_bce(fc(x_train[idx]).squeeze(1), y_train[idx], w_train[idx])
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                scheduler.step()
                total += float(loss.detach()) * len(idx)
            metrics = evaluate()
            metrics["train_loss"] = total / len(x_train)
            self.run_log.log("stage1", epoch, {**{f"val_{k}": v for k, v in metrics.items()},
                                                "lr": scheduler.get_last_lr()[0]})
            LOGGER.info("[stage1] epoch %d/%d loss %.4f %s", epoch, epochs, metrics["train_loss"], _fmt(metrics))
            if metrics["selection_score"] > best:
                best, patience = metrics["selection_score"], 0
                self._checkpoint(best_path, "stage1", metrics, full=False)
            else:
                patience += 1
                if patience >= int(scfg["early_stopping_patience"]):
                    LOGGER.info("[stage1] early stopping at epoch %d", epoch)
                    break
        self._load_into_model(best_path)
        return {"best_score": best, "checkpoint": str(best_path)}

    # ------------------------------------------------------------------ image stages
    def run_image_stage(self, stage: str, scfg: dict[str, Any], n_blocks: int, resume: bool) -> dict[str, Any]:
        full = n_blocks < 0
        self.model.set_trainable_blocks(n_blocks)
        head_lr = float(scfg.get("head_learning_rate", scfg.get("learning_rate")))
        groups = self.model.param_groups(head_lr, float(scfg.get("backbone_learning_rate", 0.0)),
                                         float(scfg.get("layer_decay", 1.0)), float(scfg["weight_decay"]))
        optimizer = torch.optim.AdamW(groups)
        trainable = [p for p in self.model.parameters() if p.requires_grad]

        dataset = ManifestDataset(self.train_df, build_clip_transform(self.cfg, training=True),
                                  weights=self.train_weights)
        loader = make_loader(dataset, int(self.cfg["loader"]["batch_size"]), True, self.cfg, self.seed,
                             drop_last=len(dataset) > int(self.cfg["loader"]["batch_size"]))
        steps_per_epoch = len(loader)
        if scfg.get("max_steps_per_epoch"):
            steps_per_epoch = min(steps_per_epoch, int(scfg["max_steps_per_epoch"]))
        accum = int(scfg.get("gradient_accumulation_steps", 1))
        updates_per_epoch = math.ceil(steps_per_epoch / accum)
        epochs = int(scfg["epochs"])
        total_updates = updates_per_epoch * epochs
        scheduler = cosine_with_warmup(optimizer, total_updates, int(float(scfg.get("warmup_ratio", 0)) * total_updates))
        scaler = torch.amp.GradScaler("cuda", enabled=self.amp_dtype == torch.float16)
        clip_norm = float(scfg.get("gradient_clip_norm", 0) or 0)

        best_path, latest_path = self.ckpt_dir / f"{stage}_best.pt", self.ckpt_dir / f"{stage}_latest.pt"
        best, patience, start_epoch, update = -math.inf, 0, 1, 0
        if resume and latest_path.is_file():
            payload = self._load_into_model(latest_path)
            ts = payload["training_state"]
            optimizer.load_state_dict(ts["optimizer"])
            scheduler.load_state_dict(ts["scheduler"])
            scaler.load_state_dict(ts["scaler"])
            best, patience, start_epoch, update = ts["best"], ts["patience"], ts["epoch"] + 1, ts["update"]
            LOGGER.info("[%s] resumed after epoch %d (best %.4f)", stage, ts["epoch"], best)

        # duration of the last epoch, carried over a resume so the budget check works from the first epoch
        epoch_seconds = float(ts.get("epoch_seconds", 0.0)) if resume and latest_path.is_file() else 0.0
        for epoch in range(start_epoch, epochs + 1):
            if patience >= int(scfg["early_stopping_patience"]):
                break
            if best_path.is_file() and epoch_seconds and not self._fits_in_budget(epoch_seconds):
                LOGGER.warning("[%s] stopping before epoch %d: another epoch (~%.0f min) would exceed "
                               "training.time_budget_hours", stage, epoch, epoch_seconds / 60)
                break
            epoch_start = time.monotonic()
            self.model.train()
            optimizer.zero_grad(set_to_none=True)
            running, seen = 0.0, 0
            bar = tqdm(enumerate(loader), total=steps_per_epoch, desc=f"[{stage}] epoch {epoch}/{epochs}")
            for step, batch in bar:
                if step >= steps_per_epoch:
                    break
                if batch is None:
                    continue
                x = batch["inputs"].to(self.device, non_blocking=True)
                y = batch["label"].to(self.device, non_blocking=True)
                w = batch["weight"].to(self.device, non_blocking=True)
                with torch.autocast(device_type=self.device.type, dtype=self.amp_dtype,
                                    enabled=self.amp_dtype is not None):
                    logits = self.model(x)
                loss = weighted_bce(logits, y, w)
                scaler.scale(loss / accum).backward()
                running += float(loss.detach()) * len(y)
                seen += len(y)
                if (step + 1) % accum == 0 or step + 1 == steps_per_epoch:
                    scaler.unscale_(optimizer)
                    grad_norm = torch.nn.utils.clip_grad_norm_(trainable, clip_norm if clip_norm > 0 else float("inf"))
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    scheduler.step()
                    update += 1
                    if update % 50 == 0:
                        self.run_log.log(stage, update, {"train_loss": running / max(seen, 1),
                                                         "grad_norm": float(grad_norm),
                                                         "lr_head": scheduler.get_last_lr()[0]})
                    bar.set_postfix(loss=f"{running / max(seen, 1):.4f}")

            metrics, _ = self.validate_model()
            metrics["train_loss"] = running / max(seen, 1)
            self.run_log.log(stage, update, {f"val_{k}": v for k, v in metrics.items()})
            LOGGER.info("[%s] epoch %d/%d %s", stage, epoch, epochs, _fmt(metrics))
            if metrics["selection_score"] > best + float(scfg.get("min_improvement", 0.0)):
                best, patience = metrics["selection_score"], 0
                self._checkpoint(best_path, stage, metrics, full=full)
            else:
                patience += 1
            self._checkpoint(latest_path, stage, metrics, full=full, training_state={
                "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(), "epoch": epoch, "update": update,
                "best": best, "patience": patience, "epoch_seconds": time.monotonic() - epoch_start,
            })
            epoch_seconds = time.monotonic() - epoch_start
        if not best_path.is_file():
            raise RuntimeError(f"{stage} produced no checkpoint")
        self._load_into_model(best_path)
        return {"best_score": best, "checkpoint": str(best_path)}

    # ------------------------------------------------------------------ orchestration
    def run(self, stages: list[int], resume: bool) -> dict[str, Any]:
        tcfg = self.cfg["training"]
        done = self.progress["stages"] if resume else {}
        self.progress["stages"] = done
        candidates: list[tuple[str, float, str]] = []
        uses_cache = 1 in stages and self.model_type == "univfd" and tcfg["stage1"].get("cache_features", True)
        if "official_validation" not in self.progress and not uses_cache:
            # before any training the model equals official UnivFD (the hybrid branch is zero-initialised)
            official, _ = self.validate_model()
            self.progress["official_validation"] = _scalars(official)
            LOGGER.info("Official UnivFD on validation: %s", _fmt(official))

        for number in stages:
            stage = f"stage{number}"
            if stage in done and done[stage].get("status") == "done":
                LOGGER.info("[%s] already complete, loading %s", stage, done[stage]["checkpoint"])
                self._load_into_model(done[stage]["checkpoint"])
                candidates.append((stage, done[stage]["best_score"], done[stage]["checkpoint"]))
                continue
            if candidates and not self._fits_in_budget(0):
                LOGGER.warning("[%s] skipped: training.time_budget_hours is used up", stage)
                continue
            seed_everything(self.seed + number)
            scfg = tcfg[stage]
            if number == 1 and self.model_type == "univfd" and scfg.get("cache_features", True):
                result = self.run_stage1_cached()
            elif number == 1:
                result = self.run_image_stage(stage, scfg, 0, resume)
            elif number == 2:
                result = self.run_image_stage(stage, scfg, int(scfg["train_last_n_blocks"]), resume)
            else:
                result = self.run_image_stage(stage, scfg, -1, resume)
            done[stage] = {"status": "done", **result}
            self._save_progress()
            candidates.append((stage, result["best_score"], result["checkpoint"]))

        if not candidates:
            raise ValueError("No stages were run")
        chosen = candidates[0]
        for stage, score, path in candidates[1:]:
            margin = float(tcfg[stage].get("min_improvement", 0.0)) if stage == "stage3" else 0.0
            if score > chosen[1] + margin:
                chosen = (stage, score, path)
            else:
                LOGGER.info("%s (%.4f) did not beat %s (%.4f); keeping %s", stage, score, chosen[0], chosen[1], chosen[0])
        return self.finalise(chosen, candidates)

    def finalise(self, chosen: tuple[str, float, str], candidates: list[tuple[str, float, str]]) -> dict[str, Any]:
        stage, score, path = chosen
        payload = self._load_into_model(path)
        metrics, logits = self.validate_model()
        labels = self.val_df["label"].to_numpy()
        valid = ~np.isnan(logits)
        calibration = calibrate(logits[valid], labels[valid], self.cfg)
        final_path = self.ckpt_dir / "univfd_finetuned.pt"
        state = {k: v for k, v in payload["state"].items()}
        version = save_checkpoint(final_path, model_type=self.model_type, clip_name=self.cfg["model"]["clip_name"],
                                  state=state, full_state=bool(payload["full_state"]), stage=stage,
                                  config=self.cfg, metrics=_scalars(metrics), calibration=calibration)
        summary = {
            "model_version": version,
            "final_checkpoint": str(final_path),
            "selected_stage": stage,
            "stage_scores": {s: sc for s, sc, _ in candidates},
            "selection_metric": self.selection_metric,
            "official_validation": self.progress.get("official_validation"),
            "final_validation": _scalars(metrics),
            "calibration": calibration,
        }
        write_json(self.out / "training_summary.json", summary)
        LOGGER.info("Final model %s from %s -> %s", version, stage, final_path)
        LOGGER.info("Calibration: T=%.3f threshold=%.3f (%s)", calibration["temperature"],
                    calibration["threshold"], calibration["threshold_rule"])
        self.run_log.close()
        return summary


def _scalars(metrics: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in metrics.items() if isinstance(v, (int, float, str, dict))}


def _fmt(metrics: dict[str, Any]) -> str:
    keys = ("roc_auc", "unseen_roc_auc", "average_precision", "accuracy", "false_positive_rate")
    return " ".join(f"{k}={metrics[k]:.4f}" for k in keys if k in metrics)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Staged UnivFD fine-tuning")
    parser.add_argument("--config", default="ai_image_detector/configs/config.yaml")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                        help="override a config value, e.g. --set training.stage2.epochs=3")
    parser.add_argument("--stages", default=None,
                        help="comma-separated stages to run (default: those enabled in the config)")
    parser.add_argument("--resume", action="store_true", help="skip finished stages and resume the current one")
    parser.add_argument("--device", default=None)
    parser.add_argument("--limit-train", type=int, default=None, help="sub-sample training images (smoke tests)")
    parser.add_argument("--limit-val", type=int, default=None, help="sub-sample validation images (smoke tests)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    cfg = load_config(args.config, args.set)
    setup_logging(log_file=Path(cfg["output_dir"]) / "logs" / "train.log")
    seed_everything(int(cfg["seed"]))
    device = get_device(args.device)
    LOGGER.info("Device: %s", device)
    if args.stages:
        stages = sorted(int(s) for s in args.stages.split(","))
    else:
        stages = [n for n in (1, 2, 3) if cfg["training"][f"stage{n}"].get("enabled", False)]
    trainer = Trainer(cfg, device, args.limit_train, args.limit_val)
    return trainer.run(stages, args.resume)


if __name__ == "__main__":
    main()
