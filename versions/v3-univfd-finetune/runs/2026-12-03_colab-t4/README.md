# Run 2026-12-03 · Colab T4

The training run that produced the released v3 model
([`../../models/MODEL_CARD.md`](../../models/MODEL_CARD.md)). These files
are copied from the run's Google Drive output folder
(`MyDrive/ForensicFusion/univfd/`).

| | |
|---|---|
| **Model version** | `univfd-stage2-20261203-fa94fc89` |
| **Hardware** | Google Colab, NVIDIA T4, fp16 mixed precision |
| **Code** | branch `univfd-finetuning` at commit `66ccd66` (the fp16 fix), config `config_colab.yaml` |
| **Timeline** | 16:27 first session (disconnected during feature extraction) · 17:59 restart · 18:33 stage 1 done · 20:27 stage 2 done · 20:32 final model · 21:02 evaluation done |
| **Selected** | stage 2, epoch 3: validation ROC-AUC 0.9157 (unseen 0.8900) |

## Contents

| Path | What it is |
|---|---|
| `training_summary.json` | Selected stage, stage scores, validation metrics before and after training, calibration (temperature, threshold) |
| `progress.json` | Stage status used by `--resume` |
| `logs/train.log` | Full training log |
| `logs/history.jsonl` | Every logged training step and validation result |
| `logs/tensorboard/` | TensorBoard event files (`tensorboard --logdir logs/tensorboard`) |
| `data/dataset_report.json` | Counts per split, source and class; duplicate and leakage statistics |
| `data/manifest.csv.gz` | The frozen split: every image's path, label, generator, split, hashes and duplicate group. The paths point to `/content/dataset/...` on Colab |
| `data/prepare_dataset.log`, `data/rejected_files.csv` | Data preparation log; rejected (corrupt or too small) files |
| `evaluation/report.md` | The evaluation report (summarised in [`../../RESULTS.md`](../../RESULTS.md)) |
| `evaluation/report.json` | The same report in machine-readable form |
| `evaluation/predictions_*.csv` | Per-image test predictions for the official UnivFD and the fine-tuned model |
| `evaluation/evaluate.log` | Evaluation log |

The CLIP feature cache (1.1 GB) and `stage2_latest.pt` (resume-only, 312 MB)
were left out: both can be re-created and neither is needed to use the model.
