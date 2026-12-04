# v3 changelog

Stage 3 of [the journey](../JOURNEY.md). The commit-by-commit record; for
what this stage taught us, see the [stage report](RETROSPECTIVE.md).

All v3 work is on the `univfd-finetuning` branch.

## Documentation: the development journey (4 Dec 2026)

Model and code did not change.

| Change | Why |
|---|---|
| New [`versions/JOURNEY.md`](../JOURNEY.md): the project told as three stages plus a final evaluation, each with its question, what was built, what was measured, what was learned and the decision it led to; with tables of how the measurement improved and how each problem was solved | Presents the work as one connected problem-solving process for the FYP report |
| Each version's `RETROSPECTIVE.md` rewritten as a **stage report** in the same template (goal, what we built, what we learned, decision, what carried forward); each README gained an "In the journey" summary; changelogs and the decision log link to the journey | The three versions read as consecutive stages, with the lessons of each feeding the next |

## v3.6: Final evaluation on internet images; v3 declared final (4 Dec 2026)

Model weights did not change.

| Change | Why |
|---|---|
| `scripts/download_internet_testset.py`, preset `artifact-style` (default): downloads 100 real images (COCO, ImageNet, FFHQ, CelebA-HQ, AFHQ, LSUN) and 100 AI images (SD 1.5, StyleGAN2, BigGAN, GLIDE, VQ-Diffusion) from public Hugging Face datasets, prepares them as 200×200 JPEG like ArtiFact, and rejects any near-duplicate (dHash, Hamming ≤ 3) of the 166,301 images in the v3 data manifest. The manifest records URLs, dataset rows, hashes and the distance to the nearest ArtiFact image | The final test must use images of the kind the model was trained for, and none it has seen |
| Preset `modern`: FLUX, DALL·E 3, Midjourney and SD3 images and full-size Unsplash photos | Kept as a supplementary check of behaviour outside the training domain |
| `evaluation/evaluate_folder.py`: scores any labelled folder through the same `Predictor` as the command-line tool, in multi-crop and single-crop modes, for several models. Overall, per-generator, seen-vs-unseen, calibration and confidence metrics with 95% bootstrap intervals, plus figures. `--from-predictions` re-draws the report without scoring again. Needs no pandas | 200 images give wide error bars, so intervals are reported. Scoring through `Predictor` tests exactly what users run |
| `tests/test_evaluate_folder.py` (2 tests) | Covers the new metrics and report |
| Final run [`runs/2026-12-04_artifact-style-test/`](runs/2026-12-04_artifact-style-test/): accuracy 88.5%, ROC-AUC 0.972, recall 79%, FPR 2% (official UnivFD: 62.5% / 0.793) | Confirms the ArtiFact test result (0.949) on new images |
| Supplementary run [`runs/2026-12-04_modern-generators-test/`](runs/2026-12-04_modern-generators-test/): accuracy 63.5%, ROC-AUC 0.654 | Documents the limit of the training domain |
| Documentation marks v3 as the **final version**: README, RESULTS, MODEL_CARD, RETROSPECTIVE, versions overview | Development of v3 is closed; the remaining problems are recorded as future work |

## Repository restructure (4 Dec 2026)

Model behaviour did not change.

| Change | Why |
|---|---|
| The package moved from the repository root (`ai_image_detector/`) to `versions/v3-univfd-finetune/code/ai_image_detector/`. Every command now runs from `versions/v3-univfd-finetune/code` | Each version is self-contained: code, models, runs and docs together |
| The notebooks `cd` into the new code folder after cloning; the Colab badge URL was updated | Saved copies of the **old** notebooks no longer work. Open them again from the new path |
| The released model is in `models/` with a model card; the training run's records are in `runs/2026-12-03_colab-t4/`; the v1 `model.pt` is in `versions/v1-multi-expert-fusion/models/` | A model, the run that produced it, and its results are kept side by side |

## v3.5: Local inference fixes and multi-crop prediction (4 Dec 2026)

| Commit | Change | Why |
|---|---|---|
| `d7bf468` | Disable transformers "hub kernels" when loading CLIP | transformers 5 enables them by default. They download replacement layer code at load time and crashed on Windows without the optional `kernels` package. Forensic inference should be reproducible and work offline |
| `9a5b2ed` | **Multi-crop prediction** for images whose shorter side is at least 336 px: the whole image shrunk to 224 px plus a 3×3 grid of native-resolution tiles. The output reports the views, and confidence is forced to `low` when they disagree | On a 941×1672 test image the verdict depended on which 224×224 square was scored (0.13 to 0.72 across crops) |

## v3.4: Speed fix: fp16 instead of emulated bf16 (3 Dec 2026)

| Commit | Change | Why |
|---|---|---|
| `66ccd66` | Choose bf16 only on GPUs with compute capability ≥ 8 (Ampere+); use fp16 otherwise | `torch.cuda.is_bf16_supported()` returns True on a T4, where bf16 is only *emulated*. Every CLIP pass ran at about 12 images/s. After the fix, a stage-2 epoch went from **1 h 53 min to 23 min** (about 6.5× faster on comparable data) |

## v3.3: Colab training from a Kaggle-exported subset (3 Dec 2026)

| Commit | Change | Why |
|---|---|---|
| `03c1a01` | `scripts/export_artifact_subset.py` and a CPU-only Kaggle notebook pack at most 5,000 original images per source and class into one zip (2.2 GB, 166,550 images). Colab downloads it each session; checkpoints after every epoch go to Drive | The full ArtiFact dataset does not fit in Colab, and the local ArtiFact zip had been deleted |
| `a6fde0e` | Find `metadata.csv` with a shallow folder search | A recursive `**` glob walked all 2.5M files on Kaggle's network storage and appeared to hang |
| `e4251f6` | Take every image from `artifact_subset.zip` when it is stored on Drive | Two sources (`cycle_gan`, `pro_gan`) contain both classes, and the per-folder extraction cap would have halved them |

## v3.2: The first full run, and making runs survive (3 Dec 2026)

| Commit | Change | Why |
|---|---|---|
| `143f089` | `training.time_budget_hours`: stop before an epoch that would not fit (timed from the previous epoch, also across resumes). Later stages are skipped once the budget is used up. The Kaggle notebook resumes from an attached earlier output, uses more loader workers and caps the evaluation | The first Kaggle run (2 Dec) reached stage-2 epoch 2 (validation ROC-AUC 0.915), then Kaggle killed it at the 12-hour limit with exit code 137, before the final model was saved |

**First Kaggle run, 2 Dec 2026** (from its log):

| Step | Time | Result |
|---|---|---|
| CLIP features, 2 training views and 1 validation view | 3 h 47 min (about 5.2 s per batch of 64) | — |
| Stage 1 (head) | Seconds, on cached features | Validation ROC-AUC 0.848 (official head: 0.762) |
| Stage 2, epoch 1 | 2 h 26 min | 0.902 |
| Stage 2, epoch 2 | 2 h 26 min | 0.915 |
| Stage 2, epoch 3 | Killed at 76% | — |

## v3.1: Notebooks for Colab and Kaggle (2 Dec 2026)

| Commit | Change |
|---|---|
| `b074e78` | `train_colab.ipynb`, `config_colab.yaml` (inherits from `config.yaml`), and `extract_artifact_subset.py` for a deterministic per-source subset on local disk |
| `bec04b3` | `train_kaggle.ipynb`: finds the ArtiFact input, writes the run config, prepares, trains, evaluates and predicts |

## v3.0: UnivFD fine-tuning pipeline (2 Dec 2026)

| Commit | Change |
|---|---|
| `a87f617` | The `ai_image_detector` package: official UnivFD (CLIP ViT-L/14 + SHA-256-verified `fc_weights.pth`), leakage-safe data preparation with held-out generators, staged fine-tuning (cached-feature head → last-N blocks → optional full), weighted BCE, AMP, cosine schedule, early stopping, TensorBoard, temperature scaling with threshold rules, per-generator and robustness evaluation, JSON inference, an optional NPR pixel branch, a loader for the v1 `model.pt` for comparison, and an end-to-end test suite |
