# UnivFD fine-tuning for AI-generated image detection

A reproducible pipeline that fine-tunes **UniversalFakeDetect (UnivFD)**
([Ojha, Li & Lee, CVPR 2023](https://github.com/Yuheng-Li/UniversalFakeDetect), MIT licence)
to separate real photographs from AI-generated images. It emphasises
**generalisation to generators never seen in training**, honest metrics
(false positives on real photos first) and calibrated probabilities.

## 1. What UnivFD is (verified against the official repo)

| | Official implementation | This project |
|---|---|---|
| Backbone | OpenAI CLIP **ViT-L/14**, `clip.load("ViT-L/14")` (vendored `clip` package), frozen | Same OpenAI weights via Hugging Face `openai/clip-vit-large-patch14` (`CLIPVisionModelWithProjection`) |
| Feature | `encode_image(x)`: CLS token → `ln_post` → projection, **768-d** | `image_embeds`: the same computation (QuickGELU, pre-LN, 768-d projection; checked at load time) |
| Head | `nn.Linear(768, 1)`, one logit, **1 = fake** | Same |
| Pretrained weights | `pretrained_weights/fc_weights.pth`: head only (`weight` 1×768, `bias` 1) | Same file, loaded **strictly** with SHA-256 check (`477100…7c847`) |
| Eval preprocessing | `CenterCrop(224)`, CLIP mean/std, no resize | Same; images with shorter side < 224 are upscaled instead of zero-padded |
| Training data | ProGAN (LSUN, 20 classes) only | Your data (default: ArtiFact) |

The official code needs a GPU (`.cuda()` everywhere), imports the removed
`scipy.ndimage.filters`, and has no requirements file. Rather than vendoring and
patching it, this project uses the maintained Hugging Face port of the
*identical* OpenAI checkpoint. **The architecture is unchanged.** The only
addition is the ability to unfreeze the last N transformer blocks.

### About the v1 `model.pt` (`versions/v1-multi-expert-fusion/models/`)

`model.pt` is **not** a UnivFD checkpoint. It is a mid-training snapshot
(`epoch 2`, `global_step 32600`, internal val AUC 0.979) of the earlier
ForensicFusion hybrid ([v1](../../../v1-multi-expert-fusion/)):
DINOv2-small + ConvNeXt V2-Tiny + high-pass CNN + FFT CNN, fused by a small
transformer, with a 33-way generator head. It cannot
initialise UnivFD. It is kept as an **external baseline**:
`models/legacy_fusion.py` rebuilds that architecture exactly (strict load; also
translates DINOv2 parameter names renamed in transformers 5) so the evaluation
report compares it alongside UnivFD. It was trained on a random split of all 33
ArtiFact sources, so on ArtiFact it has seen every "unseen" generator and
probably some test images. Compare it fairly only on external data (e.g. your
own FLUX/SDXL set).

## 2. Layout

```
ai_image_detector/
├── configs/config.yaml          all hyper-parameters, data sources and splits
├── datasets/README.md           where to obtain data legally, supported layouts
├── models/
│   ├── univfd.py                UnivFD: CLIP ViT-L/14 + Linear(768,1), staged unfreezing, LLRD
│   ├── hybrid_detector.py       experimental UnivFD + NPR pixel-forensic branch
│   ├── legacy_fusion.py         rebuild of the old ForensicFusion model (model.pt)
│   └── __init__.py              build_model / load_detector (uniform interface)
├── training/
│   ├── train.py                 staged trainer (feature cache, AMP, AdamW, cosine, early stopping, resume)
│   ├── validate.py              logits collection + validation scoring
│   └── losses.py                weighted BCE (class / class+source balancing)
├── evaluation/
│   ├── evaluate.py              per-generator, unseen vs seen, robustness, report.md/json
│   ├── evaluate_folder.py       any labelled image folder (manifest CSV), bootstrap CIs, figures
│   └── metrics.py               metrics, threshold selection, temperature scaling
├── inference/predict.py         JSON prediction for image paths
├── scripts/
│   ├── download_weights.py      official head (sha-checked) + CLIP pre-fetch
│   ├── prepare_dataset.py       collect → verify → dedup → leakage-safe split → manifest
│   ├── dataset_stats.py         statistics + leakage checks
│   ├── extract_artifact_subset.py  per-source subset of an ArtiFact zip/folder onto local disk
│   ├── export_artifact_subset.py   pack an ArtiFact subset into one zip (run on Kaggle)
│   └── download_internet_testset.py  100 Unsplash photos + 100 FLUX/DALL·E 3/Midjourney/SD3 images
├── utils/                       dataset_utils, preprocessing, checkpoint_utils, common
├── checkpoints/                 univfd_fc_weights.pth (official, 4 KB)
├── notebooks/                   Colab and Kaggle training, Kaggle data export
├── tests/                       unit tests + end-to-end CPU smoke test
├── requirements.txt
└── train.py                     entry point
```

All commands run from the **code folder of this version**, `versions/v3-univfd-finetune/code/`
(`cd versions/v3-univfd-finetune/code` from the repository root).

## 3. Setup

```bash
pip install -r ai_image_detector/requirements.txt
python -m ai_image_detector.scripts.download_weights      # head (sha256-checked) + CLIP ViT-L/14 (~1.7 GB, cached)
python -m pytest ai_image_detector/tests -q               # ~10 s on CPU, no downloads
```

Hardware: stage 2 (ViT-L/14, 224 px, batch 32, AMP) fits a 16 GB T4/P100
(Kaggle, Colab). bf16 is used on Ampere+ GPUs, fp16 + GradScaler on older ones.
If you run out of memory, use `--set loader.batch_size=16 --set training.stage2.gradient_accumulation_steps=2`.

## 4. Data preparation

See [datasets/README.md](datasets/README.md) for sources and licences. Configure
`data.sources` (ArtiFact, pre-split folders, or single labelled folders), then:

```bash
python -m ai_image_detector.scripts.prepare_dataset
python -m ai_image_detector.scripts.dataset_stats --manifest outputs/univfd/data/manifest.csv
```

`prepare_dataset` performs:

1. **Collect** JPG/JPEG/PNG/WebP files and cap each source (`max_images_per_source`).
2. **Verify** every file decodes fully (truncated, corrupt and tiny files go to `rejected_files.csv`).
3. **Hash**: SHA-256 (exact duplicates) and 64-bit dHash (near duplicates
   after resizing or re-compression, found with multi-index hashing).
4. **Split by generator**: `test_only_sources` and `validation_only_sources`
   never appear elsewhere. Other sources are split 80/10/10 **by duplicate group**,
   so copies of one picture never straddle splits.
5. **Leakage guard**: any remaining cross-split group keeps only its copy in the
   most protected split (test > validation > train). `verify_no_leakage` is
   re-checked whenever training or evaluation loads the manifest.

Default generator-separated protocol on ArtiFact:

| | Sources |
|---|---|
| Train (+ in-distribution val/test share) | stable_diffusion, pro_gan, big_gan, stylegan2, cycle_gan, star_gan, gau_gan, ddpm, taming_transformer, lama, face_synthetics; real: coco, imagenet, lsun, afhq, celebahq, ffhq |
| Validation only (checkpoint selection) | stylegan1, diffusion_gan, generative_inpainting |
| **Test only (never seen)** | latent_diffusion, glide, vq_diffusion, palette, denoising_diffusion_gan, stylegan3, projected_gan, gansformer, cips, mat, sfhq; **real**: landscape, metfaces |

ArtiFact contains no SDXL, FLUX, DALL-E 3 or Midjourney. Add those as
`type: directory` sources with `split: test` to measure them as truly unseen.

Class imbalance is handled by loss weighting (`training.balance: class_source`):
both classes weigh the same, and so does each source within a class.

## 5. Training

```bash
python -m ai_image_detector.train                       # stages enabled in the config (1 and 2)
python -m ai_image_detector.train --resume              # continue after an interruption
python -m ai_image_detector.train --stages 1            # head only
python -m ai_image_detector.train --set training.stage3.enabled=true   # also try full fine-tuning
tensorboard --logdir outputs/univfd/logs/tensorboard
```

| Stage | Trainable | Default |
|---|---|---|
| 0 | Official UnivFD head: evaluated on validation as the reference point | always |
| 1 | `Linear(768,1)` initialised from the official head. CLIP features are computed once (2 augmented views per training image) and cached, so epochs take seconds | 30 epochs, lr 1e-3, patience 5 |
| 2 | Last 2 of 24 blocks + post-LN + projection + head. Layer-wise LR decay 0.8, AMP, AdamW, cosine with warm-up, grad-clip 1.0 | 5 epochs, head 1e-4, blocks ≤1e-5, patience 2 |
| 3 | Entire network | off. Kept only if validation AUC beats stage 2 by ≥ 0.002 |

Each stage keeps its best epoch by validation ROC-AUC. Validation contains
held-out generators, so the selection rewards generalisation. A later stage is
adopted only if it beats the previous one. The final model is then calibrated on
validation: **temperature scaling** plus a decision threshold (default: highest
recall with **≤ 5 % false positives on real validation photos**).

Outputs in `outputs/univfd/`:
- `checkpoints/univfd_finetuned.pt`: final model, with calibration and version string.
- `training_summary.json`: official vs. fine-tuned validation metrics.
- `logs/`: `history.jsonl`, TensorBoard and `train.log`.

Checkpoints store only fine-tuned tensors (~100 MB for stage 2). The frozen rest
is reloaded from CLIP, and every key and shape is verified.

Augmentations are applied identically to both classes:
- Random rescale ×0.5–1.5 with random resampling filter.
- Mild brightness/contrast change.
- Gaussian blur σ 0.1–2.
- Mild Gaussian noise.
- JPEG compression, quality 50–100.
- Random crop and horizontal flip.

These are milder than UnivFD's defaults (blur and JPEG at p=0.5, JPEG down to
quality 30). The aim is robustness to sharing and compression without erasing
the forensic signal.

## 6. Evaluation and the comparison report

```bash
python -m ai_image_detector.evaluation.evaluate \
    --models official finetuned=outputs/univfd/checkpoints/univfd_finetuned.pt legacy=../../v1-multi-expert-fusion/models/model.pt \
    --fit-on-validation
```

This writes `outputs/univfd/evaluation/test/report.md`, `report.json` and per-model `predictions_*.csv`:

- **Summary per model:** accuracy, precision, recall, F1, ROC-AUC, AP, FPR (real photos flagged), confusion matrix.
- **Unseen vs. seen:** ROC-AUC restricted to generators that were never in training.
- **Per AI generator:** ROC-AUC against all real images, and recall. **Per real source:** false-positive rate.
- **Robustness:** JPEG q95/75/50, rescale ×0.75/×0.5, blur σ1/2, noise σ5/10, and re-sampling to a shorter side of 256/512/1024. Every model sees an identical stratified subset.
- **By native resolution**, and **calibration** (ECE, Brier).
- **Comparison:** each model's ΔAUC on unseen generators and ΔFPR relative to the first model listed.

`--fit-on-validation` gives every model (including official UnivFD and the
legacy model, which have no stored calibration) a temperature and threshold
fitted on the same validation split. Threshold-dependent numbers are then
comparable. ROC-AUC is threshold-free either way.

**Deciding whether fine-tuning helped:** look at *ROC-AUC unseen* and *FPR*
in the summary, and at the per-generator table for test-only generators. A gain
only on seen generators means memorisation, not generalisation.

### External test on a labelled folder

`download_internet_testset` builds a labelled test set from public datasets.
The default preset, `artifact-style`, takes new images from ArtiFact's real
sources (COCO, ImageNet, FFHQ, CelebA-HQ, AFHQ, LSUN) and generators (SD 1.5,
StyleGAN2, BigGAN, plus the held-out GLIDE and VQ-Diffusion), prepares them as
200×200 JPEG like ArtiFact, and drops any near-duplicate of an image in the
training manifest. `--preset modern` instead downloads FLUX, DALL·E 3,
Midjourney and SD3 images and full-size Unsplash photos.

`evaluate_folder` scores the set through the same `Predictor` as the
command-line tool, in both multi-crop and single-crop mode:

```bash
python -m ai_image_detector.scripts.download_internet_testset --out ../runs/2026-12-04_artifact-style-test
python -m ai_image_detector.evaluation.evaluate_folder \
    --manifest ../runs/2026-12-04_artifact-style-test/manifest.csv \
    --models model=../models/univfd_finetuned.pt official \
    --output-dir ../runs/2026-12-04_artifact-style-test/evaluation
```

The manifest needs `path` (relative to the CSV) and `label` (0 real, 1 AI);
`generator`, `source` and `seen_in_training` (yes/no) are optional. Thresholds
are never fitted on this data. The report gives overall, per-generator,
seen-vs-unseen, calibration and confidence-level metrics with 95% bootstrap
intervals, and writes `predictions.csv`, `report.md`, `report.json` and
`figures/`. Add `--from-predictions` to re-draw the report without scoring
again. The final v3 result is in
[`../../runs/2026-12-04_artifact-style-test/`](../../runs/2026-12-04_artifact-style-test/).

## 7. Inference

```bash
python -m ai_image_detector.inference.predict photo.jpg \
    --checkpoint ../models/univfd_finetuned.pt [--threshold 0.6] [--single-crop]
```

`../models/univfd_finetuned.pt` is the released v3 model. A model you train
yourself is written to `<output_dir>/checkpoints/univfd_finetuned.pt`.

```json
{
  "image": "photo.jpg",
  "prediction": "AI-generated",
  "ai_probability": 0.94,
  "real_probability": 0.06,
  "confidence": "high",
  "threshold": 0.4123,
  "calibrated": true,
  "model_version": "univfd-stage2-20261202-1a2b3c4d",
  "views": {"mode": "single_crop", "count": 1},
  "note": "Statistical estimate from a detector calibrated on its validation data. Not proof of origin; ..."
}
```

- **`ai_probability`** is the temperature-scaled probability. It is calibrated
  on validation data, so it is an estimate under that distribution, **not proof**.
- **`confidence`** is `high` when the predicted class has probability ≥ 0.90,
  and `medium` at ≥ 0.70. It is always `low` within 0.05 of the threshold.
- **Large images use multi-crop views.** One centre 224×224 square is only a
  few percent of a 1000+ px image. When the shorter side is at least 336 px,
  the image is scored on several views:
  - the whole image shrunk to 224 px;
  - up to 3×3 native-resolution tiles.

  The final logit is `0.5 × whole + 0.5 × mean(tiles)`. `views` reports each
  part, and when they point different ways (`views_agree: false`),
  `confidence` is forced to `low`. Treat that result as inconclusive.

  The calibration was fitted on single views of ~200 px images, so on large
  images the probability is a rougher estimate. Use `--single-crop` for the
  old behaviour (`inference.multi_crop` in the config).
- **Without `--checkpoint`**, the official UnivFD weights are used, uncalibrated, with threshold 0.5.

## 8. Hybrid pixel-forensic branch (experimental)

`models/hybrid_detector.py` adds an NPR branch (Tan et al., CVPR 2024). It is a
small CNN on `x − upsample(downsample(x))`, which targets generator up-sampling
artefacts. The fused logit is `univfd_logit + npr_logit` with the NPR output
**zero-initialised**, so training starts exactly at the UnivFD baseline.

Adopt it only if it wins on unseen generators:

```bash
python -m ai_image_detector.train --set model.type=hybrid --set output_dir=outputs/hybrid --stages 1,2
python -m ai_image_detector.evaluation.evaluate --fit-on-validation \
    --models finetuned=outputs/univfd/checkpoints/univfd_finetuned.pt \
             hybrid=outputs/hybrid/checkpoints/univfd_finetuned.pt
```

Both runs reuse the same manifest, so their test sets are identical. NPR-style
features are known to be fragile under JPEG, so check the robustness table as
well as clean AUC.

## 9. Kaggle / Colab quick start

**Kaggle (recommended for ArtiFact, which is hosted there):** import
[notebooks/train_kaggle.ipynb](notebooks/train_kaggle.ipynb) (*File → Import
Notebook*), add the `awsaf49/artifact-dataset` input, choose GPU T4 and turn
Internet on, then *Save Version → Save & Run All*. The notebook finds the
dataset by itself.

The same steps by hand:

```bash
# Kaggle: add the "awsaf49/artifact-dataset" input, enable GPU (T4/P100), internet ON
!git clone <this repo> && cd ForensicFusion/versions/v3-univfd-finetune/code
!pip install -q -r ai_image_detector/requirements.txt
!python -m ai_image_detector.scripts.download_weights
!python -m ai_image_detector.scripts.prepare_dataset --set output_dir=/kaggle/working/univfd \
      --set data.manifest=/kaggle/working/univfd/data/manifest.csv
!python -m ai_image_detector.train --set output_dir=/kaggle/working/univfd \
      --set data.manifest=/kaggle/working/univfd/data/manifest.csv
!python -m ai_image_detector.evaluation.evaluate --fit-on-validation --set output_dir=/kaggle/working/univfd \
      --set data.manifest=/kaggle/working/univfd/data/manifest.csv \
      --models official finetuned=/kaggle/working/univfd/checkpoints/univfd_finetuned.pt
```

Kaggle stops sessions after 12 h. The notebook passes
`training.time_budget_hours` so training stops before an epoch that would not
fit and the final model is still calibrated and saved. Attaching an earlier
version's output as an input makes it resume that run.

**Colab:** the full ArtiFact dataset does not fit on Colab, so the data comes
from Kaggle:

1. Run [notebooks/export_artifact_subset_kaggle.ipynb](notebooks/export_artifact_subset_kaggle.ipynb)
   once on Kaggle (CPU). `scripts/export_artifact_subset.py` packs at most
   5,000 original images per source and class into `artifact_subset.zip`
   (kept under 18 GB) in that notebook's Output.
2. Put your Kaggle API token at `MyDrive/ForensicFusion/kaggle.json` and set
   `KAGGLE_SUBSET_NOTEBOOK` in cell 3 of
   [notebooks/train_colab.ipynb](notebooks/train_colab.ipynb).
3. *Runtime → Run all*. Each session downloads the zip (`kaggle kernels
   output`) and extracts it to local disk, because reading many small files
   from Drive is very slow. The manifest, checkpoints (after every epoch) and
   logs stay on Drive (`configs/config_colab.yaml`), and training runs with
   `--resume`. After a disconnect, *Run all* again continues from the last
   completed epoch.

`DATA_MODE = 'zip'` or `'folder'` uses an ArtiFact copy on Drive instead.

## 10. Reproducibility

- **Fixed inputs:** one seed (`seed: 42`) drives sampling, splitting, augmentation-view seeds and loader order.
- **Frozen dataset:** the manifest is the single source of truth. Rebuilding it requires `--force`.
- **Traceable model:** checkpoints embed the full config, stage, metrics, calibration and a content-hash version string.
- **Not bit-exact:** GPU kernels (AMP, cuDNN) are not fully deterministic, so expect tiny run-to-run differences.

## 11. Limitations

- **The model's domain is its training data.** On new ArtiFact-style images
  it reached 88.5% accuracy (ROC-AUC 0.972). On current generators at full
  size (FLUX, DALL·E 3, Midjourney, SD3 vs Unsplash photos) it reached only
  63.5% (ROC-AUC 0.654); FLUX was at chance level.
- No detector reliably flags every generator. New generators, heavy editing,
  inpainting of small regions, screenshots and strong re-compression all reduce
  accuracy. The robustness table shows where.
- Biases in training data, such as format, resolution or content differences
  between classes, become shortcuts. `dataset_stats` reports format and
  resolution by class, so check it.
- Calibration holds for data resembling the validation split. On a new domain,
  re-fit the calibration with `evaluate --fit-on-validation` on representative data.
