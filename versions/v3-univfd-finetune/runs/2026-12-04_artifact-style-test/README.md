# Run 2026-12-04 · ArtiFact-style internet test (final v3 evaluation)

The final test of the released v3 model
([`../../models/MODEL_CARD.md`](../../models/MODEL_CARD.md)) on **200 new
images downloaded from the internet** that are of the same kind as its training
data: the same real-photo collections and the same generation of generators
as ArtiFact, in the same 200×200 JPEG format. None of them is a near-duplicate
of any image in the v3 data manifest. Results are summarised in
[`../../RESULTS.md`](../../RESULTS.md#final-test-200-artifact-style-images-from-the-internet).

| | |
|---|---|
| **Model** | `univfd-stage2-20261203-fa94fc89` (SHA-256 `d972831a…21cd62`, checked before the run), compared with the official UnivFD weights |
| **Hardware** | Local Windows PC, CPU only (PyTorch 2.15 CPU, transformers 5.26) |
| **Time** | 11 min for 200 images × 2 models |
| **Thresholds** | Not fitted on this data. Fine-tuned model: its validation-calibrated 0.4829; official UnivFD: 0.5 |

## The images

| Class | ArtiFact name | Downloaded from (Hugging Face) | n | Original size | In v3 training? |
|---|---|---|---|---|---|
| Real | coco | `bitmind/MS-COCO` | 20 | ~640×480 | source yes, image no |
| Real | imagenet | `evanarlian/imagenet_1k_resized_256` | 20 | ~256 px | source yes, image no |
| Real | ffhq | `bitmind/ffhq-256` | 20 | 256×256 | source yes, image no |
| Real | celebahq | `bitmind/celeb-a-hq` | 15 | 1024×1024 | source yes, image no |
| Real | afhq | `bitmind/AFHQ` | 15 | 512×512 | source yes, image no |
| Real | lsun | `pcuenq/lsun-bedrooms` | 10 | ~341×256 | source yes, image no |
| AI | stable_diffusion | `TheKernel01/Tiny-GenImage` (SD 1.5) | 20 | 512×512 | generator yes |
| AI | stylegan2 | `javi22/this-person-does-not-exist-10k` | 20 | 1024×1024 | generator yes |
| AI | big_gan | `TheKernel01/Tiny-GenImage` | 20 | 128×128 | generator yes |
| AI | glide | `TheKernel01/Tiny-GenImage` | 20 | 256×256 | **generator no** (ArtiFact test-only) |
| AI | vq_diffusion | `TheKernel01/Tiny-GenImage` | 20 | 256×256 | **generator no** (ArtiFact test-only) |

How they were prepared, the same way for both classes:

1. **Random sampling** (seed 2026): random pages of each dataset, at most 4
   images per page of 100 rows, so the images are spread out.
2. **ArtiFact format:** centre square crop, resize to **200×200** (Lanczos),
   save as **JPEG quality 95**. ArtiFact images are all 200×200 JPEG. Its
   exact JPEG quality is not recorded, so 95 is an assumption.
3. **Leakage check:** the 64-bit dHash of each prepared image is compared with
   the dHash of all 166,301 images in the v3 data manifest (training,
   validation and test), using the same hash function and threshold
   (Hamming distance ≤ 3) as the v3 data split. **5 candidates were rejected**
   as near-duplicates (1 COCO, 2 FFHQ, 1 StyleGAN2, 1 VQ-Diffusion) and
   replaced. The closest accepted image is at distance 4, and the
   `nearest_artifact_distance` column of `manifest.csv` records it for every
   image.

All 200 images are 200×200 JPEG with unique SHA-256 hashes, so neither size
nor format separates the classes.

## Results (fine-tuned model)

At 200 px every image is scored on one centre view, so multi-crop and
single-crop inference give identical results.

| Accuracy | ROC-AUC | Precision | Recall | F1 | FPR |
|---|---|---|---|---|---|
| **88.5%** (95% CI 84.0–92.5%) | **0.972** (0.950–0.988) | 97.5% | 79.0% (71–87%) | 87.3% | 2.0% (0–5%) |

The full report, with both models, per-generator, seen-vs-unseen, calibration
and confidence breakdowns, is [`evaluation/report.md`](evaluation/report.md).

![AI probability by class](evaluation/figures/probability_histogram.png)

## Reproduce

From `versions/v3-univfd-finetune/code`:

```bash
# 1. download and prepare the images (a few minutes); files that exist are skipped
python -m ai_image_detector.scripts.download_internet_testset --out ../runs/2026-12-04_artifact-style-test

# 2. score them with both models (about 11 minutes on CPU)
python -m ai_image_detector.evaluation.evaluate_folder \
    --manifest ../runs/2026-12-04_artifact-style-test/manifest.csv \
    --models model=../models/univfd_finetuned.pt official \
    --output-dir ../runs/2026-12-04_artifact-style-test/evaluation
```

Add `--from-predictions` to step 2 to re-draw the report from
`predictions.csv` without scoring again. Dataset mirrors can change. Compare
each file's SHA-256 with `manifest.csv` to confirm you have the same images.

## Contents

| Path | What it is |
|---|---|
| `manifest.csv` | One row per image: path, label, ArtiFact source/generator name, seen in training, size before and after preparation, SHA-256, dHash, distance to the nearest ArtiFact image, URL and dataset row |
| `images/` | The prepared images (**local only, not in Git**: re-create them with step 1) |
| `evaluation/report.md`, `report.json` | Full evaluation report, with 95% bootstrap intervals |
| `evaluation/predictions.csv` | Per image and model: AI probability, verdict, confidence |
| `evaluation/figures/` | Probability histogram, ROC curves, share correct per group |
| `evaluation.log` | Console log of the scoring run |
