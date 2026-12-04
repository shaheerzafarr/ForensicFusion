# v3 results (final)

Model `univfd-stage2-20261203-fa94fc89`. No threshold or model setting was
tuned on any test set.

| Test set | What it measures | Images | Accuracy | ROC-AUC | Recall | FPR |
|---|---|---|---|---|---|---|
| [ArtiFact held-out test](#artifact-held-out-test) | The held-out split of the training dataset: 11 generators and 2 real sources never seen in training | 20,003 | 86.6% | 0.949 | 85.9% | 9.1% |
| [**Final test: ArtiFact-style internet images**](#final-test-200-artifact-style-images-from-the-internet) | **200 new images downloaded from the internet**, of the same kind as the training data (same sources and generator era, 200×200 JPEG), none in the training manifest | 200 | **88.5%** | **0.972** | **79.0%** | **2.0%** |
| [Supplementary: modern generators](#supplementary-modern-generators-outside-the-training-domain) | FLUX, DALL·E 3, Midjourney, SD3 and full-size Unsplash photos: outside the training domain | 200 | 63.5% | 0.654 | 42.0% | 15.0% |

**Bottom line:** on images of the kind it was trained for, including
generators it never saw (GLIDE, VQ-Diffusion), v3 is accurate and reliable:
88.5% accuracy with 2% false positives on fresh internet images, in line
with the 0.949 ROC-AUC of the ArtiFact test. It does not extend to current
generators at full resolution, which were outside its training domain.

# ArtiFact held-out test

Source:
[`runs/2026-12-03_colab-t4/evaluation/report.md`](runs/2026-12-03_colab-t4/evaluation/report.md), from the Colab run of 3 Dec 2026.

## Test set

- **20,003 images** (2,872 real / 17,131 AI): a stratified sample of the
  held-out test split.
- **AI generators never seen in training (11):** cips,
  denoising_diffusion_gan, gansformer, glide, latent_diffusion, mat, palette,
  projected_gan, sfhq, stylegan3, vq_diffusion.
- **Real sources never seen in training (2):** landscape, metfaces.
- Every model's threshold was fitted on the validation split, never on test.

## Summary

| Model | ROC-AUC | ROC-AUC (unseen generators) | AP | Accuracy | Precision | Recall | F1 | FPR |
|---|---|---|---|---|---|---|---|---|
| Official UnivFD | 0.820 | 0.819 | 0.963 | 51.7% | 98.0% | 44.6% | 61.3% | 5.4% |
| **v3 fine-tuned** | **0.949** | **0.946** | **0.991** | **86.6%** | 98.3% | **85.9%** | **91.7%** | 9.1% |

FPR is the share of real photographs wrongly flagged as AI-generated.

| Confusion matrix | Real kept as real | Real flagged | AI missed | AI caught |
|---|---|---|---|---|
| Official UnivFD | 2,717 | 155 | 9,497 | 7,634 |
| v3 fine-tuned | 2,610 | 262 | 2,416 | 14,715 |

## Per AI generator

ROC-AUC against all real test images / recall at the calibrated threshold.

| Generator | Seen in training | Official UnivFD | v3 fine-tuned |
|---|---|---|---|
| cips | **no** | 0.764 / 25.4% | 0.986 / 96.2% |
| denoising_diffusion_gan | **no** | 0.887 / 49.2% | 0.970 / 90.9% |
| gansformer | **no** | 0.902 / 61.9% | 0.994 / 98.7% |
| glide | **no** | 0.831 / 51.5% | 0.910 / 77.2% |
| latent_diffusion | **no** | 0.788 / 39.2% | 0.930 / 79.9% |
| mat | **no** | 0.772 / 40.1% | 0.920 / 75.2% |
| palette | **no** | 0.835 / 39.9% | 0.951 / 84.1% |
| projected_gan | **no** | 0.896 / 59.0% | 0.960 / 89.4% |
| sfhq | **no** | 0.767 / 28.1% | 0.968 / 89.9% |
| stylegan3 | **no** | 0.688 / 24.2% | 0.854 / 66.3% |
| vq_diffusion | **no** | 0.881 / 56.9% | 0.961 / 87.5% |
| big_gan | yes | 0.924 / 75.6% | 0.996 / 98.8% |
| cycle_gan | yes | 0.930 / 75.2% | 0.995 / 99.3% |
| ddpm | yes | 0.881 / 51.9% | 0.995 / 96.3% |
| face_synthetics | yes | 0.426 / 3.4% | 0.999 / 100.0% |
| gau_gan | yes | 0.985 / 92.5% | 0.999 / 100.0% |
| lama | yes | 0.696 / 25.1% | 0.888 / 70.9% |
| pro_gan | yes | 0.993 / 96.6% | 0.998 / 99.3% |
| stable_diffusion | yes | 0.534 / 9.6% | 0.968 / 91.1% |
| star_gan | yes | 0.976 / 88.9% | 1.000 / 100.0% |
| stylegan2 | yes | 0.805 / 40.4% | 0.975 / 91.4% |
| taming_transformer | yes | 0.907 / 64.2% | 0.978 / 95.0% |

## False positives per real source

| Real source | Seen in training | Official UnivFD | v3 fine-tuned |
|---|---|---|---|
| afhq | yes | 3.5% | 0.0% |
| celebahq | yes | 12.0% | 7.4% |
| coco | yes | 5.5% | 5.5% |
| cycle_gan (real half) | yes | 4.9% | 3.1% |
| ffhq | yes | 5.4% | 1.8% |
| imagenet | yes | 5.4% | 3.4% |
| lsun | yes | 3.5% | 7.7% |
| pro_gan (real half) | yes | 4.6% | 11.9% |
| landscape | **no** | 6.2% | 12.1% |
| metfaces | **no** | 0.8% | 12.7% |

## Robustness

The same stratified subset is used for every model and perturbation. Cells
show ROC-AUC / recall / FPR.

| Perturbation | Official UnivFD | v3 fine-tuned |
|---|---|---|
| clean | 0.837 / 45.2% / 4.5% | 0.944 / 84.6% / 10.8% |
| JPEG q95 | 0.833 / 40.5% / 3.1% | 0.936 / 84.8% / 13.2% |
| JPEG q75 | 0.815 / 44.9% / 6.9% | 0.932 / 84.6% / 17.0% |
| JPEG q50 | 0.786 / 44.5% / 8.0% | 0.906 / 81.1% / 16.3% |
| resize ×0.75 | 0.817 / 44.5% / 6.9% | 0.924 / 86.0% / 16.7% |
| resize ×0.5 | 0.772 / 43.4% / 10.1% | 0.909 / 79.7% / 13.9% |
| blur σ=1 | 0.793 / 57.7% / 14.2% | 0.918 / 83.4% / 16.3% |
| blur σ=2 | 0.634 / 57.7% / 41.0% | 0.855 / 77.8% / 22.6% |
| noise σ=5 | 0.812 / 60.2% / 14.6% | 0.913 / 79.3% / 13.5% |
| noise σ=10 | 0.781 / 66.5% / 24.3% | 0.885 / 79.9% / 18.4% |
| shorter side → 256 px | 0.846 / 55.9% / 8.7% | 0.931 / 80.3% / 11.1% |
| shorter side → 512 px | 0.726 / 57.9% / 28.5% | 0.839 / 74.9% / 22.9% |
| shorter side → 1024 px | 0.593 / 77.3% / 65.3% | 0.663 / 84.2% / 65.3% |

## Calibration

| Model | Temperature | Threshold | ECE (test) | Brier (test) |
|---|---|---|---|---|
| Official UnivFD | 50.0 | 0.490 | 0.370 | 0.255 |
| v3 fine-tuned | 4.84 | 0.483 | 0.211 | 0.119 |

## Training curve (validation)

| Step | ROC-AUC | ROC-AUC (unseen) | FPR |
|---|---|---|---|
| Official UnivFD head | 0.760 | 0.738 | 1.0% |
| Stage 1, best (head only, epoch 12 of 17) | 0.848 | 0.814 | 7.7% |
| Stage 2, epoch 1 | 0.898 | 0.869 | 3.2% |
| Stage 2, epoch 2 | 0.913 | 0.887 | 2.7% |
| **Stage 2, epoch 3 (selected)** | **0.916** | **0.890** | 4.1% |
| Stage 2, epoch 4 | 0.916 | 0.891 | 3.0% |
| Stage 2, epoch 5 | 0.917 | 0.891 | 3.4% |

Epochs 4 and 5 did not beat epoch 3 by the required margin (0.001), so
epoch 3 was kept.

## Reading the ArtiFact numbers

- **Generalisation holds:** ROC-AUC on unseen generators (0.946) is almost
  the same as overall (0.949).
- **Weakest generators:** stylegan3 (66% recall), lama (71%, an inpainting
  tool), mat (75%, inpainting), glide (77%), latent_diffusion (80%).
- **The false-positive rate is above the 5% target** on test (9.1%), driven
  by real sources the model never saw (landscape, metfaces) and by the
  pro_gan real half.
- **Large images are the biggest risk.** Up-scaling test images to a
  1024 px shorter side makes both models flag 65% of real photos. All
  training data is about 200 px. See the [retrospective](RETROSPECTIVE.md).

# Final test: 200 ArtiFact-style images from the internet

Run [`runs/2026-12-04_artifact-style-test/`](runs/2026-12-04_artifact-style-test/),
4 Dec 2026. Full report:
[`evaluation/report.md`](runs/2026-12-04_artifact-style-test/evaluation/report.md).

## Test set

New images from the same real-photo collections and the same generators (or
generators of the same era) as ArtiFact, downloaded from public Hugging Face
datasets and prepared like ArtiFact images: centre square crop, 200×200,
JPEG quality 95, identically for both classes.

| Class | Source / generator | n | Generator in v3 training? |
|---|---|---|---|
| Real | COCO 20, ImageNet 20, FFHQ 20, CelebA-HQ 15, AFHQ 15, LSUN 10 | 100 | (all ArtiFact real sources) |
| AI | Stable Diffusion 1.5 | 20 | yes (ArtiFact's stable_diffusion) |
| AI | StyleGAN2 (thispersondoesnotexist.com) | 20 | yes |
| AI | BigGAN | 20 | yes |
| AI | GLIDE | 20 | **no**: ArtiFact test-only generator |
| AI | VQ-Diffusion | 20 | **no**: ArtiFact test-only generator |

**No leakage:** every image was compared (64-bit dHash, Hamming distance ≤ 3,
the same rule used to split ArtiFact) with all 166,301 images in the v3 data
manifest. 5 near-duplicates were rejected and replaced. The images come from
the same *collections* as training, but none is a training image.

## Summary

95% confidence intervals (stratified bootstrap, 2,000 resamples) in brackets.
At 200 px, multi-crop and single-crop inference are identical (one view).

| Model | Accuracy | ROC-AUC | AP | Precision | Recall | F1 | FPR |
|---|---|---|---|---|---|---|---|
| Official UnivFD | 62.5% [58.0–67.0] | 0.793 [0.730–0.850] | 0.813 | 96.3% | 26.0% [18–35] | 40.9% | 1.0% [0–3] |
| **v3 fine-tuned** | **88.5% [84.0–92.5]** | **0.972 [0.950–0.988]** | **0.976** | **97.5%** | **79.0% [71–87]** | **87.3%** | **2.0% [0–5]** |

| Confusion matrix (v3) | Predicted real | Predicted AI |
|---|---|---|
| **Real** (100) | 98 | 2 |
| **AI** (100) | 21 | 79 |

Fine-tuning raised accuracy by 26 points and recall from 26% to 79%, at a
similar false-positive rate (2% vs 1%). With a threshold chosen on this set
(for reference only), balanced accuracy would reach 92.5%; at a 5%
false-positive rate the model catches 87% of AI images.

![ROC curves](runs/2026-12-04_artifact-style-test/evaluation/figures/roc_curve.png)

## Per generator and per source

Recall at the calibrated threshold / ROC-AUC of that generator against all 100
real images.

| Generator | In training? | v3 fine-tuned | Official UnivFD |
|---|---|---|---|
| BigGAN | yes | **100% / 0.999** | 55% / 0.916 |
| VQ-Diffusion | **no** | **95% / 0.998** | 35% / 0.910 |
| StyleGAN2 | yes | **90% / 0.994** | 5% / 0.756 |
| Stable Diffusion 1.5 | yes | **65% / 0.924** | 15% / 0.565 |
| GLIDE | **no** | **45% / 0.946** | 20% / 0.817 |
| *All seen generators* | yes | 85.0% / 0.972 | 25.0% / 0.746 |
| *All unseen generators* | **no** | 70.0% / 0.971 | 27.5% / 0.863 |
| Real images kept as real | | **98%** | 99% |

The two false positives are one COCO and one ImageNet photo, both just above
the threshold (0.525 and 0.531). Mean AI probability on real images by
source: AFHQ 0.13, CelebA-HQ 0.20, LSUN 0.25, COCO 0.26, FFHQ 0.26,
ImageNet 0.27.

![Share correct per group](runs/2026-12-04_artifact-style-test/evaluation/figures/per_group_correct.png)

## Calibration and confidence

| Model | ECE | Brier | NLL | "high" confidence | "medium" | "low" |
|---|---|---|---|---|---|---|
| v3 fine-tuned | 0.194 | 0.105 | 0.363 | 20 images, **100%** correct | 106, **97.2%** correct | 74, 73.0% correct |
| Official UnivFD | 0.357 | 0.336 | 1.664 | 165, 64.8% correct | 18, 44.4% | 17, 58.8% |

![AI probability by class](runs/2026-12-04_artifact-style-test/evaluation/figures/probability_histogram.png)

## Reading the final-test numbers

- **The ArtiFact result holds on new images.** ROC-AUC 0.972 on fresh
  internet images, against 0.949 on the ArtiFact test split; false positives
  fell to 2% (9.1% on ArtiFact, where two real sources were unseen).
- **It generalises to unseen generators of the same era.** ROC-AUC on GLIDE
  and VQ-Diffusion together is 0.971, the same as on seen generators (0.972).
  Recall is lower on unseen generators (70% vs 85%), mainly because of GLIDE.
- **Misses are concentrated in two generators.** 18 of the 21 missed AI
  images are GLIDE (11) or Stable Diffusion 1.5 (7). Both still rank well
  (ROC-AUC 0.946 and 0.924), so their scores sit just under the threshold
  rather than among the real photos.
- **Confidence labels are trustworthy here.** All 20 `high` verdicts and
  97.2% of `medium` verdicts were correct; errors are concentrated in `low`.
  The probabilities are under-confident (real images average 0.23, AI
  images 0.67, ECE 0.194) and lean slightly towards "real" (mean 0.45 on a
  50/50 set). So the verdicts are right more often than the probabilities
  suggest, and the threshold is conservative: it protects real photos at
  some cost in recall.
- **Fine-tuning was essential.** Official UnivFD reached 62.5% accuracy and
  caught only 1 of 20 StyleGAN2 faces.

## Limits of this test

- **Small:** 100 images per class. Per-generator results (20 images each)
  are indicative only.
- **Same collections as training:** the real images come from the same
  datasets as ArtiFact's real images (but are different images), so this
  measures performance on the training *domain*, not on everyday photos.
- **Preparation assumed:** ArtiFact's JPEG quality is not documented; this
  set uses quality 95 for both classes.

# Supplementary: modern generators outside the training domain

Run [`runs/2026-12-04_modern-generators-test/`](runs/2026-12-04_modern-generators-test/):
100 full-size Unsplash photos and 25 images each from FLUX, DALL·E 3,
Midjourney and Stable Diffusion 3 (1024×1024), none of which resemble the
training data.

| Model | Accuracy | ROC-AUC | Recall | FPR |
|---|---|---|---|---|
| Official UnivFD | 51.5% | 0.640 | 3.0% | 0.0% |
| v3 fine-tuned | 63.5% [57.5–69.5] | 0.654 | 42.0% (FLUX 24%, Midjourney 40%, DALL·E 3 44%, SD3 60%) | 15.0% |

The model was not trained on these generators or on images of this size, and
it does not detect them reliably. Most of its verdicts on them are labelled
`low` confidence. Covering them requires new training data (see the
[retrospective](RETROSPECTIVE.md#future-work)).
