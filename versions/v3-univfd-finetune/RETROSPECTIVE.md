# v3 retrospective (final)

v3 is the final version of ForensicFusion. Development closed on 4 Dec 2026,
after the model was tested on 200 new images downloaded from the internet. This
page records what worked, what the final test showed, and what a future
version should do.

## What worked

- **Evaluating on held-out generators first.** For the first time, the
  project can show that the detector works on generators it never trained on:
  ROC-AUC 0.946 on 11 unseen generators.
- **Starting from UnivFD.** Fine-tuning a detector built for generalisation
  beat its own published weights by +0.127 ROC-AUC on unseen generators, after
  2.5 hours on one free T4.
- **Staged fine-tuning.** The head alone reached 0.848 (validation); the last
  2 CLIP blocks added +0.068. Training settled within 5 epochs, so more
  compute would add little on this data.
- **Calibrated, versioned output.** Every prediction states its threshold,
  model version and a "not proof" disclaimer. The threshold is set for a
  false-positive target, not an arbitrary 0.5.
- **Runs that survive interruption.** Time budget, checkpoints after every
  epoch on Drive, and resume. A disconnect now costs at most one epoch.

## What the final test showed

The released model was tested on 200 new images downloaded from the internet,
of the same kind as its training data: real photos from COCO, ImageNet, FFHQ,
CelebA-HQ, AFHQ and LSUN, and AI images from Stable Diffusion 1.5,
StyleGAN2, BigGAN and the never-seen GLIDE and VQ-Diffusion, all as 200×200
JPEG and none in the training manifest
([run](runs/2026-12-04_artifact-style-test/),
[results](RESULTS.md#final-test-200-artifact-style-images-from-the-internet)):

| | ArtiFact held-out test | Final test (internet, ArtiFact-style) |
|---|---|---|
| Accuracy | 86.6% | **88.5%** (95% CI 84.0–92.5%) |
| ROC-AUC | 0.949 | **0.972** |
| ROC-AUC, generators unseen in training | 0.946 | **0.971** |
| Recall | 85.9% | **79.0%** |
| FPR | 9.1% | **2.0%** |

- **The result holds on new images.** Fresh downloads from the same domain
  scored as well as the ArtiFact test split, so the 0.949 was not an
  artefact of the split.
- **Generalisation to unseen generators is real.** GLIDE and VQ-Diffusion,
  never seen in training, are ranked as well as the seen generators (ROC-AUC
  0.971 vs 0.972).
- **Fine-tuning was what made it work.** Official UnivFD reached 62.5%
  accuracy on the same images; it caught 1 of 20 StyleGAN2 faces.
- **Confidence labels are meaningful.** `high` verdicts were 100% correct and
  `medium` 97.2%; errors fall in `low`.
- **Remaining weak spots:** GLIDE (45% recall) and Stable Diffusion 1.5 (65%)
  sit just below the threshold. The probabilities are under-confident (ECE
  0.194).

**Outside the training domain**, a supplementary test with FLUX, DALL·E 3,
Midjourney, SD3 and full-size Unsplash photos
([run](runs/2026-12-04_modern-generators-test/)) gave 63.5% accuracy and
ROC-AUC 0.654. This confirms that the model's scope is its training domain;
current generators need new training data.

## Problems found during v3

| Problem | How it showed up | Status |
|---|---|---|
| T4 ran emulated bf16 | ~12 images/s; the first Kaggle run killed at 12 h | Fixed in v3.4 (6.5× faster) |
| Runs could end without a model | Kaggle killed the run mid-epoch, losing all output | Fixed in v3.2 (time budget, resume) |
| The full ArtiFact dataset does not fit in Colab | No local copy left | Fixed in v3.3 (2.2 GB export from Kaggle) |
| Recursive search over 2.5M files | The notebook seemed frozen | Fixed in v3.3 |
| transformers 5 hub kernels | Model failed to load on Windows | Fixed in v3.5 |
| Verdict depends on the centre crop | A 941×1672 image scored 0.13 to 0.72 depending on the crop | Mitigated in v3.5 (multi-crop with an agreement check) |
| **Training images are only ~200 px** | Real photos up-scaled to 1024 px are flagged 65% of the time. In the supplementary test, all 15 false positives were large photos downscaled 2.5–5× | **Open (main limitation)** |
| **No modern generators in training** | Supplementary test: recall 42%, ROC-AUC 0.654 on FLUX, DALL·E 3, Midjourney, SD3; FLUX at chance level | **Open** (outside the v3 domain) |
| FPR above target on unseen real sources | 9.1% on the ArtiFact test (2.0% on the final test, whose real sources were all seen), 15.0% on full-size Unsplash photos, against a 5% target | Open |
| GLIDE and SD 1.5 recall | 45% and 65% on the final test, although well ranked (ROC-AUC 0.95 / 0.92) | Open (a lower threshold or Platt calibration would help) |
| Probabilities only roughly calibrated | Test ECE 0.21; temperature-only scaling cannot correct the bias | Open (Platt scaling planned) |
| Inpainting is hard | LaMa 71% and MAT 75% recall | Open (partial edits are a different task) |

## Future work

The planned first step, an external test on new images, was done on
4 Dec 2026 (see above). What remains, in order of expected impact:

1. **Add high-resolution, modern training data**, for example OpenFake,
   Community Forensics, GenImage or Synthbuster, plus high-resolution real
   photos. Then fine-tune again from the v3 checkpoint, keeping the
   held-out-generator protocol.
2. **Platt calibration** (scale and bias) instead of temperature only, to
   fix the systematic lean that temperature scaling cannot correct.
3. **Train with multi-scale crops**, so training matches the multi-crop
   inference.
4. **Revisit the NPR pixel branch** (already implemented, off by default)
   once high-resolution data is available, keeping it only if it helps on the
   external test set.
5. **A larger, harder external test.** Extend the internet test with phone and
   social-media photos, photo-like AI images only (to remove the content
   difference between classes), GPT-Image and Gemini outputs, and the same
   processing for both classes. 100 images per class leave wide error bars.
