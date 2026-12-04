# Stage 3 report · v3 UnivFD fine-tuning (final)

Part of [the ForensicFusion journey](../JOURNEY.md). Previous stage:
[v2](../v2-convnext-residual/RETROSPECTIVE.md). This is the final stage:
development closed on 4 Dec 2026 after the final evaluation on 200 new
images.

## Goal of this stage

Answer the project's real question, which the earlier stages could not
measure: **does the detector work on generators it has never seen?** And
deliver a model that gives calibrated, usable answers.

## What we built

| Stage 1–2 lesson | Stage 3 answer |
|---|---|
| Scores never measured unseen generators | **Held-out generators:** 3 generators only in validation; 11 generators and 2 real sources only in test. Results reported separately for seen and unseen |
| Duplicates could leak (byte hash misses re-encoded copies) | Near-duplicate grouping with a 64-bit perceptual hash (Hamming ≤ 3); groups never cross splits, and a leakage check stops the pipeline if one does |
| ImageNet features learn generator fingerprints | Start from **UnivFD** (OpenAI CLIP ViT-L/14 + linear head), loaded from the official weights with a SHA-256 check |
| Training signals rewarded memorising generators | No generator-ID head; loss balanced by class and by source |
| Runs too slow to iterate | Staged fine-tuning: the head on **cached** CLIP features first, then only the last 2 of 24 blocks |
| No calibration or prediction tool | Temperature scaling, a threshold for a 5% false-positive rate, and a JSON prediction tool with confidence, model version and a disclaimer |

## Obstacles solved along the way

| Obstacle | How it showed up | Solution | Version |
|---|---|---|---|
| Runs could end without a model | The first Kaggle run was killed at the 12-hour limit mid-epoch | Time budget that stops before an epoch that would not fit; checkpoints every epoch; resume | v3.2 |
| The dataset did not fit in Colab | No local copy left | A 2.2 GB, 166,550-image export prepared once on Kaggle | v3.3 |
| Notebook appeared frozen | A recursive search walked 2.5M files | Shallow metadata search | v3.3 |
| Training ran at ~12 images/s | The T4 was **emulating** bf16 | fp16 on pre-Ampere GPUs: an epoch went from 1 h 53 min to 23 min (6.5×) | v3.4 |
| Model failed to load on Windows | transformers 5 "hub kernels" | Disabled for reproducible, offline inference | v3.5 |
| Verdict depended on the centre crop | A 941×1672 image scored 0.13–0.72 depending on the crop | Multi-crop inference with a view-agreement check | v3.5 |

## What we measured

**On the ArtiFact held-out test split** (20,003 images):

| | Official UnivFD | v3 fine-tuned |
|---|---|---|
| ROC-AUC | 0.820 | **0.949** |
| ROC-AUC, 11 unseen generators | 0.819 | **0.946** |
| Accuracy | 51.7% | **86.6%** |

**Final evaluation on 200 new internet images** of the training domain
(COCO, ImageNet, FFHQ, CelebA-HQ, AFHQ, LSUN vs SD 1.5, StyleGAN2, BigGAN,
GLIDE, VQ-Diffusion; 200×200 JPEG; none in the training manifest;
[run](runs/2026-12-04_artifact-style-test/),
[results](RESULTS.md#final-test-200-artifact-style-images-from-the-internet)):

| | Official UnivFD | v3 fine-tuned |
|---|---|---|
| Accuracy | 62.5% | **88.5%** (95% CI 84.0–92.5%) |
| ROC-AUC | 0.793 | **0.972** |
| ROC-AUC, unseen generators (GLIDE, VQ-Diffusion) | 0.863 | **0.971** |
| Recall | 26.0% | **79.0%** |
| Real photos wrongly flagged | 1% | 2% |

## What we learned

- **Measuring the right thing changed everything.** With held-out generators
  the project could, for the first time, show generalisation: 0.946 on
  unseen generators against 0.949 overall.
- **Building on published work paid off.** Fine-tuning UnivFD beat its own
  weights by +0.127 ROC-AUC on unseen generators after 2.5 hours on one free
  T4.
- **Small, staged steps were enough.** The head alone reached 0.848
  (validation); the last 2 CLIP blocks added +0.068. Training settled within
  5 epochs.
- **The result holds on new images.** Fresh downloads scored as well as the
  test split, and unseen generators were ranked as well as seen ones (0.971
  vs 0.972).
- **Calibration makes the output usable.** `high` verdicts were 100% correct
  and `medium` 97.2% on the final test; errors fall in `low`.
- **The domain has a boundary.** A supplementary test with current
  generators at full resolution (FLUX, DALL·E 3, Midjourney, SD3,
  [run](runs/2026-12-04_modern-generators-test/)) reached 63.5% accuracy.
  ArtiFact contains neither these generators nor large images, so this marks
  where the next stage must start.

## Remaining limitations

| Limitation | Evidence | Path forward |
|---|---|---|
| **Training images are ~200 px** | Real photos up-scaled to 1024 px are flagged 65% of the time; on full-size photos the false-positive rate was 15% | High-resolution training data; multi-scale training |
| **No current generators in training** | Supplementary test: 42% recall on FLUX, DALL·E 3, Midjourney, SD3 | Modern training data |
| GLIDE and SD 1.5 recall | 45% and 65% on the final test, although well ranked (ROC-AUC 0.95 / 0.92) | Platt calibration or a re-tuned threshold |
| Under-confident probabilities | ECE 0.211 (ArtiFact test), 0.194 (final test) | Platt scaling (scale and bias) |
| Inpainting (partial edits) | LaMa 71%, MAT 75% recall | A separate localisation task |

## Future work

The next stage would follow the same loop as the journey so far:

1. **Add high-resolution, modern training data**, for example OpenFake,
   Community Forensics, GenImage or Synthbuster, plus high-resolution real
   photos. Fine-tune again from the v3 checkpoint, keeping the
   held-out-generator protocol.
2. **Platt calibration** (scale and bias) instead of temperature only.
3. **Train with multi-scale crops**, so training matches multi-crop
   inference.
4. **Revisit the NPR pixel branch** (implemented, off by default) once
   high-resolution data is available, keeping it only if it helps.
5. **A larger external test**, adding phone and social-media photos and
   photo-like images from current generators, with more images per class
   for tighter error bars.
