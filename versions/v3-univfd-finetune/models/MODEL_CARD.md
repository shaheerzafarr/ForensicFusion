# Model card · `univfd-stage2-20261203-fa94fc89` (final v3 model)

| | |
|---|---|
| **File** | `univfd_finetuned.pt` (local only; deliberately kept out of Git, see the versions README) |
| **Size** | 103,945,400 bytes (99 MB) |
| **SHA-256** | `d972831a18957f3196290b1652160dfcab829f944d7667ec4b174153d321cd62` |
| **Master copy** | Google Drive: `MyDrive/ForensicFusion/univfd/checkpoints/univfd_finetuned.pt` |
| **Produced by** | [Run 2026-12-03, Colab T4](../runs/2026-12-03_colab-t4/) |
| **Checkpoint format** | `ai_image_detector/v1`: config, metrics, calibration and the fine-tuned tensors |

Check that a downloaded copy is intact:

```bash
certutil -hashfile univfd_finetuned.pt SHA256       # Windows
sha256sum univfd_finetuned.pt                       # Linux / macOS / Colab
```

## Model

- **Architecture:** UnivFD, an OpenAI CLIP ViT-L/14 image encoder
  (`openai/clip-vit-large-patch14`) followed by `Linear(768, 1)`. The output is
  one logit; 1 means AI-generated.
- **Fine-tuned parts:** the last 2 of 24 transformer blocks, the post
  layer-norm, the visual projection and the head (26.0M parameters).
- **What the file contains:** only the fine-tuned tensors, not the whole
  network. The frozen part of CLIP (about 1.7 GB) is downloaded from Hugging
  Face the first time the model is loaded, then cached.
- **Calibration:** temperature 4.842. The decision threshold is 0.4829,
  chosen for a 5% false-positive rate on the validation split.

## Use

From `versions/v3-univfd-finetune/code`:

```bash
python -m ai_image_detector.inference.predict photo.jpg --checkpoint ../models/univfd_finetuned.pt
```

```python
from ai_image_detector.utils.common import load_config
from ai_image_detector.inference.predict import Predictor

predictor = Predictor(load_config("ai_image_detector/configs/config.yaml"), "../models/univfd_finetuned.pt")
print(predictor.predict("photo.jpg"))
```

## Training data

ArtiFact: 71,641 training images (31,510 real / 40,131 AI) from 17 of the 33
source folders, with at most 5,000 per source and class. Selection used generator-separated
splits; the 13 test-only sources were never seen during training. All images
are about 200×200 px.

## Performance (ArtiFact held-out test split, 20,003 images)

| Metric | Value |
|---|---|
| ROC-AUC | 0.949 |
| ROC-AUC, 11 generators unseen in training | 0.946 |
| Accuracy / F1 | 86.6% / 91.7% |
| Recall (AI images caught) | 85.9% |
| False-positive rate (real photos flagged) | 9.1% |

## Final test: 200 ArtiFact-style images from the internet

100 real images (COCO, ImageNet, FFHQ, CelebA-HQ, AFHQ, LSUN) and 100 AI
images (Stable Diffusion 1.5, StyleGAN2, BigGAN, and the unseen GLIDE and
VQ-Diffusion), prepared like the training data (200×200 JPEG). None is a
near-duplicate of any image in the v3 data manifest. Calibrated threshold
0.483. Run:
[`../runs/2026-12-04_artifact-style-test/`](../runs/2026-12-04_artifact-style-test/).

| Metric | Value (95% CI) |
|---|---|
| Accuracy | **88.5%** (84.0–92.5%) |
| ROC-AUC | **0.972** (0.950–0.988) |
| Precision / F1 | 97.5% / 87.3% |
| Recall (AI images caught) | 79.0% (71–87%): BigGAN 100%, VQ-Diffusion 95%, StyleGAN2 90%, SD 1.5 65%, GLIDE 45% |
| ROC-AUC, generators unseen in training (GLIDE, VQ-Diffusion) | 0.971 |
| False-positive rate | **2.0%** (0–5%) |
| Correct when confidence is `high` / `medium` / `low` | 100% (20) / 97.2% (106) / 73.0% (74) |

**Outside the training domain** (supplementary test: FLUX, DALL·E 3,
Midjourney, SD3 and full-size Unsplash photos): accuracy 63.5%, ROC-AUC
0.654, recall 42%, false-positive rate 15%
([run](../runs/2026-12-04_modern-generators-test/)).

Per-generator, robustness and calibration tables for every test set are in
[`../RESULTS.md`](../RESULTS.md).

## Intended use and limitations

- **Use it as** a screening aid that gives a calibrated *estimate*. It is
  not proof of origin.
- **Domain:** it is reliable on images like its training data: ~200 px
  images from GAN and diffusion generators of 2017–2022, and real photos
  from datasets such as COCO, ImageNet and FFHQ (final test: 88.5% accuracy,
  2% false positives). Verdicts labelled `high` or `medium` confidence were
  correct 97–100% of the time there.
- **Large images:** results on photos and AI images larger than about
  1000 px are unreliable. The model was trained only on ~200 px images, and
  real photos up-scaled to 1024 px are flagged 65% of the time. Multi-crop
  inference reports when the views disagree.
- **Newer generators:** it has not seen Midjourney, DALL·E 3, FLUX, SD3 or
  GPT-Image outputs in training and does not detect them reliably (42%
  recall; FLUX at chance level). Treat a "Real" verdict on such an image as
  uninformative.
- **Weaker generators within the domain:** GLIDE (45% recall) and Stable
  Diffusion 1.5 (65%) are missed more often than GANs, although both still
  rank well (ROC-AUC 0.95 and 0.92).
- **Partial edits:** inpainting (LaMa, MAT) is detected less reliably,
  at 71–75% recall.
- **Not suitable for** automated decisions about people without human
  review.
