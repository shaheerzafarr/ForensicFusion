# Model card · `univfd-stage2-20261203-fa94fc89`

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

## Performance (held-out test split, 20,003 images)

| Metric | Value |
|---|---|
| ROC-AUC | 0.949 |
| ROC-AUC, 11 generators unseen in training | 0.946 |
| Accuracy / F1 | 86.6% / 91.7% |
| Recall (AI images caught) | 85.9% |
| False-positive rate (real photos flagged) | 9.1% |

Per-generator, robustness and calibration tables are in
[`../RESULTS.md`](../RESULTS.md).

## Intended use and limitations

- **Use it as** a screening aid that gives a calibrated *estimate*. It is
  not proof of origin.
- **Large images:** results on photos and AI images larger than about
  1000 px are unreliable. The model was trained only on ~200 px images, and
  real photos up-scaled to 1024 px are flagged 65% of the time. Multi-crop
  inference reports when the views disagree.
- **Newer generators:** it has not seen Midjourney v6+, DALL·E 3, Flux or
  GPT-Image outputs.
- **Partial edits:** inpainting (LaMa, MAT) is detected less reliably,
  at 71–75% recall.
- **Not suitable for** automated decisions about people without human
  review.
