# Stage 3 · v3 UnivFD fine-tuning (final)

| | |
|---|---|
| **Period** | 2 – 4 Dec 2026 (`a87f617` onwards) |
| **Author** | shaheerzafarr |
| **Stage** | 3 of 3 in [the journey](../JOURNEY.md): **the final version**. Development closed on 4 Dec 2026 after the final evaluation |
| **Code** | [`code/ai_image_detector/`](code/ai_image_detector/). The full technical manual is its [README](code/ai_image_detector/README.md) |
| **Released model** | [`models/univfd_finetuned.pt`](models/MODEL_CARD.md): `univfd-stage2-20261203-fa94fc89` |
| **Headline result** | ArtiFact test ROC-AUC **0.949**; on generators **unseen in training: 0.946** (official UnivFD: 0.819) |
| **Final test** | 200 new ArtiFact-style images from the internet (none in the training manifest): accuracy **88.5%**, ROC-AUC **0.972**, false positives **2%**. See [Final evaluation](#final-evaluation) |

## In the journey

| | |
|---|---|
| **Starting point** | [Stage 1](../v1-multi-expert-fusion/) and [Stage 2](../v2-convnext-residual/) built clean data handling and cloud training, but could not yet measure performance on unseen generators |
| **Question** | Can a published generalising detector be adapted to do better on generators it has never seen? |
| **Outcome** | ROC-AUC 0.946 on 11 unseen generators (official UnivFD 0.819); confirmed on 200 new internet images (accuracy 88.5%, ROC-AUC 0.972) |
| **Next** | The [stage report](RETROSPECTIVE.md#future-work) lists the data needed to extend the model to current generators |

## Folder contents

```
v3-univfd-finetune/
├── README.md                 this page
├── CHANGELOG.md              v3.0 → v3.5, with the reason for every change
├── RESULTS.md                full evaluation: ArtiFact test, final internet test, modern generators
├── RETROSPECTIVE.md          stage report: what we built, learned, and future work
├── code/                     working directory for every command
│   └── ai_image_detector/    the package: configs, models, training, evaluation,
│                             inference, scripts, notebooks, tests
├── models/
│   ├── MODEL_CARD.md         checksum, metrics, intended use, limitations
│   └── univfd_finetuned.pt   the released model (local only, not in Git)
├── runs/
│   ├── 2026-12-03_colab-t4/  the run that produced the model: logs, data split,
│   │                         evaluation report, per-image predictions
│   ├── 2026-12-04_artifact-style-test/    final test: 200 ArtiFact-style internet
│   │                         images, manifest, report, figures, predictions
│   └── 2026-12-04_modern-generators-test/ supplementary: FLUX, DALL·E 3,
│                             Midjourney, SD3 vs full-size photos
└── examples/                 images tried by hand, with recorded results
```

## Quick start

```bash
cd versions/v3-univfd-finetune/code
pip install -r ai_image_detector/requirements.txt
python -m ai_image_detector.inference.predict photo.jpg --checkpoint ../models/univfd_finetuned.pt
python -m pytest ai_image_detector/tests -q          # 24 tests, CPU only, about 20 s
```

To train again, use the notebooks in
[`code/ai_image_detector/notebooks/`](code/ai_image_detector/notebooks/):

- **Colab:** [`train_colab.ipynb`](code/ai_image_detector/notebooks/train_colab.ipynb),
  with data from [`export_artifact_subset_kaggle.ipynb`](code/ai_image_detector/notebooks/export_artifact_subset_kaggle.ipynb).
  Checkpoints are saved to Google Drive after every epoch.
- **Kaggle:** [`train_kaggle.ipynb`](code/ai_image_detector/notebooks/train_kaggle.ipynb),
  with a time budget so a run always ends with a saved model.

## Idea

Instead of training a detector from ImageNet features, start from
**UnivFD** (Ojha, Li & Lee, CVPR 2023). It is a linear head on frozen OpenAI
CLIP ViT-L/14 image embeddings, a published detector designed to generalise
to generators it was never trained on. v3 fine-tunes it on ArtiFact and
evaluates it **on generators held out of training**.

## Architecture

```mermaid
flowchart LR
    IMG[Image] --> PRE["Upscale if < 224 px<br/>CenterCrop 224 · CLIP normalisation<br/>(large images: multi-crop)"]
    PRE --> CLIP["CLIP ViT-L/14 vision encoder<br/>24 blocks: 22 frozen, last 2 fine-tuned"]
    CLIP --> EMB["768-d image embedding"]
    EMB --> FC["Linear(768, 1)<br/>initialised from official fc_weights.pth"]
    FC --> CAL["Temperature scaling (T = 4.84)<br/>threshold 0.483 (5% FPR target)"]
    CAL --> OUT["JSON: prediction, probabilities,<br/>confidence, model version"]
```

The architecture is the official UnivFD unchanged: Hugging Face
`openai/clip-vit-large-patch14`, which uses QuickGELU and the same 768-d
projection, and the official head loaded strictly with a SHA-256 check. An
optional pixel-level NPR branch (zero-initialised) exists, but is not used by
the released model.

## Pipeline

| Step | What it does |
|---|---|
| **Data preparation** | Collect ArtiFact; drop corrupt and too-small images; exact (SHA-256) and near-duplicate (64-bit dHash, Hamming distance ≤ 3) grouping; cap at 5,000 per source and class |
| **Split** | Held-out generators: 3 generators are validation-only, 13 sources are test-only, the rest go 80/10/10. Near-duplicate groups never cross splits, and a leakage check stops the pipeline if one does |
| **Stage 1** | Head only, on cached CLIP features (2 augmented views): 17 epochs, best validation ROC-AUC 0.848 |
| **Stage 2** | Last 2 CLIP blocks + head; layer-wise learning-rate decay 0.8; AMP; class × source-balanced BCE: 5 epochs, best 0.916 (epoch 3, selected) |
| **Calibration** | Temperature scaling and a threshold for a 5% false-positive rate on validation |
| **Evaluation** | Per generator (seen and unseen), false positives per real source, robustness (JPEG, resize, blur, noise, resolution), and calibration. Final check on 200 new ArtiFact-style images from the internet (`evaluation/evaluate_folder.py`) |
| **Inference** | JSON output. Large images are scored on 10 views, and disagreement between views lowers the confidence |

## The training run behind the released model

| | |
|---|---|
| Data | 71,641 train images (31,510 real / 40,131 AI) · 23,789 validation · 20,003 test (stratified sample of the test split) |
| Hardware | Google Colab T4, fp16 mixed precision |
| Time | 2 h 33 min in total: stage 1 34 min (CLIP feature extraction included), stage 2 about **23 min per epoch** × 5, calibration 5 min. Evaluation took a further 30 min |
| Records | [`runs/2026-12-03_colab-t4/`](runs/2026-12-03_colab-t4/) |
| Result | [RESULTS.md](RESULTS.md) |

## Final evaluation

The released model was tested on new images, with no threshold or setting
tuned on them.

| Test set | Images | Accuracy | ROC-AUC | Recall | FPR |
|---|---|---|---|---|---|
| ArtiFact held-out test split | 20,003 | 86.6% | 0.949 | 85.9% | 9.1% |
| **Final test: ArtiFact-style images from the internet** | 200 | **88.5%** (95% CI 84.0–92.5%) | **0.972** | **79.0%** | **2.0%** |
| Supplementary: modern generators (FLUX, DALL·E 3, Midjourney, SD3), full-size | 200 | 63.5% | 0.654 | 42.0% | 15.0% |

**The final test** uses 100 real images (COCO, ImageNet, FFHQ, CelebA-HQ,
AFHQ, LSUN) and 100 AI images (Stable Diffusion 1.5, StyleGAN2, BigGAN, and
the unseen GLIDE and VQ-Diffusion), downloaded from public datasets and
prepared like the training data (200×200 JPEG). A dHash check against all
166,301 images of the v3 data manifest guarantees that none of them was used
in training. Per generator (recall): BigGAN 100%, VQ-Diffusion 95%,
StyleGAN2 90%, SD 1.5 65%, GLIDE 45%; 98% of real images kept as real.
Official UnivFD reaches only 62.5% accuracy on the same images.

**Conclusion.** v3 meets its design goal: on images of the kind it was
trained for it is accurate (88.5%), rarely flags real photos (2%), and
generalises to generators it never saw (ROC-AUC 0.971 on GLIDE and
VQ-Diffusion vs 0.972 on seen generators). Its `high` and `medium` verdicts
were correct 100% and 97% of the time. Its scope is the training domain:
current generators at full resolution (the supplementary test) are outside
it and are not detected reliably. The [stage report](RETROSPECTIVE.md)
lists the data needed to extend it.

Full tables: [RESULTS.md](RESULTS.md#final-test-200-artifact-style-images-from-the-internet).
Run records and how to reproduce:
[`runs/2026-12-04_artifact-style-test/`](runs/2026-12-04_artifact-style-test/).

![AI probability by class on the final test](runs/2026-12-04_artifact-style-test/evaluation/figures/probability_histogram.png)
