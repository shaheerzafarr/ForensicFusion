# v3 · UnivFD fine-tuning (current)

| | |
|---|---|
| **Period** | 2 Dec 2026 – present (`a87f617` onwards) |
| **Author** | shaheerzafarr |
| **Status** | **Current version** |
| **Code** | [`code/ai_image_detector/`](code/ai_image_detector/). The full technical manual is its [README](code/ai_image_detector/README.md) |
| **Released model** | [`models/univfd_finetuned.pt`](models/MODEL_CARD.md): `univfd-stage2-20261203-fa94fc89` |
| **Headline result** | Test ROC-AUC **0.949**; on generators **unseen in training: 0.946** (official UnivFD: 0.819) |

## Folder contents

```
v3-univfd-finetune/
├── README.md                 this page
├── CHANGELOG.md              v3.0 → v3.5, with the reason for every change
├── RESULTS.md                full evaluation on held-out generators
├── RETROSPECTIVE.md          what worked, open problems, roadmap to v4
├── code/                     working directory for every command
│   └── ai_image_detector/    the package: configs, models, training, evaluation,
│                             inference, scripts, notebooks, tests
├── models/
│   ├── MODEL_CARD.md         checksum, metrics, intended use, limitations
│   └── univfd_finetuned.pt   the released model (local only, not in Git)
├── runs/
│   └── 2026-12-03_colab-t4/  the run that produced the model: logs, data split,
│                             evaluation report, per-image predictions
└── examples/                 images tried by hand, with recorded results
```

## Quick start

```bash
cd versions/v3-univfd-finetune/code
pip install -r ai_image_detector/requirements.txt
python -m ai_image_detector.inference.predict photo.jpg --checkpoint ../models/univfd_finetuned.pt
python -m pytest ai_image_detector/tests -q          # 22 tests, CPU only, about 15 s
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
| **Evaluation** | Per generator (seen and unseen), false positives per real source, robustness (JPEG, resize, blur, noise, resolution), and calibration |
| **Inference** | JSON output. Large images are scored on 10 views, and disagreement between views lowers the confidence |

## The training run behind the released model

| | |
|---|---|
| Data | 71,641 train images (31,510 real / 40,131 AI) · 23,789 validation · 20,003 test (stratified sample of the test split) |
| Hardware | Google Colab T4, fp16 mixed precision |
| Time | 2 h 33 min in total: stage 1 34 min (CLIP feature extraction included), stage 2 about **23 min per epoch** × 5, calibration 5 min. Evaluation took a further 30 min |
| Records | [`runs/2026-12-03_colab-t4/`](runs/2026-12-03_colab-t4/) |
| Result | [RESULTS.md](RESULTS.md) |
