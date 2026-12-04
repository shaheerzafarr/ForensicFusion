# v3 · UnivFD fine-tuning (current)

| | |
|---|---|
| **Period** | 2 Dec 2026 – present (`a87f617` → `9a5b2ed`) |
| **Author** | shaheerzafarr |
| **Status** | **Current version** |
| **Code** | [`ai_image_detector/`](../../ai_image_detector/) at the repository root. It stays there so the Colab and Kaggle notebooks keep working; its [README](../../ai_image_detector/README.md) is the full technical manual |
| **Model** | `univfd-stage2-20261203-fa94fc89` (`univfd_finetuned.pt`, 104 MB, stored on Google Drive, not in Git) |
| **Headline result** | Test ROC-AUC **0.949**; on generators **unseen in training: 0.946** (official UnivFD: 0.819) |

## Idea

Instead of training a detector from ImageNet features, start from
**UnivFD** (Ojha, Li & Lee, CVPR 2023). It is a linear head on frozen OpenAI
CLIP ViT-L/14 image embeddings, a published detector designed to generalise
to generators it was never trained on. v3 fine-tunes it on ArtiFact and
evaluates it **on generators held out of training**.

## Architecture

```mermaid
flowchart LR
    IMG[Image] --> PRE["Upscale if < 224 px<br/>CenterCrop 224 · CLIP normalisation"]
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
| **Inference** | `python -m ai_image_detector.inference.predict img.jpg --checkpoint univfd_finetuned.pt`. Large images use multi-crop views |

## Training run that produced the current model

| | |
|---|---|
| Data | 71,641 train images (31,510 real / 40,131 AI) · 23,789 validation · 20,003 test (stratified sample of the test split) |
| Hardware | Google Colab T4, fp16 mixed precision |
| Time | 2 h 33 min in total: stage 1 34 min (CLIP feature extraction included), stage 2 about **23 min per epoch** × 5, calibration 5 min. Evaluation took a further 30 min |
| Result | See [RESULTS.md](RESULTS.md) |

## How to run

See the [`ai_image_detector` README](../../ai_image_detector/README.md). In
short:

- **Colab:** [`notebooks/train_colab.ipynb`](../../ai_image_detector/notebooks/train_colab.ipynb)
  with data from [`notebooks/export_artifact_subset_kaggle.ipynb`](../../ai_image_detector/notebooks/export_artifact_subset_kaggle.ipynb).
- **Kaggle:** [`notebooks/train_kaggle.ipynb`](../../ai_image_detector/notebooks/train_kaggle.ipynb).
- **Tests:** `pytest ai_image_detector/tests` (22 tests, including an
  end-to-end pipeline run on CPU with a tiny CLIP).

## Documents

- [CHANGELOG.md](CHANGELOG.md): v3.0 → v3.5.
- [RESULTS.md](RESULTS.md): the full evaluation report.
- [RETROSPECTIVE.md](RETROSPECTIVE.md): known limitations and the roadmap.
