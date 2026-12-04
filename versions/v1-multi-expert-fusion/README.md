# Stage 1 · v1 multi-expert fusion detector

| | |
|---|---|
| **Period** | 16 Aug – 14 Sep 2026 (30 commits, `d61c90e` → `350643e`) |
| **Authors** | shaheerzafarr, sarimzafarr |
| **Stage** | 1 of 3 in [the journey](../JOURNEY.md). Completed; its findings led to [v2](../v2-convnext-residual/) |
| **Code** | [`code/`](code/), the repository as it was at commit `350643e` |
| **Trained weights** | [`models/model.pt`](models/MODEL_CARD.md) (local only, not in Git) |
| **Best recorded score** | Validation ROC-AUC **0.979**, on generators that were also in training. What this measured is analysed in the [stage report](RETROSPECTIVE.md) |

## In the journey

| | |
|---|---|
| **Starting point** | The project goal: detect AI-generated images, including from generators never seen in training |
| **Question** | Can combining content evidence and pixel evidence detect AI images? |
| **Outcome** | A trained 4-expert model (val ROC-AUC 0.979) and a resumable cloud-training workflow. Analysis showed the score measured known generators only |
| **Led to** | [Stage 2](../v2-convnext-residual/): make the numbers trustworthy and iteration fast |

## Idea

AI-generated images can be detected from two kinds of evidence:

- **Content:** strange semantics, textures or anatomy.
- **Pixels:** up-sampling grids, missing sensor noise, frequency-spectrum peaks.

v1 used both: two pretrained vision backbones for content and two small CNNs
for pixel evidence, fused by a transformer.

## Architecture

```mermaid
flowchart LR
    IMG[Image] --> RGB[RGB 224×224]
    IMG --> HP["High-pass residual<br/>|x − GaussianBlur(x)|"]
    IMG --> FFT["FFT log-magnitude<br/>spectrum"]
    RGB --> DINO["DINOv2-small<br/>(DINOv3 in v1.0)"] --> P1[Projection 256]
    RGB --> CNX["ConvNeXt V2-tiny"] --> P2[Projection 256]
    HP --> C1[Forensic CNN] --> T
    FFT --> C2[Forensic CNN] --> T
    P1 --> T["Fusion transformer<br/>CLS + 4 tokens, 2 layers, 4 heads"]
    P2 --> T
    T --> H1["Real / AI head<br/>(2-way softmax)"]
    T --> H2["Generator head<br/>(33 sources, auxiliary)"]
```

| Component | Detail |
|---|---|
| Semantic expert | `facebook/dinov2-small` (v1.0: `facebook/dinov3-vits16-pretrain-lvd1689m`) |
| Texture expert | `facebook/convnextv2-tiny-1k-224` |
| Forensic experts | A CNN on the high-pass residual and one on the FFT log-magnitude spectrum |
| Fusion | Learnable CLS token plus 4 expert tokens, a 2-layer pre-norm transformer encoder (d=256) |
| Heads | Real/AI classifier (Linear 256 → LayerNorm → GELU → Dropout 0.3 → Linear 2) and a generator classifier |
| Size | 52.8M parameters |

## Data

- **ArtiFact** (Kaggle `awsaf49/artifact-dataset`): **2,496,738 images**
  from 33 sources, 964,989 real and 1,531,749 AI-generated. Every image was
  used (`use_all_images: true`).
- **Split:** random, stratified by class × generator. Locally 90/5/5, on
  Kaggle 80/5/15.
- No duplicate removal (`duplicates_removed: 0` in
  [`code/data/dataset_report.json`](code/data/dataset_report.json)), and no
  class balancing.

## Training

| Setting | Value |
|---|---|
| Loss | Cross-entropy (real/AI) + 0.15 × cross-entropy (generator) |
| Optimiser | AdamW: heads 1e-4, backbones 1e-6, weight decay 0.01, gradient clipping 1.0 |
| Schedule | Backbones frozen for the first 2 epochs, then the last DINO block and the last ConvNeXt stage unfrozen. 20 epochs planned |
| Batch | Local: 1 × 8 accumulation steps. Colab / Kaggle T4: 64 × 2 |
| Augmentation | Random resized crop, horizontal flip, colour jitter. `jpeg_augmentation: true` is set in the configs but **never implemented** in `train.py` |
| Checkpointing | Every 100 steps, resumable at the exact batch |

## How to run (archived)

```bash
cd versions/v1-multi-expert-fusion/code
pip install -r requirements.txt
python train.py                           # local: config.yaml
# or open train_colab.ipynb / train_kaggle.ipynb (config_colab.yaml, config_kaggle.yaml)
```

The trained `model.pt` can still be evaluated against v3 on the same test set
using v3's loader, which rebuilds this architecture:

```bash
cd versions/v3-univfd-finetune/code
python -m ai_image_detector.evaluation.evaluate --fit-on-validation \
    --models official finetuned=../models/univfd_finetuned.pt \
             legacy=../../v1-multi-expert-fusion/models/model.pt
```

`model.pt` was trained on all 33 ArtiFact sources, so its score on ArtiFact
data is optimistic: it may have seen the test images during training.

## Folder contents

```
v1-multi-expert-fusion/
├── README.md            this page
├── CHANGELOG.md         v1.0 → v1.3, commit by commit
├── RETROSPECTIVE.md     stage report: lessons and the move to v2
├── code/                the repository as it was at commit 350643e
└── models/
    ├── MODEL_CARD.md    checksum, training state, how to read the 0.979
    └── model.pt         the trained v1 model (local only, not in Git)
```

## Documents

- [CHANGELOG.md](CHANGELOG.md): what changed in v1.0 → v1.3.
- [RETROSPECTIVE.md](RETROSPECTIVE.md): stage report: what we built, what we
  learned, and why the project moved to v2.
- [`code/README_original.md`](code/README_original.md): the README as written
  at the time.
