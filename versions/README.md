# Model versions

This folder records how the ForensicFusion AI-image detector developed. Each
version has its own folder with the code as it was, what was built, what went
wrong and why the project moved on.

| | Version | Period | Model | Status |
|---|---|---|---|---|
| [v1](v1-multi-expert-fusion/) | **Multi-expert fusion** | 16 Aug – 14 Sep 2026 | DINOv2 + ConvNeXt V2 + high-pass CNN + FFT CNN, fused by a transformer | Archived |
| [v2](v2-convnext-residual/) | **ConvNeXt + residual filters** | 17 Sep 2026 | ConvNeXt-Tiny + fixed high-pass residual bank | Archived |
| [v3](v3-univfd-finetune/) | **UnivFD fine-tuning** | 2 – 4 Dec 2026 | CLIP ViT-L/14 + linear head (UnivFD), last 2 blocks fine-tuned | **Final** |

## How the project evolved

```mermaid
flowchart LR
    V1["<b>v1 · Multi-expert fusion</b><br/>4 experts, 2.5M images<br/>stratified random split<br/>val ROC-AUC 0.979"]
    V2["<b>v2 · ConvNeXt + residual</b><br/>1 backbone + filters<br/>200k balanced, de-duplicated<br/>exact 70/20/10 split"]
    V3["<b>v3 · UnivFD fine-tuned</b><br/>CLIP ViT-L/14<br/>generators held out of training<br/>test ROC-AUC 0.949 (unseen 0.946)"]
    V1 -- "too slow to train, scores inflated<br/>by leakage and seen generators" --> V2
    V2 -- "still never tested on unseen generators,<br/>no calibration" --> V3
```

## What each version measured

The headline numbers are **not directly comparable**: each version used a
different evaluation design, and only v3 measures what matters in practice,
which is detecting images from generators the model never trained on.

| | v1 | v2 | v3 |
|---|---|---|---|
| Training data | All 2,496,738 ArtiFact images | 200,000 balanced (100k real / 100k AI) | 71,641 (capped at 5,000 per source and class) |
| Duplicate handling | None (`duplicates_removed: 0`) | Exact (byte-hash) duplicates removed | Exact and near-duplicates grouped, so they never straddle splits |
| Generators in test that training never saw | 0 of 25 | 0 of 25 | 11 of 22 AI generators in the test set, plus 2 real sources |
| Class balance | None (39% real / 61% AI) | Exact 50/50 | Loss weights per class and per source |
| Calibrated probabilities | No | No (F1 threshold only) | Yes (temperature scaling, threshold at a 5% false-positive target) |
| Best recorded score | Validation ROC-AUC **0.979** (seen generators, possible leakage) | Not recorded in the repository | Test ROC-AUC **0.949**, unseen generators **0.946** |
| Final test on new internet images | Not done | Not done | 200 ArtiFact-style images: accuracy **88.5%**, ROC-AUC **0.972**, FPR 2% |

## Read next

- [DECISIONS.md](DECISIONS.md): the key design decisions and why they were made.
- Each version's `README.md` (overview), `CHANGELOG.md` (commit history) and
  `RETROSPECTIVE.md` (problems found and why the project moved on).

## Folder layout

Every version folder follows the same layout:

| Item | Contents |
|---|---|
| `README.md` | Overview: idea, architecture, data, training, how to run |
| `CHANGELOG.md` | Every change, grouped into sub-versions, with commit hashes and reasons |
| `RETROSPECTIVE.md` | What worked, the problems found, and why the project moved on |
| `code/` | The version's complete source code |
| `models/` | Trained weights (local only, not in Git) and a `MODEL_CARD.md` |
| `runs/` | Records of the training runs: logs, data split, evaluation (v3) |
| `RESULTS.md` | Full evaluation tables (v3) |

```
versions/
├── README.md                          this page
├── DECISIONS.md                       decision log across versions
├── v1-multi-expert-fusion/
│   ├── README.md · CHANGELOG.md · RETROSPECTIVE.md
│   ├── code/                          snapshot of the repository at commit 350643e
│   └── models/                        model.pt (223 MB, local) + MODEL_CARD.md
├── v2-convnext-residual/
│   ├── README.md · CHANGELOG.md · RETROSPECTIVE.md
│   └── code/                          the v2 package (moved here with git mv)
└── v3-univfd-finetune/                ← final version
    ├── README.md · CHANGELOG.md · RESULTS.md · RETROSPECTIVE.md
    ├── code/ai_image_detector/        the package; run every command from code/
    ├── models/                        univfd_finetuned.pt (99 MB, local) + MODEL_CARD.md
    ├── runs/2026-12-03_colab-t4/      logs, frozen data split, evaluation report
    ├── runs/2026-12-04_artifact-style-test/   final test on 200 internet images
    ├── runs/2026-12-04_modern-generators-test/ supplementary: current generators
    └── examples/                      images tried by hand, with recorded results
```

v2 has no `models/` folder: no trained v2 weights were kept.

**Model weights are not in Git.**

- The v1 model (234 MB) is over GitHub's 100 MiB file limit.
- The v3 model (104 MB) is just under it, but in Git history every clone would
  download it, including each Colab and Kaggle session that clones this
  repository. Weights belong in a release or model store, not in the source
  tree.

Each model card records the file's SHA-256, so any copy can be checked. The v3 master copy is on Google Drive
(`MyDrive/ForensicFusion/univfd/checkpoints/`).

Archived code is kept exactly as it was committed. It is a record, not
maintained software. Paths inside it (for example `/kaggle/working/...` or
Google Drive folders) are the ones used at the time.
