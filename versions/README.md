# Model versions

This folder records how the ForensicFusion AI-image detector developed. Each
version has its own folder with the code as it was, what was built, what went
wrong and why the project moved on.

| | Version | Period | Model | Status |
|---|---|---|---|---|
| [v1](v1-multi-expert-fusion/) | **Multi-expert fusion** | 16 Aug – 14 Sep 2026 | DINOv2 + ConvNeXt V2 + high-pass CNN + FFT CNN, fused by a transformer | Archived |
| [v2](v2-convnext-residual/) | **ConvNeXt + residual filters** | 17 Sep 2026 | ConvNeXt-Tiny + fixed high-pass residual bank | Archived |
| [v3](v3-univfd-finetune/) | **UnivFD fine-tuning** | 2 Dec 2026 – present | CLIP ViT-L/14 + linear head (UnivFD), last 2 blocks fine-tuned | **Current**, code in [`ai_image_detector/`](../ai_image_detector/) |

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

## Read next

- [DECISIONS.md](DECISIONS.md): the key design decisions and why they were made.
- Each version's `README.md` (overview), `CHANGELOG.md` (commit history) and
  `RETROSPECTIVE.md` (problems found and why the project moved on).

## Folder layout

```
versions/
├── README.md                       this page
├── DECISIONS.md                    decision log across versions
├── v1-multi-expert-fusion/
│   ├── README.md                   architecture, data, training, how to run
│   ├── CHANGELOG.md                v1.0 → v1.3, commit by commit
│   ├── RETROSPECTIVE.md            problems found, why we moved to v2
│   └── code/                       snapshot of the repository at commit 350643e
├── v2-convnext-residual/
│   ├── README.md
│   ├── CHANGELOG.md
│   ├── RETROSPECTIVE.md            problems found, why we moved to v3
│   └── code/                       the v2 package (moved here from the repository root)
└── v3-univfd-finetune/
    ├── README.md                   overview; the code is ai_image_detector/
    ├── CHANGELOG.md                v3.0 → v3.5
    ├── RESULTS.md                  full evaluation on held-out generators
    └── RETROSPECTIVE.md            known limitations and the roadmap
```

Archived code is kept exactly as it was committed. It is a record, not
maintained software. Paths inside it (for example `/kaggle/working/...` or
Google Drive folders) are the ones used at the time.
