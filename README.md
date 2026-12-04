# ForensicFusion: AI-generated image detection

Final Year Project. ForensicFusion tells real photographs apart from
AI-generated images and reports a calibrated probability with every
prediction. It is designed and evaluated to work on images from generators it
has **never seen in training**.

| | |
|---|---|
| **Current version** | **v3: UnivFD fine-tuned** (CLIP ViT-L/14), in [`ai_image_detector/`](ai_image_detector/) |
| **Result** | Test ROC-AUC **0.949**; on 11 generators unseen in training **0.946** (official UnivFD: 0.819) |
| **Version history** | [`versions/`](versions/): three versions with code, changelogs and retrospectives |

## Quick start

```bash
pip install -r ai_image_detector/requirements.txt
python -m ai_image_detector.inference.predict photo.jpg \
    --checkpoint path/to/univfd_finetuned.pt
```

```json
{ "prediction": "AI-generated", "ai_probability": 0.94, "confidence": "high",
  "threshold": 0.483, "model_version": "univfd-stage2-20261203-fa94fc89", ... }
```

To train or evaluate, see the [`ai_image_detector` README](ai_image_detector/README.md).
The Colab and Kaggle notebooks are in
[`ai_image_detector/notebooks/`](ai_image_detector/notebooks/).

## How the project evolved

| Version | Approach | What it taught us |
|---|---|---|
| [v1](versions/v1-multi-expert-fusion/) · Aug–Sep 2026 | Four-expert fusion (DINOv2, ConvNeXt V2, high-pass, FFT) on all 2.5M ArtiFact images | Validation ROC-AUC 0.979 was inflated: every generator was also in training, with no duplicate control. It was too slow to iterate |
| [v2](versions/v2-convnext-residual/) · Sep 2026 | ConvNeXt-Tiny + fixed residual filters; balanced, de-duplicated, exact splits | Clean data and code, but the design still could not measure performance on unseen generators |
| [v3](versions/v3-univfd-finetune/) · Dec 2026 | Fine-tuned UnivFD; held-out generators, calibration, robustness tests | Generalises to unseen generators. Open issue: large and modern images |

The key decisions are in [`versions/DECISIONS.md`](versions/DECISIONS.md).

## Repository layout

```
ForensicFusion/
├── ai_image_detector/          v3: current code (package, configs, notebooks, tests)
├── versions/                   version history: v1, v2 (archived code) and v3 docs
│   ├── README.md               timeline and comparison
│   └── DECISIONS.md            decision log
└── README.md                   this page
```

Model weights (`model.pt` from v1, `univfd_finetuned.pt` from v3) and
datasets are not stored in Git.

## Data

[ArtiFact](https://www.kaggle.com/datasets/awsaf49/artifact-dataset)
(Rahman et al., 2023): 2.5M images from 33 sources, 8 real-photo collections
and 25 generators (GANs and diffusion models). See
[`ai_image_detector/datasets/README.md`](ai_image_detector/datasets/README.md)
for the sources and licences.

## Reference

U. Ojha, Y. Li, Y. J. Lee. *Towards Universal Fake Image Detectors that
Generalize Across Generative Models.* CVPR 2023
([code](https://github.com/Yuheng-Li/UniversalFakeDetect)).
