# ForensicFusion: AI-generated image detection

Final Year Project. ForensicFusion tells real photographs apart from
AI-generated images and reports a calibrated probability with every
prediction. It is designed and evaluated to work on images from generators it
has **never seen in training**.

| | |
|---|---|
| **Final version** | [**v3: UnivFD fine-tuned**](versions/v3-univfd-finetune/) (CLIP ViT-L/14) |
| **Released model** | `univfd-stage2-20261203-fa94fc89` ([model card](versions/v3-univfd-finetune/models/MODEL_CARD.md)) |
| **Result** | ArtiFact test ROC-AUC **0.949**; on 11 generators unseen in training **0.946** (official UnivFD: 0.819) |
| **Final test** | 200 new ArtiFact-style images from the internet: accuracy **88.5%**, ROC-AUC **0.972**, false positives **2%** ([results](versions/v3-univfd-finetune/RESULTS.md#final-test-200-artifact-style-images-from-the-internet)) |
| **The journey** | [**JOURNEY.md**](versions/JOURNEY.md): how the detector was developed in three stages, each answering the lessons of the last |

## Quick start

```bash
cd versions/v3-univfd-finetune/code
pip install -r ai_image_detector/requirements.txt
python -m ai_image_detector.inference.predict photo.jpg --checkpoint ../models/univfd_finetuned.pt
```

```json
{ "prediction": "AI-generated", "ai_probability": 0.94, "confidence": "high",
  "threshold": 0.483, "model_version": "univfd-stage2-20261203-fa94fc89", ... }
```

Training, evaluation and the Colab and Kaggle notebooks are described in the
[v3 README](versions/v3-univfd-finetune/README.md) and the
[package manual](versions/v3-univfd-finetune/code/ai_image_detector/README.md).

## Repository layout

```
ForensicFusion/
├── README.md                          this page
└── versions/
    ├── README.md                      stages, comparison, folder conventions
    ├── JOURNEY.md                     the development story, stage by stage
    ├── DECISIONS.md                   decision log (D-01 … D-11)
    ├── v1-multi-expert-fusion/        stage 1: code, model, changelog, stage report
    ├── v2-convnext-residual/          stage 2: code, changelog, stage report
    └── v3-univfd-finetune/            stage 3, final
        ├── code/ai_image_detector/    source, configs, notebooks, tests
        ├── models/                    released model + model card
        ├── runs/                      training run, evaluation report, final test
        └── *.md                       README, changelog, results, stage report
```

## How the project evolved

The detector was developed in three stages. Each one measured its result,
learned from it, and chose the next step. The full story is in
[JOURNEY.md](versions/JOURNEY.md).

| Stage | Approach | What we learned | What it led to |
|---|---|---|---|
| [1 · v1](versions/v1-multi-expert-fusion/) · Aug–Sep 2026 | Four-expert fusion (DINOv2, ConvNeXt V2, high-pass, FFT) on all 2.5M ArtiFact images; resumable cloud training | Validation ROC-AUC 0.979, but every generator was also in training, so it measured known generators; runs were too slow to iterate | Rebuild with trustworthy data handling |
| [2 · v2](versions/v2-convnext-residual/) · Sep 2026 | ConvNeXt-Tiny + fixed residual filters; balanced, de-duplicated, exact splits; tested package | Clean data and code, but unseen generators still could not be measured, and ImageNet features generalise poorly | Evaluate on held-out generators; start from UnivFD |
| [3 · v3](versions/v3-univfd-finetune/) · Dec 2026 | Fine-tuned UnivFD (CLIP); held-out generators, calibration, robustness tests | ROC-AUC 0.946 on unseen generators; confirmed on 200 new internet images (accuracy 88.5%, ROC-AUC 0.972) | **Final version**; next: modern, high-resolution data |

## Data

[ArtiFact](https://www.kaggle.com/datasets/awsaf49/artifact-dataset)
(Rahman et al., 2023): 2.5M images from 33 sources, 8 real-photo collections
and 25 generators (GANs and diffusion models). See the
[dataset notes](versions/v3-univfd-finetune/code/ai_image_detector/datasets/README.md)
for the sources and licences.

## Reference

U. Ojha, Y. Li, Y. J. Lee. *Towards Universal Fake Image Detectors that
Generalize Across Generative Models.* CVPR 2023
([code](https://github.com/Yuheng-Li/UniversalFakeDetect)).
