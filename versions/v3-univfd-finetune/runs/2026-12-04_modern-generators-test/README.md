# Run 2026-12-04 · Modern-generator check (supplementary)

A supplementary check, **outside the model's training domain**: 100 Unsplash
photographs (1,024 px on the longer side) and 25 images each from FLUX,
DALL·E 3, Midjourney and Stable Diffusion 3 (1024×1024). None of these
generators, and no images of this size, were in training. The model's final
evaluation is the [ArtiFact-style test](../2026-12-04_artifact-style-test/).
This run records how the model behaves outside its training domain.

| | |
|---|---|
| **Model** | `univfd-stage2-20261203-fa94fc89`, compared with the official UnivFD weights |
| **Sources** | AI: Hugging Face `Rapidata/700k_Human_Preference_Dataset_FLUX_SD3_MJ_DALLE3` (CDLA-Permissive-2.0), one image per prompt. Real: Unsplash via Lorem Picsum |
| **Hardware / time** | Local CPU, 68 min (multi-crop scores up to 10 views per image) |

## Result (fine-tuned model, default multi-crop inference)

| Accuracy | ROC-AUC | Recall | FPR |
|---|---|---|---|
| 63.5% (95% CI 57.5–69.5%) | 0.654 | 42.0% (SD3 60%, DALL·E 3 44%, Midjourney 40%, FLUX 24%) | 15.0% |

Official UnivFD: accuracy 51.5%, ROC-AUC 0.640. Full tables:
[`evaluation/report.md`](evaluation/report.md); summary in
[`../../RESULTS.md`](../../RESULTS.md#supplementary-modern-generators-outside-the-training-domain).

## Reproduce

From `versions/v3-univfd-finetune/code`:

```bash
python -m ai_image_detector.scripts.download_internet_testset --preset modern \
    --out ../runs/2026-12-04_modern-generators-test
python -m ai_image_detector.evaluation.evaluate_folder \
    --manifest ../runs/2026-12-04_modern-generators-test/manifest.csv \
    --models model=../models/univfd_finetuned.pt official \
    --output-dir ../runs/2026-12-04_modern-generators-test/evaluation
```

`manifest.csv` records every image's URL, credit (photographer or prompt) and
SHA-256; the images themselves are local only.
