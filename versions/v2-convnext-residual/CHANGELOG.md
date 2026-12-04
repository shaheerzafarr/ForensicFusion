# v2 changelog

Stage 2 of [the journey](../JOURNEY.md). The commit-by-commit record; for
what this stage taught us, see the [stage report](RETROSPECTIVE.md).

## v2.0: Clean rebuild (17 Sep 2026)

| Commit | Author | Change |
|---|---|---|
| `841187c` | shaheerzafarr | **Rebuild of the training pipeline** (+1,533 / −4,809 lines). The 3,469-line `train.py`, four of v1's five configs and both notebooks were replaced by a `src/forensic_fusion` package (`config`, `data`, `model`, `engine`, `metrics`, `utils`), `prepare_data.py`, `train.py`, `evaluate.py`, `pyproject.toml` and unit tests |
| `a264200` | shaheerzafarr | Kaggle batch size 48 → 64 (**last v2 commit**) |

### What changed compared with v1

| Area | v1 | v2 |
|---|---|---|
| Model | DINOv2 + ConvNeXt V2 + 2 forensic CNNs + fusion transformer (52.8M parameters) | ConvNeXt-Tiny + fixed residual bank + MLP fusion |
| Inputs per image | 3 (RGB, high-pass, FFT) | 1 (residuals computed inside the network) |
| Data | All 2.5M images, imbalanced | 285,714 images, exactly 50/50, balanced per generator |
| Duplicates | Not handled | Byte-hash de-duplication before splitting |
| Split | Random, stratified | Exact integer allocation per source, validated on load |
| Test protocol | Not defined | Frozen checkpoint, test evaluated once |
| JPEG augmentation | Configured but never implemented | Implemented (quality 60–100) |
| Loss | Cross-entropy + 0.15 generator cross-entropy | BCE with label smoothing + 0.10 source cross-entropy |
| Model selection | Validation AUC | Validation PR-AUC; threshold by F1 |
| Code | One 3,469-line script | Package with tests |

## Moved in v3

When v3 began, the v2 files at the repository root were moved into
`versions/v2-convnext-residual/code/`. The v2 code itself is unchanged.
