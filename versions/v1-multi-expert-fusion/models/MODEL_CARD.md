# Model card · v1 ForensicFusion (`model.pt`)

| | |
|---|---|
| **File** | `model.pt` (local only: at 234 MB it is over GitHub's 100 MiB file limit) |
| **Size** | 234,316,619 bytes (223 MB) |
| **SHA-256** | `7af478c39fb04ea782cb7e5224bcc2351743f8d415b3cbea69d2e3e3b24a383f` |
| **Training state** | `epoch` 2, `step` 1,390, `global_step` 32,600 (planned: 20 epochs) |
| **Recorded score** | `best_auc` = 0.9789 (validation, ROC-AUC) |
| **Contents** | `model` (state dict, 522 tensors), `optimizer`, `scheduler`, `seed` 42 |

## Model

The four-expert fusion network described in [`../README.md`](../README.md):

- DINOv2-small and ConvNeXt V2-tiny backbones;
- high-pass and FFT CNNs;
- a fusion transformer;
- a 2-way real/AI head and a 33-way generator head.

52.8M parameters in total.

## How to read the 0.979

The validation split was random, so **every generator in validation was also
in training**, and duplicates were not removed. The score shows how well the
model recognises *known* generators. It does not show how well it detects new
ones. See [`../RETROSPECTIVE.md`](../RETROSPECTIVE.md).

The model was trained on all 33 ArtiFact sources. Its score on any ArtiFact
data, including v3's test split, is therefore optimistic. It can only be
compared fairly with v3 on external images.

## Use

v3 includes a loader that rebuilds this architecture and loads the file
strictly. From `versions/v3-univfd-finetune/code`:

```bash
python -m ai_image_detector.evaluation.evaluate --fit-on-validation \
    --models official finetuned=../models/univfd_finetuned.pt \
             legacy=../../v1-multi-expert-fusion/models/model.pt
```
