# Stage 2 report · v2 clean rebuild

Part of [the ForensicFusion journey](../JOURNEY.md). Previous stage:
[v1](../v1-multi-expert-fusion/RETROSPECTIVE.md) · Next stage:
[v3](../v3-univfd-finetune/RETROSPECTIVE.md).

## Goal of this stage

Answer the lessons of Stage 1: get **numbers we can trust** and **runs short
enough to iterate on**, with a simpler model and clean data.

## What we built

| Stage 1 lesson | Stage 2 answer |
|---|---|
| Duplicates could cross splits | Byte-hash (BLAKE2b) de-duplication of a 1.2× candidate pool before splitting; hashes seen with both labels dropped |
| Imbalanced classes and sources | Exactly 50/50 real and AI (200k / 57k / 29k), equal quotas per generator |
| Splits not reproducible or checked | Exact integer allocation per source from a seed; a manifest validated on every load |
| JPEG robustness configured but not trained | JPEG (quality 60–100) and blur augmentation implemented |
| Test set not protected | `evaluate.py` runs once on the untouched test split; threshold chosen on validation |
| Four experts too slow | One backbone (ConvNeXt-Tiny) plus a fixed bank of 3 high-pass filters, inside one network |
| One 3,469-line script | A package (`config`, `data`, `model`, `engine`, `metrics`), CLI scripts and 6 unit tests |

## What we learned

Before committing GPU time to long runs, we reviewed whether a v2 result
would answer the project's question. Two findings said it would not:

1. **Unseen generators were still not measurable.** The manifest validator
   *requires* every generator to appear in train, validation and test:

   ```python
   if missing_coverage:
       raise ValueError(f"Fake generators missing from one or more splits: {missing_coverage}")
   ```

   A good v2 score would again show only that the model recognises
   generators it has trained on.
2. **The starting features work against generalisation.** Published work
   (Ojha et al., *Towards Universal Fake Image Detectors*, CVPR 2023) shows
   that detectors trained end to end on ImageNet backbones learn their
   training generators' fingerprints and drop sharply on new ones, while a
   linear head on frozen **CLIP ViT-L/14** features generalises much better.
   v2 would have had to learn generalisable features from 200k images alone.

Smaller points also remained: the auxiliary source head (weight 0.10) still
rewarded memorising generators, byte hashing misses re-encoded copies, and
there was no calibration or single-image prediction tool.

No v2 training results were committed: the pivot happened before long runs.

## Decision

Change direction rather than train v2:

1. **Evaluation first.** Hold whole generators out of training, and report
   seen and unseen generators separately.
2. **Start from a detector built to generalise.** Fine-tune **UnivFD** (CLIP
   ViT-L/14 + linear head), a published detector with official weights.

→ [Stage 3](../v3-univfd-finetune/RETROSPECTIVE.md), decisions
[D-04 to D-07](../DECISIONS.md)

## What carried forward

| From v2 | Became, in v3 |
|---|---|
| Manifest as the single source of truth, validated on load | v3's manifest, plus a leakage check |
| De-duplication before splitting | Extended to near-duplicates (perceptual hash) |
| Balancing across generators | Loss weights per class and source, keeping all data |
| Threshold on validation, test used once | Calibrated threshold for a 5% false-positive target |
| JPEG and blur augmentation | Kept, plus a robustness test suite |
| Package, CLI and unit tests | The `ai_image_detector` package with 24 tests |
