# v2 retrospective

## Summary

v2 fixed v1's data hygiene and code quality: balanced, de-duplicated, exactly
split and tested. However, it kept the evaluation design that hid v1's real
weakness. A good v2 score would still only show that the model recognises the
generators it was trained on. Before investing GPU time in long runs, the team
changed the approach. No v2 training results were committed.

## What worked (kept in v3)

- **A manifest as the single source of truth**, rebuilt only on purpose
  (`--force`) and validated on every load.
- **De-duplication before splitting.** v3 extends it to near-duplicates.
- **Balancing across generators.** v3 does this with loss weights per class
  and per source, instead of discarding data.
- **Threshold chosen on validation; test touched once.**
- **JPEG and blur augmentation** that is actually implemented.
- **Modules, a CLI and unit tests** instead of one script.

## Problems found

### 1. Unseen generators still could not be measured (main problem)

The manifest validator **rejects** any split where an AI generator is
missing from train, validation or test:

```python
if missing_coverage:
    raise ValueError(f"Fake generators missing from one or more splits: {missing_coverage}")
```

So by design, the test set contained no generator the model had not trained
on. The project's real question, whether the detector catches images from a
new tool, still could not be answered.

### 2. The source head still rewarded memorising generators

The auxiliary source classifier (weight 0.10) remained. It pushes the shared
features to separate the known generators from one another, the same concern
as in v1.

### 3. ImageNet features are a weak starting point for this task

The published evidence (Ojha et al., CVPR 2023) is that real-vs-fake
classifiers trained end to end on top of ImageNet backbones learn their
training generators' fingerprints and drop sharply on unseen generators. A
frozen CLIP ViT-L/14 feature space with a linear head generalises much better.
v2 would have had to learn generalisable features from 200k images on its own.

### 4. Only exact duplicates were caught

A byte hash misses re-encoded, resized or slightly cropped copies of the same
picture. Those can still leak across splits.

### 5. No calibration or inference path

The F1 threshold was the only post-processing step: probabilities were not
calibrated, and there was no command to classify one image with a versioned
output. That is needed for an FYP demo and for honest reporting.

## Why the project moved to v3

Two conclusions came together:

1. **Evaluation first.** The split must hold whole generators out of
   training (validation-only and test-only generators), and results must be
   reported separately for seen and unseen generators.
2. **Start from a detector built for generalisation.** Rather than training
   another backbone from ImageNet features, fine-tune **UnivFD** (CLIP
   ViT-L/14 + linear head). It is a published, open baseline with official
   weights that was designed to generalise to unseen generators.

v3 kept v2's engineering lessons (manifest, de-duplication, balancing,
test-once, packages and tests) and rebuilt the rest around these two points.
