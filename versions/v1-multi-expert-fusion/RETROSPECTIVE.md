# v1 retrospective

## Summary

v1 produced a model with a validation ROC-AUC of 0.979, but the number
overstated how good it was. Images found outside the dataset were often
classified wrongly, although validation said the model was accurate. The causes
were mostly in **how the data was split and evaluated**, not in the network.
Training was also too slow to iterate on.

## What worked

- **Resumable cloud training.** Exact-batch resume (`5988995`), Drive
  persistence and checkpoint auto-discovery made it possible to train across
  many interrupted free sessions. This workflow carried into v2 and v3.
- **The forensic-filter idea.** High-pass residuals came back as the fixed
  filter bank in v2, and as the optional NPR pixel branch in v3.
- **Team workflow.** Two people trained from one shared Drive folder after
  the `Errno 95` fix (`375de80`).

## Problems found

### 1. The validation score measured memory, not generalisation (main problem)

`create_splits` shuffled images *within* each class × generator group, so
**every generator appeared in train, validation and test**. A validation
ROC-AUC of 0.979 therefore meant "recognises generators it has trained on".
It did not show the model could catch images from a new generator, which is
the real task. This is why the model looked accurate but misjudged images
found outside ArtiFact.

### 2. The auxiliary generator head pushed in the wrong direction

The second head was trained to identify *which of the 33 sources* made an
image (loss weight 0.15). That explicitly rewards memorising per-generator
fingerprints, which helps on known generators but works against generalising
to unknown ones.

### 3. No duplicate or leakage control

`dataset_report.json` records `duplicates_removed: 0`. Identical or
near-identical images could fall into both train and test, which inflates
every metric. This was never measured.

### 4. Imbalance left untreated

The data was 964,989 real (39%) against 1,531,749 AI (61%), and a few large
sources (for example COCO with 163,846 images) dominated their class. There was
no re-weighting or balanced sampling, and accuracy at the default arg-max is
misleading under this imbalance.

### 5. Robustness was assumed, not trained

`jpeg_augmentation: true` appears in every config, but `train.py` never
implements JPEG augmentation. Real images found online are almost always
re-compressed, so the model never practised on them.

### 6. Too expensive to iterate

- **Compute:** four experts, three inputs per image (RGB, high-pass, FFT) and
  2.5M images per epoch on a free T4. The shipped `model.pt` stopped at
  epoch index 2 / step 32,600, far from the planned 20 epochs.
- **Engineering effort:** 24 of the 30 commits were about running the
  training at all (paths, Drive, resume, workers, Kaggle mounts, speed). Only
  `9959da3` and `8914652` changed the model.
- **Unknown value per expert:** with one run per change, it could not be
  shown which of the four experts actually helped.

### 7. Engineering debt

- A single 3,469-line script with no tests.
- Probabilities not calibrated, and no decision threshold chosen on
  validation.
- ArtiFact metadata CSVs (~1.5M lines) committed to Git and later removed.

## Why the project moved to v2

The team needed **honest numbers** and **faster runs** before it could make
any decision about the model. v2 was a clean rebuild with:

- one backbone;
- balanced, de-duplicated data;
- a test set used exactly once.

## Lessons carried forward

1. Decide how to evaluate before designing the model: a held-out generator
   split is required for this task.
2. Remove duplicates before splitting, and verify it.
3. Do not add training signals (such as a generator-ID head) that reward
   memorising generators.
4. Train robustness explicitly (JPEG, resize, blur), and test it explicitly.
