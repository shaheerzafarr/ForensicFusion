# Stage 1 report · v1 multi-expert fusion

Part of [the ForensicFusion journey](../JOURNEY.md). Next stage:
[v2](../v2-convnext-residual/RETROSPECTIVE.md).

## Goal of this stage

Find out whether a model that combines **content evidence** (semantics,
texture) with **pixel evidence** (high-pass residuals, frequency spectrum) can
tell real photos from AI images, using all of ArtiFact.

## What we built

- A four-expert fusion network (52.8M parameters): DINO, ConvNeXt V2, a
  high-pass CNN and an FFT CNN, fused by a 2-layer transformer, with a
  real/AI head and an auxiliary head naming the generator.
- A training pipeline over all 2,496,738 ArtiFact images, split randomly and
  stratified by class and generator.
- An infrastructure for free cloud GPUs, built step by step as each obstacle
  appeared:

| Obstacle | Solution | Commit |
|---|---|---|
| The model did not fit on a laptop (batch size 1) | Move training to Colab and Kaggle T4 GPUs | `8914652`, `d60b6ce` |
| Sessions ended mid-epoch | Resume at the exact batch step, with instant fast-forward | `5988995` |
| Indexing 2.5M metadata rows was slow | Vectorised pandas indexing | `0acc978` |
| DataLoader workers locked up on the Google Drive mount | `num_workers: 0` on Drive; copy data to local disk | `1a7cabe`, `e27ff77` |
| A corrupt image crashed a whole run | Retry and fall back instead of crashing | `8c285ef` |
| Two team members needed to train from one folder | Shared-Drive configuration; fix `Errno 95` (shortcuts are read-only) | `08c2202` → `375de80` |
| A checkpoint could be overwritten by an older one | Safety backup; always resume from the highest step | `f7e2e96`, `b3e8a97` |

## What we measured

Validation ROC-AUC **0.979**, reached at epoch index 2 (32,600 steps). The
trained model is kept with a [model card](models/MODEL_CARD.md).

## What we learned

Before building on the 0.979, we checked what it measured. Five findings
changed the direction of the project:

1. **The score measured known generators.** The split shuffled images
   *within* each generator, so every generator was in training, validation
   and test. The score therefore showed how well the model recognises
   generators it has trained on, not whether it can catch a new one, which
   is the actual goal. This also explains why images found outside the
   dataset were often misjudged.
2. **The generator head pulled in the wrong direction.** Training the model
   to name which of 33 sources made an image rewards memorising each
   generator's fingerprint, the opposite of generalising.
3. **Duplicates were not controlled.** `duplicates_removed: 0`: identical
   or near-identical images could sit on both sides of the split.
4. **Imbalance and robustness were untreated.** The data was 39% real / 61%
   AI with a few dominant sources, and the configured JPEG augmentation had
   never been implemented.
5. **Iteration was too slow to learn from.** 24 of the 30 commits went into
   making training run at all. Each run spanned many cloud sessions, so the
   contribution of each expert could not be measured.

## Decision

Make the numbers trustworthy and iteration fast before improving the model:
rebuild with one backbone, balanced and de-duplicated data, and a test set
used once. → [Stage 2](../v2-convnext-residual/RETROSPECTIVE.md),
decisions [D-01 to D-04](../DECISIONS.md)

## What carried forward

| From v1 | Became, in later stages |
|---|---|
| Resumable cloud training on Colab and Kaggle | The training platform of v2 and v3, extended with a time budget in v3 |
| The pixel-evidence (high-pass) idea | v2's fixed residual filter bank; v3's optional NPR pixel branch |
| Shared-Drive team workflow | Used for every later run |
| The question "what does this score measure?" | The evaluation-first design of v3 |
