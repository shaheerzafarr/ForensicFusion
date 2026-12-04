# v3 retrospective and roadmap

v3 is the current version, so this is a progress review rather than a final
one.

## What worked

- **Evaluating on held-out generators first.** For the first time, the
  project can show that the detector works on generators it never trained on:
  ROC-AUC 0.946 on 11 unseen generators.
- **Starting from UnivFD.** Fine-tuning a detector built for generalisation
  beat its own published weights by +0.127 ROC-AUC on unseen generators, after
  2.5 hours on one free T4.
- **Staged fine-tuning.** The head alone reached 0.848 (validation); the last
  2 CLIP blocks added +0.068. Training settled within 5 epochs, so more
  compute would add little on this data.
- **Calibrated, versioned output.** Every prediction states its threshold,
  model version and a "not proof" disclaimer. The threshold is set for a
  false-positive target, not an arbitrary 0.5.
- **Runs that survive interruption.** Time budget, checkpoints after every
  epoch on Drive, and resume. A disconnect now costs at most one epoch.

## Problems found during v3

| Problem | How it showed up | Status |
|---|---|---|
| T4 ran emulated bf16 | ~12 images/s; the first Kaggle run killed at 12 h | Fixed in v3.4 (6.5× faster) |
| Runs could end without a model | Kaggle killed the run mid-epoch, losing all output | Fixed in v3.2 (time budget, resume) |
| The full ArtiFact dataset does not fit in Colab | No local copy left | Fixed in v3.3 (2.2 GB export from Kaggle) |
| Recursive search over 2.5M files | The notebook seemed frozen | Fixed in v3.3 |
| transformers 5 hub kernels | Model failed to load on Windows | Fixed in v3.5 |
| Verdict depends on the centre crop | A 941×1672 image scored 0.13 to 0.72 depending on the crop | Mitigated in v3.5 (multi-crop with an agreement check) |
| **Training images are only ~200 px** | Real photos up-scaled to 1024 px are flagged 65% of the time; modern full-size images are inconclusive | **Open (main limitation)** |
| **No modern generators in training** | ArtiFact's newest diffusion model is Stable Diffusion 1.x; no Midjourney v6+, DALL·E 3, Flux or GPT-Image | **Open** |
| FPR above target on unseen real sources | 9.1% on test vs a 5% target; landscape and metfaces about 12% | Open |
| Probabilities only roughly calibrated | Test ECE 0.21; temperature-only scaling cannot correct the bias | Open (Platt scaling planned) |
| Inpainting is hard | LaMa 71% and MAT 75% recall | Open (partial edits are a different task) |

## Roadmap: towards v4

1. **External real-world test set (next step).** Full-size images: about
   100 personal phone photos, RAISE camera photos, Synthbuster (DALL·E 2/3,
   Midjourney v5, Firefly, SDXL), and images from current tools (ChatGPT,
   Gemini, Flux). Save everything in the same format, so the test measures
   AI-or-not rather than PNG-vs-JPEG.
2. **Add high-resolution, modern training data**, for example OpenFake,
   Community Forensics, GenImage or Synthbuster, plus high-resolution real
   photos. Then fine-tune again from the v3 checkpoint, keeping the
   held-out-generator protocol.
3. **Platt calibration** (scale and bias) instead of temperature only, to
   fix the systematic lean that temperature scaling cannot correct.
4. **Train with multi-scale crops**, so training matches the multi-crop
   inference.
5. **Revisit the NPR pixel branch** (already implemented, off by default)
   once high-resolution data is available, keeping it only if it helps on the
   external test set.
