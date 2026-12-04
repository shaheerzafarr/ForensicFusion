# The ForensicFusion journey

How the detector was developed, stage by stage, from a first idea to a final
evaluated model. Every stage followed the same loop:

```mermaid
flowchart LR
    Q["Question<br/>what do we need to know?"] --> B["Build<br/>the simplest thing that answers it"]
    B --> M["Measure<br/>with an evaluation we trust"]
    M --> L["Learn<br/>what the evidence says"]
    L --> D["Decide<br/>keep, fix or change direction"]
    D --> Q
```

Each decision is recorded in the [decision log](DECISIONS.md), each change in
the version changelogs, and the code of every stage is kept as it was.

---

## The problem

Image generators (GANs, diffusion models) now produce pictures that people
cannot reliably tell apart from photographs. The project's goal is a detector
that:

1. tells **real photographs** from **AI-generated images**;
2. works on images from **generators it has never seen**, because new
   generators appear faster than any detector can be retrained;
3. reports a **calibrated probability** and its confidence, not just a
   label, because wrongly accusing a real photo is costly.

The data throughout is **ArtiFact** (Rahman et al., 2023): 2.5 million images
from 33 sources, 8 real-photo collections (COCO, ImageNet, FFHQ, CelebA-HQ,
AFHQ, LSUN, …) and 25 generators (StyleGAN, BigGAN, Stable Diffusion, GLIDE, …).

## Timeline

```mermaid
flowchart LR
    S1["<b>Stage 1 · v1</b><br/>16 Aug – 14 Sep 2026<br/>Multi-expert fusion<br/>30 commits"]
    S2["<b>Stage 2 · v2</b><br/>17 Sep 2026<br/>Clean rebuild<br/>2 commits"]
    S3["<b>Stage 3 · v3</b><br/>2 – 4 Dec 2026<br/>UnivFD fine-tuning<br/>13 commits"]
    F["<b>Final evaluation</b><br/>4 Dec 2026<br/>200 new images<br/>accuracy 88.5%"]
    S1 -- "learned: the score must<br/>measure unseen generators" --> S2
    S2 -- "learned: start from features<br/>built to generalise" --> S3
    S3 --> F
    F --> Z["<b>Integration</b><br/>4 Dec 2026<br/>served by ZTDPP AI-Service<br/>with Grad-CAM"]
```

| Stage | Question it answered | What was built | Key finding | Decision |
|---|---|---|---|---|
| [**1 · v1**](v1-multi-expert-fusion/) | Can combining content and pixel evidence detect AI images? | 4-expert fusion network on all 2.5M images; cloud training that survives interruptions | Validation ROC-AUC **0.979**, but on generators also seen in training, so it did not show generalisation | Rebuild with honest data handling and faster iteration |
| [**2 · v2**](v2-convnext-residual/) | Can a clean, simpler pipeline give trustworthy numbers? | One backbone + residual filters; balanced, de-duplicated, exactly split data; package with tests | The split design still put every generator in training, so unseen generators could not be measured; ImageNet features are known to generalise poorly | Make evaluation on held-out generators the first requirement, and start from a detector built to generalise |
| [**3 · v3**](v3-univfd-finetune/) | Can a published generalising detector be adapted to do better on unseen generators? | UnivFD (CLIP ViT-L/14) fine-tuned in stages; held-out-generator split; calibration; inference tool | ROC-AUC **0.946** on 11 unseen generators (official UnivFD 0.819) | Release; confirm on new images |
| [**Final**](v3-univfd-finetune/RESULTS.md#final-test-200-artifact-style-images-from-the-internet) | Does it hold on images it has never touched? | 200 new internet images, checked against the training manifest | Accuracy **88.5%**, ROC-AUC **0.972**, false positives **2%** | v3 is the final version |

---

## Stage 1 · v1: Multi-expert fusion (16 Aug – 14 Sep 2026)

**Hypothesis.** AI images give themselves away in two ways: in *content*
(odd textures, anatomy, semantics) and in *pixels* (up-sampling grids,
frequency peaks, missing camera noise). A model that looks at both should be
strong.

**What we built.** Four experts in one network: DINO and ConvNeXt V2 for
content, a high-pass residual CNN and an FFT-spectrum CNN for pixel evidence,
fused by a small transformer, with an extra head that names the generator. It
was trained on all 2.5 million ArtiFact images.

**Problems we solved along the way.** The model did not fit on a laptop
(batch size 1), so training moved to free Colab and Kaggle GPUs. Their
sessions end every few hours, so we built:

- checkpoints that **resume at the exact batch**;
- persistence on Google Drive, with a fix for read-only shared folders
  (`Errno 95`), so two team members could train from one folder;
- data-loading fixes for Drive's file mount and a vectorised index for
  2.5M rows.

**What we measured.** Validation ROC-AUC **0.979** after 32,600 steps.

**What we learned.** Analysing the split showed that the 0.979 answered a
different question from ours:

- the split was random, so **every generator was in training, validation and
  test**, and the score measured recognition of known generators;
- duplicates were not removed, so near-identical images could sit on both
  sides of the split;
- the generator-naming head *rewarded* memorising known generators;
- JPEG augmentation was configured but not implemented;
- each run spanned many interrupted cloud sessions, so we could not afford
  the experiments needed to tell which of the four experts helped.

**Decision.** Before improving the model, make the numbers trustworthy and
iteration fast. → [D-01 to D-03](DECISIONS.md),
[v1 stage report](v1-multi-expert-fusion/RETROSPECTIVE.md)

## Stage 2 · v2: Clean rebuild (17 Sep 2026)

**Hypothesis.** With clean data and a simpler model, we can iterate quickly
and get numbers we trust.

**What we built.** A rewrite of the 3,469-line script into a tested package:

- one backbone (ConvNeXt-Tiny) plus a fixed bank of high-pass filters, so
  v1's pixel-evidence idea stayed in a cheaper form;
- **balanced** data (exactly 50/50 real and AI, equal quotas per generator);
- **de-duplication** before splitting, an exact reproducible split, and a
  manifest validated on every load;
- JPEG augmentation that is actually implemented, a test set used once, and
  unit tests.

**What we learned.** Reviewing the design before spending GPU time on long
runs showed two things:

- the manifest validator *required* every generator in every split, so the
  test still could not contain an unseen generator, and our main question
  remained unanswerable;
- published work (Ojha et al., CVPR 2023) shows that detectors trained on
  ImageNet features learn the fingerprints of their training generators,
  while a linear head on frozen **CLIP** features generalises far better.

**Decision.** Pivot rather than train: make held-out-generator evaluation the
first requirement, and start from **UnivFD**, the published CLIP-based
detector. v2's engineering (manifest, de-duplication, balancing, test-once,
tests) carries over unchanged. → [D-04, D-05](DECISIONS.md),
[v2 stage report](v2-convnext-residual/RETROSPECTIVE.md)

## Stage 3 · v3: UnivFD fine-tuning (2 – 4 Dec 2026)

**Hypothesis.** A detector designed to generalise (UnivFD), fine-tuned
carefully on ArtiFact, will beat its published weights on generators it has
never seen.

**What we built.**

1. **Evaluation first.** 3 generators appear only in validation; 11
   generators and 2 real sources appear only in test. Near-duplicates
   (perceptual hash) are grouped so none crosses a split, and a leakage check
   stops the pipeline if one does.
2. **Staged fine-tuning.** First the linear head on cached CLIP features,
   then the last 2 of 24 CLIP blocks, with class- and source-balanced loss.
3. **Calibration.** Temperature scaling and a threshold chosen for a 5%
   false-positive rate on validation.
4. **A usable tool.** JSON prediction with probability, confidence, model
   version and a disclaimer; multi-crop scoring for large images.

**Problems we solved along the way.**

- The first Kaggle run was killed at the 12-hour limit → a **time budget**
  and per-epoch checkpoints, so every run ends with a model.
- The full dataset did not fit in Colab → a 2.2 GB export prepared once on
  Kaggle.
- Training ran at 12 images/s → we found the T4 was **emulating bf16**;
  switching to fp16 made it **6.5× faster** (an epoch went from 1 h 53 min to
  23 min).

**What we measured.** On the held-out test split (20,003 images): ROC-AUC
**0.949**, and **0.946 on the 11 unseen generators**, against 0.819 for the
official UnivFD weights. Accuracy 86.6%.

**Decision.** Release the model and confirm it on images from outside the
dataset. → [D-06 to D-10](DECISIONS.md),
[v3 stage report](v3-univfd-finetune/RETROSPECTIVE.md)

## Final evaluation (4 Dec 2026)

**Question.** Does v3 hold on images it has never touched?

**Test.** 200 new images downloaded from public datasets: 100 real (COCO,
ImageNet, FFHQ, CelebA-HQ, AFHQ, LSUN) and 100 AI (Stable Diffusion 1.5,
StyleGAN2, BigGAN, and the never-seen GLIDE and VQ-Diffusion), prepared as
200×200 JPEG like the training data. A perceptual-hash check against all
166,301 manifest images ensured none had been used.

| | v3 fine-tuned | Official UnivFD |
|---|---|---|
| Accuracy | **88.5%** (95% CI 84.0–92.5%) | 62.5% |
| ROC-AUC | **0.972** | 0.793 |
| Real photos wrongly flagged | **2%** | 1% |
| ROC-AUC on unseen generators | **0.971** | 0.863 |

**Finding.** The result holds on new images, and the model ranks unseen
generators as well as seen ones. A supplementary test on current generators
at full resolution (FLUX, DALL·E 3, Midjourney, SD3) reached 63.5%, which
marks the boundary of the training domain and the starting point for future
work. → [D-11](DECISIONS.md), [full results](v3-univfd-finetune/RESULTS.md)

---

## Integration into ZTDPP (4 Dec 2026)

**Question.** Can the final model run inside the ZTDPP platform, with the
latency, explanations and failure handling a product needs?

**Build.** The ZTDPP AI-Service (FastAPI, `ZTDPP-Backend/AI-Service`) was
extended to load v3 checkpoints next to v2 ones, rebuild the network exactly
as `predict.py` does, apply the calibration, and add Grad-CAM heatmaps on the
last ViT block. The Docker image ships the CLIP backbone so the service starts
offline.

**Measure.**

| Check | Result |
|---|---|
| Same image, ForensicFusion `predict.py` vs AI-Service | 0.829743 vs 0.8297 |
| Container latency, single-crop (CPU, p50 / p95) | 1.02 s / 1.10 s |
| With Grad-CAM (p50 / p95) | 2.27 s / 2.59 s |
| Multi-crop (CPU) | about 9.5 s |

**Finding.** The model integrates cleanly, but the CPU budget rules out
multi-crop by default, and the domain boundary from the final evaluation
remains. ZTDPP therefore uses the model as one weighted signal next to signed
provenance and C2PA credentials. → [D-12](DECISIONS.md#d-12-serve-v3-in-the-ztdpp-ai-service-single-crop-by-default)

---

## How the measurements improved

Each stage made the measurement stricter, so later numbers are harder to
earn than earlier ones.

| | Stage 1 · v1 | Stage 2 · v2 | Stage 3 · v3 | Final |
|---|---|---|---|---|
| What the score measures | Generators seen in training | (designed: seen generators) | **Generators never seen in training** | **New images never touched** |
| Duplicate control | None | Exact (byte hash) | Exact + near-duplicate (perceptual hash), leakage check | Checked against all 166,301 manifest images |
| Class balance | None (39% / 61%) | Exact 50/50 | Weighted by class and source | 100 / 100 |
| Calibrated probabilities | No | No | Yes | Yes |
| Headline score | Val ROC-AUC 0.979 (optimistic) | Not recorded | Test ROC-AUC 0.949; **unseen 0.946** | Accuracy **88.5%**; ROC-AUC **0.972** |

## How each problem was solved

| Problem | Found in | Solved in | How |
|---|---|---|---|
| Score did not measure unseen generators | v1 | **v3** | Generators held out of training; seen and unseen reported separately |
| Duplicates could cross splits | v1 | v2 → **v3** | Byte hash (v2), then perceptual hash with a leakage check (v3) |
| Class and source imbalance | v1 | v2 → **v3** | Balanced sampling (v2), then loss weights (v3), keeping all data |
| Training signal rewarded memorising generators | v1 | **v3** | Generator-ID head removed |
| JPEG robustness not trained | v1 | **v2** | JPEG and blur augmentation implemented |
| Too slow to iterate | v1 | v2 → **v3** | One backbone (v2); cached features, fp16 fix, time budget (v3) |
| Cloud sessions lost work | v1 | v1 → **v3** | Exact-batch resume (v1); time budget and per-epoch checkpoints (v3) |
| ImageNet features generalise poorly | v2 | **v3** | Start from CLIP-based UnivFD |
| No calibrated output | v1, v2 | **v3** | Temperature scaling, 5%-FPR threshold, confidence labels |
| Verdict depended on the centre crop | v3 | **v3** | Multi-crop inference with a view-agreement check |

## What we would do next

The final evaluation shows where v3's domain ends: current generators at full
resolution. The next step is to add high-resolution, modern training data
(for example GenImage, Synthbuster or OpenFake, plus full-size real photos)
and fine-tune again from the v3 checkpoint, keeping the same evaluation
discipline. See the [v3 stage report](v3-univfd-finetune/RETROSPECTIVE.md#future-work).

## Lessons from the journey

1. **Decide how to measure before deciding what to build.** The most
   important improvement in the project was the evaluation design, not the
   network.
2. **A high score is a question, not an answer.** Asking *what* the 0.979
   measured redirected the whole project.
3. **Build on published work when it fits the question.** Starting from
   UnivFD gave a generalising baseline that we could then improve and measure.
4. **Engineering is part of the research.** Resumable training, time budgets
   and the fp16 fix are what made experiments on free GPUs possible.
5. **Report the boundary of a result.** The final model is strong within its
   training domain, and the documentation says where that domain ends.
