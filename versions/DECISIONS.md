# Decision log

Each entry records one significant decision: the context, the choice, and
its consequences. Read together, the entries are the reasoning behind
[the journey](JOURNEY.md): each stage's findings are the context for the next
stage's decisions. Entries are never deleted. When a decision is reversed, a
new entry supersedes the old one.

| # | Decision | Version | Status |
|---|---|---|---|
| [D-01](#d-01-combine-semantic-and-forensic-experts) | Combine semantic and forensic experts in one model | v1.0 | Superseded by D-05 |
| [D-02](#d-02-train-on-the-full-artifact-dataset) | Train on all of ArtiFact | v1.0 | Superseded by D-04 |
| [D-03](#d-03-move-training-to-colab-and-kaggle) | Move training to Colab / Kaggle GPUs | v1.1 | Accepted |
| [D-04](#d-04-balanced-de-duplicated-sampling) | Balanced, de-duplicated sampling | v2.0 | Extended by D-06 |
| [D-05](#d-05-replace-the-fusion-model-with-a-single-backbone) | Replace the fusion model with one backbone | v2.0 | Superseded by D-07 |
| [D-06](#d-06-hold-generators-out-of-training) | Hold whole generators out of training | v3.0 | Accepted |
| [D-07](#d-07-fine-tune-univfd-instead-of-training-from-imagenet-features) | Fine-tune UnivFD (CLIP) | v3.0 | Accepted |
| [D-08](#d-08-calibrate-and-pick-the-threshold-for-a-false-positive-target) | Calibrate; threshold at a 5% false-positive target | v3.0 | Accepted |
| [D-09](#d-09-every-run-must-finish-with-a-saved-model) | Every cloud run must end with a saved model | v3.2 | Accepted |
| [D-10](#d-10-multi-crop-inference-for-large-images) | Multi-crop inference for large images | v3.5 | Accepted |
| [D-11](#d-11-close-v3-with-a-test-on-new-images-from-its-own-domain) | Close v3 with a test on new images from its own domain | v3.6 | Accepted |
| [D-12](#d-12-serve-v3-in-the-ztdpp-ai-service-single-crop-by-default) | Serve v3 in the ZTDPP AI-Service, single-crop by default | v3 → ZTDPP | Accepted |

---

### D-01 Combine semantic and forensic experts

- **Context:** AI images can betray themselves in content (odd semantics)
  or in pixels (up-sampling and frequency artifacts).
- **Decision:** one network with four experts: DINO (semantics), ConvNeXt V2
  (texture), a high-pass residual CNN and an FFT-spectrum CNN, fused by a
  2-layer transformer. An extra head predicts which generator made the image.
- **Consequences:** about 53M parameters and three different inputs per image
  (RGB, high-pass, FFT), which made training slow and hard to iterate.
  Superseded by D-05.

### D-02 Train on the full ArtiFact dataset

- **Context:** ArtiFact provides 2.5M images from 33 sources.
- **Decision:** index every image (`use_all_images: true`) and split it
  randomly, stratified by class and generator.
- **Consequences:**
  - An epoch was far longer than a free GPU session, which drove most of the
    v1 engineering (resumable checkpoints, Drive persistence).
  - No duplicate removal was done.
  - Every generator appeared in train, validation and test, so the
    validation score measured recognition of known generators.

  Superseded by D-04.

### D-03 Move training to Colab and Kaggle

- **Context:** local training needed `batch_size: 1` with 8-step gradient
  accumulation.
- **Decision:** train on cloud T4 GPUs with configurations per platform, and
  checkpoints that resume at the exact batch.
- **Consequences:** many fixes for Drive and Kaggle specifics (Errno 95 on
  shared-folder shortcuts, FUSE lock-ups, dataset mount paths, 12-hour
  session limits). This remains the training platform in v3.

### D-04 Balanced, de-duplicated sampling

- **Context:** StyleGAN2 and COCO dominated their classes, and identical
  files could fall into both train and test.
- **Decision:** byte-hash de-duplication before splitting, generator-balanced
  sampling, an exact 50/50 real/AI split of 200k / 57k / 29k, and the test set
  used once only.
- **Consequences:** honest within-generator numbers. However, the manifest
  validator *required* every AI generator in every split, so generalisation
  to new generators was still never measured. Extended by D-06.

### D-05 Replace the fusion model with a single backbone

- **Context:** the four-expert model was slow, and its value per expert was
  unknown.
- **Decision:** torchvision ConvNeXt-Tiny (ImageNet weights) plus a fixed
  bank of 3 high-pass residual filters, joined by an MLP.
- **Consequences:** much faster, but still a detector learned from ImageNet
  features. The literature shows such detectors latch onto the fingerprints
  of their training generators. Superseded by D-07.

### D-06 Hold generators out of training

- **Context:** the goal is to detect images from generators the model has not
  seen, and random splits cannot measure that.
- **Decision:**
  - 3 AI generators appear only in validation.
  - 13 sources (11 AI generators and 2 real sources) appear only in test.
  - Near-duplicates (64-bit perceptual hash, Hamming distance ≤ 3) are
    grouped so they never cross splits.
  - A leakage check stops the pipeline if any group crosses.
- **Consequences:** lower but meaningful scores, reported separately for seen
  and unseen generators.

### D-07 Fine-tune UnivFD instead of training from ImageNet features

- **Context:** Ojha et al. (CVPR 2023, "Towards Universal Fake Image
  Detectors") showed that a linear head on frozen CLIP ViT-L/14 features
  generalises to unseen generators far better than detectors trained end to
  end.
- **Decision:** start from the official UnivFD weights (SHA-256 verified) and
  fine-tune in stages:
  1. the head only, on cached features;
  2. the last 2 CLIP blocks plus the head, with layer-wise learning-rate decay;
  3. full fine-tuning, kept only if it improves.
- **Consequences:** test ROC-AUC on unseen generators went from 0.819
  (official UnivFD) to 0.946 (fine-tuned).

### D-08 Calibrate and pick the threshold for a false-positive target

- **Context:** a raw 0.5 cut-off is arbitrary, and wrongly accusing a real
  photo is the costlier error.
- **Decision:** temperature scaling on validation logits, and a threshold
  chosen for 5% false positives on validation. Every prediction carries the
  model version and a disclaimer.
- **Consequences:**
  - Probabilities are better behaved: test negative log-likelihood fell
    from 1.07 to 0.50.
  - The real-photo false-positive rate on test is 9.1%, above the 5% target,
    because test contains real-photo sources unseen in training.

### D-09 Every run must finish with a saved model

- **Context:** the first v3 Kaggle run hit the 12-hour limit mid-epoch and
  lost everything.
- **Decision:**
  - A training time budget stops before an epoch that would not fit.
  - Checkpoints after every epoch go to persistent storage.
  - Resume continues from the last epoch.
  - Data for Colab is exported once from Kaggle as a 2 GB zip.
- **Consequences:** the next run (Colab) completed. The same investigation
  found that the T4 was running emulated bf16; switching to fp16 made it
  about 6.5× faster.

### D-10 Multi-crop inference for large images

- **Context:** the model sees one 224×224 crop, which is about 3% of a
  1000 px image, so the verdict depended on what was in the centre.
- **Decision:** for images whose shorter side is at least 336 px, score the
  whole image shrunk to 224 px plus a 3×3 grid of native-resolution tiles.
  Report whether the views agree, and force `confidence: low` when they
  disagree.
- **Consequences:** stable results, and uncertainty is reported honestly. It
  does not fix the underlying gap: the model was trained only on ~200 px
  images (see the [v3 stage report](v3-univfd-finetune/RETROSPECTIVE.md)).

### D-11 Close v3 with a test on new images from its own domain

- **Context:** every earlier score came from the ArtiFact test split. v3
  was to be declared final, and needed a check on images it had never
  touched. A first trial with current generators (FLUX, DALL·E 3,
  Midjourney, SD3) at full size mixed two questions: whether the model works
  on new images, and whether it works outside its training domain.
- **Decision:**
  - The final test uses 200 new internet images **of the kind the model was
    trained on**: ArtiFact's real sources and generators (plus two held-out
    generators, GLIDE and VQ-Diffusion), prepared as 200×200 JPEG like
    ArtiFact.
  - A dHash check against all 166,301 manifest images guarantees that no
    test image was used in training.
  - Nothing is fitted on the test set: the validation-calibrated threshold
    (0.483) is used, and official UnivFD is scored alongside.
  - The modern-generator trial is kept as a clearly labelled supplementary
    result, not the headline.
- **Consequences:** final test accuracy 88.5%, ROC-AUC 0.972, 2% false
  positives, confirming the ArtiFact result on new images. The documented
  scope of v3 is its training domain. Outside it (current generators,
  full-size images) accuracy is 63.5%, which is future work.

### D-12 Serve v3 in the ZTDPP AI-Service, single-crop by default

- **Context:** ZTDPP's AI-Service (in the `ZTDPP-Backend` repository) still
  served the v2 ConvNeXt checkpoint. v3 is a different architecture (CLIP
  ViT-L/14 + linear head) whose checkpoint stores only the fine-tuned layers,
  so it cannot be loaded by the v2 code. The platform also needed the SRS
  Grad-CAM heatmap, which v3 did not produce. Measured on CPU, v3 takes about
  1 s per image single-crop, 2.3 s with Grad-CAM and about 9.5 s multi-crop.
- **Decision:**
  - The service detects the checkpoint format (`ai_image_detector/v1` = v3,
    otherwise v2) so v2 stays available for rollback by changing
    `MODEL_PATH` only.
  - It rebuilds the network exactly like `predict.py`: pretrained CLIP plus
    the stored layers, strict loading (any missing or unexpected tensor
    stops start-up), the validation temperature (4.84) and threshold
    (0.483). Outputs match ForensicFusion's own predictor to 4 decimals.
  - Single-crop is the default because ZTDPP runs on CPU and verification
    has a latency budget; multi-crop (D-10) is one setting away
    (`MODEL_MULTI_CROP=true`) for GPU deployments.
  - Grad-CAM is computed on the last ViT block (16×16 patch grid) and returned
    only on request, as numbers plus the image region analysed. No pixels
    are stored.
  - The model is one signal among several: ZTDPP combines it with signed
    provenance, the ledger and external C2PA credentials, and never gives a
    positive verdict from the model score alone.
- **Consequences:** the platform runs v3 with calibrated probabilities and
  explanations. Single-crop inherits the limitation D-10 addressed: on large
  images the verdict depends on the centre crop. The domain boundary from
  D-11 (modern generators at full resolution, 63.5%) applies in production
  too, which is why ZTDPP treats the model as supporting evidence. Example:
  an OpenAI image (941×1672) scored 0.519, just above the 0.483 threshold;
  its valid C2PA credential independently declared it AI-generated.

