# Datasets

No images are stored or downloaded automatically. Obtain each dataset from its
official source and respect its licence / terms of use.

## Supported layouts

Configure any mix of these under `data.sources` in `configs/config.yaml`.

**1. Pre-split folders** (`type: split_folders`)

```
dataset/
├── train/
│   ├── real/[<source>/]*.jpg|png|webp
│   └── ai_generated/[<generator>/]*.jpg|png|webp
├── validation/ (same)
└── test/       (same)
```

Put each generator in its own subfolder (`ai_generated/sdxl/...`) so results
are reported per generator. Files directly in `ai_generated/` are labelled
`unspecified_ai_generated`.

**2. A single folder with a fixed label** (`type: directory`): ideal for
generators you only want in the test set (`split: test`).

**3. ArtiFact** (`type: artifact`): folder-per-source with `metadata.csv`.

## Where to get data (legally)

| Data | Source | Notes |
|---|---|---|
| ArtiFact (25 generators + 8 real sources, incl. COCO, ImageNet, LSUN, SD, GLIDE, LDM, VQ-Diffusion, StyleGAN1-3, ProGAN, BigGAN...) | Kaggle: `awsaf49/artifact-dataset` | Default training source; add the dataset to a Kaggle notebook |
| GenImage (Midjourney v5, SD 1.4/1.5, ADM, GLIDE, Wukong, VQDM, BigGAN + ImageNet reals) | Project page / GitHub `GenImage-Dataset/GenImage` | Request access per the authors' instructions |
| UnivFD test set (LDM, GLIDE, DALL-E mini, Guided diffusion) | GitHub `Yuheng-Li/UniversalFakeDetect` README | Download links in the official repo |
| CNNDetection / ProGAN (Wang et al. 2020) | GitHub `PeterWang512/CNNDetection` | UnivFD's original training data |
| COCO | cocodataset.org | CC BY 4.0 annotations; image licences vary (Flickr) |
| ImageNet | image-net.org | Registration + non-commercial terms |
| RAISE / Dresden | Their official websites | Unprocessed camera photos: valuable for FPR on genuine photos |
| SDXL / FLUX / DALL-E / Midjourney | Generate them yourself with the official tools, or use a published set with a clear licence | Check each provider's terms; record the prompt source so real/fake content matches |

## Tips for a trustworthy evaluation

* Keep entire generators out of training (`test_only_sources`). Testing on
  held-out images of a *seen* generator measures memorisation, not generalisation.
* Match content and format between classes where possible (same prompts as the
  real captions, same resolution range, same JPEG/PNG mix). Otherwise the model
  can learn "PNG = fake". `dataset_stats.py` reports format and size by class.
* Include real photos from sources the model never saw (phones, different
  cameras, social-media re-uploads) to measure false positives honestly.
