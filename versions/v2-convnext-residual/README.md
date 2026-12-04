# Stage 2 · v2 clean rebuild: ConvNeXt + residual filters, balanced data

| | |
|---|---|
| **Period** | 17 Sep 2026 (2 commits: `841187c`, `a264200`) |
| **Author** | shaheerzafarr |
| **Stage** | 2 of 3 in [the journey](../JOURNEY.md). Completed; its findings led to [v3](../v3-univfd-finetune/) |
| **Code** | [`code/`](code/), the package that lived at the repository root until v3. Moved here with `git mv`, so `git log --follow` still shows its history |
| **Recorded results** | None: the design review led to the v3 pivot before long training runs |

## In the journey

| | |
|---|---|
| **Starting point** | [Stage 1](../v1-multi-expert-fusion/) showed that its score measured known generators, data was not de-duplicated or balanced, and runs were too slow |
| **Question** | Can a clean, simpler pipeline give numbers we can trust? |
| **Outcome** | A tested package with balanced, de-duplicated, exactly split data. The design review found that unseen generators still could not be measured, and that ImageNet features generalise poorly |
| **Led to** | [Stage 3](../v3-univfd-finetune/): evaluation on held-out generators first, starting from UnivFD |

## Idea

v2 was a **clean rebuild** that answered v1's problems with data handling and
speed:

- one pretrained backbone instead of four experts;
- data that is balanced, de-duplicated and split exactly;
- a test set evaluated once, by a separate script.

## Architecture

```mermaid
flowchart LR
    IMG["Image (ImageNet-normalised)"] --> CNX["ConvNeXt-Tiny<br/>torchvision, ImageNet weights"] --> SEM["768-d semantic features"]
    IMG --> RES["Fixed residual bank<br/>3 high-pass kernels on grey<br/>(Laplacian, 1-D 2nd derivative, 5×5 SRM)"] --> ENC["Small CNN encoder<br/>→ 128-d"]
    SEM --> F["Concatenate → Linear 512<br/>LayerNorm · GELU · Dropout 0.25"]
    ENC --> F
    F --> B["Real / AI logit"]
    F --> S["Source head (AI images only,<br/>auxiliary, weight 0.10)"]
```

The residual filters are fixed (registered as buffers), so only the small
encoder after them is learned. The high-pass is computed inside the network
on the normalised input, so there is no separate high-pass or FFT input image
as there was in v1.

## Data

| Split | Real | AI | Total |
|---|---:|---:|---:|
| Train | 100,000 | 100,000 | 200,000 |
| Validation | 28,571 | 28,571 | 57,142 |
| Test | 14,286 | 14,286 | 28,572 |

- **Balanced per generator:** AI images are sampled with equal quotas per
  generator, capped by availability, so StyleGAN2 or COCO cannot dominate.
- **De-duplicated:** a candidate pool 1.2× larger is hashed (BLAKE2b) before
  splitting. Byte-identical files are dropped, as are hashes that appear with
  both labels.
- **Exact split:** integer allocation per source, reproducible from the seed.
  The manifest is validated on every load (class counts, split counts, no
  shared hashes).
- **Coverage rule:** every AI generator with at least 3 images must appear in
  **all three** splits. The validator enforces this.

## Training and evaluation

| Setting | Value |
|---|---|
| Loss | BCE with label smoothing 0.02, plus 0.10 × source cross-entropy (on AI images only) |
| Optimiser | AdamW: backbone 2e-5, heads 2e-4, weight decay 0.02 |
| Schedule | 1 warm-up epoch, cosine decay, backbone frozen for epoch 1, 12 epochs, early stopping (patience 3) |
| Precision | Mixed precision (AMP) |
| Augmentation | Random resized crop (0.85–1), flip, colour jitter, **JPEG 60–100** (now actually implemented), light blur |
| Model selection | Validation PR-AUC. The threshold is picked on validation by F1 |
| Test | `evaluate.py` runs once on the untouched test split, with horizontal-flip test-time augmentation |
| Tests | 6 unit tests (data allocation, metrics, model shapes) |

## How to run (archived)

```bash
cd versions/v2-convnext-residual/code
pip install -r requirements.txt
python prepare_data.py --config config_kaggle.yaml
python train.py        --config config_kaggle.yaml [--resume]
python evaluate.py     --config config_kaggle.yaml
```

## Documents

- [CHANGELOG.md](CHANGELOG.md)
- [RETROSPECTIVE.md](RETROSPECTIVE.md): stage report: what we built, what we
  learned, and why the project moved to v3.
- [`code/README_original.md`](code/README_original.md): the README as written
  at the time.
