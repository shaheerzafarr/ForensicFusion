# Examples

Images used to try the model by hand. **The image files are kept out of Git**
(their origin and licence are unknown); only this record is committed.

## `Lavender Botanical Kurta Suit Portrait.png`

941×1672 PNG with no camera metadata. The true origin is unknown, so this
is not a labelled test case.

| Method | AI probability | Verdict |
|---|---|---|
| Single centre crop (v3.4 behaviour) | 0.519 | AI-generated, confidence low |
| **Multi-crop (v3.5, default)** | **0.292** | **Real, confidence low; views disagree** |
| ↳ whole image shrunk to 224 px | 0.127 | Real |
| ↳ 9 native-resolution tiles | mean 0.539, range 0.22–0.72; 7 of 9 above the threshold | Mostly AI |

**What it showed:** the single-crop verdict depended on which 224×224 square
happened to be in the centre. This led to multi-crop inference (decision
D-10) and confirmed that large, modern images are v3's main limitation.

Reproduce it from `versions/v3-univfd-finetune/code`:

```bash
python -m ai_image_detector.inference.predict "../examples/Lavender Botanical Kurta Suit Portrait.png" \
    --checkpoint ../models/univfd_finetuned.pt
```
