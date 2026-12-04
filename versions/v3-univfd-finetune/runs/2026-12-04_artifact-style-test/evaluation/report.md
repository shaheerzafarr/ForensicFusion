# Evaluation: 2026-12-04_artifact-style-test

100 real / 100 AI-generated images · run 2026-12-04 on cpu · 659 s

Every image is smaller than the multi-crop minimum (shorter side 336 px), so multi-crop and single-crop inference both score one centre view and give identical results.

| Model | Mode | Accuracy | Balanced acc. | ROC-AUC | AP | Precision | Recall | F1 | FPR |
|---|---|---|---|---|---|---|---|---|---|
| v3 fine-tuned | multi_crop | 88.5% | 88.5% | 0.972 | 0.976 | 97.5% | 79.0% | 87.3% | 2.0% |
| v3 fine-tuned | single_crop | 88.5% | 88.5% | 0.972 | 0.976 | 97.5% | 79.0% | 87.3% | 2.0% |
| Official UnivFD | multi_crop | 62.5% | 62.5% | 0.793 | 0.813 | 96.3% | 26.0% | 40.9% | 1.0% |
| Official UnivFD | single_crop | 62.5% | 62.5% | 0.793 | 0.813 | 96.3% | 26.0% | 40.9% | 1.0% |

## 95% bootstrap intervals

| Model | Mode | Accuracy | ROC-AUC | Recall | FPR |
|---|---|---|---|---|---|
| v3 fine-tuned | multi_crop | 84.0%–92.5% | 0.950–0.988 | 71.0%–87.0% | 0.0%–5.0% |
| v3 fine-tuned | single_crop | 84.0%–92.5% | 0.950–0.988 | 71.0%–87.0% | 0.0%–5.0% |
| Official UnivFD | multi_crop | 58.0%–67.0% | 0.730–0.850 | 18.0%–35.0% | 0.0%–3.0% |
| Official UnivFD | single_crop | 58.0%–67.0% | 0.730–0.850 | 18.0%–35.0% | 0.0%–3.0% |

## Confusion matrices

| Model | Mode | TN | FP | FN | TP | Threshold |
|---|---|---|---|---|---|---|
| v3 fine-tuned | multi_crop | 98 | 2 | 21 | 79 | 0.4829 |
| v3 fine-tuned | single_crop | 98 | 2 | 21 | 79 | 0.4829 |
| Official UnivFD | multi_crop | 99 | 1 | 74 | 26 | 0.5000 |
| Official UnivFD | single_crop | 99 | 1 | 74 | 26 | 0.5000 |

## Per generator (recall / ROC-AUC against all real photos)

| Generator | n | v3 fine-tuned multi_crop | v3 fine-tuned single_crop | Official UnivFD multi_crop | Official UnivFD single_crop |
|---|---|---|---|---|---|
| big_gan | 20 | 100.0% / 0.999 | 100.0% / 0.999 | 55.0% / 0.916 | 55.0% / 0.916 |
| glide | 20 | 45.0% / 0.946 | 45.0% / 0.946 | 20.0% / 0.817 | 20.0% / 0.817 |
| stable_diffusion | 20 | 65.0% / 0.924 | 65.0% / 0.924 | 15.0% / 0.565 | 15.0% / 0.565 |
| stylegan2 | 20 | 90.0% / 0.994 | 90.0% / 0.994 | 5.0% / 0.756 | 5.0% / 0.756 |
| vq_diffusion | 20 | 95.0% / 0.998 | 95.0% / 0.998 | 35.0% / 0.910 | 35.0% / 0.910 |
| real images | 100 | 98.0% kept as real | 98.0% kept as real | 99.0% kept as real | 99.0% kept as real |

## AI generators seen vs not seen in training (recall / ROC-AUC against all real)

| Generators | n | v3 fine-tuned multi_crop | v3 fine-tuned single_crop | Official UnivFD multi_crop | Official UnivFD single_crop |
|---|---|---|---|---|---|
| seen in training | 60 | 85.0% / 0.972 | 85.0% / 0.972 | 25.0% / 0.746 | 25.0% / 0.746 |
| not seen in training | 40 | 70.0% / 0.971 | 70.0% / 0.971 | 27.5% / 0.863 | 27.5% / 0.863 |

## Calibration and confidence

| Model | Mode | NLL | Brier | ECE | High conf. (n, acc.) | Medium | Low |
|---|---|---|---|---|---|---|---|
| v3 fine-tuned | multi_crop | 0.363 | 0.105 | 0.194 | 20, 100.0% | 106, 97.2% | 74, 73.0% |
| v3 fine-tuned | single_crop | 0.363 | 0.105 | 0.194 | 20, 100.0% | 106, 97.2% | 74, 73.0% |
| Official UnivFD | multi_crop | 1.664 | 0.336 | 0.357 | 165, 64.8% | 18, 44.4% | 17, 58.8% |
| Official UnivFD | single_crop | 1.664 | 0.336 | 0.357 | 165, 64.8% | 18, 44.4% | 17, 58.8% |

## Threshold diagnostics (fitted on this test set: optimistic, not for deployment)

| Model | Mode | Best threshold | Balanced acc. there | Recall at 5% FPR |
|---|---|---|---|---|
| v3 fine-tuned | multi_crop | 0.406 | 92.5% | 87.0% |
| v3 fine-tuned | single_crop | 0.406 | 92.5% | 87.0% |
| Official UnivFD | multi_crop | 0.028 | 73.5% | 40.0% |
| Official UnivFD | single_crop | 0.028 | 73.5% | 40.0% |
