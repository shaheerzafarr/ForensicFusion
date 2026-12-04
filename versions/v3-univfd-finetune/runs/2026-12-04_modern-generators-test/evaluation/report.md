# Evaluation: 2026-12-04_modern-generators-test

100 real / 100 AI-generated images · run 2026-12-04 on cpu · 4098 s

| Model | Mode | Accuracy | Balanced acc. | ROC-AUC | AP | Precision | Recall | F1 | FPR |
|---|---|---|---|---|---|---|---|---|---|
| v3 fine-tuned | multi_crop | 63.5% | 63.5% | 0.654 | 0.673 | 73.7% | 42.0% | 53.5% | 15.0% |
| v3 fine-tuned | single_crop | 61.0% | 61.0% | 0.656 | 0.666 | 76.2% | 32.0% | 45.1% | 10.0% |
| Official UnivFD | multi_crop | 51.5% | 51.5% | 0.640 | 0.630 | 100.0% | 3.0% | 5.8% | 0.0% |
| Official UnivFD | single_crop | 51.5% | 51.5% | 0.553 | 0.567 | 60.0% | 9.0% | 15.7% | 6.0% |

## 95% bootstrap intervals

| Model | Mode | Accuracy | ROC-AUC | Recall | FPR |
|---|---|---|---|---|---|
| v3 fine-tuned | multi_crop | 57.5%–69.5% | 0.574–0.731 | 33.0%–52.0% | 9.0%–22.0% |
| v3 fine-tuned | single_crop | 55.5%–66.5% | 0.584–0.734 | 23.0%–41.0% | 5.0%–16.0% |
| Official UnivFD | multi_crop | 50.0%–53.5% | 0.561–0.711 | 0.0%–7.0% | 0.0%–0.0% |
| Official UnivFD | single_crop | 48.0%–55.0% | 0.471–0.628 | 4.0%–15.0% | 2.0%–11.0% |

## Confusion matrices

| Model | Mode | TN | FP | FN | TP | Threshold |
|---|---|---|---|---|---|---|
| v3 fine-tuned | multi_crop | 85 | 15 | 58 | 42 | 0.4829 |
| v3 fine-tuned | single_crop | 90 | 10 | 68 | 32 | 0.4829 |
| Official UnivFD | multi_crop | 100 | 0 | 97 | 3 | 0.5000 |
| Official UnivFD | single_crop | 94 | 6 | 91 | 9 | 0.5000 |

## Per generator (recall / ROC-AUC against all real photos)

| Generator | n | v3 fine-tuned multi_crop | v3 fine-tuned single_crop | Official UnivFD multi_crop | Official UnivFD single_crop |
|---|---|---|---|---|---|
| dalle3 | 25 | 44.0% / 0.767 | 44.0% / 0.686 | 0.0% / 0.624 | 8.0% / 0.536 |
| flux | 25 | 24.0% / 0.458 | 16.0% / 0.490 | 0.0% / 0.417 | 0.0% / 0.439 |
| midjourney | 25 | 40.0% / 0.579 | 20.0% / 0.664 | 8.0% / 0.755 | 8.0% / 0.624 |
| sd3 | 25 | 60.0% / 0.812 | 48.0% / 0.784 | 4.0% / 0.764 | 20.0% / 0.616 |
| real images | 100 | 85.0% kept as real | 90.0% kept as real | 100.0% kept as real | 94.0% kept as real |

## Calibration and confidence

| Model | Mode | NLL | Brier | ECE | High conf. (n, acc.) | Medium | Low |
|---|---|---|---|---|---|---|---|
| v3 fine-tuned | multi_crop | 0.679 | 0.241 | 0.107 | 1, 0.0% | 42, 59.5% | 157, 65.0% |
| v3 fine-tuned | single_crop | 0.684 | 0.245 | 0.129 | 0, n/a | 65, 63.1% | 135, 60.0% |
| Official UnivFD | multi_crop | 2.412 | 0.462 | 0.470 | 150, 50.7% | 3, 33.3% | 47, 55.3% |
| Official UnivFD | single_crop | 2.546 | 0.433 | 0.441 | 156, 52.6% | 30, 53.3% | 14, 35.7% |

## Threshold diagnostics (fitted on this test set: optimistic, not for deployment)

| Model | Mode | Best threshold | Balanced acc. there | Recall at 5% FPR |
|---|---|---|---|---|
| v3 fine-tuned | multi_crop | 0.442 | 67.0% | 15.0% |
| v3 fine-tuned | single_crop | 0.476 | 62.0% | 21.0% |
| Official UnivFD | multi_crop | 0.007 | 64.5% | 10.0% |
| Official UnivFD | single_crop | 0.028 | 57.5% | 8.0% |
