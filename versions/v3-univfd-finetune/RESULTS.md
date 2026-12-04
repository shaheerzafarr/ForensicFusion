# v3 results

Model `univfd-stage2-20261203-fa94fc89`. Source:
[`runs/2026-12-03_colab-t4/evaluation/report.md`](runs/2026-12-03_colab-t4/evaluation/report.md), from the Colab run of 3 Dec 2026.

## Test set

- **20,003 images** (2,872 real / 17,131 AI): a stratified sample of the
  held-out test split.
- **AI generators never seen in training (11):** cips,
  denoising_diffusion_gan, gansformer, glide, latent_diffusion, mat, palette,
  projected_gan, sfhq, stylegan3, vq_diffusion.
- **Real sources never seen in training (2):** landscape, metfaces.
- Every model's threshold was fitted on the validation split, never on test.

## Summary

| Model | ROC-AUC | ROC-AUC (unseen generators) | AP | Accuracy | Precision | Recall | F1 | FPR |
|---|---|---|---|---|---|---|---|---|
| Official UnivFD | 0.820 | 0.819 | 0.963 | 51.7% | 98.0% | 44.6% | 61.3% | 5.4% |
| **v3 fine-tuned** | **0.949** | **0.946** | **0.991** | **86.6%** | 98.3% | **85.9%** | **91.7%** | 9.1% |

FPR is the share of real photographs wrongly flagged as AI-generated.

| Confusion matrix | Real kept as real | Real flagged | AI missed | AI caught |
|---|---|---|---|---|
| Official UnivFD | 2,717 | 155 | 9,497 | 7,634 |
| v3 fine-tuned | 2,610 | 262 | 2,416 | 14,715 |

## Per AI generator

ROC-AUC against all real test images / recall at the calibrated threshold.

| Generator | Seen in training | Official UnivFD | v3 fine-tuned |
|---|---|---|---|
| cips | **no** | 0.764 / 25.4% | 0.986 / 96.2% |
| denoising_diffusion_gan | **no** | 0.887 / 49.2% | 0.970 / 90.9% |
| gansformer | **no** | 0.902 / 61.9% | 0.994 / 98.7% |
| glide | **no** | 0.831 / 51.5% | 0.910 / 77.2% |
| latent_diffusion | **no** | 0.788 / 39.2% | 0.930 / 79.9% |
| mat | **no** | 0.772 / 40.1% | 0.920 / 75.2% |
| palette | **no** | 0.835 / 39.9% | 0.951 / 84.1% |
| projected_gan | **no** | 0.896 / 59.0% | 0.960 / 89.4% |
| sfhq | **no** | 0.767 / 28.1% | 0.968 / 89.9% |
| stylegan3 | **no** | 0.688 / 24.2% | 0.854 / 66.3% |
| vq_diffusion | **no** | 0.881 / 56.9% | 0.961 / 87.5% |
| big_gan | yes | 0.924 / 75.6% | 0.996 / 98.8% |
| cycle_gan | yes | 0.930 / 75.2% | 0.995 / 99.3% |
| ddpm | yes | 0.881 / 51.9% | 0.995 / 96.3% |
| face_synthetics | yes | 0.426 / 3.4% | 0.999 / 100.0% |
| gau_gan | yes | 0.985 / 92.5% | 0.999 / 100.0% |
| lama | yes | 0.696 / 25.1% | 0.888 / 70.9% |
| pro_gan | yes | 0.993 / 96.6% | 0.998 / 99.3% |
| stable_diffusion | yes | 0.534 / 9.6% | 0.968 / 91.1% |
| star_gan | yes | 0.976 / 88.9% | 1.000 / 100.0% |
| stylegan2 | yes | 0.805 / 40.4% | 0.975 / 91.4% |
| taming_transformer | yes | 0.907 / 64.2% | 0.978 / 95.0% |

## False positives per real source

| Real source | Seen in training | Official UnivFD | v3 fine-tuned |
|---|---|---|---|
| afhq | yes | 3.5% | 0.0% |
| celebahq | yes | 12.0% | 7.4% |
| coco | yes | 5.5% | 5.5% |
| cycle_gan (real half) | yes | 4.9% | 3.1% |
| ffhq | yes | 5.4% | 1.8% |
| imagenet | yes | 5.4% | 3.4% |
| lsun | yes | 3.5% | 7.7% |
| pro_gan (real half) | yes | 4.6% | 11.9% |
| landscape | **no** | 6.2% | 12.1% |
| metfaces | **no** | 0.8% | 12.7% |

## Robustness

The same stratified subset is used for every model and perturbation. Cells
show ROC-AUC / recall / FPR.

| Perturbation | Official UnivFD | v3 fine-tuned |
|---|---|---|
| clean | 0.837 / 45.2% / 4.5% | 0.944 / 84.6% / 10.8% |
| JPEG q95 | 0.833 / 40.5% / 3.1% | 0.936 / 84.8% / 13.2% |
| JPEG q75 | 0.815 / 44.9% / 6.9% | 0.932 / 84.6% / 17.0% |
| JPEG q50 | 0.786 / 44.5% / 8.0% | 0.906 / 81.1% / 16.3% |
| resize ×0.75 | 0.817 / 44.5% / 6.9% | 0.924 / 86.0% / 16.7% |
| resize ×0.5 | 0.772 / 43.4% / 10.1% | 0.909 / 79.7% / 13.9% |
| blur σ=1 | 0.793 / 57.7% / 14.2% | 0.918 / 83.4% / 16.3% |
| blur σ=2 | 0.634 / 57.7% / 41.0% | 0.855 / 77.8% / 22.6% |
| noise σ=5 | 0.812 / 60.2% / 14.6% | 0.913 / 79.3% / 13.5% |
| noise σ=10 | 0.781 / 66.5% / 24.3% | 0.885 / 79.9% / 18.4% |
| shorter side → 256 px | 0.846 / 55.9% / 8.7% | 0.931 / 80.3% / 11.1% |
| shorter side → 512 px | 0.726 / 57.9% / 28.5% | 0.839 / 74.9% / 22.9% |
| shorter side → 1024 px | 0.593 / 77.3% / 65.3% | 0.663 / 84.2% / 65.3% |

## Calibration

| Model | Temperature | Threshold | ECE (test) | Brier (test) |
|---|---|---|---|---|
| Official UnivFD | 50.0 | 0.490 | 0.370 | 0.255 |
| v3 fine-tuned | 4.84 | 0.483 | 0.211 | 0.119 |

## Training curve (validation)

| Step | ROC-AUC | ROC-AUC (unseen) | FPR |
|---|---|---|---|
| Official UnivFD head | 0.760 | 0.738 | 1.0% |
| Stage 1, best (head only, epoch 12 of 17) | 0.848 | 0.814 | 7.7% |
| Stage 2, epoch 1 | 0.898 | 0.869 | 3.2% |
| Stage 2, epoch 2 | 0.913 | 0.887 | 2.7% |
| **Stage 2, epoch 3 (selected)** | **0.916** | **0.890** | 4.1% |
| Stage 2, epoch 4 | 0.916 | 0.891 | 3.0% |
| Stage 2, epoch 5 | 0.917 | 0.891 | 3.4% |

Epochs 4 and 5 did not beat epoch 3 by the required margin (0.001), so
epoch 3 was kept.

## Reading these numbers

- **Generalisation holds:** ROC-AUC on unseen generators (0.946) is almost
  the same as overall (0.949).
- **Weakest generators:** stylegan3 (66% recall), lama (71%, an inpainting
  tool), mat (75%, inpainting), glide (77%), latent_diffusion (80%).
- **The false-positive rate is above the 5% target** on test (9.1%), driven
  by real sources the model never saw (landscape, metfaces) and by the
  pro_gan real half.
- **Large images are the biggest risk.** Up-scaling test images to a
  1024 px shorter side makes both models flag 65% of real photos. All
  training data is about 200 px. See the [retrospective](RETROSPECTIVE.md).
