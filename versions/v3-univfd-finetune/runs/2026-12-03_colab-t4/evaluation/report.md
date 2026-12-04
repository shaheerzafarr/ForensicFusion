# Evaluation report - split `test`

- Images: 20003 (2872 real / 17131 AI-generated)
- AI generators **unseen** in training: cips, denoising_diffusion_gan, gansformer, glide, latent_diffusion, mat, palette, projected_gan, sfhq, stylegan3, vq_diffusion
- AI generators seen in training: big_gan, cycle_gan, ddpm, face_synthetics, gau_gan, lama, pro_gan, stable_diffusion, star_gan, stylegan2, taming_transformer
- Real sources unseen in training: landscape, metfaces

> **official_univfd**: Official UnivFD: CLIP ViT-L/14 + fc_weights.pth (trained on ProGAN/LSUN only).

## Summary

Positive class = AI-generated. FPR = share of real photographs flagged as AI-generated. Threshold-dependent metrics use each model's calibrated threshold.

| Model | Version | ROC-AUC | ROC-AUC unseen | AP | Accuracy | Precision | Recall | F1 | FPR | Threshold |
|---|---|---|---|---|---|---|---|---|---|---|
| official_univfd | `univfd-official-fc_weights` | 0.8195 | 0.8191 | 0.9632 | 51.7% | 98.0% | 44.6% | 61.3% | 5.4% | 0.490 |
| finetuned | `univfd-stage2-20261203-fa94fc89` | 0.9487 | 0.9456 | 0.9909 | 86.6% | 98.3% | 85.9% | 91.7% | 9.1% | 0.483 |

## Confusion matrices

| Model | TN (real ok) | FP (real flagged) | FN (AI missed) | TP (AI caught) |
|---|---|---|---|---|
| official_univfd | 2717 | 155 | 9497 | 7634 |
| finetuned | 2610 | 262 | 2416 | 14715 |

## Per AI generator

ROC-AUC against all real test images / recall at the threshold.

| Generator | Seen in training | official_univfd | finetuned |
|---|---|---|---|
| big_gan | yes | 0.9239 / 75.6% | 0.9962 / 98.8% |
| cips | **no** | 0.7638 / 25.4% | 0.9856 / 96.2% |
| cycle_gan | yes | 0.9297 / 75.2% | 0.9946 / 99.3% |
| ddpm | yes | 0.8814 / 51.9% | 0.9949 / 96.3% |
| denoising_diffusion_gan | **no** | 0.8873 / 49.2% | 0.9701 / 90.9% |
| face_synthetics | yes | 0.4261 / 3.4% | 0.9987 / 100.0% |
| gansformer | **no** | 0.9017 / 61.9% | 0.9938 / 98.7% |
| gau_gan | yes | 0.9853 / 92.5% | 0.9991 / 100.0% |
| glide | **no** | 0.8305 / 51.5% | 0.9096 / 77.2% |
| lama | yes | 0.6961 / 25.1% | 0.8875 / 70.9% |
| latent_diffusion | **no** | 0.7882 / 39.2% | 0.9295 / 79.9% |
| mat | **no** | 0.7718 / 40.1% | 0.9204 / 75.2% |
| palette | **no** | 0.8351 / 39.9% | 0.9509 / 84.1% |
| pro_gan | yes | 0.9934 / 96.6% | 0.9977 / 99.3% |
| projected_gan | **no** | 0.8956 / 59.0% | 0.9600 / 89.4% |
| sfhq | **no** | 0.7674 / 28.1% | 0.9681 / 89.9% |
| stable_diffusion | yes | 0.5338 / 9.6% | 0.9681 / 91.1% |
| star_gan | yes | 0.9757 / 88.9% | 0.9998 / 100.0% |
| stylegan2 | yes | 0.8050 / 40.4% | 0.9745 / 91.4% |
| stylegan3 | **no** | 0.6882 / 24.2% | 0.8536 / 66.3% |
| taming_transformer | yes | 0.9067 / 64.2% | 0.9779 / 95.0% |
| vq_diffusion | **no** | 0.8808 / 56.9% | 0.9605 / 87.5% |

## False positives per real source

| Real source | Seen in training | official_univfd | finetuned |
|---|---|---|---|
| afhq | yes | 3.5% | 0.0% |
| celebahq | yes | 12.0% | 7.4% |
| coco | yes | 5.5% | 5.5% |
| cycle_gan | yes | 4.9% | 3.1% |
| ffhq | yes | 5.4% | 1.8% |
| imagenet | yes | 5.4% | 3.4% |
| landscape | **no** | 6.2% | 12.1% |
| lsun | yes | 3.5% | 7.7% |
| metfaces | **no** | 0.8% | 12.7% |
| pro_gan | yes | 4.6% | 11.9% |

## Robustness

Same stratified subset for every model and perturbation. Cells: ROC-AUC / recall / FPR.

| Perturbation | official_univfd | finetuned |
|---|---|---|
| clean | 0.8366 / 45.2% / 4.5% | 0.9438 / 84.6% / 10.8% |
| jpeg_q95 | 0.8333 / 40.5% / 3.1% | 0.9362 / 84.8% / 13.2% |
| jpeg_q75 | 0.8152 / 44.9% / 6.9% | 0.9319 / 84.6% / 17.0% |
| jpeg_q50 | 0.7864 / 44.5% / 8.0% | 0.9062 / 81.1% / 16.3% |
| resize_x0.75 | 0.8167 / 44.5% / 6.9% | 0.9238 / 86.0% / 16.7% |
| resize_x0.5 | 0.7721 / 43.4% / 10.1% | 0.9090 / 79.7% / 13.9% |
| blur_s1.0 | 0.7932 / 57.7% / 14.2% | 0.9181 / 83.4% / 16.3% |
| blur_s2.0 | 0.6336 / 57.7% / 41.0% | 0.8545 / 77.8% / 22.6% |
| noise_s5.0 | 0.8120 / 60.2% / 14.6% | 0.9128 / 79.3% / 13.5% |
| noise_s10.0 | 0.7814 / 66.5% / 24.3% | 0.8846 / 79.9% / 18.4% |
| short_side_256 | 0.8464 / 55.9% / 8.7% | 0.9309 / 80.3% / 11.1% |
| short_side_512 | 0.7259 / 57.9% / 28.5% | 0.8388 / 74.9% / 22.9% |
| short_side_1024 | 0.5928 / 77.3% / 65.3% | 0.6628 / 84.2% / 65.3% |

## By native resolution (shorter side)

Cells: ROC-AUC / accuracy / n.

| Bin | official_univfd | finetuned |
|---|---|---|
| short_side_0-255 | 0.8195 / 51.7% / 20003 | 0.9487 / 86.6% / 20003 |

## Calibration

| Model | Temperature | Threshold | Source | ECE (test) | Brier (test) |
|---|---|---|---|---|---|
| official_univfd | 50.000 | 0.490 | fitted on validation split | 0.3701 | 0.2551 |
| finetuned | 4.842 | 0.483 | fitted on validation split | 0.2107 | 0.1185 |

## Comparison against the first model

- **finetuned** vs official_univfd: ROC-AUC on unseen generators 0.8191 → 0.9456 (Δ +0.1265); FPR 5.4% → 9.1%.

## Caveats

- Probabilities are calibrated on the validation split. A score of 0.94 is the model's estimate under that data distribution, not proof that an image is AI-generated.
- Performance on generators absent from this report (new releases, heavy editing, screenshots) is unknown.
- Differences of a few thousandths of AUC on small test sets are within noise.
