# v1 changelog

Stage 1 of [the journey](../JOURNEY.md). The commit-by-commit record; for
what this stage taught us, see the [stage report](RETROSPECTIVE.md).

Reconstructed from the Git history. Sub-versions group commits that served
one goal. Commit hashes link the text to `git show <hash>`.

## v1.3: shared Google Drive training and Kaggle notebook (12 – 14 Sep 2026)

Goal: let the team train from one shared Drive folder and continue on Kaggle.

| Commit | Author | Change |
|---|---|---|
| `08c2202` | shaheerzafarr | `new.yaml` and `config_colab_shared.yaml` for training from a shared Drive folder, with automatic path resolution |
| `6a6cfe9` | shaheerzafarr | Checkpoint auto-discovery on Drive, with clearer messages in `load_checkpoint` |
| `f7e2e96` | shaheerzafarr | Safety backup in `save_checkpoint`, so a checkpoint with more steps is never overwritten |
| `b3e8a97`, `e43af69` | shaheerzafarr | Support a Drive shortcut folder; automatically pick the checkpoint with the highest step |
| `375de80` | shaheerzafarr | **Fix `Errno 95`**: shortcut ("shared with me") folders are read-only through the Drive mount, so writable paths stay in MyDrive and checkpoints are only *read* from the shortcut |
| `a91b3b2` | shaheerzafarr | `train_kaggle.ipynb`; Kaggle config synced with Colab |
| `350643e` | shaheerzafarr | Kaggle dataset path fixed to `/kaggle/input/datasets/awsaf49/artifact-dataset` (**last v1 commit**) |

## v1.2: Colab throughput and resilience (6 – 10 Sep 2026)

Goal: make long runs on free Colab and Kaggle GPUs survive and go faster.

| Commit | Author | Change |
|---|---|---|
| `ee93ba5`, `502d5dd` | sarimzafarr | `config_colab.yaml` with outputs persisted on Google Drive |
| `a8dadd5`, `f0fb6a9` | sarimzafarr | Batch size 32 on Colab / Kaggle |
| `6a0faf9` | sarimzafarr | Ignore CSVs and checkpoints that exceed GitHub's file-size limits |
| `0acc978` | sarimzafarr | Vectorised pandas metadata indexing (−264 lines; indexing 2.5M rows was slow) |
| `5d672d1`, `cbae6ff` | sarimzafarr | `--resume` and checkpoint discovery in Kaggle inputs, without scanning the 2.5M dataset files |
| `8c285ef` | sarimzafarr | Retry and fallback when an image fails to load, instead of crashing the DataLoader |
| `1a7cabe` | sarimzafarr | `num_workers: 0` on Colab: reading from the Google Drive FUSE mount locked up worker processes |
| `e27ff77` | sarimzafarr | Detect the unzipped 33-folder dataset on Colab's local disk; `--root` override |
| `757f4e2` | sarimzafarr | Batch 64, 2 workers, pinned memory and prefetching for throughput |

## v1.1: Leaving the laptop: DINOv2, Kaggle and resumable training (30 Aug – 5 Sep 2026)

Goal: training locally was impractical, so it moved to cloud GPUs.

| Commit | Author | Change |
|---|---|---|
| `8914652` | sarimzafarr | Stopped tracking the 1.5M-line ArtiFact metadata CSVs. **Semantic expert changed from DINOv3 ViT-S/16 to `facebook/dinov2-small`** (the reason is not recorded in the commit). `samples_per_epoch` / `validation_samples` added, so an "epoch" can be a random subset |
| `d60b6ce`, `1b3891a` | sarimzafarr | `config_kaggle.yaml`, `train_colab.ipynb`, README and `requirements.txt` |
| `51d2bfd` | sarimzafarr | Kaggle dataset root path |
| `e1a5aa0` | sarimzafarr | Fixed a `NameError` (scheduler) when saving checkpoints inside `train_one_epoch` |
| `5988995` | sarimzafarr | **Resume at the exact batch step** with instant fast-forward, because sessions ended mid-epoch |

## v1.0: First model (16 Aug 2026)

Goal: a first end-to-end detector on ArtiFact.

| Commit | Author | Change |
|---|---|---|
| `d61c90e` | shaheerzafarr | Initial commit |
| `9959da3` | shaheerzafarr | Folder structure and a 3,126-line `train.py`: metadata indexing for all 33 ArtiFact sources, stratified random split, the four-expert fusion model (DINOv3 + ConvNeXt V2 + high-pass + FFT), training with an auxiliary generator head, checkpoints and CSV logs |
| `1e4329b` | shaheerzafarr | Added the ArtiFact metadata CSVs to the repository (≈1.5M lines) |
| `c825a81` | shaheerzafarr | Full `config.yaml`: 90/5/5 split, `batch_size: 1` with 8-step accumulation, 20 epochs, backbones frozen for 2 epochs |
