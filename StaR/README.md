# StaR: stability-weighted regularization for AI-generated image detectors

Code for "Stability-Weighted Direction Regularization Disentangles Generator
Shortcuts from Detection Signal" (NeurIPS 2026),
https://neurips.cc/virtual/2026/loc/sydney/poster/155837

StaR scores generator-discriminative LDA directions by
leave-one-generator-out stability and penalizes the classifier along the
unstable ones. This repository holds the training and evaluation code for
ResNet-50-NoDown on the Corvi-LDM corpus and CLIP ViT-L/14 on a GenImage
subset, with the ERM baselines, the L2 controls, the ablations and the
post-hoc baselines of the paper. The EFFORT baseline, the released detectors
of Table 1 and the analysis scripts are not included.

## Method

1. Keep a running centroid of the backbone features of each training
   generator. The top-k right singular vectors of the centered centroids are
   the LDA directions that separate the generators.
2. Recompute the directions with each generator left out. The stability
   `s_i` of a direction is its largest absolute inner product with the
   directions of a leave-one-out basis, minimized over the left-out
   generators.
3. Penalize the classifier weight `w` along the unstable directions with
   `sum_i omega_i (v_i . w)^2 / ||w||^2`, where `omega_i = max(1 - s_i, 0)`
   (continuous form) or `omega_i = 1[s_i < t]` (thresholded form).

1S-StaR trains with the penalty from the pretrained backbone. 2S-StaR starts
from an ERM checkpoint. The regularizer is in `star/regularizer.py`.

## Installation

Python 3.10 with the pinned packages:

```
pip install -r requirements.txt
```

`openai/clip-vit-large-patch14` (Hugging Face hub, revision `32bd642`) and torchvision's
ImageNet V1 `resnet50-19c8e357.pth` are downloaded on first use. No trained
checkpoints are released.

## Data

DATA.md describes how to build `data/corvi_ldm_corpus` (ResNet) and
`data/genimage` (CLIP) and gives the layout, counts and source of each
benchmark folder. The two training-corpus paths can be changed with
`RESNET_DATA` and `CLIP_DATA` (`configs/_common.sh`). The benchmark folders
are read from `data/`.

## Training

Each training file in `configs/` holds the arguments of one configuration
of the paper or of one group of ablations and sweeps. Run them from this
folder (`StaR/`). The paper uses `SEED` 42 and 1 to 7. Each run writes to
`runs/<name>/`. `configs/_common.sh` also reads `PY` (interpreter), `RUNS`
(output folder), `DEVICE`, `WORKERS`, `WS` (seed of the CLIP warm start) and
`CLIP_ERM_CKPT` / `RESNET_ERM_CKPT` (warm-start checkpoints).

```
SEED=42 configs/resnet_erm.sh               # ResNet-50-NoDown ERM baseline
SEED=42 configs/resnet_thresholded.sh       # 1S-StaR, thresholded (lambda 15, t 0.9)
SEED=42 configs/resnet_continuous.sh        # 1S-StaR, continuous (lambda 15)
SEED=42 configs/resnet_2s_thresholded.sh    # 2S-StaR from the seed-42 ERM checkpoint

SEED=42 configs/clip_erm.sh                 # CLIP-ERM, baseline and warm start
SEED=42 configs/clip_2s_continuous.sh       # 2S-StaR, continuous (lambda 19)
SEED=42 configs/clip_2s_thresholded.sh      # 2S-StaR, thresholded (lambda 19, t 0.9)
SEED=42 configs/clip_1s_thresholded.sh      # 1S-StaR, thresholded (lambda 2, t 0.9)
```

Two-stage CLIP runs start from `runs/clip_erm_seed42/best_model.pth` and
the two-stage ResNet run from `runs/resnet_erm_seed42/final_model.pth`, so
train the seed-42 ERM runs first. The ablations, controls and sweeps use the other
files in `configs/`. The header of each file lists its options, grids and
seeds.

## Evaluation

`configs/eval_all.sh` evaluates one run on the paper's benchmarks and writes
one JSON per benchmark to `results/`. The reported number is `overall_auc`
(real vs. all generated images).

```
RUN=resnet_thr_seed42 BACKBONE=resnet configs/eval_all.sh
RUN=clip_2s_thr_lambda19_k5_t0.9_aggmin_ws42_seed42 BACKBONE=clip configs/eval_all.sh
JPEG_QF=70 RUN=clip_erm_seed42 BACKBONE=clip configs/eval_all.sh    # JPEG robustness: 90, 70, 50
BACKBONE=clip configs/posthoc.sh            # LDA / SLDA / TSLDA / LEACE-style on the eight ERM checkpoints
```

With `JPEG_QF`, each image is re-encoded after the resize and crop, before
normalization, and the result files get the suffix `_jq<quality>`
(summarize them with `--benches synthbuster_jq70 ...`). ResNet models are
evaluated on a 200x200 center crop at native resolution. Smaller images are
zero-padded.

`scripts/summarize.py` prints the per-run averages, the mean and SD across
runs, the two-sided Welch t-test and the one-sided F-test of the baseline
variance over the method variance:

```
STAR=$(for s in 42 1 2 3 4 5 6 7; do echo clip_2s_thr_lambda19_k5_t0.9_aggmin_ws42_seed$s; done)
ERM=$(for s in 42 1 2 3 4 5 6 7; do echo clip_erm_seed$s; done)
python scripts/summarize.py --results_dir results --runs $STAR --compare_runs $ERM \
    --benches synthbuster wildrf cocoai_val ldmfakedetect
```

Avg.(4) is synthbuster, wildrf, cocoai_val and ldmfakedetect for CLIP, and
synthbuster, wildrf, cocoai_val and genimage for ResNet. Avg.(6) is
synthbuster, wildrf, cocoai_val, ldmfakedetect, chameleon and commfor for
both backbones.

`configs/posthoc.sh` writes `results/posthoc_<backbone>.csv` with one row
per checkpoint, benchmark and method. The paper's post-hoc rows are the mean
and SD over the checkpoints, tested on the within-checkpoint differences
from the `erm` rows.

## Reproduction details

### Checkpoint selection

ResNet runs are evaluated at `final_model.pth` (after the last of the 20
epochs), CLIP runs at `best_model.pth` (highest mean validation AUC).
`--seed` sets the model initialization and the train/validation split.

### ResNet augmentation

The augmentation runs at native resolution. Each operation is drawn
independently.

| Operation | Parameters | p |
|---|---|---|
| Random resized crop to 256x256 | area scale 0.08 to 1, aspect ratio 0.75 to 1.33 | 0.2 |
| Color jitter | brightness, contrast, saturation 0.4, hue 0.1 | 0.8 |
| Grayscale | | 0.2 |
| Cutout | one 48x48 hole, fill 128 | 0.2 |
| Gaussian noise | `GaussNoise(var_limit=(10, 50))` | 0.2 |
| Gaussian blur | sigma uniform in [0, 3] | 0.5 |
| JPEG recompression | quality uniform in {30..100}, OpenCV or PIL encoder | 0.5 |
| Rotation | random multiple of 90 degrees | 1 |
| Horizontal flip | | 0.5 |
| Random crop | 200x200 | 1 |

albumentations is pinned to 1.4.24 because the noise strength depends on the
version. This version applies `var_limit=(10, 50)` with a standard deviation
of about 50 to 113 gray levels before clipping. The Gaussian-noise and
cutout draws are not controlled by `--seed`, and the DataLoader workers
share one random stream for these two operations.

CLIP training uses Resize-224, CenterCrop-224 and a horizontal flip.

### Recompute counts

The basis and the stability scores are recomputed every 10
batches, counted from the start of each epoch. That is 507 times per epoch
for ResNet (5,062 batches) and 61 times for CLIP (603 batches).

### Sweep grids

| Sweep | Values | Seeds |
|---|---|---|
| CLIP 2S lambda | 5, 10, 15, 16, 17, 18, 19, 20, 30, 50 | 42, 1 to 7 |
| CLIP 2S k | 1, 3, 5, 6 | 42, 1 to 7 |
| CLIP 2S t | 0.5, 0.7, 0.9 | 42, 1 to 7 |
| CLIP 1S lambda | 2, 3, 4, 5, 6, 7, 8, 10, 12, 15 | 42 |
| CLIP classifier-only L2 | 0.001, 0.01, 0.1 | 42, 1 to 7 |
| ResNet lambda check | 10, 15, 25 | 42, 1 to 3 |
| ResNet classifier-only L2 | 0.001, 0.01 | 42, 1 to 7 |
| ResNet weight decay | 0.0001, 0.001, 0.005, 0.01, 0.05, 0.1 | 42 |

### Post-hoc baselines

Features are taken from the seed-42 training split of
the corpus for all eight ERM checkpoints. For ResNet the script keeps
min(k, K) = 5 directions, one more than the K-1 the regularizer uses. The
fifth has a zero singular value.

## Tests

```
python tests/test_regularizer.py    # unit tests of the regularizer
```

## License

CC BY-NC 4.0 (see LICENSE).
The two files in `star/third_party/` are adapted from Apache-2.0 code and
stay under that license. THIRD_PARTY.md lists the source URLs and license
names of the datasets, backbones and baselines.
