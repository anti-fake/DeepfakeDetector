#!/bin/bash
# ResNet-50-NoDown ablations of thresholded 1S-StaR (lambda 15, t 0.9), SEED in 42 1 2 3.
# ABL in: anti (penalize the stable directions), uniform (weight 1 on every direction),
#         random (random orthonormal directions, uniform weights), perp (directions perpendicular to the
#         LDA basis, uniform weights). The ResNet random/perp runs set --uniform_weights; the CLIP ones do not.
set -e; source "$(dirname "$0")/_common.sh"
ABL="${ABL:?set ABL to anti, uniform, random or perp}"
case "$ABL" in
  anti) FLAGS="--reverse_stability" ;;
  uniform) FLAGS="--uniform_weights" ;;
  random) FLAGS="--random_directions --uniform_weights" ;;
  perp) FLAGS="--perpendicular_directions --uniform_weights" ;;
  *) echo "unknown ABL $ABL"; exit 1 ;;
esac
$PY scripts/train_resnet.py --data_root "$RESNET_DATA" --output_dir "$RUNS" --exp_name "resnet_thr_${ABL}_seed$SEED" \
  --lambda_star 15 --k 5 --threshold 0.9 --momentum 0.99 --update_interval 10 $FLAGS \
  --epochs 20 --batch_size 64 --lr 1e-4 --weight_decay 0 --train_ratio 0.9 --crop_size 200 \
  --seed "$SEED" --num_workers "$WORKERS" --device "$DEVICE"
