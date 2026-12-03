#!/bin/bash
# ResNet-50-NoDown 1S-StaR, thresholded form: lambda 15, t 0.9, k 5 (capped at 4). SEED in 42 1 2 3 4 5 6 7.
# LAMBDA overrides lambda for the four-seed check: 10, 15, 25 at seeds 42 1 2 3.
set -e; source "$(dirname "$0")/_common.sh"
LAMBDA="${LAMBDA:-15}"
NAME="resnet_thr_seed$SEED"; [ "$LAMBDA" != "15" ] && NAME="resnet_thr_lambda${LAMBDA}_seed$SEED"
$PY scripts/train_resnet.py --data_root "$RESNET_DATA" --output_dir "$RUNS" --exp_name "$NAME" \
  --lambda_star "$LAMBDA" --k 5 --threshold 0.9 --momentum 0.99 --update_interval 10 \
  --epochs 20 --batch_size 64 --lr 1e-4 --weight_decay 0 --train_ratio 0.9 --crop_size 200 \
  --seed "$SEED" --num_workers "$WORKERS" --device "$DEVICE"
