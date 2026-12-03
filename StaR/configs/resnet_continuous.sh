#!/bin/bash
# ResNet-50-NoDown 1S-StaR, continuous form: lambda 15, k 5, no threshold. SEED in 42 1 2 3 4 5 6 7.
set -e; source "$(dirname "$0")/_common.sh"
$PY scripts/train_resnet.py --data_root "$RESNET_DATA" --output_dir "$RUNS" --exp_name "resnet_cont_seed$SEED" \
  --lambda_star 15 --k 5 --momentum 0.99 --update_interval 10 \
  --epochs 20 --batch_size 64 --lr 1e-4 --weight_decay 0 --train_ratio 0.9 --crop_size 200 \
  --seed "$SEED" --num_workers "$WORKERS" --device "$DEVICE"
