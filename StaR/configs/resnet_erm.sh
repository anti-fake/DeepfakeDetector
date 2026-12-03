#!/bin/bash
# ResNet-50-NoDown ERM baseline on Corvi-LDM (lambda 0). Eight runs: SEED in 42 1 2 3 4 5 6 7.
# Also the warm start of resnet_2s_thresholded.sh (seed 42, final_model.pth).
set -e; source "$(dirname "$0")/_common.sh"
$PY scripts/train_resnet.py --data_root "$RESNET_DATA" --output_dir "$RUNS" --exp_name "resnet_erm_seed$SEED" \
  --lambda_star 0 --k 5 --threshold 0.9 --momentum 0.99 --update_interval 10 \
  --epochs 20 --batch_size 64 --lr 1e-4 --weight_decay 0 --train_ratio 0.9 --crop_size 200 \
  --seed "$SEED" --num_workers "$WORKERS" --device "$DEVICE"
