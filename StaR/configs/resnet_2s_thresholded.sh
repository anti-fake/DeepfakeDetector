#!/bin/bash
# ResNet-50-NoDown 2S-StaR (same recipe as the single-stage runs): warm start from the seed-42 ERM
# final_model.pth, lambda 15, t 0.9.
# SEED in 42 1 2 3 4 5 6 7 (the warm start is seed 42 for every run; SEED sets the stage-2 split and RNG).
set -e; source "$(dirname "$0")/_common.sh"
$PY scripts/train_resnet.py --data_root "$RESNET_DATA" --output_dir "$RUNS" --exp_name "resnet_2s_thr_seed$SEED" \
  --lambda_star 15 --k 5 --threshold 0.9 --momentum 0.99 --update_interval 10 \
  --epochs 20 --batch_size 64 --lr 1e-4 --weight_decay 0 --train_ratio 0.9 --crop_size 200 \
  --init_from "$RESNET_ERM_CKPT" --seed "$SEED" --num_workers "$WORKERS" --device "$DEVICE"
