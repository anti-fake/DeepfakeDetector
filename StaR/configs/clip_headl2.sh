#!/bin/bash
# CLIP classifier-only L2 control: warm start CLIP-ERM seed 42, lambda 0, head_l2 in 0.001 0.01 0.1.
# SEED in 42 1 2 3 4 5 6 7.
set -e; source "$(dirname "$0")/_common.sh"
[ "$WS" = 42 ] || { echo "this config supports the seed-42 warm start only"; exit 1; }
HEAD_L2="${HEAD_L2:-0.01}"
$PY scripts/train_clip.py --data_root "$CLIP_DATA" --output_dir "$RUNS" --exp_name "clip_2s_headl2${HEAD_L2}_seed$SEED" \
  --lambda_star 0 --k 5 --head_l2 "$HEAD_L2" --momentum 0.99 --update_interval 10 \
  --epochs 20 --batch_size 32 --lr 2e-4 --weight_decay 5e-4 --train_ratio 0.5 \
  --init_from "$CLIP_ERM_CKPT" --seed "$SEED" --num_workers "$WORKERS" --device "$DEVICE"
