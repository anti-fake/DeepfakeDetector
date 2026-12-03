#!/bin/bash
# CLIP 1S-StaR (single stage from CLIP weights), thresholded form, lambda 2, t 0.9. SEED in 42 1 2 3 4 5 6 7.
# LAMBDA overrides lambda for the single-seed sweep 2 3 4 5 6 7 8 10 12 15 (seed 42).
set -e; source "$(dirname "$0")/_common.sh"
LAMBDA="${LAMBDA:-2}"
$PY scripts/train_clip.py --data_root "$CLIP_DATA" --output_dir "$RUNS" --exp_name "clip_1s_thr_lambda${LAMBDA}_seed$SEED" \
  --lambda_star "$LAMBDA" --k 5 --threshold 0.9 --momentum 0.99 --update_interval 10 \
  --epochs 20 --batch_size 32 --lr 2e-4 --weight_decay 5e-4 --train_ratio 0.5 \
  --seed "$SEED" --num_workers "$WORKERS" --device "$DEVICE"
