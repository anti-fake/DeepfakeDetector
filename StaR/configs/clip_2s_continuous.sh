#!/bin/bash
# CLIP 2S-StaR, continuous form: warm start from CLIP-ERM seed 42, lambda 19, k 5. SEED in 42 1 2 3 4 5 6 7.
# LAMBDA=0 gives the continuation control (warm start trained 20 more epochs without the penalty).
# Warm-start table: WS in 1 2 3 with SEED in 1 2 3 4 5 6.
set -e; source "$(dirname "$0")/_common.sh"
LAMBDA="${LAMBDA:-19}"
$PY scripts/train_clip.py --data_root "$CLIP_DATA" --output_dir "$RUNS" --exp_name "clip_2s_cont_lambda${LAMBDA}_ws${WS}_seed$SEED" \
  --lambda_star "$LAMBDA" --k 5 --momentum 0.99 --update_interval 10 \
  --epochs 20 --batch_size 32 --lr 2e-4 --weight_decay 5e-4 --train_ratio 0.5 \
  --init_from "$CLIP_ERM_CKPT" --seed "$SEED" --num_workers "$WORKERS" --device "$DEVICE"
