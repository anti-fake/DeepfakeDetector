#!/bin/bash
# CLIP-ERM (lambda 0): the baseline of the CLIP tables and the warm start of every two-stage CLIP run.
# Eight runs: SEED in 42 1 2 3 4 5 6 7. The paper evaluates best_model.pth.
set -e; source "$(dirname "$0")/_common.sh"
$PY scripts/train_clip.py --data_root "$CLIP_DATA" --output_dir "$RUNS" --exp_name "clip_erm_seed$SEED" \
  --lambda_star 0 --k 5 --momentum 0.99 --update_interval 10 \
  --epochs 20 --batch_size 32 --lr 2e-4 --weight_decay 5e-4 --train_ratio 0.5 \
  --seed "$SEED" --num_workers "$WORKERS" --device "$DEVICE"
