#!/bin/bash
# CLIP 2S-StaR, thresholded form: warm start from CLIP-ERM seed 42 (WS=42), lambda 19, t 0.9, k 5.
# Main-table runs: SEED in 42 1 2 3 4 5 6 7. Sweeps (seeds 42 1 2 3 4 5 6 7): LAMBDA in 5 10 15 16 17 18 19 20 30 50;
# K (number of directions) in 1 3 5 6; T in 0.5 0.7 0.9. AGG=mean gives the mean-aggregation runs (seeds 42 1 2 3).
# Warm-start table: WS in 1 2 3 with SEED in 1 2 3 4 5 6.
set -e; source "$(dirname "$0")/_common.sh"
LAMBDA="${LAMBDA:-19}"; K="${K:-5}"; T="${T:-0.9}"; AGG="${AGG:-min}"
NAME="clip_2s_thr_lambda${LAMBDA}_k${K}_t${T}_agg${AGG}_ws${WS}_seed$SEED"
$PY scripts/train_clip.py --data_root "$CLIP_DATA" --output_dir "$RUNS" --exp_name "$NAME" \
  --lambda_star "$LAMBDA" --k "$K" --threshold "$T" --stability_agg "$AGG" --momentum 0.99 --update_interval 10 \
  --epochs 20 --batch_size 32 --lr 2e-4 --weight_decay 5e-4 --train_ratio 0.5 \
  --init_from "$CLIP_ERM_CKPT" --seed "$SEED" --num_workers "$WORKERS" --device "$DEVICE"
