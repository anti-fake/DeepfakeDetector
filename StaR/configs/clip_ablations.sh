#!/bin/bash
# CLIP two-stage ablations (warm start CLIP-ERM seed 42, lambda 19, k 5), SEED in 42 1 2 3 4 5 6 7.
# FORM in thr (t 0.9) or cont; ABL in anti, perp, random, uniform. Unlike the ResNet runs, the CLIP
# random/perp runs keep the stability weights (no --uniform_weights).
set -e; source "$(dirname "$0")/_common.sh"
[ "$WS" = 42 ] || { echo "this config supports the seed-42 warm start only"; exit 1; }
FORM="${FORM:-thr}"; ABL="${ABL:?set ABL to anti, perp, random or uniform}"
case "$ABL" in
  anti) FLAGS="--reverse_stability" ;;
  perp) FLAGS="--perpendicular_directions" ;;
  random) FLAGS="--random_directions" ;;
  uniform) FLAGS="--uniform_weights" ;;
  *) echo "unknown ABL $ABL"; exit 1 ;;
esac
case "$FORM" in thr) FLAGS="$FLAGS --threshold 0.9" ;; cont) ;; *) echo "unknown FORM $FORM (thr or cont)"; exit 1 ;; esac
$PY scripts/train_clip.py --data_root "$CLIP_DATA" --output_dir "$RUNS" --exp_name "clip_2s_${FORM}_${ABL}_seed$SEED" \
  --lambda_star 19 --k 5 --momentum 0.99 --update_interval 10 $FLAGS \
  --epochs 20 --batch_size 32 --lr 2e-4 --weight_decay 5e-4 --train_ratio 0.5 \
  --init_from "$CLIP_ERM_CKPT" --seed "$SEED" --num_workers "$WORKERS" --device "$DEVICE"
