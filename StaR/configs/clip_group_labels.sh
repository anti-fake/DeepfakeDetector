#!/bin/bash
# CLIP two-stage StaR with coarser generator labels (lambda 19, k 5, warm start CLIP-ERM seed 42).
# LABELS=family: progan | adm,glide,vqdm | sdv4,wukong | midjourney (4 groups, effective k 3);
#                FORM in thr, cont; SEED in 42 1 2 3 4 5 6 7.
# LABELS=kmeans: k-means (k 7) on the warm start's features of the generated training images;
#                FORM=thr; SEED in 42 1 2 3.
# The map is built first for the run's split seed (same --data_root, --seed, --train_ratio).
set -e; source "$(dirname "$0")/_common.sh"
[ "$WS" = 42 ] || { echo "this config supports the seed-42 warm start only"; exit 1; }
LABELS="${LABELS:-family}"; FORM="${FORM:-thr}"
case "$LABELS" in family|kmeans) ;; *) echo "unknown LABELS $LABELS (family or kmeans)"; exit 1 ;; esac
case "$FORM" in thr|cont) ;; *) echo "unknown FORM $FORM (thr or cont)"; exit 1 ;; esac
[ "$LABELS" = family ] || [ "$FORM" = thr ] || { echo "LABELS=kmeans supports FORM=thr only"; exit 1; }
MAP="$RUNS/maps/${LABELS}_ws${WS}_seed${SEED}.json"
if [ ! -f "$MAP" ]; then
  if [ "$LABELS" = family ]; then
    $PY scripts/build_group_maps.py --kind family --data_root "$CLIP_DATA" --seed "$SEED" --train_ratio 0.5 --output "$MAP"
  else
    $PY scripts/build_group_maps.py --kind kmeans --data_root "$CLIP_DATA" --seed "$SEED" --train_ratio 0.5 \
      --ckpt "$CLIP_ERM_CKPT" --device "$DEVICE" --num_workers "$WORKERS" --output "$MAP"
  fi
fi
FLAGS=""; [ "$FORM" = thr ] && FLAGS="--threshold 0.9"
$PY scripts/train_clip.py --data_root "$CLIP_DATA" --output_dir "$RUNS" --exp_name "clip_2s_${FORM}_${LABELS}_seed$SEED" \
  --lambda_star 19 --k 5 --momentum 0.99 --update_interval 10 $FLAGS --pseudo_label_file "$MAP" \
  --epochs 20 --batch_size 32 --lr 2e-4 --weight_decay 5e-4 --train_ratio 0.5 \
  --init_from "$CLIP_ERM_CKPT" --seed "$SEED" --num_workers "$WORKERS" --device "$DEVICE"
