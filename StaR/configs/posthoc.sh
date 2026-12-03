#!/bin/bash
# Post-hoc projection baselines (LDA / SLDA / TSLDA / LEACE-style) on the eight ERM checkpoints of one backbone.
# BACKBONE=resnet (final_model.pth, split 0.9) or clip (best_model.pth, split 0.5). Output: results/posthoc_<backbone>.csv
set -e; source "$(dirname "$0")/_common.sh"
BACKBONE="${BACKBONE:?set BACKBONE to resnet or clip}"
if [ "$BACKBONE" = resnet ]; then
  CKPTS=""; for s in 42 1 2 3 4 5 6 7; do CKPTS="$CKPTS $RUNS/resnet_erm_seed$s/final_model.pth"; done
  ROOT="$RESNET_DATA"; RATIO=0.9
  OOD="synthbuster:data/synthbuster:flat wildrf:data/wildrf:wildrf cocoai_val:data/cocoai_val:flat genimage:data/genimage:flat \
       ldmfakedetect:data/ldmfakedetect:flat chameleon:data/chameleon_wrf:wildrf commfor:data/commfor:flat"
else
  CKPTS=""; for s in 42 1 2 3 4 5 6 7; do CKPTS="$CKPTS $RUNS/clip_erm_seed$s/best_model.pth"; done
  ROOT="$CLIP_DATA"; RATIO=0.5
  OOD="synthbuster:data/synthbuster:flat wildrf:data/wildrf:wildrf cocoai_val:data/cocoai_val:flat ldmfakedetect:data/ldmfakedetect:flat"
fi
$PY scripts/posthoc_baselines.py --backbone "$BACKBONE" --erm_ckpts $CKPTS --train_root "$ROOT" --train_ratio $RATIO \
  --seed 42 --k 5 --tslda_threshold 0.5 --ood $OOD --crop_size 200 --device "$DEVICE" --num_workers "$WORKERS" \
  --output "results/posthoc_${BACKBONE}.csv"
