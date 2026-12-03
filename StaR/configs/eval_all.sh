#!/bin/bash
# Evaluate one run on the paper's benchmarks: RUN=<run name> BACKBONE=resnet|clip [CKPT=best_model.pth]
# Writes results/ood_<run>_<bench>.json. Benchmarks (see DATA.md): synthbuster, wildrf, cocoai_val, ldmfakedetect,
# chameleon, commfor, and genimage for the ResNet models (the CLIP training corpus is OOD for them).
# JPEG_QF=<quality> re-encodes every image after the resize and crop (results get the suffix _jq<quality>).
# A missing benchmark folder is an error unless ALLOW_PARTIAL=1.
set -e; source "$(dirname "$0")/_common.sh"
RUN="${RUN:?set RUN to a run name}"; BACKBONE="${BACKBONE:?set BACKBONE to resnet or clip}"
DEFAULT_CKPT=best_model.pth; [ "$BACKBONE" = resnet ] && DEFAULT_CKPT=final_model.pth
CKPT="$RUNS/$RUN/${CKPT:-$DEFAULT_CKPT}"
JQ="${JPEG_QF:+--jpeg_qf $JPEG_QF}"; SUFFIX="${JPEG_QF:+_jq$JPEG_QF}"
BENCHES="synthbuster:data/synthbuster:flat wildrf:data/wildrf:wildrf cocoai_val:data/cocoai_val:flat \
         ldmfakedetect:data/ldmfakedetect:flat chameleon:data/chameleon_wrf:wildrf commfor:data/commfor:flat"
[ "$BACKBONE" = resnet ] && BENCHES="$BENCHES genimage:data/genimage:flat"
for spec in $BENCHES; do
  IFS=: read -r NAME ROOT FMT <<< "$spec"
  if [ ! -e "$ROOT" ]; then
    [ "${ALLOW_PARTIAL:-0}" = 1 ] || { echo "benchmark folder missing: $ROOT (set ALLOW_PARTIAL=1 to skip)"; exit 1; }
    echo "skip $NAME ($ROOT missing)"; continue
  fi
  $PY scripts/eval_ood.py --backbone "$BACKBONE" --model_path "$CKPT" --ood_root "$ROOT" --dataset_format "$FMT" \
    --crop_size 200 $JQ --batch_size 64 --num_workers "$WORKERS" --device "$DEVICE" \
    --output "results/ood_${RUN}_${NAME}${SUFFIX}.json"
done
