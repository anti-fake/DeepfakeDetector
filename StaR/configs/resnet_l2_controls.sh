#!/bin/bash
# ResNet-50-NoDown L2 controls (lambda 0). Two kinds:
#   KIND=head   classifier-only L2 on the fc weight vector: HEAD_L2 in 0.001 0.01, SEED in 42 1 2 3 4 5 6 7
#   KIND=wd     Adam weight decay on all parameters: WD in 0.0001 0.001 0.005 0.01 0.05 0.1 (seed 42)
set -e; source "$(dirname "$0")/_common.sh"
KIND="${KIND:-head}"
case "$KIND" in head|wd) ;; *) echo "unknown KIND $KIND (head or wd)"; exit 1 ;; esac
if [ "$KIND" = head ]; then
  HEAD_L2="${HEAD_L2:-0.01}"; NAME="resnet_erm_headl2${HEAD_L2}_seed$SEED"; EXTRA="--head_l2 $HEAD_L2 --weight_decay 0"
else
  WD="${WD:-0.01}"; NAME="resnet_erm_wd${WD}_seed$SEED"; EXTRA="--weight_decay $WD"
fi
$PY scripts/train_resnet.py --data_root "$RESNET_DATA" --output_dir "$RUNS" --exp_name "$NAME" \
  --lambda_star 0 --k 5 --threshold 0.9 --momentum 0.99 --update_interval 10 $EXTRA \
  --epochs 20 --batch_size 64 --lr 1e-4 --train_ratio 0.9 --crop_size 200 \
  --seed "$SEED" --num_workers "$WORKERS" --device "$DEVICE"
