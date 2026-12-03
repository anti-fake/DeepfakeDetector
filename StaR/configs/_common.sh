# Sourced by every config. Run the configs from the StaR/ folder with the conda/venv python on PATH.
# SEED selects the model initialization and the train/validation split (paper: 42 and 1 to 7).
SEED="${SEED:-42}"
PY="${PY:-python}"
RUNS="${RUNS:-runs}"
DEVICE="${DEVICE:-cuda}"
WORKERS="${WORKERS:-8}"
RESNET_DATA="${RESNET_DATA:-data/corvi_ldm_corpus}"
CLIP_DATA="${CLIP_DATA:-data/genimage}"
# Warm start of the two-stage CLIP runs: the CLIP-ERM run with seed WS (42 in the paper's main tables).
WS="${WS:-42}"
CLIP_ERM_CKPT="${CLIP_ERM_CKPT:-$RUNS/clip_erm_seed${WS}/best_model.pth}"
RESNET_ERM_CKPT="${RESNET_ERM_CKPT:-$RUNS/resnet_erm_seed42/final_model.pth}"
# Stops the version check that albumentations runs over the network at import.
export NO_ALBUMENTATIONS_UPDATE=1
