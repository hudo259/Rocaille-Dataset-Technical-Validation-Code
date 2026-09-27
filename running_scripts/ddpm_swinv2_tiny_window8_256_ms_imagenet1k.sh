#!/usr/bin/env bash
set -euo pipefail

# One frozen segmentation run. Override INIT/SEED/LR from the environment when
# running the other initialization conditions or final repeated seeds.
ROOT="dataset"
IMAGES="${ROOT}/images"
MASKS="${ROOT}/masks"
BACKBONE="swinv2_tiny_window8_256.ms_in1k"
INIT="ddpm"
SEED=1337
LR=0.00008       
OUTPUT_ROOT="."

python -u train_ddpm.py \
  --backbone "${BACKBONE}" \
  --images-dir "${IMAGES}" \
  --split "${ROOT}/splits/ddpm_train_set.txt" \
  --checkpoint-dir "${OUTPUT_ROOT}/checkpoints/swinv2_tiny_timm/${INIT}/seed${SEED}" \
  --image-size 512 \
  --timesteps 1000 \
  --objective "pred_v" \
  --beta-schedule "sigmoid" \
  --train-steps 100000 \
  --log-every 100 \
  --save-every 10000 \
  --batch-size 4 \
  --grad-accum 2 \
  --lr "${LR}" \
  --weight-decay 0.0001 \
  --grad-clip 1.0 \
  --num-workers 4 \
  --seed "${SEED}" \
  --device "cuda" \
  --amp 
