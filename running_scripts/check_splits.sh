#!/usr/bin/env bash
set -euo pipefail

ROOT="dataset"
IMAGES="${ROOT}/images"
MASKS="${ROOT}/masks"

python -m tools.check_splits \
  --train "${ROOT}/splits/train_set.txt" \
  --val "${ROOT}/splits/val_set.txt" \
  --test "${ROOT}/splits/test_set.txt" \
  --ddpm "${ROOT}/splits/ddpm_train_set.txt"
