#!/usr/bin/env bash
set -euo pipefail

python -m tests.preflight \
  --backbone "convnextv2_tiny.fcmae_ft_in1k" \
  --backbone "swinv2_tiny_window8_256.ms_in1k" \
  --seg-size 1024 \
  --transfer-steps 10 \
  --ddpm-size 512 \
  --device "cuda"
