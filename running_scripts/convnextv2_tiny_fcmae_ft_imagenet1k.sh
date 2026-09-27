#!/usr/bin/env bash
set -euo pipefail

ROOT="dataset"
IMAGES="${ROOT}/images"
MASKS="${ROOT}/masks"
BACKBONE="convnextv2_tiny.fcmae_ft_in1k"
INITS=("ddpm" "random" "imagenet")
SEEDS=(1337 42 1729)
LR=0.0001 # literature-grounded anchor and sanity-checked with tools/find_lr.py

OUTPUT_ROOT="."
DDPM_CKPT="${OUTPUT_ROOT}/checkpoints/convnextv2_tiny_timm/ddpm/seed1337/step_100000.pt"

RUN_TRAIN=0
RUN_TEST=1 

python tools/check_splits.py \
  --train "${ROOT}/splits/train_set.txt" \
  --val "${ROOT}/splits/val_set.txt" \
  --test "${ROOT}/splits/test_set.txt" \
  --ddpm "${ROOT}/splits/ddpm_train_set.txt"

for seed in ${SEEDS[@]}; do
    echo "processing seed ${seed}"

    for init in "${INITS[@]}"; do
        INIT_ARGS=()
        if [[ "${init}" == "ddpm" ]]; then
          INIT_ARGS+=(--ddpm-encoder-checkpoint "${DDPM_CKPT}")
        fi

        echo "processing init ${init}"
        if [[ "${RUN_TRAIN}" == "1" ]]; then
            python -u train_segmentation.py \
              --backbone "${BACKBONE}" \
              --init "${init}" \
              "${INIT_ARGS[@]}" \
              --images-dir "${IMAGES}" \
              --masks-dir "${MASKS}" \
              --train-split "${ROOT}/splits/train_set.txt" \
              --val-split "${ROOT}/splits/val_set.txt" \
              --mask-suffix "" \
              --checkpoint-dir "${OUTPUT_ROOT}/checkpoints/convnextv2_tiny_timm/ft/${init}/seed${seed}" \
              --patch-size 1024 \
              --fpn-channels 128 \
              --epochs 300 \
              --batch-size 2 \
              --grad-accum 4 \
              --lr ${LR} \
              --backbone-lr-scale 1.0 \
              --weight-decay 0.05 \
              --dice-weight 1.0 \
              --aux-weight 0.4 \
              --grad-clip 5.0 \
              --val-every 10 \
              --tile-overlap 0.0 \
              --num-workers 4 \
              --seed ${seed} \
              --device "cuda" \
              --amp \
              --scheduler "poly" \
              --poly-power 1.0 \
              --warmup-epochs 6 \
              --warmup-start-factor 0.01
        fi

        # Final held-out test is intentionally opt-in so exploratory/training runs do
        # not accidentally touch it.
        if [[ "${RUN_TEST}" == "1" ]]; then
          python -u evaluate.py \
            --backbone "${BACKBONE}" \
            --checkpoint "${OUTPUT_ROOT}/checkpoints/convnextv2_tiny_timm/ft/${init}/seed${seed}/best.pt" \
            --images-dir "${IMAGES}" \
            --masks-dir "${MASKS}" \
            --split "${ROOT}/splits/test_set.txt" \
            --output-dir "${OUTPUT_ROOT}/eval/test_set/convnextv2_tiny_timm/${init}/seed${seed}" \
            --patch-size 1024 \
            --fpn-channels 128 \
            --tile-overlap 0.5 \
            --device cuda \
            --amp \
            --save-predictions

          python -u evaluate.py \
            --backbone "${BACKBONE}" \
            --checkpoint "${OUTPUT_ROOT}/checkpoints/convnextv2_tiny_timm/ft/${init}/seed${seed}/best.pt" \
            --images-dir "${IMAGES}" \
            --masks-dir "${MASKS}" \
            --split "${ROOT}/splits/train_set.txt" \
            --output-dir "${OUTPUT_ROOT}/eval/train_set/convnextv2_tiny_timm/${init}/seed${seed}" \
            --patch-size 1024 \
            --fpn-channels 128 \
            --tile-overlap 0.5 \
            --device cuda \
            --amp \
            --save-predictions          
        fi
    done
done
