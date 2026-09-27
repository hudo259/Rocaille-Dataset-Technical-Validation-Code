#!/usr/bin/env bash
set -euo pipefail

ROOT="dataset"
ARTIFACT_ROOT="."

SETS=("test_set" "train_set")
MODELS=("convnextv2_tiny_timm" "swinv2_tiny_timm")
INITS=("ddpm" "random" "imagenet")

for eval_set in "${SETS[@]}"; do
    echo "processing set ${eval_set}"

    for model in "${MODELS[@]}"; do
        echo "processing model ${model}"

        for init in "${INITS[@]}"; do
            echo "processing init ${init}"

            python -u -m utils.generate_tables \
                --metrics "${ARTIFACT_ROOT}/eval/${eval_set}/${model}/${init}/seed1337/metrics.json" \
                          "${ARTIFACT_ROOT}/eval/${eval_set}/${model}/${init}/seed42/metrics.json" \
                          "${ARTIFACT_ROOT}/eval/${eval_set}/${model}/${init}/seed1729/metrics.json" \
                --output-dir "${ARTIFACT_ROOT}/eval/${eval_set}/${model}/${init}/" \
                --split-file "${ROOT}/splits/${eval_set}.txt"
        done
    done
done



