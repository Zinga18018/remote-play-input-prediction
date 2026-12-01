#!/usr/bin/env bash
set -euo pipefail

DATASET_FOLDER="${1:-recordings/gta_hour}"
RUNS_FOLDER="${2:-runs}"
EPOCHS="${3:-10}"
BATCH="${4:-32}"
DEVICE="${5:-auto}"

mkdir -p "$RUNS_FOLDER"

echo "Training history-only model..."
remoteplay train "$DATASET_FOLDER" "$RUNS_FOLDER/history" --model history --epochs "$EPOCHS" --batch "$BATCH" --device "$DEVICE"

echo "Training CNN model..."
remoteplay train "$DATASET_FOLDER" "$RUNS_FOLDER/cnn" --model cnn --epochs "$EPOCHS" --batch "$BATCH" --device "$DEVICE"

echo "Training ViT model..."
remoteplay train "$DATASET_FOLDER" "$RUNS_FOLDER/vit" --model vit --epochs "$EPOCHS" --batch "$BATCH" --device "$DEVICE"

echo "Finished training the three main model variants."
