#!/usr/bin/env bash
set -euo pipefail

# Download only pretrain_t2t_mini.jsonl into ./dataset
DATASET_DIR="./dataset"
FILE_NAME="dpo.jsonl"
URL="https://www.modelscope.cn/datasets/gongjy/minimind_dataset/resolve/master/${FILE_NAME}"

mkdir -p "$DATASET_DIR"

# Use curl if available, otherwise fallback to wget
if command -v curl >/dev/null 2>&1; then
  curl -L --fail -o "${DATASET_DIR}/${FILE_NAME}" "$URL"
elif command -v wget >/dev/null 2>&1; then
  wget -O "${DATASET_DIR}/${FILE_NAME}" "$URL"
else
  echo "Error: curl or wget is required to download the file." >&2
  exit 1
fi

echo "Downloaded ${FILE_NAME} to ${DATASET_DIR}/"
