#!/usr/bin/env bash
set -euo pipefail

# Download shibing624/medical from hf-mirror.com.
# Default target:
#   ./dataset/medical/{pretrain,finetune,reward}
#
# Usage:
#   bash download_medical_dataset.sh
#   bash download_medical_dataset.sh --all
#   bash download_medical_dataset.sh --pretrain-only
#   HF_ENDPOINT=https://huggingface.co bash download_medical_dataset.sh --pretrain-only

DATASET_DIR="./dataset/medical"
REPO_ID="shibing624/medical"
HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
MODE="default"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --all)
      MODE="all"
      shift
      ;;
    --pretrain-only)
      MODE="pretrain"
      shift
      ;;
    --sft-only)
      MODE="sft"
      shift
      ;;
    --output-dir)
      DATASET_DIR="$2"
      shift 2
      ;;
    -h|--help)
      sed -n '1,18p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 1
      ;;
  esac
done

download_file() {
  local relative_path="$1"
  local output_path="${DATASET_DIR}/${relative_path}"
  local url="${HF_ENDPOINT}/datasets/${REPO_ID}/resolve/main/${relative_path}"

  mkdir -p "$(dirname "$output_path")"

  if [[ -f "$output_path" ]] && [[ -s "$output_path" ]]; then
    echo "Already exists, skipping: ${relative_path}"
    return
  fi

  echo "Downloading ${relative_path}"

  if command -v curl >/dev/null 2>&1; then
    curl -L --fail --retry 5 --retry-delay 3 -C - -o "$output_path" "$url"
  elif command -v wget >/dev/null 2>&1; then
    wget -c -O "$output_path" "$url"
  else
    echo "Error: curl or wget is required." >&2
    exit 1
  fi
}

PRETRAIN_FILES=(
  "pretrain/train_encyclopedia.json"
  "pretrain/valid_encyclopedia.json"
  "pretrain/test_encyclopedia.json"
  "pretrain/medical_book_zh.json"
)

SFT_FILES=(
  "finetune/train_zh_0.json"
  "finetune/valid_zh_0.json"
  "finetune/test_zh_0.json"
)

EN_SFT_FILES=(
  "finetune/train_en_1.json"
  "finetune/valid_en_1.json"
  "finetune/test_en_1.json"
)

REWARD_FILES=(
  "reward/train.json"
  "reward/valid.json"
  "reward/test.json"
)

case "$MODE" in
  pretrain)
    FILES=("${PRETRAIN_FILES[@]}")
    ;;
  sft)
    FILES=("${SFT_FILES[@]}")
    ;;
  all)
    FILES=("${PRETRAIN_FILES[@]}" "${SFT_FILES[@]}" "${EN_SFT_FILES[@]}" "${REWARD_FILES[@]}")
    ;;
  default)
    # Recommended for medical continued pretraining + later Chinese medical SFT.
    FILES=("${PRETRAIN_FILES[@]}" "${SFT_FILES[@]}")
    ;;
esac

mkdir -p "$DATASET_DIR"

for file in "${FILES[@]}"; do
  download_file "$file"
done

echo "Downloaded shibing624/medical files to ${DATASET_DIR}/"
