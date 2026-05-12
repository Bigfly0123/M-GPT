#!/bin/bash
cd "$(dirname "$0")/trainer"

python train_dpo.py \
    --data_path ../dataset/medical_dpo_cleaned.jsonl \
    --hidden_size 768 \
    --num_hidden_layers 8 \
    --epochs 1 \
    --batch_size 4 \
    --accumulation_steps 8 \
    --learning_rate 1e-8 \
    --beta 0.08 \
    --max_seq_len 512 \
    --save_weight dpo_medical \
    --dtype bfloat16 \
    --from_weight full_sft_medical_mix \
    --grad_clip 0.5 \
    --save_dir ../out \
    --log_interval 50 \
    --save_interval 500
