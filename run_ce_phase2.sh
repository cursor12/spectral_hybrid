#!/usr/bin/env bash
set -euo pipefail

cd /home/opencode/workspace

LOG_DIR=distill_embeding/logs
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/ce_phase2_$(date +%Y%m%d_%H%M%S).log"

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

nohup python -u distill_embeding/train_ce_phase2.py \
  --epochs 1 \
  --batch_size 4 \
  --seq_len 512 \
  --npz_path clean_dataset/dclm1b_vital_pretrain.npz \
  --save_dir distill_embeding/checkpoints_ce_phase2 \
  --embedding_init_path distill_embeding/phase2_embedding_init.pt \
  --spectral_tau 8.0 \
  --emb_lr_mult 0.1 \
  --lr 3e-4 \
  --head_weight_decay 0.005 \
  --spectral_weight_decay 0.01 \
  --warmup_steps 15000 \
  --eval_every 2500 \
  --drift_every 2500 \
  --nn_every 2500 \
  --save_every 10000 \
  --keep_last_n 3 \
  --keep_best_n 3 \
  > "$LOG_FILE" 2>&1 &

PID=$!
echo "started background job pid=$PID"
echo "log saved to $LOG_FILE"
