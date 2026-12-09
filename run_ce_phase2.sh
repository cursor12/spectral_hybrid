#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

LOG_DIR=logs
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/ce_phase2_$(date +%Y%m%d_%H%M%S).log"

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

nohup python -u train_ce_phase2.py \
  --epochs 1 \
  --batch_size 16 \
  --seq_len 512 \
  --npz_path /home/opencode/workspace/clean_dataset/dclm1b_vital_pretrain.npz \
  --save_dir checkpoints_ce_8l_tau8-12_cplm_v2 \
  --resume checkpoints_ce_8l_tau8-12_cplm_v2/best_step_00067500_val_3.1118.pt \
  --embedding_init_path init_embed765d.pt \
  --spectral_tau 8,12 \
  --use_cp_head \
  --emb_lr_mult 0.1 \
  --lr 3e-4 \
  --head_weight_decay 0.005 \
  --spectral_weight_decay 0.01 \
  --warmup_steps 1000 \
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
