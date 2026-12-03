#!/usr/bin/env bash
# Decode a checkpoint on the evaluation sets and print SRCC / PLCC per set.
#   bash recipes/3_eval.sh                               # the GRPO checkpoint of $SEED on the eight protocol sets
#   CKPT=runs/sft/s17/epoch1 bash recipes/3_eval.sh      # any checkpoint directory
#   EVAL_SETS="eval_esplhdr eval_hriq" BATCH=32 bash recipes/3_eval.sh   # zero-shot HDR and 4K
source "$(dirname "$0")/common.sh"
CKPT="${CKPT:-$GRPO/step1500}"
decode_and_score "$CKPT" "${OUT:-$CKPT/eval}" $EVAL_SETS
