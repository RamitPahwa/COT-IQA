#!/usr/bin/env bash
# Stage 1: supervised fine-tuning (Sec. 3.5). Two epochs over the KonIQ-10k training rationales; writes $SFT/epoch1.
source "$(dirname "$0")/common.sh"
scripts/launch.sh "$NGPU" $PY scripts/train_arm.py --model "$MODEL" --attn "$ATTN" --loader-threads 4 \
  --arm register --train-manifest data/manifests/train_curated_koniq.jsonl --seed "$SEED" --out-dir "$SFT" \
  --epochs 2 --lr 1e-4 --accum 16 --max-pixels 1003520 \
  --full-ft --full-lr 1e-5 --vision-lora --vision-lora-rank 16 --vision-lr 1e-4 \
  --scales 1,L384,L224 --saliency-dropout 0.3 \
  --qformer --qformer-layers 2 --qformer-heads 6 --qformer-width 384 \
  --qformer-vision --qformer-vision-input direct --qformer-vision-block 7 --qformer-vision-select 32 --qformer-vision-patches \
  --zoom-boxes detail --zoom-registers \
  --score-weight 0.1 --grade-weight 0.1 --score-digit-weight 0.3 \
  --rank-weight 0.05 --listnet-weight 0.05 --rank-scenes 64 --rank-label-sd data/koniq/koniq10k_scores_and_distributions.csv \
  --attr-queries --attr-weight 0.1 --attr-map-weight 0 \
  --where-maps dataset/where/visibility_all_synthetic.jsonl,dataset/where/visibility_synth_where_v1.jsonl \
  --where-manifest data/manifests/where_train.jsonl --where-scale 2
decode_and_score "$SFT/epoch1" "$SFT/eval" $EVAL_SETS
