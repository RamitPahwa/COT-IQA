#!/usr/bin/env bash
# Stage 2: GRPO with the accuracy, ranking and degraded-pair rewards (Sec. 3.6). Starts from $SFT/epoch1, writes
# $GRPO/step1500. Global batch = NGPU x PROMPTS prompts per step (the paper: 4 x 8 = 32).
source "$(dirname "$0")/common.sh"
PROMPTS="${PROMPTS:-8}"

# 1. degraded copies of the training images: one heavy copy per image (blur, noise or JPEG) and two copies from
#    the 17 KADIS-style kinds at a random level
$PY scripts/degrade_images.py --manifest data/manifests/koniq_train.jsonl --variants v2 --copies-per-image 2 \
  --workers 10 --seed 0 --out-manifest data/manifests/deg_train_v2.jsonl
$PY scripts/degrade_images.py --manifest data/manifests/koniq_train.jsonl --one-per-image --seed 0 \
  --out-manifest data/manifests/deg_train.jsonl
python - <<'PY'
import json
rows = []
for line in open("data/manifests/deg_train.jsonl"):
    row = json.loads(line); row["level"] = None; rows.append(row)
heavy = len(rows)
rows += [json.loads(line) for line in open("data/manifests/deg_train_v2.jsonl")]
with open("data/manifests/deg_train_v12.jsonl", "w") as f:
    for row in rows: f.write(json.dumps(row) + "\n")
print({"heavy_copies": heavy, "kadis_style_copies": len(rows) - heavy})
PY

# 2. prompt weights (Eq. 6): greedy decode of the SFT model over the training images
mkdir -p "$GRPO/prompt_weights"
scripts/launch.sh "$NGPU" $PY scripts/decode_adapter.py --attn "$ATTN" --adapter "$SFT/epoch1" \
  --eval data/manifests/train_gr.jsonl:reasoning --out-dir "$GRPO/prompt_weights" --shard "{RANK}/{WORLD}" --batch 64
python scripts/merge_shards.py "$GRPO/prompt_weights/train_gr.reasoning.jsonl" --world "$NGPU" --manifest data/manifests/train_gr.jsonl
$PY scripts/grpo/prompt_weights.py --manifest data/manifests/train_gr.jsonl \
  --decode "$GRPO/prompt_weights/train_gr.reasoning.jsonl" --out "$GRPO/prompt_weights/weights.json" --alpha 0.5 --floor 0.1

# 3. GRPO
scripts/launch.sh "$NGPU" $PY scripts/grpo/train_grpo2.py --adapter "$SFT/epoch1" --out "$GRPO" --seed "$GRPO_SEED" \
  --steps 1500 --prompts "$PROMPTS" --group 8 --temperature 0.7 --lr 5e-6 --beta 0.005 --max-new 512 \
  --w-acc 0.3 --sigma 0.35 --sigma-end 0.15 --w-rank 1.0 --min-spread 0.05 --answer-weight 0.5 \
  --prompt-weights "$GRPO/prompt_weights/weights.json" \
  --pair-manifest data/manifests/deg_train_v12.jsonl --pair-frac 0.25 --w-pair 1.0 --pair-margin 0.05 --pair-level-margin 0.05 \
  --val-n 512 --val-every 50
decode_and_score "$GRPO/step1500" "$GRPO/eval/step1500" $EVAL_SETS
