#!/usr/bin/env bash
# Supplementary experiment: 200 further GRPO steps with half of the pair copies drawn from four HDR tone-mapping
# kinds (halo, flat local contrast, clipping, over-enhancement). Starts from $GRPO/step1500.
source "$(dirname "$0")/common.sh"
OUT="$GRPO-hdr"
$PY scripts/degrade_images.py --manifest data/manifests/koniq_train.jsonl --variants hdr --copies-per-image 2 \
  --workers 10 --seed 1 --out-manifest data/manifests/deg_train_hdr2.jsonl
$PY scripts/degrade_images.py --manifest data/manifests/koniq_train.jsonl --variants v2 --copies-per-image 1 \
  --workers 10 --seed 1 --out-manifest data/manifests/deg_train_v2one.jsonl
[ -f data/manifests/deg_train.jsonl ] || $PY scripts/degrade_images.py --manifest data/manifests/koniq_train.jsonl \
  --one-per-image --seed 0 --out-manifest data/manifests/deg_train.jsonl
python - <<'PY'
import json
rows = []
for line in open("data/manifests/deg_train.jsonl"):
    row = json.loads(line); row["level"] = None; rows.append(row)
for name in ("deg_train_v2one", "deg_train_hdr2"):
    rows += [json.loads(line) for line in open(f"data/manifests/{name}.jsonl")]
with open("data/manifests/deg_train_hdr.jsonl", "w") as f:
    for row in rows: f.write(json.dumps(row) + "\n")
print({"copies": len(rows)})
PY
# the continuation starts from the step-1500 policy and heads; the base weights come from the SFT checkpoint
mkdir -p "$OUT/start"
ln -sfn "$(realpath "$GRPO/step1500/adapter/policy")" "$OUT/start/adapter"
ln -sfn "$(realpath "$GRPO/step1500/heads.pt")" "$OUT/start/heads.pt"
scripts/launch.sh "$NGPU" $PY scripts/grpo/train_grpo2.py --adapter "$OUT/start" --out "$OUT" --seed "$GRPO_SEED" \
  --steps 200 --prompts "${PROMPTS:-8}" --group 8 --temperature 0.7 --lr 5e-6 --beta 0.005 --max-new 512 \
  --w-acc 0.3 --sigma 0.15 --sigma-end 0.15 --w-rank 1.0 --min-spread 0.05 --answer-weight 0.5 \
  --prompt-weights "$GRPO/prompt_weights/weights.json" \
  --pair-manifest data/manifests/deg_train_hdr.jsonl --pair-frac 0.25 --w-pair 1.0 --pair-margin 0.05 --pair-level-margin 0.05 \
  --val-n 512 --val-every 100
EVAL_SETS="eval_esplhdr eval_hriq $EVAL_SETS" decode_and_score "$OUT/step200" "$OUT/eval/step200" eval_esplhdr eval_hriq $EVAL_SETS
