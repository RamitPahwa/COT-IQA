# Shared settings of the recipes. Override from the environment, e.g. NGPU=8 SEED=23 bash recipes/1_sft.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
NGPU="${NGPU:-4}"                                   # the paper's runs used 4 GPUs (global batch 32 in GRPO)
SEED="${SEED:-17}"                                  # the paper reports seeds 17 and 23
MODEL="${MODEL:-checkpoints/qwen3-vl-8b-instruct}"  # local copy of Qwen/Qwen3-VL-8B-Instruct
ATTN="${ATTN:-flash_attention_3}"                   # sdpa on GPUs without FlashAttention-3
GRPO_SEED="${GRPO_SEED:-$([ "$SEED" = 17 ] && echo 0 || echo "$SEED")}"  # the paper's seed-17 model ran GRPO with --seed 0
SFT="runs/sft/s$SEED"
GRPO="runs/grpo/s$SEED"
PY="${PY:-uv run --no-sync python}"
EVAL_SETS="${EVAL_SETS:-koniq_test kadid_test eval_pipal eval_clive eval_live eval_csiq eval_agiqa3k test_spaq512}"

decode_and_score() {  # <checkpoint dir> <output dir> <manifest stems...>
  local ckpt="$1" out="$2"; shift 2
  mkdir -p "$out"
  for m in "$@"; do
    scripts/launch.sh "$NGPU" $PY scripts/decode_adapter.py --attn "$ATTN" --adapter "$ckpt" \
      --eval "data/manifests/$m.jsonl:reasoning" --out-dir "$out" --shard "{RANK}/{WORLD}" --batch "${BATCH:-64}"
    python scripts/merge_shards.py "$out/$m.reasoning.jsonl" --world "$NGPU" --manifest "data/manifests/$m.jsonl"
    python scripts/score.py "$out/$m.reasoning.jsonl" --out "$out/$m.score.json"
  done
}
