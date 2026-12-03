#!/usr/bin/env bash
# Run one command on N GPUs of this node, one process per GPU.
#
#   scripts/launch.sh 4 python scripts/train_arm.py ...
#
# Each process gets CUDA_VISIBLE_DEVICES=<its GPU>, RANK, WORLD_SIZE, LOCAL_RANK=0 and MASTER_ADDR / MASTER_PORT,
# which is what train_arm.py, grpo/train_grpo2.py (NCCL process group) and decode_adapter.py (--shard) read.
# Inside the command, the literal strings {RANK} and {WORLD} are replaced per process, e.g. --shard {RANK}/{WORLD}.
# GPUS="0,2,5,7" picks specific devices. Logs go to logs/launch_rank<r>.log; the first failing rank stops the rest.
set -euo pipefail
n="$1"; shift
IFS=',' read -r -a gpus <<< "${GPUS:-$(seq -s, 0 $((n - 1)))}"
[ "${#gpus[@]}" -eq "$n" ] || { echo "GPUS lists ${#gpus[@]} devices, expected $n" >&2; exit 2; }
export WORLD_SIZE="$n" MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}" MASTER_PORT="${MASTER_PORT:-$((20000 + RANDOM % 20000))}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}" TOKENIZERS_PARALLELISM=false
mkdir -p logs
pids=()
for r in $(seq 0 $((n - 1))); do
  cmd=()
  for a in "$@"; do a="${a//\{RANK\}/$r}"; cmd+=("${a//\{WORLD\}/$n}"); done
  CUDA_VISIBLE_DEVICES="${gpus[$r]}" RANK="$r" LOCAL_RANK=0 "${cmd[@]}" > "logs/launch_rank$r.log" 2>&1 &
  pids+=("$!")
done
trap 'kill "${pids[@]}" 2>/dev/null || true' INT TERM
status=0
for i in "${!pids[@]}"; do
  if ! wait "${pids[$i]}"; then
    echo "rank $i failed (logs/launch_rank$i.log)" >&2; status=1; kill "${pids[@]}" 2>/dev/null || true
  fi
done
exit "$status"
