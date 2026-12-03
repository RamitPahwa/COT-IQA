#!/usr/bin/env bash
# Serve an open vision-language model with vLLM as an OpenAI-compatible endpoint for generate_rationales.py --backend local.
#
# Defaults target an 8 x H200 node with Qwen3-VL-235B-A22B-Instruct (MoE, 22B active; bf16 weights ~470 GB, TP=8).
# Alternatives: MODEL=Qwen/Qwen3-VL-235B-A22B-Instruct-FP8 TP=4|8 (half the weight memory, more KV cache);
#               MODEL=Qwen/Qwen2.5-VL-72B-Instruct TP=4; MODEL=Qwen/Qwen3-VL-8B-Instruct TP=1 (plumbing test).
# Everything is parameterised by environment variables; nothing is written outside VENV_DIR, HF_HOME and LOG_DIR.
# Driver >= 580 runs current vLLM; 570-579 gets vLLM 0.11.0 (CUDA 12.8); below 570 has no prebuilt wheel with Qwen3-VL.
#
#   MODEL=Qwen/Qwen3-VL-235B-A22B-Instruct TP=8 PORT=8000 VENV_DIR=/data/venvs/vllm HF_HOME=/data/hf bash scripts/reasondata/serve_vllm.sh
#   bash scripts/reasondata/serve_vllm.sh smoke     # one guided-JSON request against the running server
set -euo pipefail
MODEL="${MODEL:-Qwen/Qwen3-VL-235B-A22B-Instruct}"
TP="${TP:-8}"
PORT="${PORT:-8000}"
HOST="${HOST:-127.0.0.1}"   # localhost only; reach it from another machine through an SSH tunnel (ssh -N -L PORT:127.0.0.1:PORT host)
SERVED_NAME="${SERVED_NAME:-local}"
MAX_LEN="${MAX_LEN:-16384}"
GPU_UTIL="${GPU_UTIL:-0.90}"
MAX_SEQS="${MAX_SEQS:-64}"
VENV_DIR="${VENV_DIR:-$HOME/venvs/vllm}"
HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
LOG_DIR="${LOG_DIR:-$VENV_DIR/logs}"
PY="${PY:-3.12}"
export HF_HOME VLLM_LOGGING_LEVEL="${VLLM_LOGGING_LEVEL:-INFO}"
# keep every cache off the root disk (shared boxes often have / full): compile caches, triton, tmp
export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-$VENV_DIR/cache/vllm}" TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$VENV_DIR/cache/triton}" \
       TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$VENV_DIR/cache/inductor}" TMPDIR="${TMPDIR:-$VENV_DIR/tmp}" \
       UV_CACHE_DIR="${UV_CACHE_DIR:-$VENV_DIR/cache/uv}" UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-$VENV_DIR/cache/uv-python}"
mkdir -p "$LOG_DIR" "$HF_HOME" "$VLLM_CACHE_ROOT" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$TMPDIR" "$UV_CACHE_DIR" "$UV_PYTHON_INSTALL_DIR"

if [ "${1:-}" = "smoke" ]; then
  python3 - "$PORT" "$SERVED_NAME" <<'PY'
import json, sys, urllib.request, base64, io
port, name = sys.argv[1], sys.argv[2]
try:
    from PIL import Image
    buf = io.BytesIO(); Image.new("RGB", (256, 192), (120, 160, 200)).save(buf, "PNG"); b64 = base64.b64encode(buf.getvalue()).decode()
    content = [{"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}, {"type": "text", "text": "Rate this image 1-5 and name the dominant degradation. JSON only."}]
except Exception:
    content = "Return JSON with score 3 and distortion_type_name 'none'."
body = {"model": name, "max_tokens": 200, "temperature": 0.0, "messages": [{"role": "user", "content": content}],
        "response_format": {"type": "json_schema", "json_schema": {"name": "blind", "schema": {"type": "object", "additionalProperties": False, "required": ["score", "distortion_type_name"],
                            "properties": {"score": {"type": "number"}, "distortion_type_name": {"type": "string"}}}}}}
req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
j = json.load(urllib.request.urlopen(req, timeout=600)); print(json.dumps({"model": j.get("model"), "content": j["choices"][0]["message"]["content"], "usage": j.get("usage")}))
PY
  exit 0
fi

if ! command -v uv >/dev/null 2>&1; then
  echo "installing uv into ~/.local/bin"; curl -LsSf https://astral.sh/uv/install.sh | sh; export PATH="$HOME/.local/bin:$PATH"
fi
if [ ! -x "$VENV_DIR/bin/python" ]; then
  uv venv --allow-existing --python "$PY" "$VENV_DIR"
fi
# vLLM version by NVIDIA driver. PyTorch refuses any CUDA runtime newer than the driver's CUDA version, so the wheel's
# CUDA build must not exceed the driver: >= 580 (CUDA 13) -> current vLLM (torch cu130); 570-579 (CUDA 12.8) -> vLLM 0.11.0
# (torch 2.8 cu128, supports Qwen3-VL); < 570 -> no prebuilt wheel with Qwen3-VL support. Override with VLLM_VERSION=... .
drv=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -n 1 | cut -d. -f1)
if [ -z "${VLLM_VERSION:-}" ]; then
  if [ "${drv:-0}" -ge 580 ]; then VLLM_VERSION=0.32.0
  elif [ "${drv:-0}" -ge 570 ]; then VLLM_VERSION=0.11.0
  else echo "driver ${drv:-unknown} is below 570: no prebuilt vLLM wheel runs Qwen3-VL here; set VLLM_VERSION yourself or use another machine"; exit 2; fi
fi
need_install=1
# force a real CUDA context: is_available() is lazy and passes on a driver that the runtime then rejects
if "$VENV_DIR/bin/python" -c "import vllm, torch, transformers; assert vllm.__version__.startswith('$VLLM_VERSION'); assert not ('$VLLM_VERSION'.startswith('0.11.') and transformers.__version__.startswith('5')); torch.zeros(1, device='cuda')" 2>/dev/null; then need_install=0; fi
if [ "$need_install" = 1 ]; then
  echo "installing vllm $VLLM_VERSION for driver $drv into $VENV_DIR (several minutes)"
  extra=""; case "$VLLM_VERSION" in 0.11.*) extra="transformers>=4.57,<5";; esac   # vLLM 0.11 breaks with transformers 5.x
  uv pip install --python "$VENV_DIR/bin/python" "vllm==${VLLM_VERSION}" ${extra:+"$extra"} pillow requests 2>&1 | tail -n 3
fi
"$VENV_DIR/bin/python" -c "import vllm, torch; torch.zeros(1, device='cuda'); print('vllm', vllm.__version__, 'torch', torch.__version__, 'cuda ok, gpus', torch.cuda.device_count())"

echo "serving $MODEL  TP=$TP  port=$PORT  served name=$SERVED_NAME  log=$LOG_DIR/vllm_$PORT.log"
exec "$VENV_DIR/bin/vllm" serve "$MODEL" \
  --served-model-name "$SERVED_NAME" --port "$PORT" --host "$HOST" \
  --tensor-parallel-size "$TP" --max-model-len "$MAX_LEN" --gpu-memory-utilization "$GPU_UTIL" --max-num-seqs "$MAX_SEQS" \
  --limit-mm-per-prompt '{"image": 1}' --trust-remote-code ${VLLM_EXTRA_ARGS:-} \
  2>&1 | tee "$LOG_DIR/vllm_$PORT.log"
