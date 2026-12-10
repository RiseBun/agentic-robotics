#!/usr/bin/env bash
set -euo pipefail

# Serve Qwen3.8-27B locally on NVIDIA Jetson Thor for embuddies (local-qwen channel).
# Tuned for 122 GiB unified memory shared with SAM3 + GraspNet + cuRobo + MuJoCo.

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
MODEL_NAME="${MODEL_NAME:-Qwen/Qwen3.8-27B-FP8}"
MODEL_PATH="${MODEL_PATH:-$REPO_ROOT/models/qwen3.8-27b-fp8}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.45}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-16}"
ENABLE_MTP="${ENABLE_MTP:-1}"
MTP_TOKENS="${MTP_TOKENS:-2}"
DOCKER_IMAGE="${DOCKER_IMAGE:-ghcr.io/nvidia-ai-iot/vllm:latest-jetson-thor}"

# Jetson Thor (Blackwell sm_110 / CUDA 13.2) runtime paths
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export CUDA_PATH="${CUDA_PATH:-$CUDA_HOME}"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-11.0a}"
export TRITON_PTXAS_PATH="${TRITON_PTXAS_PATH:-$CUDA_HOME/bin/ptxas}"
export PATH="$REPO_ROOT/.venv-vllm/bin:$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"

if [ "${1:-}" = "--probe" ]; then
  echo "Probing local Qwen3.8 endpoint at http://${HOST}:${PORT}/v1/models ..."
  curl -fsS "http://${HOST}:${PORT}/v1/models" | python3 -m json.tool
  echo ""
  echo "Testing non-thinking JSON decision completion ..."
  curl -fsS "http://${HOST}:${PORT}/v1/chat/completions" \
    -H "Content-Type: application/json" \
    -d "{
      \"model\": \"${MODEL_NAME}\",
      \"messages\": [{\"role\": \"user\", \"content\": \"Return JSON only: {\\\"ok\\\": true}\"}],
      \"response_format\": {\"type\": \"json_object\"},
      \"chat_template_kwargs\": {\"enable_thinking\": false},
      \"max_tokens\": 32
    }" | python3 -m json.tool
  exit 0
fi

TARGET="$MODEL_NAME"
if [ -f "$MODEL_PATH/config.json" ]; then
  TARGET="$MODEL_PATH"
fi

COMMON_ARGS=(
  --served-model-name "$MODEL_NAME"
  --host "$HOST"
  --port "$PORT"
  --tensor-parallel-size 1
  --gpu-memory-utilization "$GPU_MEM_UTIL"
  --max-model-len "$MAX_MODEL_LEN"
  --max-num-seqs "$MAX_NUM_SEQS"
  --enable-auto-tool-choice
  --tool-call-parser qwen3_coder
  --reasoning-parser qwen3
  --mm-encoder-tp-mode data
)

if [ "$ENABLE_MTP" = "1" ]; then
  COMMON_ARGS+=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":${MTP_TOKENS}}")
fi

if [ "${1:-}" = "--docker" ]; then
  exec docker run --rm --runtime nvidia --network host \
    -e VLLM_USE_RUST_FRONTEND=1 \
    -v "$REPO_ROOT/models:/models:ro" \
    -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
    "$DOCKER_IMAGE" \
    vllm serve "${TARGET/#$REPO_ROOT\/models/\/models}" "${COMMON_ARGS[@]}"
fi

VLLM_BIN=""
if [ -x "$REPO_ROOT/.venv-vllm/bin/vllm" ]; then
  VLLM_BIN="$REPO_ROOT/.venv-vllm/bin/vllm"
elif command -v vllm >/dev/null 2>&1; then
  VLLM_BIN="$(command -v vllm)"
else
  echo "ERROR: vLLM not found. Run scripts/linux/prepare-qwen38-thor.sh first or use --docker." >&2
  exit 1
fi

export VLLM_USE_RUST_FRONTEND=1
echo "Launching $MODEL_NAME from $TARGET on http://${HOST}:${PORT}/v1 (gpu_util=${GPU_MEM_UTIL}, max_len=${MAX_MODEL_LEN}) ..."
exec "$VLLM_BIN" serve "$TARGET" "${COMMON_ARGS[@]}"
