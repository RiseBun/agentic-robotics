#!/usr/bin/env bash
set -euo pipefail

# Preflight & model download preparation for Qwen3.8-27B on NVIDIA Jetson Thor.
# Keeps existing .venv (torch 2.13+cu132 + MuJoCo + SAM3) untouched.

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
MODEL_ID="${MODEL_ID:-Qwen/Qwen3.8-27B-FP8}"
MODEL_DIR="${MODEL_DIR:-$REPO_ROOT/models/qwen3.8-27b-fp8}"
DOWNLOAD="${DOWNLOAD:-0}"

echo "=== [1/4] Jetson Thor Hardware & L4T Check ==="
cat /etc/nv_tegra_release 2>/dev/null || echo "L4T release file not found"
free -h
df -h "$REPO_ROOT"

AVAIL_GB=$(df -BG --output=avail "$REPO_ROOT" | tail -n 1 | tr -dc '0-9')
if [ "${AVAIL_GB:-0}" -lt 45 ]; then
  echo "ERROR: Need at least 45 GB free disk space for FP8 weights (found ${AVAIL_GB} GB)." >&2
  exit 1
fi
echo "OK: ${AVAIL_GB} GB disk available."

echo ""
echo "=== [2/4] Model Hub Reachability ==="
if [ -n "${HF_ENDPOINT:-}" ]; then
  echo "Using custom HF_ENDPOINT=$HF_ENDPOINT"
elif curl -sI --connect-timeout 4 https://huggingface.co >/dev/null 2>&1; then
  echo "OK: huggingface.co reachable directly."
elif curl -sI --connect-timeout 4 https://hf-mirror.com >/dev/null 2>&1; then
  export HF_ENDPOINT="https://hf-mirror.com"
  echo "OK: Using HF_ENDPOINT=$HF_ENDPOINT"
else
  echo "WARN: Neither huggingface.co nor hf-mirror.com responded within 4s. Configure proxy or HF_ENDPOINT before downloading."
fi

echo ""
echo "=== [3/4] Inference Engine Check (Isolated from .venv) ==="
VLLM_FOUND=0
if [ -x "$REPO_ROOT/.venv-vllm/bin/vllm" ]; then
  echo "OK: Found isolated vLLM at $REPO_ROOT/.venv-vllm/bin/vllm"
  VLLM_FOUND=1
elif command -v vllm >/dev/null 2>&1; then
  echo "OK: Found system vLLM at $(command -v vllm)"
  VLLM_FOUND=1
fi

if command -v docker >/dev/null 2>&1; then
  if docker info >/dev/null 2>&1; then
    echo "OK: Docker is accessible without sudo (recommended for JetPack 7 / L4T r39 vLLM container)."
  else
    echo "NOTE: Docker is installed, but current user lacks socket permission."
    echo "      Run once: sudo usermod -aG docker \$USER && newgrp docker"
  fi
fi

if [ "$VLLM_FOUND" -eq 0 ]; then
  echo "NOTE: vLLM not yet installed in .venv-vllm."
  echo "      Do NOT install vLLM into .venv (keep .venv pinned to torch 2.13+cu132 + MuJoCo + SAM3)."
  echo "      Option A (Recommended on Thor): Run NVIDIA JetPack 7 / L4T r39 vLLM container via serve-qwen38-thor.sh --docker"
  echo "      Option B (Dedicated venv):      python3 -m venv $REPO_ROOT/.venv-vllm && $REPO_ROOT/.venv-vllm/bin/pip install -U 'vllm>=0.17.0'"
fi

echo ""
echo "=== [4/4] Model Weights ($MODEL_ID -> $MODEL_DIR) ==="
if [ -f "$MODEL_DIR/config.json" ]; then
  echo "OK: Model directory already contains config.json: $MODEL_DIR"
elif [ "$DOWNLOAD" = "1" ]; then
  echo "Downloading $MODEL_ID into $MODEL_DIR ..."
  mkdir -p "$MODEL_DIR"
  "$REPO_ROOT/.venv/bin/python" -c "
from huggingface_hub import snapshot_download
snapshot_download(repo_id='$MODEL_ID', local_dir='$MODEL_DIR', resume_download=True)
print('DOWNLOAD COMPLETE:', '$MODEL_DIR')
"
else
  echo "SKIPPED download (dry-run preflight). To download weights now, run:"
  echo "  DOWNLOAD=1 MODEL_ID=$MODEL_ID $0"
fi
