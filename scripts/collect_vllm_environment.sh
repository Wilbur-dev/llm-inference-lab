#!/usr/bin/env bash
set -euo pipefail

OUTPUT_PATH="${1:-artifacts/vllm/environment.txt}"
mkdir -p "$(dirname "${OUTPUT_PATH}")"

{
  echo "collected_at_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "git_commit=$(git rev-parse HEAD)"
  echo "git_dirty=$(test -n "$(git status --porcelain)" && echo true || echo false)"
  echo "os=$(uname -a)"
  echo "python=$(python3 --version 2>&1)"
  if command -v docker >/dev/null 2>&1; then
    echo "runtime=docker"
    echo "docker=$(docker --version 2>&1)"
  else
    echo "runtime=native"
    echo "docker=unavailable"
  fi
  echo "vllm=$(vllm --version 2>&1 || echo unavailable)"
  python3 - <<'PY'
try:
    import torch
except ImportError:
    print("torch=unavailable")
else:
    print(f"torch={torch.__version__}")
    print(f"torch_cuda={torch.version.cuda}")
    print(f"cuda_available={torch.cuda.is_available()}")
PY
  echo "gpu_summary:"
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
  echo "gpu_full:"
  nvidia-smi
  if command -v docker >/dev/null 2>&1; then
    echo "vllm_image:"
    docker image inspect "${VLLM_IMAGE:-vllm/vllm-openai:latest}" \
      --format 'id={{.Id}} created={{.Created}}'
  fi
  echo "served_models:"
  curl -fsS "${VLLM_BASE_URL:-http://127.0.0.1:8000/v1}/models"
} > "${OUTPUT_PATH}"

echo "Wrote ${OUTPUT_PATH}"
