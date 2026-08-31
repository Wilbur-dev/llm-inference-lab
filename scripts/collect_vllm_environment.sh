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
  echo "docker=$(docker --version 2>&1)"
  echo "gpu_summary:"
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
  echo "gpu_full:"
  nvidia-smi
  echo "vllm_image:"
  docker image inspect "${VLLM_IMAGE:-vllm/vllm-openai:latest}" \
    --format 'id={{.Id}} created={{.Created}}'
  echo "served_models:"
  curl -fsS "${VLLM_BASE_URL:-http://127.0.0.1:8000/v1}/models"
} > "${OUTPUT_PATH}"

echo "Wrote ${OUTPUT_PATH}"
