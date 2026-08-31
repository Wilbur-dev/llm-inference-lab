# vLLM Two-Day Runbook

This runbook keeps paid GPU time focused on real serving and measurement. Run
the repository tests and build the fixed prompt set locally before renting GPU.

## 1. Local preparation

```bash
conda activate llm-inference-lab
pytest -q
python scripts/build_vllm_prompts.py \
  --tokenizer Qwen/Qwen2.5-1.5B-Instruct \
  --output data/vllm/prompts_qwen2_5_1_5b.jsonl
```

The prompt file must contain three measured input groups near 128, 512 and 2048
tokens. Model weights are not needed for this step; only tokenizer files are
downloaded.

## 2. GPU L0/L1 checks

Use Ubuntu 22.04 with a working NVIDIA driver, at least 50 GB free disk and a
persistent model-cache directory.

```bash
nvidia-smi
python3 --version
docker --version
df -h
free -h
docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi
```

Stop here if the host or CUDA container cannot see the GPU.

## 3. Start vLLM (L2)

Do not commit `HF_TOKEN`. Export it only in the GPU terminal if the selected
model requires authentication.

```bash
export MODEL_ID=Qwen/Qwen2.5-1.5B-Instruct
export SERVED_MODEL_NAME=qwen2.5-1.5b
export HF_CACHE_DIR=/data/hf-cache
scripts/start_vllm_server.sh 2>&1 | tee artifacts/vllm/server.log
```

The default server parameters are dtype auto, GPU memory utilization 0.85 and
maximum model length 4096. Keep them fixed for the first baseline.

On an AutoDL instance without Docker, activate the dedicated environment and
start the server natively. Keep the full Hugging Face model ID as the served
model name so the smoke test and benchmark runner use the same identifier:

```bash
source /root/autodl-tmp/vllm-env/bin/activate
source /etc/network_turbo
export HF_HOME=/root/autodl-tmp/hf-cache
export HUGGINGFACE_HUB_CACHE=/root/autodl-tmp/hf-cache/hub
export HF_HUB_DISABLE_XET=1
vllm serve Qwen/Qwen2.5-1.5B-Instruct \
  --host 127.0.0.1 \
  --port 8000 \
  --dtype auto \
  --max-model-len 4096 \
  --gpu-memory-utilization 0.85 \
  --generation-config vllm
```

## 4. API smoke tests (L3/L4)

```bash
curl -fsS http://127.0.0.1:8000/v1/models \
  | tee artifacts/vllm/models_response.json

curl -fsS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d @artifacts/vllm/smoke_request.json \
  | tee artifacts/vllm/smoke_response.json
```

`smoke_request.json` uses model `Qwen/Qwen2.5-1.5B-Instruct`, temperature 0 and a small
`max_tokens` such as 128. A non-empty assistant response passes L4.

If port 8000 must remain private, create an SSH tunnel from the local machine:

```bash
ssh -L 8000:127.0.0.1:8000 USER@GPU_HOST
```

## 5. Project Provider test (L5)

```bash
export LLM_PROVIDER=vllm
export LLM_BASE_URL=http://127.0.0.1:8000/v1
export LLM_MODEL=Qwen/Qwen2.5-1.5B-Instruct
export LLM_TIMEOUT_SECONDS=120
```

Use `VLLM_API_KEY` only when the server was started with API-key enforcement.
Never commit the value.

## 6. Trial before the full matrix

Run one request per group at low concurrency and inspect every JSONL field:

```bash
python scripts/benchmark_vllm.py \
  --base-url http://127.0.0.1:8000/v1 \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --prompt-file data/vllm/prompts_qwen2_5_1_5b.jsonl \
  --concurrency 1 \
  --max-tokens 128 \
  --requests-per-group 1 \
  --warmup 1 \
  --ignore-eos \
  --run-id trial
```

Confirm success status, actual prompt/output token counts, TTFT, E2E and TPOT.

## 7. Official baseline matrix

```bash
python scripts/benchmark_vllm.py \
  --base-url http://127.0.0.1:8000/v1 \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --prompt-file data/vllm/prompts_qwen2_5_1_5b.jsonl \
  --concurrency 1 4 8 16 \
  --max-tokens 128 256 \
  --requests-per-group 20 \
  --warmup 3 \
  --ignore-eos
```

This produces 24 groups and 480 measured requests. Warm-ups are executed but
excluded. `--ignore-eos` fixes the generated length at `max-tokens`, preventing
early end-of-sequence tokens from changing the amount of work across groups.
Metrics are client-observed and include HTTP/network overhead.

During the matrix, sample GPU utilization and memory in a separate terminal:

```bash
nvidia-smi dmon -s pucvmet -d 1 -o DT > artifacts/vllm/gpu_dmon.log
```

## 8. Required evidence

Keep the following files, with secrets removed:

```text
artifacts/vllm/environment.txt
artifacts/vllm/server.log
artifacts/vllm/models_response.json
artifacts/vllm/smoke_request.json
artifacts/vllm/smoke_response.json
artifacts/vllm/gpu_dmon.log
runs/vllm/<run_id>/requests.jsonl
runs/vllm/<run_id>/summary.json
```

For the controlled performance baseline, start the native server with
`--generation-config vllm`, keep `OMP_NUM_THREADS` explicit, and run the matrix
with `--ignore-eos`. This guarantees that every successful request performs the
same configured amount of decode work. Preserve natural-EOS runs separately;
they represent application behavior but are not directly interchangeable with
fixed-output capacity measurements.

The validated AutoDL environment used native vLLM rather than Docker. Docker
L1 is therefore not evidence from this run and must not be reported as passed.
See `results/vllm/README.md` for external archive hashes and
`docs/vllm_benchmark_report.md` for the audited results.
