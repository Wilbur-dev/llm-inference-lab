# vLLM single-GPU benchmark report

## 1. Objective

The goal was to build and measure a real, reproducible single-GPU inference
path rather than a mocked integration. The project client calls a native vLLM
OpenAI-compatible server, records streaming latency and usage, and preserves
request-level evidence for audit and recomputation.

The experiment answers three questions:

1. How do concurrency and prompt length affect throughput and latency?
2. Are TTFT, E2E and TPOT collected correctly at the client boundary?
3. Does changing `OMP_NUM_THREADS` from 16 to 1 materially improve this load?

## 2. Environment

| Component | Value |
|---|---|
| Platform | AutoDL, native Python deployment (no Docker inside the instance) |
| GPU | NVIDIA GeForce RTX 4090, 24,564 MiB |
| CPU / RAM | 16 vCPU / 60 GB |
| OS | Ubuntu 22.04 userspace, Linux 5.15 host kernel |
| NVIDIA driver | 580.105.08 |
| vLLM | 0.28.0 |
| PyTorch | 2.13.0+cu132 |
| Model | Qwen/Qwen2.5-1.5B-Instruct |
| Model length | 4096 tokens |
| GPU memory utilization | 0.85 |
| Attention backend | FlashAttention 2 |
| Measurement | Client-observed over loopback HTTP |

The server used `--generation-config vllm`, temperature 0 and a fixed output
policy. The controlled baseline used `OMP_NUM_THREADS=16`; the paired candidate
changed only this value to 1.

## 3. Method

The prompt builder used the Qwen tokenizer to produce exact prompt lengths of
128, 512 and 2048 tokens. For each combination of concurrency 1/4/8/16,
prompt length and output length 128/256, the runner executed three warm-ups and
then 20 measured streaming requests. This yields 24 groups and 480 measured
requests per run.

`ignore_eos=true` forces every successful request to generate exactly the
configured output length. This corrects an exploratory run in which 145 of 480
requests stopped early and made cross-group work unequal.

Metrics are defined as:

- TTFT: request start to first non-empty streamed content.
- E2E: request start to stream completion.
- TPOT: `(E2E - TTFT) / (output_tokens - 1)`.
- Output throughput: completed output tokens divided by group wall time.
- Request throughput: successful requests divided by group wall time.

Warm-ups are excluded from raw results. Every measured response records actual
prompt/output usage, status and any error.

## 4. Controlled baseline results

All 480 requests succeeded. All 480 prompt lengths matched their targets and
all 480 outputs matched `max_tokens`.

| Concurrency | Output throughput range | TTFT P95 range | Request throughput range |
|---:|---:|---:|---:|
| 1 | 227.7-234.7 tok/s | 22.1-45.5 ms | 0.91-1.81 req/s |
| 4 | 741.3-794.7 tok/s | 39.7-54.9 ms | 2.97-6.11 req/s |
| 8 | 1191.7-1329.1 tok/s | 42.0-86.1 ms | 4.81-10.17 req/s |
| 16 | 1775.1-2060.3 tok/s | 71.0-130.4 ms | 7.30-15.54 req/s |

The best observed output throughput was 2060.3 tok/s at concurrency 16,
128-token prompts and 256-token outputs. The highest TTFT P95 was 130.4 ms at
concurrency 16, 2048-token prompts and 256-token outputs.

During active samples, GPU SM utilization averaged 97.9%, memory-controller
utilization averaged 89.0%, power averaged 289.6 W and temperature peaked at
64 C. Frame-buffer allocation was approximately 21.2 GB. There were no OOMs,
timeouts or server errors.

## 5. Analysis

### Throughput-latency trade-off

Output throughput at concurrency 16 was roughly 8-9 times the concurrency-1
level, showing that vLLM continuous batching kept the GPU substantially busier.
The scaling is sub-linear: multiple requests share each decode step and incur
scheduling/batching overhead. TTFT P95 rises with concurrency because requests
wait for prefill and scheduling capacity even while aggregate throughput grows.

### Prompt and output length

Longer prompts increase prefill work. At concurrency 16, the 2048-token groups
reached about 127-130 ms TTFT P95, compared with about 71-85 ms for shorter
prompts. Longer outputs primarily increase E2E because they require more decode
steps. TPOT remains comparatively stable, which is consistent with measuring a
steady decode phase after the first token.

### OMP thread candidate

Changing `OMP_NUM_THREADS` from 16 to 1 produced a median output-throughput
change of +0.04% and a mean change of approximately 0.00% across the 24 paired
groups. Median TTFT-P95 change was -0.36%; individual groups varied in both
directions. GPU utilization and power were effectively unchanged.

This is a neutral result, not a demonstrated speedup. OMP=1 is still a sensible
operational default because it removes vLLM's CPU spin-contention warning, but
the data does not support claiming a performance improvement.

## 6. Integration evidence and limitations

The repository's `Settings -> factory -> VLLMClient` path called the real local
endpoint with `used_mock=false` and received a non-empty response. The 1.5B
model's answer described continuous batching as improving training efficiency;
that wording is technically weak because the tested mechanism is serving-time
inference batching. The response therefore proves connectivity, not answer
quality.

Limitations:

- One RTX 4090 and one 1.5B model; results do not generalize to 7B/H100/multi-GPU.
- Loopback client timing includes HTTP/client overhead but not wide-area network.
- Twenty requests per group support P50/P95 summaries but not strong P99 claims.
- The closed-loop client does not model a production arrival-rate distribution.
- `nvidia-smi dmon` is one-second telemetry, not a kernel-level profiler.
- Model revision was not pinned in the original download evidence.

Next experiments should target arrival-rate/SLO goodput, prefix-cache hit/miss
workloads, chunked prefill and a larger model. Those are follow-up work, not
requirements for this two-day MVP.

The full paired table is in `results/vllm/baseline_vs_omp1.csv`; archive hashes
and reproduction provenance are in `results/vllm/README.md`.
