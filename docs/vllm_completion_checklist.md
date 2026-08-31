# vLLM two-day MVP completion checklist

## Completed

- [x] Single worktree and branch: `codex/vllm-benchmark`.
- [x] Real NVIDIA RTX 4090 recognized by PyTorch and vLLM.
- [x] Native vLLM 0.28.0 loaded Qwen/Qwen2.5-1.5B-Instruct.
- [x] `/v1/models`, non-streaming chat and streaming chat smoke tests passed.
- [x] Repository `VLLMClient` called the real endpoint with `used_mock=false`.
- [x] Streaming runner records TTFT, E2E, TPOT, usage, status and error.
- [x] Controlled 24-group, 480-request matrix completed with 100% success.
- [x] Request-level raw JSONL, summary JSON and GPU telemetry exported.
- [x] P50/P95, request throughput, output throughput and success rate reported.
- [x] Benchmark report, runbook, result provenance and interview notes added.
- [x] No API key, HF token, SSH credential or public inference endpoint committed.

## Explicitly not claimed

- Docker GPU passthrough was not tested because the AutoDL container did not
  expose Docker. The validated path is native Python/vLLM.
- OMP=1 did not measurably improve performance; it only removes a runtime
  contention warning.
- The experiment does not establish answer quality, production SLO goodput,
  multi-GPU scaling or performance for larger models.

## Follow-up gaps

- Pin and record the Hugging Face model revision in future runs.
- Add open-loop arrival-rate, repeated-run variance and P99 measurements.
- Test prefix-cache hit/miss and chunked-prefill workloads independently.
