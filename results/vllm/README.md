# vLLM experiment evidence

This directory contains small, reviewable evidence derived from real runs on a
single AutoDL RTX 4090. Large raw JSONL and server/GPU logs remain in external
archives and are intentionally excluded from Git.

## Runs

| Run | Purpose | Requests | Result |
|---|---|---:|---|
| `baseline_controlled_autodl_rtx4090` | Official fixed-output baseline, `OMP_NUM_THREADS=16` | 480 | 480 successful |
| `optimization_omp1_autodl_rtx4090` | Paired candidate, only `OMP_NUM_THREADS=1` changed | 480 | 480 successful |

Both runs use vLLM 0.28.0, Qwen/Qwen2.5-1.5B-Instruct, temperature 0,
`ignore_eos=true`, 3 warm-ups per group, 20 measured requests per group,
prompt targets 128/512/2048, output lengths 128/256, and concurrency
1/4/8/16.

`baseline_vs_omp1.csv` is generated from the two run-level `summary.json`
files:

```bash
python scripts/compare_vllm_runs.py \
  --baseline /path/to/baseline/summary.json \
  --candidate /path/to/omp1/summary.json \
  --output results/vllm/baseline_vs_omp1.csv
```

## External archive integrity

| Archive | SHA-256 |
|---|---|
| Natural-EOS baseline | `e4935506d3218fbd44f9cea6dbfb9afaca3456205fad46bac1a8f272a8abddfd` |
| Controlled baseline | `24746d1ece715148c96d37e36671618edd7931332b7034b3ef99e1c18009bfe2` |
| OMP=1 candidate | `3fa7ba769605fdada1019468f2f7e71380b659ed13c4246ed1d2a6669970a9f6` |
| Original real Provider response | `384ce0b3576809266cccb3122cfc146007cf140352c8877c9f7c1bd83289a630` |

The archives contain raw per-request JSONL, run summaries, server logs and
one-second `nvidia-smi dmon` samples. They contain no tokens or API keys.

`provider_connectivity_evidence.json` is a public, sanitized derivative of the
original Provider response. It proves a non-Mock, non-empty response without
presenting one small model answer as a quality evaluation. The original file is
identified by its SHA-256 above.

`huggingface_connectivity_evidence.json` records a separate non-Mock CPU test
through the repository's Hugging Face Transformers Provider. Model output is
represented by a content hash for the same reason.
