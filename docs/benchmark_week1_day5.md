# Benchmark Week 1 - Day 5 Dataset and First Baseline

## Goal

Turn the frozen ten-document corpus into a human-reviewed retrieval benchmark,
index the exact catalog chunks, and capture the first reproducible dense baseline.

## Dataset completion

- Dataset: `industrial_revolution_zh`, version `1`
- Questions: 40 total, including 35 answerable and 5 unanswerable
- Difficulty: 15 easy, 11 medium, 14 hard
- Dataset fingerprint:
  `dbf31a56630129f13e8cbadb8a3007e63a07ea44610bb9a71f340b95079e0b2a`

| Question type | Count |
|---|---:|
| Single-document fact | 15 |
| Exact name/place/number | 5 |
| Single-document multi-chunk | 7 |
| Multi-document | 5 |
| Ambiguous/easily confused | 3 |
| Unanswerable | 5 |

The human review record is `docs/benchmark_week1_day5_review.md`; the strict
runner input is `data/eval/retrieval_benchmark.json`.

## Index verification

The frozen corpus was indexed into `benchmark_baseline_dense_v1` using character
chunking v1, size 300 and overlap 50. Qdrant contained 81 points. Comparing all
point IDs with the frozen chunk catalog found 81 matches, zero missing IDs and
zero extra IDs.

The Compose health check was changed from container-local `curl` to Bash TCP
probing because `qdrant/qdrant:v1.12.5` contains neither curl nor wget. `runs/`
is ignored so experiment output does not incorrectly mark its own Git metadata
as dirty.

## Reproduction

```bash
conda activate llm-inference-lab
docker compose up -d qdrant

HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
python -m experiments.runner \
  --config experiments/configs/baseline_dense_v1.yaml \
  --dataset data/eval/retrieval_benchmark.json \
  --output-dir runs
```

The corpus must already be indexed with the stable `benchmark_corpus` namespace
and `history_industrial_revolution/<filename>` source keys. Rebuilding the chunk
catalog and the Qdrant collection with different identity inputs invalidates the
gold chunk labels.

## Official local baseline

- Run ID: `20260830T064903Z_baseline_dense_v1_c9e674cc_dbf31a56`
- Git commit: `862f88d615e4d4a140e82740dd4b21a7e4b27c3b`
- Git dirty: `false`
- Python: 3.11.13
- Platform: macOS x86_64
- Successful / failed: 40 / 0

| Metric | Result |
|---|---:|
| Hit@1 | 0.1429 |
| Hit@3 | 0.3714 |
| Hit@5 | 0.5143 |
| Recall@1 | 0.0667 |
| Recall@3 | 0.2071 |
| Recall@5 | 0.3224 |
| MRR | 0.2819 |
| Retrieval latency mean | 34.57 ms |
| Retrieval latency p50 | 26.77 ms |
| Retrieval latency p95 | 85.22 ms |

Retrieval metrics use the 35 answerable questions. All 40 pipeline calls completed;
the retrieval-only generation stage does not evaluate reference-answer quality.

## Breakdown and handoff

| Question type | Questions | Hit@5 | MRR |
|---|---:|---:|---:|
| Single-document fact | 15 | 0.5333 | 0.2889 |
| Exact match | 5 | 0.4000 | 0.1167 |
| Multi-chunk | 7 | 0.5714 | 0.4286 |
| Multi-document | 5 | 0.6000 | 0.1900 |
| Ambiguous | 3 | 0.3333 | 0.3333 |

The baseline is intentionally recorded without tuning. The Hit@5 misses are:

```text
q0003 q0005 q0006 q0007 q0008 q0012 q0013 q0016 q0017
q0020 q0022 q0023 q0024 q0028 q0029 q0033 q0034
```

The low score is a useful baseline rather than a release target. The next step is
error analysis: inspect returned chunks for these queries, separate embedding
failures from incomplete/over-strict gold labels, and only then compare chunking,
multilingual embeddings, BM25/hybrid retrieval or reranking.

## Verification

```text
62 passed, 1 dependency deprecation warning
Qdrant collection status: green
Catalog/index IDs: 81/81, missing 0, extra 0
```
