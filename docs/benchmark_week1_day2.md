# Benchmark Week 1 - Day 2 Implementation

## Goal

Define stable data contracts, deterministic identifiers, a common pipeline
interface, and validated experiment configuration. Changing the baseline config
must not require editing retrieval or generation code.

## Implemented contracts

- `Document` separates logical `doc_id` from content `version`.
- `Chunk` records `document_version`, `chunking_fingerprint`, and a strategy-owned
  locator in addition to its text and metadata.
- `RetrievedChunk` records retrieval `rank` and retriever name.
- `Answer`, `PipelineTimings`, `GroundingResult`, and `PipelineResult` define the
  stable result consumed by future experiment runners.
- `RAGPipelineContract` defines `ingest`, `retrieve`, `generate`, and `run`.

`RAGPipeline` is the current dense implementation. Its legacy `query()` method
adapts the typed result back to the existing HTTP response, so current API clients
do not change.

## Deterministic identity

```text
document_id = UUID5(source_namespace + source_key)
document_version = SHA256(normalized content)
chunking_fingerprint = SHA256(strategy + implementation version + parameters)
chunk_id = UUID5(document identity + version + fingerprint + locator + text hash)
```

For local files, `source_key` is repository-relative when possible. Uploads use
the normalized filename until the API accepts a caller-provided business key.
Run/request IDs remain random because every execution is a distinct event.

The four-item legacy retrieval benchmark was migrated to deterministic chunk
IDs. An existing `documents_topk` collection created before Day 2 still contains
the old random IDs and must be recreated or replaced before using the migrated
labels. The new baseline uses the separate `benchmark_baseline_dense_v1`
collection, so no automatic destructive migration is performed.

## Configuration boundary

The validated baseline is stored in
`experiments/configs/baseline_dense_v1.yaml`. It contains dataset identity,
random seed, chunking, embedding, retrieval, disabled optional stages, generation,
and grounding parameters. Unknown fields and invalid ranges are rejected.

Environment settings still own deployment-specific or secret values:

- Qdrant host and port
- API keys and compatible API base URLs
- application environment and log level

The YAML fingerprint contains no secret values and can be persisted with a run.

## Current baseline

| Component | Value |
|---|---|
| Chunking | character v1, size 500, overlap 50 |
| Embedding | `sentence-transformers/all-MiniLM-L6-v2` |
| Retrieval | dense cosine, top-k 5 |
| Collection | `benchmark_baseline_dense_v1` |
| Reranker | disabled |
| Query rewrite | disabled |
| Generation | retrieval-only (`provider: none`), temperature 0 |
| Prompt | `v1_grounded` |
| Seed | 42 |

## Verification

- 38 tests pass without Qdrant or model downloads.
- Tests cover deterministic document/chunk identity, config validation and
  fingerprints, the runtime-checkable pipeline contract, typed results, API
  compatibility, and existing retrieval/grounding behavior.
- Python compilation and `git diff --check` pass.

## Deliberately deferred

- Day 3 batch runner and result directories
- `predictions.jsonl`, `metrics.json`, `failures.jsonl`, and reports
- BM25, hybrid retrieval, reranking, and query rewrite implementations
- token/cost aggregation and p50/p95 metrics
- the final 30-50 question benchmark dataset
