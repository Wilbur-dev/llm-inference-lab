# Current Architecture - Benchmark Week 1 Day 3

This document describes the code that exists today. Stable data contracts,
deterministic indexing, YAML experiment configuration, and the resumable Day 3
batch runner are complete.

## Current data flow

```mermaid
flowchart LR
    subgraph Offline[Offline ingestion]
        File[PDF or Markdown] --> Parser[ingestion]
        Parser --> Document[Document]
        Document --> Chunker[chunking]
        Chunker --> Chunks[list of Chunk]
        Chunks --> Embedder[EmbeddingService]
        Embedder --> Vectors[list of vectors]
        Chunks --> Store[(Qdrant)]
        Vectors --> Store
    end

    subgraph Online[Online query]
        Request[RetrieveRequest or QueryRequest] --> Pipeline[RAGPipeline]
        Pipeline --> QueryEmbedding[EmbeddingService]
        QueryEmbedding --> Store
        Store --> Retrieved[list of RetrievedChunk]
        Retrieved --> Threshold[score filter]
        Threshold --> Generator[LLM client or retrieval-only fallback]
        Generator --> Grounding[citation and grounding checks]
        Grounding --> Response[QueryResponse]
    end

    subgraph Evaluation[Current retrieval evaluation]
        Dataset[retrieval_benchmark.json] --> EvalRunner[evaluation.runner]
        EvalRunner --> Pipeline
        EvalRunner --> Metrics[Hit@K / Recall@K / MRR]
        Metrics --> APIResult[EvaluateResponse]
    end
```

The legacy evaluation path returns an API response only. Full experiment runs
persist `config.yaml`, `dataset.json`, `manifest.json`, `predictions.jsonl`,
`metrics.json`, `failures.jsonl`, and `report.md` under a fingerprinted run ID.

## Module contracts

| Module | Input | Output | Responsibility |
|---|---|---|---|
| `app/rag/ingestion.py` | file path or uploaded bytes | `Document` | Parse PDF/Markdown and attach source metadata |
| `app/rag/chunking.py` | `Document`, optional size/overlap | `list[Chunk]` | Split text and record character offsets |
| `app/rag/embedding.py` | text strings | normalized vectors | Load/cache the embedding model and batch inference |
| `app/rag/vector_store.py` | chunks/vectors or query vector | count or `list[RetrievedChunk]` | Own all Qdrant access |
| `app/rag/pipeline.py` | `Document` or query text | ingest summary, retrieved chunks, or query result | Orchestrate components; it does not parse files or expose HTTP |
| `app/rag/grounding.py` | answer and retrieved chunks | grounding report | Score filtering, refusal and citation validation |
| `app/llm/` | chat messages | generated text | Provider-specific generation behind a common client |
| `app/api/` | HTTP payloads | validated HTTP responses | Transport, validation, dependency injection and error mapping |
| `evaluation/metrics.py` | gold/retrieved ID pairs | aggregate retrieval metrics | Pure metric calculations |
| `evaluation/runner.py` | labeled retrieval queries and retrieve callback | in-memory evaluation report | Current retrieval-only evaluation loop |
| `app/rag/identifiers.py` | source identity, content, chunking descriptor | UUIDs and hashes | Deterministic document/chunk identity |
| `app/rag/contracts.py` | pipeline method signatures | `RAGPipelineContract` | Common behavior required by future pipeline types |
| `experiments/config.py` | YAML mapping | validated `ExperimentConfig` | Strict experiment parameters and fingerprint |
| `experiments/dataset.py` | benchmark JSON | validated `BenchmarkDataset` | Strict question labels and dataset fingerprint |
| `experiments/runner.py` | config, dataset, pipeline | persisted run artifacts | Batch execution, failure isolation, metrics and resume |
| `app/rag/registry.py` | `ExperimentConfig` | `RAGPipelineContract` | Create the configured pipeline without Runner branching |

## Boundary decisions

- File parsing happens in the API or caller before `RAGPipeline.index_document`.
  The former `index_file` and `index_upload` pass-through methods were removed so
  the pipeline has one ingestion entry point.
- `RAGPipeline` owns orchestration, while `VectorStore` is the only Qdrant adapter.
- Runtime connectivity and secrets come from `app/config.py`; reproducible
  experiment variables come from validated YAML.
- API Pydantic schemas remain separate from the internal typed `PipelineResult`.
  `query()` is a compatibility adapter around the common `run()` contract.
- The current `RAGPipeline` is the dense implementation. Future BM25, hybrid, or
  reranking pipelines must satisfy the same `RAGPipelineContract`.

## Runnable baseline

The current baseline is dense retrieval with Qdrant, `top_k=5`, no reranker and
no query rewrite. Generation uses the configured LLM provider or the deterministic
retrieval-only fallback.

```bash
docker compose up -d --build
./scripts/run_week1_demo.sh
```

The script verifies health, ingestion, retrieval, grounded query, and Qdrant
health. This is a functional RAG baseline, not yet the reproducible batch
Benchmark baseline required at the end of Week 1.

## Remaining gaps after Day 2

- The evaluation dataset contains only four retrieval questions.
- There is no persisted run directory or complete experiment metadata.
- Latency is logged per request, but p50/p95 and token statistics are not aggregated.
- `evaluation.runner` remains the retrieval-only API adapter; full pipeline
  execution and failure isolation live in `experiments.runner`.
