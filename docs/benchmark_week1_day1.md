# Benchmark Week 1 - Day 1 Audit

## Goal

Map the existing RAG system, make every module's input and output explicit,
remove duplicate pass-through wrappers, and keep the current baseline runnable.

## Existing assets retained

- PDF and Markdown ingestion
- configurable overlapping chunking
- cached, batched sentence-transformer embeddings
- Qdrant dense retrieval
- optional LLM generation with retrieval-only fallback
- citations, refusal behavior, and grounding checks
- retrieval metrics: Hit@K, Recall@K, and MRR
- FastAPI endpoints, Docker files, and unit/API tests

## Changes made on Day 1

1. Replaced the old feature-oriented architecture note with the actual offline,
   online, and evaluation data flows.
2. Documented the input, output, and ownership boundary of every current module.
3. Removed `RAGPipeline.index_file` and `RAGPipeline.index_upload`. Both methods
   only forwarded to ingestion before calling `index_document`; callers now parse
   the input and use the single pipeline ingestion boundary.
4. Restored per-run `chunk_size` and `chunk_overlap` arguments on
   `chunk_document`. The pipeline and chunk sweep already called this interface,
   but the implementation no longer accepted it, which made baseline ingestion
   fail at runtime.
5. Added validation and regression tests for chunk overrides.

## Current baseline definition

| Component | Current default |
|---|---|
| Chunking | character window, size 512, overlap 64 |
| Embedding | `sentence-transformers/all-MiniLM-L6-v2` |
| Retriever | Qdrant dense cosine retrieval |
| Top K | 5 |
| Reranker | disabled |
| Query rewrite | disabled |
| Generation | configured provider or retrieval-only fallback |

These defaults describe the existing runnable baseline. Aligning them with the
PDF's fixed Benchmark baseline is deferred to the configuration work on Day 2.

## Definition of done

- [x] Current RAG code and call sites inventoried
- [x] Offline, online, and evaluation flows documented
- [x] Module inputs and outputs documented
- [x] Duplicate ingestion pass-through wrappers removed
- [x] Known baseline-breaking chunking mismatch fixed
- [ ] Full Docker baseline executed against Qdrant

The final item requires Docker/Qdrant and the project's ML dependencies. Unit
and static validation can be performed independently; a full run should use the
commands in `docs/architecture.md`.

## Next-day handoff

Day 2 should introduce the unified internal data models, pipeline protocol, and
experiment configuration. It should not redesign ingestion, embeddings, or the
vector store unless a contract test demonstrates a need.
