"""Behavioral contract implemented by all benchmark RAG pipelines."""

from typing import Protocol, runtime_checkable

from app.rag.models import (
    Answer,
    Document,
    IngestionResult,
    PipelineResult,
    QueryInput,
    RetrievedChunk,
)


@runtime_checkable
class RAGPipelineContract(Protocol):
    name: str
    version: str

    def ingest(self, documents: list[Document]) -> IngestionResult: ...

    def retrieve(self, query: str, top_k: int) -> list[RetrievedChunk]: ...

    def generate(self, query: str, chunks: list[RetrievedChunk]) -> Answer: ...

    def run(self, request: QueryInput) -> PipelineResult: ...
