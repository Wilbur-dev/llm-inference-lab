"""Stable internal contracts shared by RAG pipelines and experiment runners."""

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class Document:
    doc_id: str
    source: str
    content: str
    metadata: dict[str, Any] = field(default_factory=dict)
    version: str = ""
    source_namespace: str = "unknown"
    source_key: str = ""


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    text: str
    index: int
    metadata: dict[str, Any] = field(default_factory=dict)
    document_version: str = ""
    chunking_fingerprint: str = ""
    locator: dict[str, Any] = field(default_factory=dict)


@dataclass
class RetrievedChunk:
    chunk_id: str
    text: str
    score: float
    metadata: dict[str, Any] = field(default_factory=dict)
    rank: int = 0
    retriever: str = "dense"


@dataclass(frozen=True)
class QueryInput:
    question: str
    top_k: int | None = None
    score_threshold: float | None = None
    prompt_version: str | None = None


@dataclass(frozen=True)
class CitationData:
    chunk_id: str
    score: float
    source: str
    excerpt: str


@dataclass(frozen=True)
class Answer:
    text: str
    provider: str
    model: str | None
    prompt_version: str
    citations: list[CitationData] = field(default_factory=list)
    input_tokens: int | None = None
    output_tokens: int | None = None


@dataclass(frozen=True)
class PipelineTimings:
    retrieval_ms: float
    generation_ms: float
    total_ms: float


@dataclass(frozen=True)
class GroundingResult:
    grounded: bool
    reason: str
    top_score: float
    is_refusal: bool
    citation_check: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PipelineError:
    stage: str
    error_type: str
    message: str


@dataclass(frozen=True)
class IngestionResult:
    documents_processed: int
    chunks_indexed: int
    latency_ms: float


@dataclass(frozen=True)
class PipelineResult:
    request_id: str
    pipeline_name: str
    pipeline_version: str
    question: str
    answer: Answer
    retrieved_chunks: list[RetrievedChunk]
    timings: PipelineTimings
    grounding: GroundingResult
    error: PipelineError | None = None

    def to_api_dict(self) -> dict[str, Any]:
        """Preserve the existing HTTP response while the runner uses this contract."""
        return {
            "question": self.question,
            "answer": self.answer.text,
            "generation_mode": self.answer.provider,
            "prompt_version": self.answer.prompt_version,
            "citations": [asdict(citation) for citation in self.answer.citations],
            "retrieval_count": len(self.retrieved_chunks),
            "grounding": asdict(self.grounding),
            "latency_ms": self.timings.total_ms,
        }
