"""End-to-end RAG pipeline — Week 1 + Week 2 retrieval quality."""

import time
import uuid
from typing import TYPE_CHECKING

from app.config import get_settings
from app.exceptions import GenerationError, RetrievalError
from app.llm.base import LLMClient, LLMGenerationError
from app.llm.factory import get_llm_client
from app.logging_config import get_logger
from app.rag.chunking import chunk_document
from app.rag.embedding import EmbeddingService
from app.rag.grounding import assess_grounding, filter_by_score_threshold
from app.rag.models import (
    Answer,
    CitationData,
    Document,
    GroundingResult,
    IngestionResult,
    PipelineResult,
    PipelineTimings,
    QueryInput,
    RetrievedChunk,
)
from app.rag.prompts import PromptBuilder
from app.rag.vector_store import VectorStore

logger = get_logger(__name__)

if TYPE_CHECKING:
    from experiments.config import ExperimentConfig


class RAGPipeline:
    """Current dense-retrieval implementation of the benchmark contract."""

    name = "dense"
    version = "1"

    def __init__(
        self,
        collection_name: str | None = None,
        *,
        llm_client: LLMClient | None = None,
        embedder: EmbeddingService | None = None,
        vector_store: VectorStore | None = None,
        experiment_config: "ExperimentConfig | None" = None,
    ) -> None:
        self._config = experiment_config
        embedding_config = experiment_config.embedding if experiment_config else None
        configured_collection = (
            experiment_config.retrieval.collection_name
            if experiment_config
            else collection_name
        )
        self._embedder = embedder or EmbeddingService(
            model_name=embedding_config.model if embedding_config else None,
            batch_size=embedding_config.batch_size if embedding_config else None,
            normalize=embedding_config.normalize if embedding_config else True,
        )
        self._store = vector_store or VectorStore(collection_name=configured_collection)
        self._store.ensure_collection(self._embedder.dimension)
        self._llm_client = (
            llm_client
            if llm_client is not None or experiment_config is not None
            else get_llm_client()
        )

    def ingest(self, documents: list[Document]) -> IngestionResult:
        """Index multiple documents through the stable pipeline contract."""
        t0 = time.perf_counter()
        total_chunks = 0
        for document in documents:
            result = self.index_document(document)
            total_chunks += int(result["chunks_indexed"])
        return IngestionResult(
            documents_processed=len(documents),
            chunks_indexed=total_chunks,
            latency_ms=round((time.perf_counter() - t0) * 1000, 2),
        )

    def index_document(
        self,
        doc: Document,
        *,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ) -> dict:
        t0 = time.perf_counter()
        if self._config is not None:
            chunk_size = (
                chunk_size
                if chunk_size is not None
                else self._config.chunking.chunk_size
            )
            chunk_overlap = (
                chunk_overlap
                if chunk_overlap is not None
                else self._config.chunking.overlap
            )
        chunks = chunk_document(
            doc,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            strategy=(
                self._config.chunking.strategy
                if self._config
                else "character"
            ),
            implementation_version=(
                self._config.chunking.implementation_version
                if self._config
                else "1"
            ),
        )
        if not chunks:
            return {
                "doc_id": doc.doc_id,
                "source": doc.source,
                "chunks_indexed": 0,
                "latency_ms": 0,
            }

        vectors = self._embedder.embed_texts([c.text for c in chunks])
        count = self._store.upsert_chunks(chunks, vectors)
        latency_ms = (time.perf_counter() - t0) * 1000
        logger.info(
            "document_indexed",
            doc_id=doc.doc_id,
            source=doc.source,
            chunks=count,
            latency_ms=round(latency_ms, 2),
        )
        return {
            "doc_id": doc.doc_id,
            "source": doc.source,
            "chunks_indexed": count,
            "latency_ms": round(latency_ms, 2),
        }

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        *,
        score_threshold: float | None = None,
    ) -> list[RetrievedChunk]:
        settings = get_settings()
        default_top_k = (
            self._config.retrieval.top_k if self._config else settings.top_k
        )
        k = top_k or default_top_k
        configured_threshold = (
            self._config.retrieval.score_threshold
            if self._config
            else settings.score_threshold
        )
        threshold = (
            score_threshold
            if score_threshold is not None
            else configured_threshold
        )
        t0 = time.perf_counter()
        try:
            qvec = self._embedder.embed_query(query)
            results = self._store.search(qvec, k)
        except Exception as exc:
            raise RetrievalError(
                "Vector search failed",
                details={"query_len": len(query), "error": str(exc)},
            ) from exc

        filtered = filter_by_score_threshold(results, threshold)
        latency_ms = (time.perf_counter() - t0) * 1000
        logger.info(
            "retrieval_complete",
            query_len=len(query),
            hits=len(results),
            hits_after_threshold=len(filtered),
            score_threshold=threshold,
            latency_ms=round(latency_ms, 2),
        )
        return filtered

    def generate(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        *,
        prompt_version: str | None = None,
    ) -> Answer:
        """Generate an answer in the common contract format."""
        settings = get_settings()
        generation_config = self._config.generation if self._config else None
        version = (
            prompt_version
            or (generation_config.prompt_version if generation_config else None)
            or settings.prompt_version
        )
        temperature = (
            generation_config.temperature
            if generation_config
            else settings.llm_temperature
        )
        text, provider = _generate_answer(
            query,
            _format_context(chunks),
            chunks,
            version,
            temperature=temperature,
            llm_client=self._llm_client,
        )
        return Answer(
            text=text,
            provider=provider,
            model=(
                generation_config.model
                if generation_config and generation_config.model
                else settings.resolved_llm_model
                if provider not in {"no_context", "retrieval_only"}
                else None
            ),
            prompt_version=version,
            citations=[
                CitationData(
                    chunk_id=chunk.chunk_id,
                    score=round(chunk.score, 4),
                    source=str(chunk.metadata.get("source", "unknown")),
                    excerpt=chunk.text[:200]
                    + ("..." if len(chunk.text) > 200 else ""),
                )
                for chunk in chunks
            ],
        )

    def run(self, request: QueryInput) -> PipelineResult:
        """Run retrieval and generation with one stable result shape."""
        total_start = time.perf_counter()
        retrieval_start = time.perf_counter()
        chunks = self.retrieve(
            request.question,
            request.top_k,
            score_threshold=request.score_threshold,
        )
        retrieval_ms = (time.perf_counter() - retrieval_start) * 1000

        generation_start = time.perf_counter()
        answer = self.generate(
            request.question,
            chunks,
            prompt_version=request.prompt_version,
        )
        generation_ms = (time.perf_counter() - generation_start) * 1000
        grounding_data = assess_grounding(
            answer.text,
            chunks,
            min_top_score=(
                self._config.generation.min_grounding_score
                if self._config
                else get_settings().min_grounding_score
            ),
        )
        total_ms = (time.perf_counter() - total_start) * 1000
        return PipelineResult(
            request_id=str(uuid.uuid4()),
            pipeline_name=self.name,
            pipeline_version=self.version,
            question=request.question,
            answer=answer,
            retrieved_chunks=chunks,
            timings=PipelineTimings(
                retrieval_ms=round(retrieval_ms, 2),
                generation_ms=round(generation_ms, 2),
                total_ms=round(total_ms, 2),
            ),
            grounding=GroundingResult(
                grounded=bool(grounding_data["grounded"]),
                reason=str(grounding_data["reason"]),
                top_score=float(grounding_data["top_score"]),
                is_refusal=bool(grounding_data["is_refusal"]),
                citation_check=dict(grounding_data["citation_check"]),
            ),
        )

    def query(
        self,
        question: str,
        top_k: int | None = None,
        *,
        score_threshold: float | None = None,
        prompt_version: str | None = None,
    ) -> dict:
        """Backward-compatible API adapter around the typed ``run`` contract."""
        return self.run(
            QueryInput(
                question=question,
                top_k=top_k,
                score_threshold=score_threshold,
                prompt_version=prompt_version,
            )
        ).to_api_dict()

    def run_retrieval_experiment(
        self,
        query: str,
        *,
        top_k_values: list[int] | None = None,
        score_thresholds: list[float | None] | None = None,
    ) -> dict:
        """Compare retrieval under different top_k and score thresholds."""
        settings = get_settings()
        configured_top_k = (
            self._config.retrieval.top_k if self._config else settings.top_k
        )
        k_list = top_k_values or [1, 3, 5, configured_top_k]
        thresholds = score_thresholds or [None, 0.3, 0.5]
        runs = []
        for k in k_list:
            for th in thresholds:
                t0 = time.perf_counter()
                hits = self.retrieve(query, k, score_threshold=th)
                runs.append(
                    {
                        "top_k": k,
                        "score_threshold": th,
                        "hit_count": len(hits),
                        "top_score": round(hits[0].score, 4) if hits else None,
                        "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
                    }
                )
        return {"query": query, "runs": runs}


def _format_context(chunks: list[RetrievedChunk]) -> str:
    parts = []
    for i, c in enumerate(chunks, 1):
        src = c.metadata.get("source", "doc")
        parts.append(f"[{i}] (source={src}, score={c.score:.3f})\n{c.text}")
    return "\n\n".join(parts)


def _generate_answer(
    question: str,
    context: str,
    chunks: list[RetrievedChunk],
    prompt_version: str,
    *,
    temperature: float,
    llm_client: LLMClient | None = None,
) -> tuple[str, str]:
    if not chunks:
        return (
            "I don't have enough information in the knowledge base to answer this question.",
            "no_context",
        )

    client = llm_client
    if client is not None:
        messages = PromptBuilder(prompt_version).build_messages(question, context)
        try:
            answer = client.generate(messages, temperature=temperature)
            return answer, client.provider_name
        except LLMGenerationError as exc:
            raise GenerationError(
                "LLM generation failed",
                details={"provider": client.provider_name, **exc.details},
            ) from exc

    top = chunks[0]
    return (
        f"Based on retrieved context [1] (score={top.score:.3f}):\n\n"
        f"{top.text}\n\n"
        f"(Set LLM_PROVIDER in .env for full synthesis with prompt {prompt_version}.)",
        "retrieval_only",
    )
