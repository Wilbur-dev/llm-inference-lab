from app.rag.contracts import RAGPipelineContract
from app.rag.models import Document, QueryInput, RetrievedChunk
from app.rag.pipeline import RAGPipeline


class FakeEmbedder:
    dimension = 3

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0, 0.0] for _ in texts]

    def embed_query(self, query: str) -> list[float]:
        return [1.0, 0.0, 0.0]


class FakeStore:
    collection_name = "fake"

    def __init__(self) -> None:
        self.indexed = []

    def ensure_collection(self, vector_size: int) -> None:
        assert vector_size == 3

    def upsert_chunks(self, chunks, vectors) -> int:
        self.indexed.extend(chunks)
        return len(chunks)

    def search(self, query_vector, top_k: int):
        return [
            RetrievedChunk(
                chunk_id="chunk-1",
                text="RAG retrieves context.",
                score=0.9,
                metadata={"source": "test.md"},
                rank=1,
            )
        ][:top_k]


def test_dense_pipeline_satisfies_contract_and_returns_typed_result():
    pipeline = RAGPipeline(embedder=FakeEmbedder(), vector_store=FakeStore())

    assert isinstance(pipeline, RAGPipelineContract)
    result = pipeline.run(QueryInput(question="What does RAG do?", top_k=1))

    assert result.pipeline_name == "dense"
    assert result.answer.provider == "retrieval_only"
    assert result.retrieved_chunks[0].rank == 1
    assert result.timings.total_ms >= 0


def test_pipeline_ingest_uses_common_contract():
    store = FakeStore()
    pipeline = RAGPipeline(embedder=FakeEmbedder(), vector_store=store)
    document = Document("doc", "test.md", "content")

    result = pipeline.ingest([document])

    assert result.documents_processed == 1
    assert result.chunks_indexed == 1
    assert len(store.indexed) == 1
