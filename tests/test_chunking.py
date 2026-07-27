import pytest

from app.rag.chunking import chunk_document
from app.rag.models import Document


def test_chunk_document_with_overlap():
    doc = Document(
        doc_id="d1",
        source="test.txt",
        content="a" * 1000,
        metadata={},
    )
    chunks = chunk_document(doc)
    assert len(chunks) >= 2
    assert all(c.doc_id == "d1" for c in chunks)
    assert chunks[0].index == 0


def test_chunk_document_accepts_per_run_overrides():
    doc = Document(doc_id="d1", source="test.md", content="a" * 250)

    chunks = chunk_document(doc, chunk_size=100, chunk_overlap=20)

    assert len(chunks) == 3
    assert chunks[0].metadata["char_start"] == 0
    assert chunks[1].metadata["char_start"] == 80


def test_chunk_ids_are_deterministic_and_config_sensitive():
    doc = Document(
        doc_id="stable-document",
        source="test.md",
        content="a" * 250,
        version="content-v1",
    )

    first = chunk_document(doc, chunk_size=100, chunk_overlap=20)
    repeated = chunk_document(doc, chunk_size=100, chunk_overlap=20)
    changed_config = chunk_document(doc, chunk_size=120, chunk_overlap=20)

    assert [chunk.chunk_id for chunk in first] == [
        chunk.chunk_id for chunk in repeated
    ]
    assert first[0].chunk_id != changed_config[0].chunk_id
    assert first[0].chunking_fingerprint != changed_config[0].chunking_fingerprint


@pytest.mark.parametrize(
    ("chunk_size", "chunk_overlap", "message"),
    [
        (0, 0, "chunk_size must be greater than zero"),
        (100, -1, "chunk_overlap must be zero or greater"),
        (100, 100, "chunk_overlap must be smaller than chunk_size"),
    ],
)
def test_chunk_document_rejects_invalid_overrides(
    chunk_size: int,
    chunk_overlap: int,
    message: str,
) -> None:
    doc = Document(doc_id="d1", source="test.md", content="content")

    with pytest.raises(ValueError, match=message):
        chunk_document(
            doc,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
