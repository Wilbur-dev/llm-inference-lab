"""Deterministic character chunking with overlap."""

from app.config import get_settings
from app.rag.identifiers import (
    build_chunk_id,
    build_chunking_fingerprint,
    build_document_version,
)
from app.rag.models import Chunk, Document

CHUNKING_STRATEGY = "character"
CHUNKING_IMPLEMENTATION_VERSION = "1"


def chunk_document(
    doc: Document,
    *,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
    strategy: str = CHUNKING_STRATEGY,
    implementation_version: str = CHUNKING_IMPLEMENTATION_VERSION,
) -> list[Chunk]:
    settings = get_settings()
    size = chunk_size if chunk_size is not None else settings.chunk_size
    overlap = (
        chunk_overlap if chunk_overlap is not None else settings.chunk_overlap
    )
    if size <= 0:
        raise ValueError("chunk_size must be greater than zero")
    if overlap < 0:
        raise ValueError("chunk_overlap must be zero or greater")
    if overlap >= size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")
    if strategy != CHUNKING_STRATEGY:
        raise ValueError(f"Unsupported chunking strategy: {strategy}")

    text = doc.content
    if not text:
        return []

    document_version = doc.version or build_document_version(text)
    fingerprint = build_chunking_fingerprint(
        strategy=strategy,
        implementation_version=implementation_version,
        parameters={"chunk_size": size, "overlap": overlap},
    )

    chunks: list[Chunk] = []
    start = 0
    index = 0
    while start < len(text):
        end = min(start + size, len(text))
        piece = text[start:end].strip()
        if piece:
            locator = {
                "type": "character_range",
                "index": index,
                "start": start,
                "end": end,
            }
            chunks.append(
                Chunk(
                    chunk_id=build_chunk_id(
                        document_id=doc.doc_id,
                        document_version=document_version,
                        chunking_fingerprint=fingerprint,
                        locator=locator,
                        text=piece,
                    ),
                    doc_id=doc.doc_id,
                    text=piece,
                    index=index,
                    metadata={
                        "source": doc.source,
                        "char_start": start,
                        "char_end": end,
                        **doc.metadata,
                    },
                    document_version=document_version,
                    chunking_fingerprint=fingerprint,
                    locator=locator,
                )
            )
            index += 1
        if end >= len(text):
            break
        start = end - overlap

    return chunks
