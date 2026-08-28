"""Build a deterministic, human-reviewable chunk catalog from a frozen corpus."""

import hashlib
import json
import os
from pathlib import Path
from typing import Any

from app.rag.chunking import chunk_document
from app.rag.ingestion import ingest_file


def load_frozen_manifest(path: str | Path) -> dict[str, Any]:
    manifest_path = Path(path)
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read corpus manifest: {manifest_path}") from exc

    corpus = manifest.get("corpus", {})
    documents = manifest.get("documents")
    chunking = manifest.get("chunking_contract", {})
    if corpus.get("status") != "frozen":
        raise ValueError("Corpus manifest must have status=frozen")
    if not isinstance(documents, list) or not documents:
        raise ValueError("Corpus manifest must contain documents")
    if corpus.get("document_count") != len(documents):
        raise ValueError("Corpus document_count does not match documents")
    if chunking.get("strategy") != "character":
        raise ValueError("Only character chunking is supported")
    if not isinstance(chunking.get("chunk_size"), int):
        raise ValueError("chunk_size must be an integer")
    if not isinstance(chunking.get("overlap"), int):
        raise ValueError("overlap must be an integer")
    return manifest


def build_chunk_catalog(
    manifest_path: str | Path,
) -> list[dict[str, Any]]:
    manifest_path = Path(manifest_path).resolve()
    manifest = load_frozen_manifest(manifest_path)
    corpus_dir = manifest_path.parent
    corpus = manifest["corpus"]
    chunking = manifest["chunking_contract"]
    records: list[dict[str, Any]] = []

    for entry in sorted(
        manifest["documents"], key=lambda item: item["source_key"]
    ):
        source_key = str(entry["source_key"])
        document_path = corpus_dir / source_key
        if not document_path.is_file():
            raise ValueError(f"Corpus document not found: {source_key}")
        actual_hash = hashlib.sha256(document_path.read_bytes()).hexdigest()
        if actual_hash != entry.get("sha256"):
            raise ValueError(f"Corpus document hash mismatch: {source_key}")

        stable_source_key = f"history_industrial_revolution/{source_key}"
        document = ingest_file(
            document_path,
            source_namespace="benchmark_corpus",
            source_key=stable_source_key,
        )
        chunks = chunk_document(
            document,
            chunk_size=chunking["chunk_size"],
            chunk_overlap=chunking["overlap"],
            strategy=chunking["strategy"],
            implementation_version=chunking["implementation_version"],
        )
        for chunk in chunks:
            records.append(
                {
                    "schema_version": "1",
                    "corpus_name": corpus["name"],
                    "corpus_version": corpus["version"],
                    "document_id": document.doc_id,
                    "document_version": document.version,
                    "source_key": stable_source_key,
                    "source": document.source,
                    "chunk_id": chunk.chunk_id,
                    "chunk_index": chunk.index,
                    "char_start": chunk.locator["start"],
                    "char_end": chunk.locator["end"],
                    "chunking_fingerprint": chunk.chunking_fingerprint,
                    "text": chunk.text,
                }
            )

    chunk_ids = [record["chunk_id"] for record in records]
    if len(chunk_ids) != len(set(chunk_ids)):
        raise ValueError("Chunk catalog contains duplicate chunk IDs")
    return records


def write_chunk_catalog(path: str | Path, records: list[dict[str, Any]]) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
        file.flush()
        os.fsync(file.fileno())
    os.replace(temporary, output_path)
