"""Deterministic identifiers for reproducible document and chunk indexing."""

import hashlib
import json
import uuid
from pathlib import PurePosixPath
from typing import Any, Mapping

DOCUMENT_NAMESPACE_UUID = uuid.UUID("8899a43c-f4d7-4aaf-b4cf-cc939d42c4d6")
CHUNK_NAMESPACE_UUID = uuid.UUID("54238349-c819-4c4b-90ad-45db02615bb0")


def canonical_json(value: Mapping[str, Any]) -> str:
    """Serialize configuration in a stable form suitable for hashing."""
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def content_hash(content: str) -> str:
    """Return the SHA-256 version of normalized text content."""
    normalized = content.replace("\r\n", "\n").replace("\r", "\n").strip()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def normalize_source_key(source_key: str) -> str:
    """Normalize a logical source key without binding it to a host absolute path."""
    normalized = source_key.replace("\\", "/").strip()
    return str(PurePosixPath(normalized))


def build_document_id(source_namespace: str, source_key: str) -> str:
    """Build a stable logical document UUID from its source-system identity."""
    identity = f"{source_namespace.strip().lower()}:{normalize_source_key(source_key)}"
    return str(uuid.uuid5(DOCUMENT_NAMESPACE_UUID, identity))


def build_document_version(content: str) -> str:
    """Build a content version; the logical document ID remains unchanged."""
    return content_hash(content)


def build_chunking_fingerprint(
    *,
    strategy: str,
    implementation_version: str,
    parameters: Mapping[str, Any],
) -> str:
    """Fingerprint the chunking algorithm, implementation version, and parameters."""
    descriptor = {
        "schema_version": 1,
        "strategy": strategy,
        "implementation_version": implementation_version,
        "parameters": dict(parameters),
    }
    return hashlib.sha256(canonical_json(descriptor).encode("utf-8")).hexdigest()


def build_chunk_id(
    *,
    document_id: str,
    document_version: str,
    chunking_fingerprint: str,
    locator: Mapping[str, Any],
    text: str,
) -> str:
    """Build a Qdrant-compatible deterministic UUID for a chunk."""
    identity = canonical_json(
        {
            "document_id": document_id,
            "document_version": document_version,
            "chunking_fingerprint": chunking_fingerprint,
            "locator": dict(locator),
            "content_hash": content_hash(text),
        }
    )
    return str(uuid.uuid5(CHUNK_NAMESPACE_UUID, identity))
