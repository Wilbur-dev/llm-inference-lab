import hashlib
import json

import pytest

from experiments.chunk_catalog import build_chunk_catalog, write_chunk_catalog


def _write_manifest(tmp_path, *, content="# Title\n\nStable content."):
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    document_path = corpus_dir / "document.md"
    document_path.write_text(content, encoding="utf-8")
    digest = hashlib.sha256(document_path.read_bytes()).hexdigest()
    manifest = {
        "schema_version": "1",
        "corpus": {
            "name": "test_corpus",
            "version": "1",
            "status": "frozen",
            "document_count": 1,
        },
        "chunking_contract": {
            "strategy": "character",
            "implementation_version": "1",
            "chunk_size": 10,
            "overlap": 2,
        },
        "documents": [
            {
                "source_key": "document.md",
                "sha256": digest,
            }
        ],
    }
    manifest_path = corpus_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return manifest_path, document_path


def test_catalog_is_deterministic_and_contains_stable_ids(tmp_path):
    manifest_path, _ = _write_manifest(tmp_path)

    first = build_chunk_catalog(manifest_path)
    second = build_chunk_catalog(manifest_path)

    assert first == second
    assert len(first) > 1
    assert len({record["document_id"] for record in first}) == 1
    assert len({record["chunk_id"] for record in first}) == len(first)
    assert all(record["text"] for record in first)


def test_catalog_rejects_document_changed_after_freeze(tmp_path):
    manifest_path, document_path = _write_manifest(tmp_path)
    document_path.write_text("Changed after freeze.", encoding="utf-8")

    with pytest.raises(ValueError, match="hash mismatch"):
        build_chunk_catalog(manifest_path)


def test_catalog_jsonl_output_is_reproducible(tmp_path):
    manifest_path, _ = _write_manifest(tmp_path)
    records = build_chunk_catalog(manifest_path)
    output = tmp_path / "catalog.jsonl"

    write_chunk_catalog(output, records)
    first_bytes = output.read_bytes()
    write_chunk_catalog(output, records)

    assert output.read_bytes() == first_bytes
    assert len(output.read_text(encoding="utf-8").splitlines()) == len(records)
