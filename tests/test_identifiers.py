from app.rag.identifiers import (
    build_chunk_id,
    build_chunking_fingerprint,
    build_document_id,
    build_document_version,
)
from experiments.dataset import load_benchmark_dataset


def test_document_identity_is_stable_but_version_tracks_content():
    document_id = build_document_id("local_file", "docs/handbook.md")

    assert document_id == build_document_id("LOCAL_FILE", "docs/handbook.md")
    assert build_document_version("same\r\ncontent") == build_document_version(
        "same\ncontent"
    )
    assert build_document_version("old") != build_document_version("new")


def test_chunk_id_includes_algorithm_config_and_locator():
    base = build_chunking_fingerprint(
        strategy="character",
        implementation_version="1",
        parameters={"chunk_size": 500, "overlap": 50},
    )
    changed = build_chunking_fingerprint(
        strategy="character",
        implementation_version="2",
        parameters={"chunk_size": 500, "overlap": 50},
    )
    args = {
        "document_id": "doc",
        "document_version": "v1",
        "locator": {"type": "character_range", "start": 0, "end": 10},
        "text": "content",
    }

    first = build_chunk_id(chunking_fingerprint=base, **args)
    assert first == build_chunk_id(chunking_fingerprint=base, **args)
    assert first != build_chunk_id(chunking_fingerprint=changed, **args)


def test_day3_benchmark_placeholder_uses_strict_schema():
    benchmark = load_benchmark_dataset("data/eval/retrieval_benchmark.json")

    assert benchmark.dataset.name == "industrial_revolution_zh"
    assert len(benchmark.items) == 40
