import json

import pytest

from app.exceptions import ValidationError
from experiments.dataset import BenchmarkDataset, load_benchmark_dataset


def _dataset(items):
    return {
        "schema_version": "1",
        "dataset": {"name": "company_docs_v1", "version": "1"},
        "items": items,
    }


def test_dataset_is_strict_and_does_not_accept_legacy_query_field(tmp_path):
    path = tmp_path / "benchmark.json"
    path.write_text(
        json.dumps(
            _dataset(
                [
                    {
                        "query_id": "q0001",
                        "query": "legacy field",
                        "relevant_chunk_ids": ["chunk-1"],
                        "answerable": True,
                        "tags": [],
                    }
                ]
            )
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValidationError, match="Invalid benchmark dataset"):
        load_benchmark_dataset(path)


def test_dataset_rejects_duplicate_query_ids():
    item = {
        "query_id": "q0001",
        "question": "What is RAG?",
        "relevant_chunk_ids": ["chunk-1"],
        "answerable": True,
        "tags": [],
    }

    with pytest.raises(ValueError, match="query_id values must be unique"):
        BenchmarkDataset.model_validate(_dataset([item, item]))


def test_dataset_fingerprint_ignores_semantically_irrelevant_order():
    first = BenchmarkDataset.model_validate(
        _dataset(
            [
                {
                    "query_id": "q0002",
                    "question": "Second?",
                    "relevant_chunk_ids": ["b", "a"],
                    "answerable": True,
                    "tags": ["two", "one"],
                },
                {
                    "query_id": "q0001",
                    "question": "First?",
                    "relevant_chunk_ids": [],
                    "answerable": False,
                    "tags": [],
                },
            ]
        )
    )
    second = BenchmarkDataset.model_validate(
        _dataset(
            [
                first.items[1].model_dump(),
                {
                    **first.items[0].model_dump(),
                    "relevant_chunk_ids": ["a", "b"],
                    "tags": ["one", "two"],
                },
            ]
        )
    )

    assert first.fingerprint() == second.fingerprint()
