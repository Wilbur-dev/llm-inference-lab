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


def _answerable_item(**overrides):
    item = {
        "query_id": "q0001",
        "question": "What is RAG?",
        "reference_answer": "Retrieval-augmented generation.",
        "relevant_document_ids": ["document-1"],
        "relevant_chunk_ids": ["chunk-1"],
        "question_type": "single_document_fact",
        "difficulty": "easy",
        "answerable": True,
        "tags": ["rag"],
    }
    item.update(overrides)
    return item


def _unanswerable_item(**overrides):
    item = {
        "query_id": "q0002",
        "question": "What is not covered?",
        "reference_answer": None,
        "relevant_document_ids": [],
        "relevant_chunk_ids": [],
        "question_type": "unanswerable",
        "difficulty": "medium",
        "answerable": False,
        "tags": [],
    }
    item.update(overrides)
    return item


def test_dataset_is_strict_and_does_not_accept_legacy_query_field(tmp_path):
    path = tmp_path / "benchmark.json"
    path.write_text(
        json.dumps(
            _dataset(
                [
                    {
                        **_answerable_item(),
                        "query": "legacy field",
                    }
                ]
            )
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValidationError, match="Invalid benchmark dataset"):
        load_benchmark_dataset(path)


def test_dataset_rejects_duplicate_query_ids():
    item = _answerable_item()

    with pytest.raises(ValueError, match="query_id values must be unique"):
        BenchmarkDataset.model_validate(_dataset([item, item]))


def test_dataset_fingerprint_ignores_semantically_irrelevant_order():
    first = BenchmarkDataset.model_validate(
        _dataset(
            [
                {
                    **_answerable_item(
                        query_id="q0002",
                        question="Second?",
                        relevant_document_ids=["document-b", "document-a"],
                        relevant_chunk_ids=["b", "a"],
                        tags=["two", "one"],
                    ),
                },
                _unanswerable_item(query_id="q0001", question="First?"),
            ]
        )
    )
    second = BenchmarkDataset.model_validate(
        _dataset(
            [
                first.items[1].model_dump(),
                {
                    **first.items[0].model_dump(),
                    "relevant_document_ids": ["document-a", "document-b"],
                    "relevant_chunk_ids": ["a", "b"],
                    "tags": ["one", "two"],
                },
            ]
        )
    )

    assert first.fingerprint() == second.fingerprint()


def test_answerable_item_requires_reference_answer():
    with pytest.raises(ValueError, match="require reference_answer"):
        BenchmarkDataset.model_validate(
            _dataset([_answerable_item(reference_answer=None)])
        )


def test_answerable_item_requires_relevant_document_ids():
    with pytest.raises(ValueError, match="require relevant_document_ids"):
        BenchmarkDataset.model_validate(
            _dataset([_answerable_item(relevant_document_ids=[])])
        )


def test_answerable_item_requires_relevant_chunk_ids():
    with pytest.raises(ValueError, match="require relevant_chunk_ids"):
        BenchmarkDataset.model_validate(
            _dataset([_answerable_item(relevant_chunk_ids=[])])
        )


def test_answerable_item_rejects_unanswerable_question_type():
    with pytest.raises(ValueError, match="cannot use unanswerable"):
        BenchmarkDataset.model_validate(
            _dataset([_answerable_item(question_type="unanswerable")])
        )


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("reference_answer", "unexpected", "cannot have reference_answer"),
        ("relevant_document_ids", ["document-1"], "cannot have relevant_document_ids"),
        ("relevant_chunk_ids", ["chunk-1"], "cannot have relevant_chunk_ids"),
        ("question_type", "ambiguous", "must use unanswerable question_type"),
    ],
)
def test_unanswerable_item_rejects_inconsistent_annotations(field, value, message):
    with pytest.raises(ValueError, match=message):
        BenchmarkDataset.model_validate(
            _dataset([_unanswerable_item(**{field: value})])
        )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("relevant_document_ids", ["document-1", "document-1"]),
        ("relevant_chunk_ids", ["chunk-1", "chunk-1"]),
        ("tags", ["rag", "rag"]),
    ],
)
def test_item_rejects_duplicate_list_values(field, value):
    with pytest.raises(ValueError, match="values must be unique"):
        BenchmarkDataset.model_validate(
            _dataset([_answerable_item(**{field: value})])
        )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("question_type", "unsupported"),
        ("difficulty", "extreme"),
    ],
)
def test_item_rejects_unknown_taxonomy_values(field, value):
    with pytest.raises(ValueError):
        BenchmarkDataset.model_validate(
            _dataset([_answerable_item(**{field: value})])
        )


def test_dataset_fingerprint_changes_when_annotation_changes():
    original = BenchmarkDataset.model_validate(
        _dataset([_answerable_item()])
    )
    changed = BenchmarkDataset.model_validate(
        _dataset([_answerable_item(reference_answer="A changed answer.")])
    )

    assert original.fingerprint() != changed.fingerprint()
