"""Strict benchmark dataset contract and deterministic fingerprinting."""

import hashlib
import json
from pathlib import Path
from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError as PydanticValidationError,
    field_validator,
    model_validator,
)

from app.exceptions import ValidationError
from app.rag.identifiers import canonical_json


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class DatasetMetadata(StrictModel):
    name: str = Field(min_length=1)
    version: str = Field(min_length=1)


QuestionType = Literal[
    "single_document_fact",
    "exact_match",
    "multi_chunk",
    "multi_document",
    "ambiguous",
    "unanswerable",
]
Difficulty = Literal["easy", "medium", "hard"]


class BenchmarkItem(StrictModel):
    query_id: str = Field(min_length=1)
    question: str = Field(min_length=1)
    reference_answer: str | None = None
    relevant_document_ids: list[str] = Field(default_factory=list)
    relevant_chunk_ids: list[str] = Field(default_factory=list)
    question_type: QuestionType
    difficulty: Difficulty
    answerable: bool
    tags: list[str] = Field(default_factory=list)

    @field_validator("query_id", "question")
    @classmethod
    def reject_blank_strings(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must not be blank")
        return value

    @field_validator("relevant_document_ids", "relevant_chunk_ids", "tags")
    @classmethod
    def reject_blank_or_duplicate_values(cls, values: list[str]) -> list[str]:
        if any(not value.strip() for value in values):
            raise ValueError("values must not be blank")
        if len(values) != len(set(values)):
            raise ValueError("values must be unique")
        return values

    @model_validator(mode="after")
    def validate_answerability(self) -> "BenchmarkItem":
        if self.answerable:
            if not self.reference_answer or not self.reference_answer.strip():
                raise ValueError("answerable items require reference_answer")
            if not self.relevant_document_ids:
                raise ValueError("answerable items require relevant_document_ids")
            if not self.relevant_chunk_ids:
                raise ValueError("answerable items require relevant_chunk_ids")
            if self.question_type == "unanswerable":
                raise ValueError(
                    "answerable items cannot use unanswerable question_type"
                )
        else:
            if self.reference_answer is not None:
                raise ValueError("unanswerable items cannot have reference_answer")
            if self.relevant_document_ids:
                raise ValueError(
                    "unanswerable items cannot have relevant_document_ids"
                )
            if self.relevant_chunk_ids:
                raise ValueError("unanswerable items cannot have relevant_chunk_ids")
            if self.question_type != "unanswerable":
                raise ValueError(
                    "unanswerable items must use unanswerable question_type"
                )
        return self


class BenchmarkDataset(StrictModel):
    schema_version: str = Field(pattern=r"^1$")
    dataset: DatasetMetadata
    items: list[BenchmarkItem]

    @model_validator(mode="after")
    def validate_unique_query_ids(self) -> "BenchmarkDataset":
        query_ids = [item.query_id for item in self.items]
        if len(query_ids) != len(set(query_ids)):
            raise ValueError("query_id values must be unique")
        return self

    def fingerprint(self) -> str:
        """Hash semantic dataset content, independent of irrelevant list ordering."""
        payload = self.model_dump(mode="json")
        payload["items"] = sorted(payload["items"], key=lambda item: item["query_id"])
        for item in payload["items"]:
            item["relevant_document_ids"] = sorted(
                item["relevant_document_ids"]
            )
            item["relevant_chunk_ids"] = sorted(item["relevant_chunk_ids"])
            item["tags"] = sorted(item["tags"])
        return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def load_benchmark_dataset(path: str | Path) -> BenchmarkDataset:
    dataset_path = Path(path)
    if not dataset_path.exists():
        raise ValidationError(f"Benchmark dataset not found: {dataset_path}")
    try:
        raw = json.loads(dataset_path.read_text(encoding="utf-8"))
        return BenchmarkDataset.model_validate(raw)
    except (OSError, json.JSONDecodeError, PydanticValidationError) as exc:
        raise ValidationError(
            f"Invalid benchmark dataset: {dataset_path}",
            details={"error": str(exc)},
        ) from exc
