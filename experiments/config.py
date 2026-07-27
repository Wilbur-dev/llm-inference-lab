"""Strict, serializable experiment configuration loaded from YAML."""

import hashlib
from pathlib import Path
from typing import Literal

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError as PydanticValidationError,
    model_validator,
)

from app.exceptions import ValidationError
from app.rag.identifiers import canonical_json


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ExperimentMetadata(StrictModel):
    name: str = Field(min_length=1)
    seed: int


class DatasetConfig(StrictModel):
    name: str = Field(min_length=1)
    version: str = Field(min_length=1)


class ChunkingConfig(StrictModel):
    strategy: Literal["character"] = "character"
    implementation_version: str = "1"
    chunk_size: int = Field(gt=0)
    overlap: int = Field(ge=0)

    @model_validator(mode="after")
    def validate_overlap(self) -> "ChunkingConfig":
        if self.overlap >= self.chunk_size:
            raise ValueError("overlap must be smaller than chunk_size")
        return self


class EmbeddingConfig(StrictModel):
    provider: Literal["sentence_transformers"] = "sentence_transformers"
    model: str = Field(min_length=1)
    batch_size: int = Field(gt=0)
    normalize: bool = True


class RetrievalConfig(StrictModel):
    type: Literal["dense"] = "dense"
    top_k: int = Field(gt=0)
    score_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    collection_name: str = Field(min_length=1)


class OptionalStageConfig(StrictModel):
    enabled: bool = False


class GenerationConfig(StrictModel):
    provider: Literal["none", "openai", "huggingface", "vllm"] = "none"
    model: str | None = None
    temperature: float = Field(ge=0.0)
    prompt_version: Literal[
        "v1_grounded",
        "v2_strict_citations",
        "v3_refusal_aware",
    ]
    citation_required: bool = True
    min_grounding_score: float = Field(default=0.0, ge=0.0, le=1.0)


class ExperimentConfig(StrictModel):
    schema_version: Literal["1"] = "1"
    experiment: ExperimentMetadata
    dataset: DatasetConfig
    chunking: ChunkingConfig
    embedding: EmbeddingConfig
    retrieval: RetrievalConfig
    reranker: OptionalStageConfig = OptionalStageConfig()
    query_rewrite: OptionalStageConfig = OptionalStageConfig()
    generation: GenerationConfig

    def fingerprint(self) -> str:
        payload = canonical_json(self.model_dump(mode="json"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_experiment_config(path: str | Path) -> ExperimentConfig:
    config_path = Path(path)
    if not config_path.exists():
        raise ValidationError(f"Experiment config not found: {config_path}")
    try:
        with config_path.open(encoding="utf-8") as file:
            raw = yaml.safe_load(file)
        if not isinstance(raw, dict):
            raise ValueError("configuration root must be a mapping")
        return ExperimentConfig.model_validate(raw)
    except (OSError, yaml.YAMLError, ValueError, PydanticValidationError) as exc:
        raise ValidationError(
            f"Invalid experiment config: {config_path}",
            details={"error": str(exc)},
        ) from exc
