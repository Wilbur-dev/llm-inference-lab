"""Centralized configuration — Day 1."""

from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

LLMProvider = Literal["none", "openai", "huggingface", "vllm"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "industrial-rag-platform"
    app_env: str = "development"
    log_level: str = "INFO"

    chunk_size: int = 512
    chunk_overlap: int = 64
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_batch_size: int = 32
    top_k: int = 5
    score_threshold: float | None = None
    min_grounding_score: float = 0.0
    prompt_version: str = "v1_grounded"
    eval_k_values: str = "1,3,5"
    eval_benchmark_path: str = "data/eval/retrieval_benchmark.json"

    qdrant_host: str = "localhost"
    qdrant_port: int = 6333
    qdrant_collection: str = "documents"
    topk_eval_collection: str = "documents_topk"

    # Unified LLM provider
    llm_provider: LLMProvider = "none"
    llm_model: str | None = None
    llm_api_key: str | None = None
    llm_base_url: str | None = None
    llm_temperature: float = 0.2
    llm_timeout_seconds: float = 60.0
    llm_max_new_tokens: int = 512
    llm_device: str = "auto"

    # Legacy OpenAI (auto-selected when llm_provider=none and key is set)
    openai_api_key: str | None = None
    openai_model: str = "gpt-4o-mini"

    @property
    def resolved_llm_provider(self) -> LLMProvider:
        if self.llm_provider != "none":
            return self.llm_provider
        if self.openai_api_key or self.llm_api_key:
            return "openai"
        return "none"

    @property
    def resolved_llm_api_key(self) -> str | None:
        return self.llm_api_key or self.openai_api_key

    @property
    def resolved_llm_model(self) -> str:
        if self.llm_model:
            return self.llm_model
        if self.resolved_llm_provider == "huggingface":
            return "Qwen/Qwen2.5-0.5B-Instruct"
        return self.openai_model

    @property
    def qdrant_url(self) -> str:
        return f"http://{self.qdrant_host}:{self.qdrant_port}"

    @property
    def eval_k_list(self) -> list[int]:
        return [int(x.strip()) for x in self.eval_k_values.split(",") if x.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
