"""Build LLM clients from settings."""

from functools import lru_cache

from app.config import Settings, get_settings
from app.llm.base import LLMClient
from app.llm.hf_client import HuggingFaceLLMClient
from app.llm.openai_client import OpenAIClient
from app.llm.vllm_client import VLLMClient


def create_llm_client(settings: Settings | None = None) -> LLMClient | None:
    cfg = settings or get_settings()
    provider = cfg.resolved_llm_provider
    if provider == "none":
        return None
    if provider == "openai":
        return OpenAIClient(cfg)
    if provider == "huggingface":
        return HuggingFaceLLMClient(cfg)
    if provider == "vllm":
        return VLLMClient(cfg)
    raise ValueError(f"Unknown LLM provider: {provider}")


@lru_cache
def get_llm_client() -> LLMClient | None:
    return create_llm_client()
