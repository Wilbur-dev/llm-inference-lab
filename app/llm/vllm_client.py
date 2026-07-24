"""vLLM OpenAI-compatible server — interface reserved, implementation TBD."""

from app.config import Settings
from app.llm.base import ChatMessage, LLMClient, LLMGenerationError


class VLLMClient(LLMClient):
    """Future: HTTP client to vLLM ``/v1/chat/completions``."""

    def __init__(self, settings: Settings) -> None:
        self._base_url = settings.llm_base_url or "http://localhost:8001/v1"
        self._model = settings.resolved_llm_model
        self._timeout = settings.llm_timeout_seconds

    @property
    def provider_name(self) -> str:
        return "vllm"

    def generate(
        self,
        messages: list[ChatMessage],
        *,
        temperature: float | None = None,
    ) -> str:
        raise LLMGenerationError(
            "vLLM provider is not implemented yet; use huggingface or openai",
            details={
                "provider": self.provider_name,
                "base_url": self._base_url,
                "model": self._model,
            },
        )
