"""vLLM OpenAI-compatible Chat Completions client."""

import httpx

from app.config import Settings
from app.llm.base import ChatMessage, LLMClient, LLMGenerationError


class VLLMClient(LLMClient):
    """HTTP client for a vLLM ``/v1/chat/completions`` endpoint."""

    def __init__(self, settings: Settings) -> None:
        self._base_url = settings.llm_base_url or "http://localhost:8001/v1"
        self._model = settings.resolved_llm_model
        self._api_key = settings.resolved_llm_api_key
        self._timeout = settings.llm_timeout_seconds
        self._max_tokens = settings.llm_max_new_tokens

    @property
    def provider_name(self) -> str:
        return "vllm"

    def generate(
        self,
        messages: list[ChatMessage],
        *,
        temperature: float | None = None,
    ) -> str:
        temp = 0.2 if temperature is None else temperature
        headers = (
            {"Authorization": f"Bearer {self._api_key}"}
            if self._api_key
            else {}
        )
        try:
            with httpx.Client(timeout=self._timeout) as client:
                response = client.post(
                    f"{self._base_url.rstrip('/')}/chat/completions",
                    headers=headers,
                    json={
                        "model": self._model,
                        "messages": messages,
                        "temperature": temp,
                        "max_tokens": self._max_tokens,
                        "stream": False,
                    },
                )
                response.raise_for_status()
                content = response.json()["choices"][0]["message"]["content"]
                if not isinstance(content, str):
                    raise TypeError("response content is not a string")
                return content
        except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError) as exc:
            raise LLMGenerationError(
                "vLLM chat completion failed",
                details={
                    "provider": self.provider_name,
                    "base_url": self._base_url,
                    "model": self._model,
                    "error": str(exc),
                },
            ) from exc
