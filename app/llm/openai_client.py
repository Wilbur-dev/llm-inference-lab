"""OpenAI Chat Completions API."""

import httpx

from app.config import Settings
from app.llm.base import ChatMessage, LLMClient, LLMGenerationError


class OpenAIClient(LLMClient):
    def __init__(self, settings: Settings) -> None:
        self._api_key = settings.resolved_llm_api_key
        self._model = settings.resolved_llm_model
        self._base_url = (settings.llm_base_url or "https://api.openai.com/v1").rstrip("/")
        self._timeout = settings.llm_timeout_seconds

    @property
    def provider_name(self) -> str:
        return "openai"

    def generate(
        self,
        messages: list[ChatMessage],
        *,
        temperature: float | None = None,
    ) -> str:
        if not self._api_key:
            raise LLMGenerationError(
                "OpenAI API key is not configured",
                details={"provider": self.provider_name},
            )
        temp = 0.2 if temperature is None else temperature
        try:
            with httpx.Client(timeout=self._timeout) as client:
                resp = client.post(
                    f"{self._base_url}/chat/completions",
                    headers={"Authorization": f"Bearer {self._api_key}"},
                    json={
                        "model": self._model,
                        "messages": messages,
                        "temperature": temp,
                    },
                )
                resp.raise_for_status()
                return resp.json()["choices"][0]["message"]["content"]
        except httpx.HTTPError as exc:
            raise LLMGenerationError(
                "OpenAI chat completion failed",
                details={"provider": self.provider_name, "error": str(exc)},
            ) from exc
