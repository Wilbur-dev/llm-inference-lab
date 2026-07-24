"""Unified LLM client interface."""

from abc import ABC, abstractmethod
from typing import Any

ChatMessage = dict[str, str]


class LLMClient(ABC):
    """Provider-agnostic chat completion."""

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Value for ``generation_mode`` (e.g. ``huggingface``)."""

    @abstractmethod
    def generate(
        self,
        messages: list[ChatMessage],
        *,
        temperature: float | None = None,
    ) -> str:
        """Return assistant text from OpenAI-style chat messages."""


class LLMGenerationError(Exception):
    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.details = details or {}
