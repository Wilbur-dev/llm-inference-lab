"""Unit tests for LLM provider abstraction (no heavy model load)."""

from unittest.mock import MagicMock, patch

import pytest

from app.config import Settings
from app.llm.factory import create_llm_client
from app.llm.hf_client import HuggingFaceLLMClient
from app.llm.openai_client import OpenAIClient
from app.llm.vllm_client import VLLMClient
from app.llm.base import LLMGenerationError


def test_factory_none():
    assert create_llm_client(Settings(llm_provider="none")) is None


def test_factory_openai_legacy_key():
    client = create_llm_client(Settings(llm_provider="none", openai_api_key="sk-test"))
    assert isinstance(client, OpenAIClient)
    assert client.provider_name == "openai"


def test_factory_huggingface():
    client = create_llm_client(Settings(llm_provider="huggingface"))
    assert isinstance(client, HuggingFaceLLMClient)


def test_factory_vllm_stub():
    client = create_llm_client(Settings(llm_provider="vllm"))
    assert isinstance(client, VLLMClient)
    with pytest.raises(LLMGenerationError, match="not implemented"):
        client.generate([{"role": "user", "content": "hi"}])


@patch("app.llm.hf_client._load_hf_model")
def test_hf_generate(mock_load):
    import sys

    input_ids = MagicMock()
    input_ids.shape = (1, 3)
    new_tokens = MagicMock()
    output_ids = MagicMock()
    output_ids.__getitem__ = lambda self, key: new_tokens if key[0] == 0 else MagicMock()

    mock_tokenizer = MagicMock()
    mock_tokenizer.apply_chat_template.return_value = "prompt"
    mock_tokenizer.eos_token_id = 0
    mock_tokenizer.return_value.to.return_value = {"input_ids": input_ids}
    mock_tokenizer.decode.return_value = "hello"

    mock_model = MagicMock()
    mock_model.generate.return_value = output_ids
    mock_load.return_value = (mock_tokenizer, mock_model, "cpu")

    mock_torch = MagicMock()
    mock_torch.no_grad.return_value.__enter__ = MagicMock(return_value=None)
    mock_torch.no_grad.return_value.__exit__ = MagicMock(return_value=None)
    sys.modules["torch"] = mock_torch
    try:
        client = HuggingFaceLLMClient(Settings(llm_provider="huggingface", llm_model="test"))
        assert client.generate([{"role": "user", "content": "hi"}], temperature=0.0) == "hello"
    finally:
        sys.modules.pop("torch", None)

