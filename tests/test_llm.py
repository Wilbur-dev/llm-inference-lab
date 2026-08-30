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


def test_factory_vllm():
    client = create_llm_client(Settings(llm_provider="vllm"))
    assert isinstance(client, VLLMClient)


@patch("app.llm.vllm_client.httpx.Client")
def test_vllm_generate_uses_openai_compatible_endpoint(mock_client):
    response = MagicMock()
    response.json.return_value = {
        "choices": [{"message": {"content": "hello from vLLM"}}]
    }
    mock_client.return_value.__enter__.return_value.post.return_value = response
    client = VLLMClient(
        Settings(
            llm_provider="vllm",
            llm_base_url="http://gpu-host:8000/v1/",
            llm_model="qwen2.5-1.5b",
            llm_api_key="test-key",
            llm_max_new_tokens=64,
            llm_timeout_seconds=12,
        )
    )

    result = client.generate(
        [{"role": "user", "content": "hi"}], temperature=0.0
    )

    assert result == "hello from vLLM"
    mock_client.assert_called_once_with(timeout=12)
    mock_client.return_value.__enter__.return_value.post.assert_called_once_with(
        "http://gpu-host:8000/v1/chat/completions",
        headers={"Authorization": "Bearer test-key"},
        json={
            "model": "qwen2.5-1.5b",
            "messages": [{"role": "user", "content": "hi"}],
            "temperature": 0.0,
            "max_tokens": 64,
            "stream": False,
        },
    )


@patch("app.llm.vllm_client.httpx.Client")
def test_vllm_generate_wraps_invalid_response(mock_client):
    response = MagicMock()
    response.json.return_value = {"choices": []}
    mock_client.return_value.__enter__.return_value.post.return_value = response
    client = VLLMClient(Settings(llm_provider="vllm", llm_model="test-model"))

    with pytest.raises(LLMGenerationError, match="vLLM chat completion failed"):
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
