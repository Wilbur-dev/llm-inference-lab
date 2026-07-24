"""In-process HuggingFace transformers generation."""

from functools import lru_cache
from typing import TYPE_CHECKING

from app.config import Settings
from app.llm.base import ChatMessage, LLMClient, LLMGenerationError
from app.logging_config import get_logger

if TYPE_CHECKING:
    from transformers import PreTrainedModel, PreTrainedTokenizerBase

logger = get_logger(__name__)


def _resolve_device(device: str) -> str:
    import torch

    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


@lru_cache
def _load_hf_model(
    model_name: str,
    device: str,
) -> tuple["PreTrainedTokenizerBase", "PreTrainedModel", str]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    resolved = _resolve_device(device)
    logger.info("loading_llm_model", provider="huggingface", model=model_name, device=resolved)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    dtype = torch.float16 if resolved == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype)
    model.eval()
    model.to(resolved)
    return tokenizer, model, resolved


class HuggingFaceLLMClient(LLMClient):
    def __init__(self, settings: Settings) -> None:
        self._model_name = settings.resolved_llm_model
        self._device_setting = settings.llm_device
        self._max_new_tokens = settings.llm_max_new_tokens
        self._tokenizer: PreTrainedTokenizerBase | None = None
        self._model: PreTrainedModel | None = None
        self._device: str | None = None

    @property
    def provider_name(self) -> str:
        return "huggingface"

    def _ensure_loaded(self) -> tuple["PreTrainedTokenizerBase", "PreTrainedModel", str]:
        if self._model is None:
            self._tokenizer, self._model, self._device = _load_hf_model(
                self._model_name,
                self._device_setting,
            )
        assert self._tokenizer and self._model and self._device
        return self._tokenizer, self._model, self._device

    def generate(
        self,
        messages: list[ChatMessage],
        *,
        temperature: float | None = None,
    ) -> str:
        import torch

        temp = 0.2 if temperature is None else temperature
        tokenizer, model, device = self._ensure_loaded()
        try:
            if hasattr(tokenizer, "apply_chat_template"):
                prompt = tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            else:
                prompt = _fallback_prompt(messages)

            inputs = tokenizer(prompt, return_tensors="pt").to(device)
            input_len = inputs["input_ids"].shape[-1]
            gen_kwargs: dict = {
                "max_new_tokens": self._max_new_tokens,
                "pad_token_id": tokenizer.eos_token_id,
            }
            if temp > 0:
                gen_kwargs.update(temperature=temp, do_sample=True)
            else:
                gen_kwargs["do_sample"] = False

            with torch.no_grad():
                output_ids = model.generate(**inputs, **gen_kwargs)

            new_tokens = output_ids[0, input_len:]
            return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        except Exception as exc:
            raise LLMGenerationError(
                "HuggingFace generation failed",
                details={
                    "provider": self.provider_name,
                    "model": self._model_name,
                    "error": str(exc),
                },
            ) from exc


def _fallback_prompt(messages: list[ChatMessage]) -> str:
    lines = [f"{m['role'].upper()}:\n{m['content']}\n" for m in messages]
    lines.append("ASSISTANT:\n")
    return "\n".join(lines)
