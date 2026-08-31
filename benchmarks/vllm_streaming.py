"""Client-observed metrics for a streaming OpenAI-compatible endpoint."""

import json
import time
import uuid
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from typing import Any, Callable

import httpx

Clock = Callable[[], float]


def _utc_now() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


@dataclass(frozen=True)
class BenchmarkRequest:
    run_id: str
    model: str
    prompt: str
    concurrency: int
    max_tokens: int
    request_id: str = ""
    target_prompt_tokens: int | None = None
    temperature: float = 0.0
    ignore_eos: bool = False

    def resolved_request_id(self) -> str:
        return self.request_id or str(uuid.uuid4())


@dataclass(frozen=True)
class RequestResult:
    schema_version: str
    run_id: str
    request_id: str
    timestamp: str
    model: str
    concurrency: int
    target_prompt_tokens: int | None
    prompt_tokens: int | None
    output_tokens: int | None
    max_tokens: int
    ttft_ms: float | None
    e2e_ms: float
    tpot_ms: float | None
    status: str
    error: str | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


async def run_request(
    client: httpx.AsyncClient,
    request: BenchmarkRequest,
    *,
    api_key: str | None = None,
    clock: Clock = time.perf_counter,
) -> RequestResult:
    """Execute one streaming request and return client-observed timings.

    Token counts come from the final OpenAI-compatible ``usage`` object. The
    caller should run warm-ups separately so they never enter raw measurements.
    """

    request_id = request.resolved_request_id()
    started_at = clock()
    first_token_at: float | None = None
    finished_at = started_at
    prompt_tokens: int | None = None
    output_tokens: int | None = None
    received_text = False
    status = "success"
    error: str | None = None
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}

    try:
        payload = {
            "model": request.model,
            "messages": [{"role": "user", "content": request.prompt}],
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if request.ignore_eos:
            payload["ignore_eos"] = True

        async with client.stream(
            "POST",
            "/chat/completions",
            headers=headers,
            json=payload,
        ) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if not data or data == "[DONE]":
                    continue
                event = json.loads(data)
                usage = event.get("usage")
                if usage:
                    prompt_tokens = _optional_int(usage.get("prompt_tokens"))
                    output_tokens = _optional_int(usage.get("completion_tokens"))
                choices = event.get("choices") or []
                for choice in choices:
                    content = (choice.get("delta") or {}).get("content")
                    if content:
                        received_text = True
                        if first_token_at is None:
                            first_token_at = clock()
        finished_at = clock()
        if not received_text:
            raise ValueError("stream completed without assistant text")
        if request.ignore_eos and output_tokens != request.max_tokens:
            raise ValueError(
                "fixed-output request returned "
                f"{output_tokens} tokens, expected {request.max_tokens}"
            )
    except Exception as exc:
        finished_at = clock()
        status = "failure"
        error = f"{type(exc).__name__}: {exc}"

    e2e_ms = max((finished_at - started_at) * 1000, 0.0)
    ttft_ms = (
        max((first_token_at - started_at) * 1000, 0.0)
        if first_token_at is not None
        else None
    )
    tpot_ms = None
    if (
        status == "success"
        and output_tokens is not None
        and output_tokens > 1
        and ttft_ms is not None
    ):
        tpot_ms = max((e2e_ms - ttft_ms) / (output_tokens - 1), 0.0)

    return RequestResult(
        schema_version="1",
        run_id=request.run_id,
        request_id=request_id,
        timestamp=_utc_now(),
        model=request.model,
        concurrency=request.concurrency,
        target_prompt_tokens=request.target_prompt_tokens,
        prompt_tokens=prompt_tokens,
        output_tokens=output_tokens,
        max_tokens=request.max_tokens,
        ttft_ms=_rounded(ttft_ms),
        e2e_ms=_rounded(e2e_ms) or 0.0,
        tpot_ms=_rounded(tpot_ms),
        status=status,
        error=error,
    )


def _optional_int(value: Any) -> int | None:
    if value is None:
        return None
    return int(value)


def _rounded(value: float | None) -> float | None:
    return round(value, 2) if value is not None else None
