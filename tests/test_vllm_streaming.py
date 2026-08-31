import json

import httpx
import pytest

from benchmarks.vllm_streaming import BenchmarkRequest, run_request


class FakeClock:
    def __init__(self, values: list[float]) -> None:
        self._values = iter(values)

    def __call__(self) -> float:
        return next(self._values)


@pytest.mark.asyncio
async def test_streaming_request_records_usage_and_timings():
    events = [
        {"choices": [{"delta": {"content": "hello"}}]},
        {"choices": [{"delta": {"content": " world"}}]},
        {
            "choices": [],
            "usage": {"prompt_tokens": 128, "completion_tokens": 3},
        },
    ]
    body = "\n\n".join(f"data: {json.dumps(event)}" for event in events)
    body += "\n\ndata: [DONE]\n\n"

    async def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        assert request.url.path == "/v1/chat/completions"
        assert payload["stream"] is True
        assert payload["stream_options"] == {"include_usage": True}
        assert payload["ignore_eos"] is True
        return httpx.Response(200, text=body)

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(
        base_url="http://test/v1", transport=transport
    ) as client:
        result = await run_request(
            client,
            BenchmarkRequest(
                run_id="run-1",
                request_id="req-1",
                model="test-model",
                prompt="test prompt",
                concurrency=4,
                target_prompt_tokens=128,
                max_tokens=3,
                ignore_eos=True,
            ),
            clock=FakeClock([10.0, 10.1, 10.5]),
        )

    assert result.status == "success"
    assert result.prompt_tokens == 128
    assert result.output_tokens == 3
    assert result.ttft_ms == 100.0
    assert result.e2e_ms == 500.0
    assert result.tpot_ms == 200.0


@pytest.mark.asyncio
async def test_streaming_request_records_http_failure():
    async def handler(request: httpx.Request) -> httpx.Response:
        assert "ignore_eos" not in json.loads(request.content)
        return httpx.Response(503, text="unavailable")

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(
        base_url="http://test/v1", transport=transport
    ) as client:
        result = await run_request(
            client,
            BenchmarkRequest(
                run_id="run-1",
                request_id="req-1",
                model="test-model",
                prompt="test",
                concurrency=1,
                max_tokens=16,
            ),
            clock=FakeClock([10.0, 10.2]),
        )

    assert result.status == "failure"
    assert result.e2e_ms == 200.0
    assert result.ttft_ms is None
    assert "503" in (result.error or "")


@pytest.mark.asyncio
async def test_fixed_output_request_rejects_short_usage():
    event = {
        "choices": [{"delta": {"content": "short"}}],
        "usage": {"prompt_tokens": 4, "completion_tokens": 2},
    }
    body = f"data: {json.dumps(event)}\n\ndata: [DONE]\n\n"

    transport = httpx.MockTransport(lambda request: httpx.Response(200, text=body))
    async with httpx.AsyncClient(
        base_url="http://test/v1", transport=transport
    ) as client:
        result = await run_request(
            client,
            BenchmarkRequest(
                run_id="run-1",
                model="test-model",
                prompt="test",
                concurrency=1,
                max_tokens=3,
                ignore_eos=True,
            ),
            clock=FakeClock([10.0, 10.1, 10.2, 10.3]),
        )

    assert result.status == "failure"
    assert "expected 3" in (result.error or "")
