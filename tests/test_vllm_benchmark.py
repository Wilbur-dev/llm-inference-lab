from benchmarks.vllm_streaming import RequestResult
from scripts.benchmark_vllm import summarize_group


def _result(**updates):
    values = {
        "schema_version": "1",
        "run_id": "run",
        "request_id": "request",
        "timestamp": "2026-01-01T00:00:00Z",
        "model": "model",
        "concurrency": 4,
        "target_prompt_tokens": 128,
        "prompt_tokens": 128,
        "output_tokens": 10,
        "max_tokens": 16,
        "ttft_ms": 100.0,
        "e2e_ms": 500.0,
        "tpot_ms": 44.44,
        "status": "success",
        "error": None,
    }
    values.update(updates)
    return RequestResult(**values)


def test_summarize_group_keeps_failures_out_of_latency_and_throughput():
    summary = summarize_group(
        [
            _result(request_id="a", e2e_ms=400.0, output_tokens=10),
            _result(request_id="b", e2e_ms=600.0, output_tokens=20),
            _result(
                request_id="c",
                status="failure",
                error="timeout",
                output_tokens=None,
                ttft_ms=None,
                tpot_ms=None,
                e2e_ms=120000.0,
            ),
        ],
        wall_seconds=2.0,
    )

    assert summary["requests"] == 3
    assert summary["successful_requests"] == 2
    assert summary["success_rate"] == 0.6667
    assert summary["request_throughput_rps"] == 1.0
    assert summary["output_throughput_tokens_per_second"] == 15.0
    assert summary["e2e_ms"] == {"mean": 500.0, "p50": 500.0, "p95": 590.0}
