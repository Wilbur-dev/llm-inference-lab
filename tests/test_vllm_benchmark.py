import argparse
import asyncio
import json

from benchmarks.vllm_streaming import RequestResult
from scripts import benchmark_vllm
from scripts.benchmark_vllm import run_matrix, summarize_group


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


def test_run_matrix_passes_fixed_output_mode(tmp_path, monkeypatch):
    prompt_file = tmp_path / "prompts.jsonl"
    prompt_file.write_text(
        json.dumps(
            {
                "prompt_id": "p1",
                "prompt": "test",
                "target_prompt_tokens": 128,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    observed = []

    async def fake_run_group(*args, **kwargs):
        observed.append(kwargs["ignore_eos"])
        return [], 1.0

    monkeypatch.setattr(benchmark_vllm, "_run_group", fake_run_group)
    args = argparse.Namespace(
        base_url="http://test/v1",
        model="test-model",
        api_key=None,
        prompt_file=prompt_file,
        concurrency=[1],
        max_tokens=[3],
        requests_per_group=1,
        warmup=1,
        ignore_eos=True,
        timeout_seconds=1.0,
        output_dir=tmp_path / "runs",
        run_id="controlled",
    )

    run_dir = asyncio.run(run_matrix(args))
    manifest = json.loads((run_dir / "summary.json").read_text())

    assert observed == [True]
    assert manifest["ignore_eos"] is True
