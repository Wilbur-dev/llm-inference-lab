from scripts.compare_vllm_runs import compare_runs


def _manifest(throughput: float, ttft: float) -> dict:
    return {
        "summary": [
            {
                "concurrency": 1,
                "target_prompt_tokens": 128,
                "max_tokens": 128,
                "success_rate": 1.0,
                "request_throughput_rps": throughput / 128,
                "output_throughput_tokens_per_second": throughput,
                "ttft_ms": {"p50": ttft - 1, "p95": ttft},
                "e2e_ms": {"p50": 500, "p95": 510},
                "tpot_ms": {"p50": 4, "p95": 4.1},
            }
        ]
    }


def test_compare_runs_calculates_paired_percentage_changes():
    rows = compare_runs(_manifest(200, 20), _manifest(220, 18))

    assert len(rows) == 1
    assert rows[0]["delta_output_throughput_tokens_per_second_pct"] == 10.0
    assert rows[0]["delta_ttft_ms_p95_pct"] == -10.0
