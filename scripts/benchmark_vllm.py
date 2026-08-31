#!/usr/bin/env python3
"""Run a streaming benchmark matrix against an OpenAI-compatible vLLM server."""

import argparse
import asyncio
import json
import os
import sys
import time
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.vllm_streaming import BenchmarkRequest, RequestResult, run_request


def _run_id() -> str:
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ_vllm_baseline")


def _load_prompts(path: Path) -> list[dict[str, Any]]:
    prompts = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
            prompt = item["prompt"]
            target = int(item["target_prompt_tokens"])
        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid prompt at {path}:{line_number}: {exc}") from exc
        if not isinstance(prompt, str) or not prompt.strip() or target <= 0:
            raise ValueError(f"Invalid prompt at {path}:{line_number}")
        prompts.append(
            {
                "prompt_id": str(item.get("prompt_id", f"prompt-{line_number}")),
                "prompt": prompt,
                "target_prompt_tokens": target,
            }
        )
    if not prompts:
        raise ValueError(f"No prompts found: {path}")
    return prompts


async def _run_group(
    client: httpx.AsyncClient,
    *,
    run_id: str,
    model: str,
    api_key: str | None,
    prompts: list[dict[str, Any]],
    concurrency: int,
    max_tokens: int,
    request_count: int,
    warmup_count: int,
    ignore_eos: bool,
    raw_path: Path,
) -> tuple[list[RequestResult], float]:
    semaphore = asyncio.Semaphore(concurrency)

    async def execute(index: int, *, warmup: bool) -> RequestResult:
        prompt = prompts[index % len(prompts)]
        request_id = (
            f"{run_id}_c{concurrency}_in{prompt['target_prompt_tokens']}_"
            f"out{max_tokens}_{'warmup' if warmup else index:>03}"
        )
        request = BenchmarkRequest(
            run_id=run_id,
            request_id=request_id,
            model=model,
            prompt=prompt["prompt"],
            concurrency=concurrency,
            target_prompt_tokens=prompt["target_prompt_tokens"],
            max_tokens=max_tokens,
            temperature=0.0,
            ignore_eos=ignore_eos,
        )
        async with semaphore:
            return await run_request(client, request, api_key=api_key)

    for index in range(warmup_count):
        warmup = await execute(index, warmup=True)
        if warmup.status != "success":
            raise RuntimeError(f"Warm-up failed: {warmup.error}")

    started_at = time.perf_counter()
    tasks = [asyncio.create_task(execute(index, warmup=False)) for index in range(request_count)]
    results = []
    with raw_path.open("a", encoding="utf-8") as raw_file:
        for completed in asyncio.as_completed(tasks):
            result = await completed
            results.append(result)
            raw_file.write(json.dumps(result.to_dict(), ensure_ascii=False) + "\n")
            raw_file.flush()
            os.fsync(raw_file.fileno())
    wall_seconds = time.perf_counter() - started_at
    return results, wall_seconds


def _percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * percentile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return round(ordered[lower] + (ordered[upper] - ordered[lower]) * fraction, 2)


def summarize_group(
    results: list[RequestResult], wall_seconds: float
) -> dict[str, Any]:
    successful = [result for result in results if result.status == "success"]

    def metric(name: str) -> dict[str, float | None]:
        values = [
            float(value)
            for result in successful
            if (value := getattr(result, name)) is not None
        ]
        return {
            "mean": round(sum(values) / len(values), 2) if values else None,
            "p50": _percentile(values, 0.50),
            "p95": _percentile(values, 0.95),
        }

    output_tokens = sum(result.output_tokens or 0 for result in successful)
    total = len(results)
    return {
        "requests": total,
        "successful_requests": len(successful),
        "failed_requests": total - len(successful),
        "success_rate": round(len(successful) / total, 4) if total else 0.0,
        "wall_seconds": round(wall_seconds, 4),
        "request_throughput_rps": (
            round(len(successful) / wall_seconds, 4) if wall_seconds > 0 else None
        ),
        "output_throughput_tokens_per_second": (
            round(output_tokens / wall_seconds, 4) if wall_seconds > 0 else None
        ),
        "e2e_ms": metric("e2e_ms"),
        "ttft_ms": metric("ttft_ms"),
        "tpot_ms": metric("tpot_ms"),
    }


async def run_matrix(args: argparse.Namespace) -> Path:
    prompts = _load_prompts(args.prompt_file)
    prompts_by_target: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for prompt in prompts:
        prompts_by_target[prompt["target_prompt_tokens"]].append(prompt)

    run_id = args.run_id or _run_id()
    run_dir = args.output_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    raw_path = run_dir / "requests.jsonl"
    summaries = []
    timeout = httpx.Timeout(args.timeout_seconds)
    async with httpx.AsyncClient(
        base_url=args.base_url.rstrip("/"), timeout=timeout
    ) as client:
        for concurrency in args.concurrency:
            for target, target_prompts in sorted(prompts_by_target.items()):
                for max_tokens in args.max_tokens:
                    results, wall_seconds = await _run_group(
                        client,
                        run_id=run_id,
                        model=args.model,
                        api_key=args.api_key,
                        prompts=target_prompts,
                        concurrency=concurrency,
                        max_tokens=max_tokens,
                        request_count=args.requests_per_group,
                        warmup_count=args.warmup,
                        ignore_eos=args.ignore_eos,
                        raw_path=raw_path,
                    )
                    summaries.append(
                        {
                            "concurrency": concurrency,
                            "target_prompt_tokens": target,
                            "max_tokens": max_tokens,
                            **summarize_group(results, wall_seconds),
                        }
                    )

    manifest = {
        "schema_version": "1",
        "run_id": run_id,
        "measurement_location": "client-observed",
        "base_url": args.base_url,
        "model": args.model,
        "temperature": 0.0,
        "ignore_eos": args.ignore_eos,
        "concurrency": args.concurrency,
        "target_prompt_tokens": sorted(prompts_by_target),
        "max_tokens": args.max_tokens,
        "requests_per_group": args.requests_per_group,
        "warmup_per_group": args.warmup,
        "summary": summaries,
    }
    (run_dir / "summary.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return run_dir


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", required=True)
    parser.add_argument("--api-key", default=os.getenv("VLLM_API_KEY"))
    parser.add_argument("--prompt-file", type=Path, required=True)
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 4, 8, 16])
    parser.add_argument("--max-tokens", type=int, nargs="+", default=[128, 256])
    parser.add_argument("--requests-per-group", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument(
        "--ignore-eos",
        action="store_true",
        help="Force every successful request to generate exactly max-tokens.",
    )
    parser.add_argument("--timeout-seconds", type=float, default=120.0)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/vllm"))
    parser.add_argument("--run-id")
    args = parser.parse_args()
    if any(value <= 0 for value in args.concurrency + args.max_tokens):
        parser.error("concurrency and max-tokens values must be positive")
    if args.requests_per_group <= 0 or args.warmup < 0:
        parser.error("requests-per-group must be positive and warmup non-negative")
    run_dir = asyncio.run(run_matrix(args))
    print(json.dumps({"run_dir": str(run_dir)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
