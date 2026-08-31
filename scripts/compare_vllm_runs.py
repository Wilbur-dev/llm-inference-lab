#!/usr/bin/env python3
"""Compare two vLLM summary manifests and export a reproducible CSV."""

import argparse
import csv
import json
from pathlib import Path
from typing import Any


KEY_FIELDS = ("concurrency", "target_prompt_tokens", "max_tokens")
METRICS = (
    ("request_throughput_rps",),
    ("output_throughput_tokens_per_second",),
    ("ttft_ms", "p50"),
    ("ttft_ms", "p95"),
    ("e2e_ms", "p50"),
    ("e2e_ms", "p95"),
    ("tpot_ms", "p50"),
    ("tpot_ms", "p95"),
)


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _key(row: dict[str, Any]) -> tuple[int, int, int]:
    return tuple(int(row[field]) for field in KEY_FIELDS)


def _metric_name(path: tuple[str, ...]) -> str:
    return "_".join(path)


def _value(row: dict[str, Any], path: tuple[str, ...]) -> float:
    value: Any = row
    for part in path:
        value = value[part]
    return float(value)


def compare_runs(
    baseline: dict[str, Any], candidate: dict[str, Any]
) -> list[dict[str, Any]]:
    baseline_rows = {_key(row): row for row in baseline["summary"]}
    candidate_rows = {_key(row): row for row in candidate["summary"]}
    if baseline_rows.keys() != candidate_rows.keys():
        raise ValueError("baseline and candidate matrices do not match")

    output = []
    for key in sorted(baseline_rows):
        base = baseline_rows[key]
        cand = candidate_rows[key]
        row: dict[str, Any] = dict(zip(KEY_FIELDS, key, strict=True))
        row["baseline_success_rate"] = base["success_rate"]
        row["candidate_success_rate"] = cand["success_rate"]
        for metric in METRICS:
            name = _metric_name(metric)
            base_value = _value(base, metric)
            candidate_value = _value(cand, metric)
            row[f"baseline_{name}"] = base_value
            row[f"candidate_{name}"] = candidate_value
            row[f"delta_{name}_pct"] = round(
                (candidate_value / base_value - 1.0) * 100.0, 4
            )
        output.append(row)
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    rows = compare_runs(_load(args.baseline), _load(args.candidate))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
