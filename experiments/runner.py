"""Configuration-driven, resumable benchmark experiment runner."""

import argparse
import hashlib
import json
import os
import platform
import random
import subprocess
import sys
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Callable

import yaml

from app.rag.contracts import RAGPipelineContract
from app.rag.models import PipelineResult, QueryInput
from app.rag.registry import create_pipeline
from evaluation.metrics import aggregate_metrics
from experiments.artifacts import RunLock, append_jsonl, atomic_write_json, latest_records, read_jsonl
from experiments.config import ExperimentConfig, load_experiment_config
from experiments.dataset import BenchmarkDataset, load_benchmark_dataset

PipelineFactory = Callable[[ExperimentConfig], RAGPipelineContract]


def _utc_now() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def _git_metadata() -> dict[str, Any]:
    def command(*args: str) -> bytes:
        return subprocess.check_output(
            ["git", *args], stderr=subprocess.DEVNULL, timeout=5
        ).strip()

    try:
        commit = command("rev-parse", "HEAD").decode("ascii")
        status = command("status", "--porcelain")
        diff = command("diff", "--binary", "HEAD")
        untracked = command("ls-files", "--others", "--exclude-standard", "-z")
        dirty_hash = hashlib.sha256()
        dirty_hash.update(status)
        dirty_hash.update(diff)
        for raw_path in sorted(path for path in untracked.split(b"\0") if path):
            dirty_hash.update(raw_path)
            try:
                dirty_hash.update(Path(os.fsdecode(raw_path)).read_bytes())
            except OSError:
                dirty_hash.update(b"<unreadable>")
        return {
            "commit": commit,
            "dirty": bool(status),
            "diff_sha256": dirty_hash.hexdigest() if status else None,
        }
    except (OSError, subprocess.SubprocessError, UnicodeDecodeError):
        return {"commit": None, "dirty": None, "diff_sha256": None}


def _percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * percentile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return round(ordered[lower] + (ordered[upper] - ordered[lower]) * fraction, 2)


def _latency_summary(values: list[float]) -> dict[str, float | None]:
    return {
        "mean": round(sum(values) / len(values), 2) if values else None,
        "p50": _percentile(values, 0.50),
        "p95": _percentile(values, 0.95),
    }


def _prediction_record(
    query_id: str,
    attempt: int,
    result: PipelineResult,
    *,
    config_fingerprint: str,
    dataset_fingerprint: str,
) -> dict[str, Any]:
    return {
        "schema_version": "1",
        "query_id": query_id,
        "attempt": attempt,
        "status": "success",
        "completed_at": _utc_now(),
        "config_fingerprint": config_fingerprint,
        "dataset_fingerprint": dataset_fingerprint,
        "result": asdict(result),
    }


def _build_metrics(
    dataset: BenchmarkDataset,
    predictions: dict[str, dict[str, Any]],
    failures: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    items = {item.query_id: item for item in dataset.items}
    pairs: list[tuple[set[str], list[str]]] = []
    retrieval_values: list[float] = []
    generation_values: list[float] = []
    total_values: list[float] = []
    grounded = 0
    refusals = 0

    for query_id, prediction in predictions.items():
        item = items.get(query_id)
        if item is None:
            continue
        result = prediction["result"]
        if item.answerable:
            pairs.append(
                (
                    set(item.relevant_chunk_ids),
                    [chunk["chunk_id"] for chunk in result["retrieved_chunks"]],
                )
            )
        grounded += int(result["grounding"]["grounded"])
        refusals += int(result["grounding"]["is_refusal"])
        retrieval_values.append(float(result["timings"]["retrieval_ms"]))
        generation_values.append(float(result["timings"]["generation_ms"]))
        total_values.append(float(result["timings"]["total_ms"]))

    successful = len(predictions)
    failed = len(failures)
    total = len(dataset.items)
    retrieval_metrics = aggregate_metrics(pairs, [1, 3, 5])
    return {
        "schema_version": "1",
        "total_queries": total,
        "successful_queries": successful,
        "failed_queries": failed,
        "remaining_queries": max(total - successful - failed, 0),
        "failure_rate": round(failed / total, 4) if total else 0.0,
        "grounded_rate": round(grounded / successful, 4) if successful else 0.0,
        "refusal_rate": round(refusals / successful, 4) if successful else 0.0,
        "retrieval": retrieval_metrics,
        "latency_ms": {
            "retrieval": _latency_summary(retrieval_values),
            "generation": _latency_summary(generation_values),
            "total": _latency_summary(total_values),
        },
    }


def _write_report(path: Path, manifest: dict[str, Any], metrics: dict[str, Any]) -> None:
    retrieval = metrics["retrieval"]
    report = f"""# Experiment Report: {manifest['experiment_name']}

- Run ID: `{manifest['run_id']}`
- Status: `{manifest['status']}`
- Config fingerprint: `{manifest['config_fingerprint']}`
- Dataset fingerprint: `{manifest['dataset_fingerprint']}`
- Successful / failed / total: {metrics['successful_queries']} / {metrics['failed_queries']} / {metrics['total_queries']}
- Hit@5: {retrieval.get('hit@5', 0.0)}
- Recall@5: {retrieval.get('recall@5', 0.0)}
- MRR: {retrieval.get('mrr', 0.0)}
- Grounded rate: {metrics['grounded_rate']}
- Total latency p50 / p95: {metrics['latency_ms']['total']['p50']} / {metrics['latency_ms']['total']['p95']} ms
"""
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(report, encoding="utf-8")
    os.replace(temporary, path)


def _create_run(
    config: ExperimentConfig,
    dataset: BenchmarkDataset,
    output_dir: Path,
) -> tuple[Path, dict[str, Any]]:
    if (config.dataset.name, config.dataset.version) != (
        dataset.dataset.name,
        dataset.dataset.version,
    ):
        raise ValueError("Experiment config and benchmark dataset identity do not match")
    config_fingerprint = config.fingerprint()
    dataset_fingerprint = dataset.fingerprint()
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    run_id = (
        f"{timestamp}_{config.experiment.name}_"
        f"{config_fingerprint[:8]}_{dataset_fingerprint[:8]}"
    )
    run_dir = output_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "config.yaml").write_text(
        yaml.safe_dump(config.model_dump(mode="json"), sort_keys=False),
        encoding="utf-8",
    )
    atomic_write_json(run_dir / "dataset.json", dataset.model_dump(mode="json"))
    manifest = {
        "schema_version": "1",
        "run_id": run_id,
        "experiment_name": config.experiment.name,
        "status": "created",
        "config_fingerprint": config_fingerprint,
        "dataset_fingerprint": dataset_fingerprint,
        "pipeline": None,
        "seed": config.experiment.seed,
        "started_at": None,
        "completed_at": None,
        "total_queries": len(dataset.items),
        "successful_queries": 0,
        "failed_queries": 0,
        "remaining_queries": len(dataset.items),
        "runtime": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "git": _git_metadata(),
        },
    }
    atomic_write_json(run_dir / "manifest.json", manifest)
    return run_dir, manifest


def _load_resume(run_dir: Path) -> tuple[ExperimentConfig, BenchmarkDataset, dict[str, Any]]:
    config = load_experiment_config(run_dir / "config.yaml")
    dataset = load_benchmark_dataset(run_dir / "dataset.json")
    try:
        manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read run manifest: {run_dir / 'manifest.json'}") from exc
    if config.fingerprint() != manifest.get("config_fingerprint"):
        raise ValueError("Cannot resume run: config fingerprint mismatch")
    if dataset.fingerprint() != manifest.get("dataset_fingerprint"):
        raise ValueError("Cannot resume run: dataset fingerprint mismatch")
    return config, dataset, manifest


def run_experiment(
    config: ExperimentConfig,
    dataset: BenchmarkDataset,
    run_dir: Path,
    manifest: dict[str, Any],
    *,
    pipeline_factory: PipelineFactory = create_pipeline,
    retry_failures: bool = False,
) -> dict[str, Any]:
    """Execute pending queries and persist every terminal result immediately."""
    config_fingerprint = config.fingerprint()
    dataset_fingerprint = dataset.fingerprint()
    if config_fingerprint != manifest.get("config_fingerprint"):
        raise ValueError("Cannot run experiment: config fingerprint mismatch")
    if dataset_fingerprint != manifest.get("dataset_fingerprint"):
        raise ValueError("Cannot run experiment: dataset fingerprint mismatch")

    with RunLock(run_dir):
        _seed_everything(config.experiment.seed)
        pipeline = pipeline_factory(config)
        pipeline_identity = {"name": pipeline.name, "version": pipeline.version}
        existing_identity = manifest.get("pipeline")
        if existing_identity is not None and existing_identity != pipeline_identity:
            raise ValueError("Cannot resume run: pipeline identity mismatch")

        prediction_path = run_dir / "predictions.jsonl"
        failure_path = run_dir / "failures.jsonl"
        predictions = latest_records(read_jsonl(prediction_path))
        failures = latest_records(read_jsonl(failure_path))
        for query_id, prediction in predictions.items():
            failure = failures.get(query_id)
            if failure and int(prediction.get("attempt", 1)) >= int(failure.get("attempt", 1)):
                failures.pop(query_id)
        manifest.update(
            status="running",
            pipeline=pipeline_identity,
            started_at=manifest.get("started_at") or _utc_now(),
            completed_at=None,
        )
        atomic_write_json(run_dir / "manifest.json", manifest)

        try:
            for item in dataset.items:
                if item.query_id in predictions:
                    continue
                previous_failure = failures.get(item.query_id)
                if previous_failure and not retry_failures:
                    continue
                attempt = int(previous_failure.get("attempt", 0)) + 1 if previous_failure else 1
                try:
                    result = pipeline.run(
                        QueryInput(
                            question=item.question,
                            top_k=config.retrieval.top_k,
                            score_threshold=config.retrieval.score_threshold,
                            prompt_version=config.generation.prompt_version,
                        )
                    )
                    record = _prediction_record(
                        item.query_id,
                        attempt,
                        result,
                        config_fingerprint=config_fingerprint,
                        dataset_fingerprint=dataset_fingerprint,
                    )
                    append_jsonl(prediction_path, record)
                    predictions[item.query_id] = record
                    failures.pop(item.query_id, None)
                except Exception as exc:
                    failure = {
                        "schema_version": "1",
                        "query_id": item.query_id,
                        "attempt": attempt,
                        "status": "failure",
                        "completed_at": _utc_now(),
                        "stage": getattr(exc, "stage", "pipeline"),
                        "error_type": type(exc).__name__,
                        "message": str(exc),
                    }
                    append_jsonl(failure_path, failure)
                    failures[item.query_id] = failure

                metrics = _build_metrics(dataset, predictions, failures)
                manifest.update(**{key: metrics[key] for key in (
                    "successful_queries", "failed_queries", "remaining_queries"
                )})
                atomic_write_json(run_dir / "manifest.json", manifest)
        except BaseException:
            manifest["status"] = "interrupted"
            atomic_write_json(run_dir / "manifest.json", manifest)
            raise

        metrics = _build_metrics(dataset, predictions, failures)
        manifest.update(
            status="completed",
            completed_at=_utc_now(),
            **{key: metrics[key] for key in (
                "successful_queries", "failed_queries", "remaining_queries"
            )},
        )
        atomic_write_json(run_dir / "metrics.json", metrics)
        atomic_write_json(run_dir / "manifest.json", manifest)
        _write_report(run_dir / "report.md", manifest, metrics)
        return metrics


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run a reproducible RAG benchmark")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("runs"))
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--retry-failures", action="store_true")
    args = parser.parse_args(argv)

    if args.resume:
        if args.config or args.dataset:
            parser.error("--resume uses saved snapshots; do not pass --config or --dataset")
        run_dir = args.resume
        config, dataset, manifest = _load_resume(run_dir)
    else:
        if not args.config or not args.dataset:
            parser.error("--config and --dataset are required for a new run")
        config = load_experiment_config(args.config)
        dataset = load_benchmark_dataset(args.dataset)
        run_dir, manifest = _create_run(config, dataset, args.output_dir)

    metrics = run_experiment(
        config,
        dataset,
        run_dir,
        manifest,
        retry_failures=args.retry_failures,
    )
    print(json.dumps({"run_dir": str(run_dir), "metrics": metrics}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
