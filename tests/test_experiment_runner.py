import json

import pytest

from app.rag.models import (
    Answer,
    GroundingResult,
    PipelineResult,
    PipelineTimings,
    RetrievedChunk,
)
from experiments.artifacts import read_jsonl
from experiments.config import load_experiment_config
from experiments.dataset import BenchmarkDataset
from experiments.runner import _create_run, _load_resume, run_experiment


def _dataset() -> BenchmarkDataset:
    return BenchmarkDataset.model_validate(
        {
            "schema_version": "1",
            "dataset": {"name": "industrial_revolution_zh", "version": "1"},
            "items": [
                {
                    "query_id": f"q{index:04d}",
                    "question": f"Question {index}?",
                    "reference_answer": f"Answer {index}.",
                    "relevant_document_ids": [f"document-{index}"],
                    "relevant_chunk_ids": [f"chunk-{index}"],
                    "question_type": "single_document_fact",
                    "difficulty": "easy",
                    "answerable": True,
                    "tags": ["test"],
                }
                for index in range(1, 5)
            ],
        }
    )


def _result(question: str, chunk_id: str) -> PipelineResult:
    chunk = RetrievedChunk(
        chunk_id=chunk_id,
        text="Evidence",
        score=0.9,
        rank=1,
        metadata={"source": "test.md"},
    )
    return PipelineResult(
        request_id=f"request-{chunk_id}",
        pipeline_name="fake",
        pipeline_version="1",
        question=question,
        answer=Answer(
            text="Answer [1]",
            provider="retrieval_only",
            model=None,
            prompt_version="v1_grounded",
        ),
        retrieved_chunks=[chunk],
        timings=PipelineTimings(retrieval_ms=1.0, generation_ms=2.0, total_ms=3.0),
        grounding=GroundingResult(
            grounded=True,
            reason="ok",
            top_score=0.9,
            is_refusal=False,
        ),
    )


class FakePipeline:
    name = "fake"
    version = "1"

    def __init__(self, calls: list[str], interrupt_on: str | None = None) -> None:
        self.calls = calls
        self.interrupt_on = interrupt_on

    def run(self, request):
        self.calls.append(request.question)
        if request.question == self.interrupt_on:
            raise KeyboardInterrupt
        index = request.question.split()[1].rstrip("?")
        return _result(request.question, f"chunk-{index}")


def test_runner_persists_artifacts_and_metrics(tmp_path):
    config = load_experiment_config("experiments/configs/baseline_dense_v1.yaml")
    dataset = _dataset()
    run_dir, manifest = _create_run(config, dataset, tmp_path)
    calls = []

    metrics = run_experiment(
        config,
        dataset,
        run_dir,
        manifest,
        pipeline_factory=lambda _: FakePipeline(calls),
    )

    assert calls == [f"Question {index}?" for index in range(1, 5)]
    assert len(read_jsonl(run_dir / "predictions.jsonl")) == 4
    assert metrics["retrieval"]["hit@1"] == 1.0
    assert metrics["latency_ms"]["total"]["p95"] == 3.0
    saved_manifest = json.loads((run_dir / "manifest.json").read_text())
    assert saved_manifest["status"] == "completed"
    assert (run_dir / "config.yaml").exists()
    assert (run_dir / "dataset.json").exists()
    assert (run_dir / "report.md").exists()


def test_resume_skips_completed_queries_after_interrupt(tmp_path):
    config = load_experiment_config("experiments/configs/baseline_dense_v1.yaml")
    dataset = _dataset()
    run_dir, manifest = _create_run(config, dataset, tmp_path)
    first_calls = []

    with pytest.raises(KeyboardInterrupt):
        run_experiment(
            config,
            dataset,
            run_dir,
            manifest,
            pipeline_factory=lambda _: FakePipeline(first_calls, "Question 3?"),
        )

    assert first_calls == ["Question 1?", "Question 2?", "Question 3?"]
    assert len(read_jsonl(run_dir / "predictions.jsonl")) == 2
    assert json.loads((run_dir / "manifest.json").read_text())["status"] == "interrupted"

    resumed_config, resumed_dataset, resumed_manifest = _load_resume(run_dir)
    resumed_calls = []
    run_experiment(
        resumed_config,
        resumed_dataset,
        run_dir,
        resumed_manifest,
        pipeline_factory=lambda _: FakePipeline(resumed_calls),
    )

    assert resumed_calls == ["Question 3?", "Question 4?"]
    records = read_jsonl(run_dir / "predictions.jsonl")
    assert [record["query_id"] for record in records] == [
        "q0001",
        "q0002",
        "q0003",
        "q0004",
    ]


def test_resume_rejects_modified_dataset_snapshot(tmp_path):
    config = load_experiment_config("experiments/configs/baseline_dense_v1.yaml")
    run_dir, _ = _create_run(config, _dataset(), tmp_path)
    snapshot = json.loads((run_dir / "dataset.json").read_text())
    snapshot["items"][0]["question"] = "Changed?"
    (run_dir / "dataset.json").write_text(json.dumps(snapshot), encoding="utf-8")

    with pytest.raises(ValueError, match="dataset fingerprint mismatch"):
        _load_resume(run_dir)
