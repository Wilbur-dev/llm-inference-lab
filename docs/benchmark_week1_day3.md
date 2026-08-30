# Benchmark Week 1 - Day 3 Batch Runner

## Goal

Execute a strict benchmark dataset through the configured pipeline, persist each
result immediately, and make interrupted runs safe to resume without repeating
completed queries.

## Dataset contract

`data/eval/retrieval_benchmark.json` now uses the strict schema in
`experiments/dataset.py`. The old four-item dataset and the legacy `query` field
were removed. New items must use a stable `query_id` and `question`:

```json
{
  "schema_version": "1",
  "dataset": {"name": "industrial_revolution_zh", "version": "1"},
  "items": [
    {
      "query_id": "q0001",
      "question": "What does the document say?",
      "relevant_chunk_ids": ["deterministic-chunk-id"],
      "answerable": true,
      "tags": ["example"]
    }
  ]
}
```

Answerable items require at least one gold chunk ID. Unanswerable items must
have no gold chunk IDs. Unknown fields, blank values, duplicate IDs, and mixed
answerability labels are rejected before a run starts.

## New run

After rebuilding and labeling the dataset:

```bash
python -m experiments.runner \
  --config experiments/configs/baseline_dense_v1.yaml \
  --dataset data/eval/retrieval_benchmark.json \
  --output-dir runs
```

Each run contains:

```text
runs/<run_id>/
├── config.yaml
├── dataset.json
├── manifest.json
├── predictions.jsonl
├── failures.jsonl
├── metrics.json
└── report.md
```

The saved config and dataset are immutable run snapshots. Their SHA-256
fingerprints, pipeline identity, seed, Python/platform data, Git commit, dirty
state, and diff hash are recorded in `manifest.json`.

## Resume

```bash
python -m experiments.runner --resume runs/<run_id>
```

The runner reads the saved snapshots, verifies their fingerprints, skips query
IDs already present in `predictions.jsonl` or `failures.jsonl`, and executes only
unfinished items. A changed snapshot or pipeline identity aborts the resume.
Failures are terminal by default; use `--retry-failures` to append a new attempt.

Predictions and failures are appended one JSON object at a time and flushed with
`fsync`. Manifest and metrics files use temporary files plus atomic replacement.
A `.run.lock` file prevents concurrent writers.

## Verification

```bash
pytest tests/test_experiment_dataset.py tests/test_experiment_runner.py -v
pytest tests/ -v
python -m experiments.runner --help
```

The runner tests use a fake pipeline and require neither Qdrant nor model
downloads. They cover strict schema validation, stable dataset fingerprints,
artifact generation, interruption, resume, and snapshot mismatch rejection.
