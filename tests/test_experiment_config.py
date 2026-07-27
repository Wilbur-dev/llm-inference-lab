from pathlib import Path

import pytest
from pydantic import ValidationError

from experiments.config import ExperimentConfig, load_experiment_config

BASELINE = Path("experiments/configs/baseline_dense_v1.yaml")


def test_load_baseline_config_and_fingerprint():
    config = load_experiment_config(BASELINE)

    assert config.experiment.name == "baseline_dense_v1"
    assert config.retrieval.type == "dense"
    assert config.chunking.chunk_size == 500
    assert config.fingerprint() == load_experiment_config(BASELINE).fingerprint()


def test_config_fingerprint_changes_with_top_k():
    config = load_experiment_config(BASELINE)
    changed = config.model_copy(
        update={
            "retrieval": config.retrieval.model_copy(update={"top_k": 10}),
        }
    )

    assert config.fingerprint() != changed.fingerprint()


def test_config_rejects_overlap_equal_to_chunk_size():
    config = load_experiment_config(BASELINE).model_dump()
    config["chunking"]["overlap"] = config["chunking"]["chunk_size"]

    with pytest.raises(ValidationError, match="overlap must be smaller"):
        ExperimentConfig.model_validate(config)
