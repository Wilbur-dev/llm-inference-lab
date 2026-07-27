"""Create a pipeline from validated experiment configuration."""

from app.config import get_settings
from app.llm.factory import create_llm_client
from app.rag.contracts import RAGPipelineContract
from app.rag.pipeline import RAGPipeline
from experiments.config import ExperimentConfig


def create_pipeline(config: ExperimentConfig) -> RAGPipelineContract:
    """Build the configured pipeline without branching in future runners."""
    if config.retrieval.type != "dense":
        raise ValueError(f"Unsupported retrieval pipeline: {config.retrieval.type}")

    runtime = get_settings()
    llm_settings = runtime.model_copy(
        update={
            "llm_provider": config.generation.provider,
            "llm_model": config.generation.model,
            "llm_temperature": config.generation.temperature,
        }
    )
    return RAGPipeline(
        llm_client=create_llm_client(llm_settings),
        experiment_config=config,
    )
