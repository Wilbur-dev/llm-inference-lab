from functools import lru_cache

from app.llm.factory import get_llm_client
from app.rag.pipeline import RAGPipeline


@lru_cache
def get_pipeline() -> RAGPipeline:
    return RAGPipeline(llm_client=get_llm_client())
