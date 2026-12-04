from __future__ import annotations

from typing import Any

from aifunckit._internal.log_config import logger
from aifunckit._internal.orchestrator.general_methods import (
    compute_capabilities_hash,
    extract_tasks_from_rag_record,
    maybe_await,
)
from aifunckit._internal.orchestrator.orchestrator_services.base_pipeline_service import (
    BasePipelineServiceClass,
)
from aifunckit._internal.schemas.pipeline_context import PipelineContext

FAST_PATH_THRESHOLD: float = 0.92


class FastPathRAGStep(BasePipelineServiceClass):
    """CoR step: bypass LLM decomposition when a high-confidence RAG match exists."""

    def __init__(self, runtime_memory: Any, threshold: float = FAST_PATH_THRESHOLD) -> None:
        self.runtime_memory = runtime_memory
        self.threshold = threshold

    async def execute(self, context: PipelineContext) -> None:
        context.capabilities_hash = compute_capabilities_hash(context.metadata.cached_metadata)

        if context.prompt_embedding is None:
            context.prompt_embedding = await maybe_await(
                context.embedding._encode_text(context.user_prompt)
            )

        if not hasattr(self.runtime_memory, "search_with_score"):
            return

        try:
            match = await self.runtime_memory.search_with_score(
                layer="decomposition",
                current_task_embedding=context.prompt_embedding,
                capabilities_hash=context.capabilities_hash,
                threshold=self.threshold,
            )
        except Exception as exc:
            logger.error("FastPathRAGStep lookup failed: %s", exc, exc_info=True)
            return

        if match is None:
            return

        record, score = match
        tasks = extract_tasks_from_rag_record(record)
        if not tasks:
            return

        context.decomposed_tasks = tasks
        context.used_rag_record_id = record.id
        context.skip_decomposition = True
        logger.info(
            "FastPathRAGStep hit (record_id=%s, score=%.4f); skipping LLM decomposition",
            record.id,
            score,
        )
