from __future__ import annotations

from typing import Any

from aifunckit._internal.log_config import logger
from aifunckit._internal.orchestrator.orchestrator_services.base_pipeline_service import BasePipelineServiceClass
from aifunckit._internal.schemas.memory_schemas import RecordData
from aifunckit._internal.schemas.pipeline_context import PipelineContext


class PersistDecompositionMemoryStep(BasePipelineServiceClass):
    """CoR step: persist successful decomposition results or increment hit on fast-path reuse."""

    def __init__(self, runtime_memory: Any) -> None:
        self.runtime_memory = runtime_memory

    async def execute(self, context: PipelineContext) -> None:
        if not context.execution_results:
            return

        if context.skip_decomposition and context.used_rag_record_id is not None:
            try:
                await self.runtime_memory.increment_hit(
                    context.used_rag_record_id,
                    layer="decomposition",
                )
            except TypeError:
                await self.runtime_memory.increment_hit(context.used_rag_record_id)
            except Exception as exc:
                logger.error("Failed to increment hit for RAG record %s: %s", context.used_rag_record_id, exc)
            return

        if context.prompt_embedding is None:
            return

        decomposition_result: dict[str, list[Any]] = {
            "tasks": list(context.decomposed_tasks)
        }
        original_prompt = (
            context.prompt.user_prompt if context.prompt is not None else context.user_prompt
        )
        try:
            record_data = RecordData(
                layer="decomposition",
                user_prompt=original_prompt,
                context_dict={},
                args=decomposition_result,
                raw_vector=context.prompt_embedding,
                capabilities_hash=context.capabilities_hash,
            )
            await self.runtime_memory.add_record(record_data=record_data)
        except Exception as exc:
            logger.error("Failed to persist decomposition memory: %s", exc, exc_info=True)
