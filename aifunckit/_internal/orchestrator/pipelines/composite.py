from __future__ import annotations

from aifunckit._internal.orchestrator.pipelines.base import BasePipeline
from aifunckit._internal.schemas.pipeline_context import PipelineContext


class CompositePipeline(BasePipeline):
    """Recursive composite pipeline that dispatches each child node to its matching strategy."""

    pipeline_type = "composite"

    async def execute(self, context: PipelineContext) -> None:
        await self.execute_nodes(context.decomposed_tasks, context)
