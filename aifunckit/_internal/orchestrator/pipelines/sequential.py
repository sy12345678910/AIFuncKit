from __future__ import annotations

from typing import Any

from aifunckit._internal.schemas.pipeline_context import PipelineContext
from aifunckit._internal.orchestrator.pipelines.base import BasePipeline


class SequentialPipeline(BasePipeline):
    """Execute atomic tasks one after another on a shared pipeline context."""

    pipeline_type = "sequential"

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)

    async def execute(self, context: PipelineContext) -> None:
        """Iterate over nodes sequentially with recursive topology dispatch."""
        await self.execute_nodes(context.decomposed_tasks, context)
