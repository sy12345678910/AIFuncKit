from __future__ import annotations

import asyncio
from typing import Any, Iterable

from aifunckit._internal.log_config import logger
from aifunckit._internal.schemas.pipeline_context import PipelineContext
from aifunckit._internal.orchestrator.pipelines.import_strategies.base import ExecutionStrategy


class ParallelExecutionStrategy(ExecutionStrategy):
    strategy_type = "parallel"

    async def execute(self, context: PipelineContext, nodes: Iterable[Any]) -> None:
        expanded_nodes: list[Any] = []
        for node in list(nodes):
            if isinstance(node, dict) and isinstance(node.get("tasks"), list):
                expanded_nodes.extend(node["tasks"])
            else:
                expanded_nodes.append(node)
        tasks = [self.pipeline.execute_node(n, context) for n in expanded_nodes]

        if not tasks:
            return
        results = await asyncio.gather(*tasks, return_exceptions=True)
        for node, result in zip(expanded_nodes, results):
            if isinstance(result, Exception):
                logger.error(
                    "Parallel pipeline node '%s' raised a critical exception: %s",
                    node,
                    result,
                    exc_info=(type(result), result, result.__traceback__),
                )
