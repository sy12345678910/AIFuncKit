from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from aifunckit._internal.log_config import logger
from aifunckit._internal.orchestrator.orchestrator_services.base_pipeline_service import BasePipelineServiceClass
from aifunckit._internal.orchestrator.services.prompt_decomposition import PromptDecompositionService
from aifunckit._internal.schemas.pipeline_context import PipelineContext


class DecomposePromptStep(BasePipelineServiceClass):
    """CoR step: decompose prompt into tasks and store prompt_embedding on context."""

    def __init__(self, decomposition: PromptDecompositionService) -> None:
        self.decomposition = decomposition

    async def execute(self, context: PipelineContext) -> None:
        if context.skip_decomposition:
            logger.debug("Skipping LLM decomposition due to FastPathRAG hit")
            return

        prompt_emb: NDArray[np.float32] = await self.decomposition.decompose(context)
        context.prompt_embedding = prompt_emb
        if not context.decomposed_tasks:
            logger.warning("Pipeline aborted: no tasks produced from prompt")
            context.should_abort = True
