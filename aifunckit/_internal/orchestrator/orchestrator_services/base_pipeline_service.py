from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from aifunckit._internal.schemas.pipeline_context import PipelineContext


class BasePipelineServiceClass(ABC):
    """Base contract for Chain-of-Responsibility pipeline and orchestrator steps."""

    @abstractmethod
    async def execute(self, context: PipelineContext) -> Any:
        """Execute this step against the shared pipeline context."""
        pass
