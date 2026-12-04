from __future__ import annotations

from aifunckit._internal.orchestrator.orchestrator_services.base_pipeline_service import BasePipelineServiceClass
from aifunckit._internal.orchestrator.services.break_circus import BreakCircusService
from aifunckit._internal.schemas.pipeline_context import PipelineContext


class CircuitBreakerCheckStep(BasePipelineServiceClass):
    """CoR step: verify that the circuit breaker is closed before running."""

    def __init__(self, breaker_circus: BreakCircusService) -> None:
        self.breaker_circus = breaker_circus

    async def execute(self, context: PipelineContext) -> None:
        self.breaker_circus.check_status()
