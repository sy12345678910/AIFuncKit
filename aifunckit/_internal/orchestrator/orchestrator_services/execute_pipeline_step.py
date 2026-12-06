from __future__ import annotations

from typing import Any, Optional

from aifunckit._internal.engine.action_approval import ActionApprovalStrategy
from aifunckit._internal.log_config import logger
from aifunckit._internal.orchestrator.services.action_execution import ActionExecutionService
from aifunckit._internal.orchestrator.services.argument_extraction import ArgumentExtractionService
from aifunckit._internal.orchestrator.orchestrator_services.base_pipeline_service import BasePipelineServiceClass
from aifunckit._internal.orchestrator.services.plugin_routing import PluginRoutingService
from aifunckit._internal.orchestrator.services.break_circus import BreakCircusService
from aifunckit._internal.orchestrator.services.state_manager import StateManagerService
from aifunckit._internal.orchestrator.topology_resolver import TopologyResolver
from aifunckit._internal.schemas.pipeline_context import PipelineContext
from aifunckit.exceptions.pipeline_exceptions import CircuitBreakerOpenException


class ExecutePipelineStep(BasePipelineServiceClass):
    """CoR step: resolve topology, validate state, snapshot, and execute pipeline."""

    def __init__(
        self,
        topology_resolver: TopologyResolver,
        routing: PluginRoutingService,
        extraction: ArgumentExtractionService,
        execution: ActionExecutionService,
        breaker_circus: BreakCircusService,
        runtime_memory: Any = None,
        approval_strategy: Optional[ActionApprovalStrategy] = None,
    ) -> None:
        self.topology_resolver = topology_resolver
        self.routing = routing
        self.extraction = extraction
        self.execution = execution
        self.breaker_circus = breaker_circus
        self.runtime_memory = runtime_memory
        self.approval_strategy = approval_strategy

    async def execute(self, context: PipelineContext) -> None:
        pipeline_cls = self.topology_resolver.resolve(context)
        pipeline = pipeline_cls(
            routing=self.routing,
            extraction=self.extraction,
            execution=self.execution,
            circuit_breaker=self.breaker_circus,
            approval_strategy=self.approval_strategy,
        )
        pipeline.validate_state(context)
        snapshot = StateManagerService(context=context)
        snapshot.capture()
        try:
            await pipeline.execute(context)
        except CircuitBreakerOpenException:
            snapshot.rollback()
            raise
        except Exception:
            snapshot.rollback()
            if (
                self.runtime_memory is not None
                and context.used_rag_record_id is not None
                and hasattr(self.runtime_memory, "penalize_record")
            ):
                try:
                    await self.runtime_memory.penalize_record(context.used_rag_record_id)
                except Exception as exc:
                    logger.error("Failed to penalize RAG record %s: %s", context.used_rag_record_id, exc)
            self.breaker_circus.record_failure()
            raise
