from __future__ import annotations

from typing import Any, Optional

import numpy as np
from numpy.typing import NDArray

from aifunckit._internal.engine.action_approval import ActionApprovalStrategy
from aifunckit._internal.events.progress import progress_events, ProgressEvent, ProgressStatus
from aifunckit.exceptions.pipeline_exceptions import ActionApprovalRejectedException
from aifunckit._internal.log_config import logger
from aifunckit._internal.orchestrator.general_methods import maybe_await, extract_task_text
from aifunckit._internal.orchestrator.services.action_execution import ActionExecutionService
from aifunckit._internal.orchestrator.services.argument_extraction import ArgumentExtractionService
from aifunckit._internal.orchestrator.services.break_circus import BreakCircusService
from aifunckit._internal.orchestrator.services.plugin_routing import PluginRoutingService
from aifunckit._internal.schemas.memory_schemas import MemoryRecord, RecordData
from aifunckit._internal.schemas.pipeline_context import PipelineContext
from aifunckit._internal.schemas.domain_schemas import ActionMetadata, ExecutionPayload

class StepExecuter:
    """Execute individual atomic pipeline task nodes with routing, extraction, and memory persistence."""

    def __init__(
        self,
        routing: Optional[PluginRoutingService] = None,
        extraction: Optional[ArgumentExtractionService] = None,
        execution: Optional[ActionExecutionService] = None,
        circuit_breaker: Optional[BreakCircusService] = None,
        approval_strategy: Optional[ActionApprovalStrategy] = None,
    ) -> None:
        self.routing = routing or PluginRoutingService()
        self.extraction = extraction or ArgumentExtractionService()
        self.execution = execution or ActionExecutionService()
        self.circuit_breaker = circuit_breaker or BreakCircusService()
        self.approval_strategy = approval_strategy or ActionApprovalStrategy()

    async def _execute_task_node(
        self,
        task: Any,
        context: PipelineContext,
        plugin_meta: Optional[dict[str, Any]] = None,
    ) -> Optional[dict[str, Any]]:
        """Execute a single task node with circuit-breaker checks and memory persistence."""
        if hasattr(self, "circuit_breaker") and self.circuit_breaker is not None:
            self.circuit_breaker.check_status()

        result = await self.process_task(task, context, plugin_meta=plugin_meta)
        if result is None:
            if hasattr(self, "circuit_breaker") and self.circuit_breaker is not None:
                self.circuit_breaker.record_failure()
            return None

        func_data, task_ctx, task_emb = result
        try:
            approved = await self.approval_strategy.approve(
                action_name=func_data.action_name,
                args=func_data.args,
                is_acceptable_by_default=func_data.is_acceptable_by_default,
            )
            if not approved:
                await progress_events.publish(ProgressEvent(
                    action_name=func_data.action_name,
                    status=ProgressStatus.REJECTED,
                    progress=1.0,
                    metadata={"args": func_data.args},
                ))
                rejected = ExecutionPayload(
                    method=None,
                    action_name=func_data.action_name,
                    plugin_name=func_data.plugin_name,
                    args=func_data.args,
                    result={"status": "rejected", "reason": "approval_denied"},
                    has_result=True,
                    is_acceptable_by_default=False,
                )
                context.execution_results.append(rejected)
                return rejected

            executed = await self.execution.execute(func_data)
            func_data.result = executed
            func_data.has_result = True
            context.execution_results.append(func_data)

            self._update_context_after_execution(func_data, executed, context, task)
            await self.persist_extraction(context, task, task_ctx, func_data, task_emb)

            if hasattr(self, "circuit_breaker") and self.circuit_breaker is not None:
                self.circuit_breaker.record_succes()

            return func_data
        except Exception as exc:
            logger.error("Pipeline task '%s' execution failed: %s", task, exc, exc_info=True)
            if hasattr(self, "circuit_breaker") and self.circuit_breaker is not None:
                self.circuit_breaker.record_failure()
            return None

    def _update_context_after_execution(
        self,
        func_data: ExecutionPayload,
        executed: Any,
        context: PipelineContext,
        task: Any,
    ) -> None:
        """Update plugin's live context and result of steps in environment."""
        plugin_name = func_data.plugin_name
        target_method = func_data.method

        if target_method and hasattr(target_method, "__self__"):
            plugin_inst = getattr(target_method, "__self__", None)
            if plugin_inst and hasattr(plugin_inst, "get_live_context"):
                try:
                    live_ctx = plugin_inst.get_live_context()
                    if plugin_name and isinstance(live_ctx, dict):
                        context.environment_state.setdefault(plugin_name, {}).update(live_ctx)
                except Exception as exc:
                    logger.error(
                        "Failed to update live context for plugin '%s': %s",
                        plugin_name,
                        exc,
                        exc_info=True,
                    )

        if executed is not None:
            context.environment_state["_last_result"] = executed
            action_key = func_data.get("action_name") or str(task)
            context.environment_state.setdefault("_step_results", {})[action_key] = executed

    def _build_extraction_context(
        self,
        context: PipelineContext,
        plugin_name: str,
    ) -> dict[str, Any]:
        """Extract plugin-scoped runtime state for argument extraction."""
        return context.environment_state.get(plugin_name, {})

    async def process_task(
        self,
        task: Any,
        context: PipelineContext,
        plugin_meta: Optional[ActionMetadata] = None,
    ) -> Optional[tuple[ExecutionPayload, ActionMetadata, NDArray[np.float32]]]:
        """Route, extract arguments, and prepare a single atomic task."""
        task_str: str = str(task)
        try:
            if plugin_meta is None:
                try:
                    task_text = extract_task_text(task)
                    plugin_meta = await self.routing.route(task_text, context)
                except Exception as exc:
                    logger.error(
                        "Routing failed for task '%s': %s",
                        task_str,
                        exc,
                        exc_info=True,
                    )
                    plugin_meta = None

            if plugin_meta is None:
                return None

            plugin_name: str = plugin_meta.plugin_name
            plugin_context: dict[str, Any] = self._build_extraction_context(context, plugin_name)
            expected_schema: ExecutionPayload = plugin_meta.args

            task_emb: NDArray[np.float32] = await maybe_await(
                context.embedding._encode_text(task_str)
            )
            try:
                memory_example: Optional[MemoryRecord] = await context.memory.search_relevant_example(
                    "extraction", task_emb
                )
            except Exception as exc:
                logger.error("RAG lookup for extraction failed: %s", exc, exc_info=True)
                memory_example = None

            needable_args: dict[str, Any] = await self.extraction.extract(
                task_str,
                expected_schema,
                plugin_context,
                context.llm_config,
                memory_example,
            )
            func_data: ExecutionPayload = self.execution.build_payload(plugin_meta, needable_args)
            return func_data, plugin_context, task_emb
        except Exception as exc:
            logger.error(
                "Plugin task '%s' failed: %s",
                task_str,
                exc,
                exc_info=True,
            )
            return None

    async def persist_extraction(
        self,
        context: PipelineContext,
        task: Any,
        task_ctx: dict[str, Any],
        func_data: ExecutionPayload,
        task_emb: NDArray[np.float32],
    ) -> None:
        """Store a successful extraction example in runtime memory."""
        try:
            clean_args: dict[str, Any] = func_data.args
            record_data = RecordData(
                layer="extraction",
                user_prompt=str(task),
                context_dict=task_ctx,
                args=clean_args,
                raw_vector=task_emb,
            )
            await context.memory.add_record(record_data=record_data)
        except Exception as exc:
            logger.error(
                "Failed to persist extraction memory for '%s': %s",
                task,
                exc,
                exc_info=True,
            )