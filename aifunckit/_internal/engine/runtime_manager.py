from __future__ import annotations

import inspect
from typing import Any, Dict, List, Optional

from aifunckit._internal.engine.plugin_register import PluginRegisterClass
from aifunckit._internal.log_config import logger
from aifunckit._internal.orchestrator.pipeline import MasterOrchestrationEngine
from aifunckit._internal.schemas.domain_schemas import ExecutionPayload
from aifunckit._internal.engine.action_approval import ActionApprovalStrategy
from aifunckit.exceptions.pipeline_exceptions import ActionApprovalRejectedException

class RuntimeManager:
    """Manage engine lifecycle, execution, scheduling, and emergency braking."""

    def __init__(
        self,
        orchestrator: MasterOrchestrationEngine,
        plugin_register: PluginRegisterClass,
        approval_strategy: Optional[ActionApprovalStrategy] = None,
    ) -> None:
        self.orchestrator = orchestrator
        self.approval_strategy = approval_strategy or ActionApprovalStrategy()
        self.plugin_register = plugin_register

    async def initialize(self) -> None:
        """Ensure the embedding model and runtime memory cache are initialized."""
        try:
            if hasattr(self.orchestrator, "ensure_embedding_model"):
                await self.orchestrator.ensure_embedding_model()
            if hasattr(self.orchestrator.runtime_memory, "init_and_load_cache"):
                await self.orchestrator.runtime_memory.init_and_load_cache()
            logger.info("AIEngine runtime initialized")
        except Exception as exc:
            logger.error("Failed to initialize AIEngine runtime: %s", exc, exc_info=True)
            raise

    async def run_engine(self, user_prompt: str) -> List[ExecutionPayload]:
        """Execute the pipeline for a prompt and return the action results."""
        self.orchestrator.breaker_circus.check_status()
        logger.info("Engine run started for prompt: %s", user_prompt)
        current_context: dict[str, Any] = self.plugin_register.get_current_global_context()

        try:
            data_for_execute: list[ExecutionPayload] = await self.orchestrator.run_pipeline(
                user_prompt, current_context
            )
        except Exception as exc:
            logger.error("Orchestrator pipeline failed completely: %s", exc, exc_info=True)
            return []

        results: List[ExecutionPayload] = []

        for data in data_for_execute:
            if isinstance(data, dict):
                data = ExecutionPayload.model_validate(data)
            results.append(data)

        logger.info("Engine run finished with %s result(s)", len(results))
        return results

    async def delete_engine(self) -> None:
        """Release orchestrator resources and clear all engine state."""
        try:
            if hasattr(self.orchestrator.runtime_memory, "search_engine"):
                se = self.orchestrator.runtime_memory.search_engine
                for k in getattr(se, "_ids", {}):
                    se._ids[k] = []
                for k in getattr(se, "_matrices", {}):
                    se._matrices[k] = None
            elif hasattr(self.orchestrator.runtime_memory, "vector_list_cache"):
                for layer in self.orchestrator.runtime_memory.vector_list_cache:
                    self.orchestrator.runtime_memory.vector_list_cache[layer] = []

            if hasattr(self.orchestrator.runtime_memory, "close"):
                await self.orchestrator.runtime_memory.close()

            if hasattr(self.orchestrator.client, "close"):
                if inspect.iscoroutinefunction(self.orchestrator.client.close):
                    await self.orchestrator.client.close()
                else:
                    self.orchestrator.client.close()

            self.plugin_register.cached_metadata.clear()
            self.plugin_register.actions.clear()
            self.plugin_register.plugins.clear()
            logger.info("AIEngine resources released")
        except Exception as exc:
            logger.error("Failed while shutting down AIEngine: %s", exc, exc_info=True)
            raise

    def stop_engine(self, reason: str = "Stopped by user") -> None:
        """Emergency brake."""
        logger.warning("Emergancy brake %s", reason)
        self.orchestrator.breaker_circus.emergency_halt(reason)

    def resume_engine(self) -> None:
        """Resume emergency brake."""
        self.orchestrator.breaker_circus.reset()
        logger.info("Engine is repeared and now it's working")
