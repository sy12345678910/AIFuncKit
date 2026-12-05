from __future__ import annotations

import inspect
from typing import Any, Optional

from aifunckit._internal.log_config import logger
from aifunckit._internal.schemas.domain_schemas import ActionMetadata, ExecutionPayload


class ActionExecutionService:
    """Prepare and invoke dynamically selected plugin callables."""

    def build_payload(
        self,
        plugin_meta: ActionMetadata,
        needable_args: dict[str, Any],
    ) -> ExecutionPayload:
        """Assemble the executable payload produced by routing and argument extraction."""
        plugin_name: Optional[str] = plugin_meta.plugin_name
        func_data = ExecutionPayload(
            method=plugin_meta.name,
            action_name=plugin_meta.action_name,
            plugin_name=plugin_name,
            args=needable_args,
            is_acceptable_by_default=plugin_meta.is_acceptable_by_default,
        )
        logger.info("Prepared execution payload for action '%s'", func_data.action_name)
        return func_data

    async def execute(self, task_data: ExecutionPayload) -> Any:
        """Invoke a callable method payload prepared by the planner and argument extraction."""
        target_func: Any = task_data.method
        args: dict[str, Any] = task_data.args
        if not callable(target_func):
            raise TypeError("ActionExecutionService received a non-callable method payload")
        try:
            if inspect.iscoroutinefunction(target_func):
                return await target_func(**args)
            return target_func(**args)
        except Exception as exc:
            logger.error(
                "Callable action '%s' execution failed: %s",
                task_data.action_name,
                exc,
                exc_info=True,
            )
            raise
