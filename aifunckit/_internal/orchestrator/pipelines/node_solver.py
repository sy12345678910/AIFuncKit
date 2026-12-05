from __future__ import annotations

from typing import Any, Iterable

class NodeSolver:
    """Instance-based universal node classifier for pipeline execution."""

    def _get(self, node: Any, key: str) -> Any:
        if isinstance(node, dict):
            return node.get(key)
        return getattr(node, key, None)

    def is_parallel_node(self, node: Any) -> bool:
        return self._get(node, "execution_type") == "parallel" or self._get(node, "type") == "parallel"

    def is_conditional_node(self, node: Any) -> bool:
        return self._get(node, "condition_variable") is not None

    def is_loop_node(self, node: Any) -> bool:
        return (
            self._get(node, "loop_variable") is not None
            or self._get(node, "iterations") is not None
            or self._get(node, "repetitions") is not None
        )

    def is_for_each_node(self, node: Any) -> bool:
        return (
            self._get(node, "items") is not None
            or self._get(node, "for_each") is not None
            or self._get(node, "collection") is not None
        )

    def is_timeout_node(self, node: Any) -> bool:
        return (
            self._get(node, "timeout") is not None
            or self._get(node, "timeout_seconds") is not None
        )

    def has_parallel_nodes(self, tasks: Iterable[Any]) -> bool:
        return any(self.is_parallel_node(node) for node in (tasks or []))

    def has_conditional_nodes(self, tasks: Iterable[Any]) -> bool:
        return any(self.is_conditional_node(node) for node in (tasks or []))

    def has_loop_nodes(self, tasks: Iterable[Any]) -> bool:
        return any(self.is_loop_node(node) for node in (tasks or []))

    def has_for_each_nodes(self, tasks: Iterable[Any]) -> bool:
        return any(self.is_for_each_node(node) for node in (tasks or []))

    def has_timeout_nodes(self, tasks: Iterable[Any]) -> bool:
        return any(self.is_timeout_node(node) for node in (tasks or []))
