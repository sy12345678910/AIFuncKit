from __future__ import annotations

from typing import Any, Callable, Iterable

from aifunckit._internal.log_config import logger
from aifunckit._internal.orchestrator.pipelines.base import BasePipeline
from aifunckit._internal.orchestrator.pipelines.composite import CompositePipeline
from aifunckit._internal.orchestrator.pipelines.conditional import ConditionalPipeline
from aifunckit._internal.orchestrator.pipelines.for_each_loop import ForEachLoopPipeline
from aifunckit._internal.orchestrator.pipelines.loop import LoopPipeline
from aifunckit._internal.orchestrator.pipelines.node_solver import NodeSolver
from aifunckit._internal.orchestrator.pipelines.parallel import ParallelPipeline
from aifunckit._internal.orchestrator.pipelines.sequential import SequentialPipeline
from aifunckit._internal.orchestrator.pipelines.timeout import TimeoutPipeline

NodeMatcher = Callable[[Any], bool]


class TopologyResolver:
    """Registry-based resolver that maps each individual node to its execution pipeline."""

    def __init__(
        self,
        matchers: Iterable[tuple[NodeMatcher, type[BasePipeline]]] | None = None,
        default: type[BasePipeline] = SequentialPipeline,
    ) -> None:
        self._matchers: list[tuple[NodeMatcher, type[BasePipeline]]] = []
        self._default = default
        self._by_type: dict[str, type[BasePipeline]] = {
            default.pipeline_type: default,
            CompositePipeline.pipeline_type: CompositePipeline,
        }

        if matchers is not None:
            for matcher, pipeline_cls in matchers:
                self.register(matcher, pipeline_cls)
        else:
            solver = NodeSolver()
            self.register(solver.is_parallel_node, ParallelPipeline)
            self.register(solver.is_conditional_node, ConditionalPipeline)
            self.register(solver.is_for_each_node, ForEachLoopPipeline)
            self.register(solver.is_loop_node, LoopPipeline)
            self.register(solver.is_timeout_node, TimeoutPipeline)

    def register(self, matcher: NodeMatcher, pipeline_cls: type[BasePipeline]) -> None:
        """Register a single-node matcher and its target pipeline class."""
        self._matchers.append((matcher, pipeline_cls))
        self._by_type[pipeline_cls.pipeline_type] = pipeline_cls

    def resolve_node(self, node: Any) -> type[BasePipeline]:
        """Select the execution pipeline class for a single task node."""
        explicit_type = (
            node.get("pipeline_type")
            if isinstance(node, dict)
            else getattr(node, "pipeline_type", None)
        )
        if explicit_type and explicit_type in self._by_type:
            pipeline_cls = self._by_type[explicit_type]
            logger.info("TopologyResolver selected explicit '%s'", pipeline_cls.__name__)
            return pipeline_cls

        for matcher, pipeline_cls in self._matchers:
            try:
                if matcher(node):
                    logger.info("TopologyResolver selected '%s'", pipeline_cls.__name__)
                    return pipeline_cls
            except Exception as exc:
                logger.error(
                    "Topology matcher '%s' failed: %s",
                    getattr(matcher, "__name__", matcher),
                    exc,
                    exc_info=True,
                )

        return self._default

    def resolve(self, context: Any) -> type[BasePipeline]:
        """Always return CompositePipeline as top-level runner for decomposed tasks."""
        tasks = getattr(context, "decomposed_tasks", context)
        if not list(tasks or []):
            return self._default
        return CompositePipeline


topology_resolver = TopologyResolver()
