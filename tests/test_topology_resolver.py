"""
Tests for TopologyResolver.

Covers:
  - Empty task list → SequentialPipeline (default).
  - Tasks with execution_type="parallel" → ParallelPipeline.
  - Tasks with condition_variable key → ConditionalPipeline.
  - Tasks with loop_variable / iterations / repetitions → LoopPipeline.
  - Tasks with timeout / timeout_seconds → TimeoutPipeline.
  - Tasks with items / for_each / collection → ForEachLoopPipeline.
  - Matcher priority: parallel beats conditional when both keys present.
  - Object-based tasks (not just dicts).
  - context object with .decomposed_tasks attribute is handled.

NOTE: TopologyResolver._matchers is a class variable shared across ALL tests in
the process.  We must NOT mutate it; we only read it via resolve().
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from aifunckit._internal.orchestrator.pipelines.composite import CompositePipeline
from aifunckit._internal.orchestrator.pipelines.conditional import ConditionalPipeline
from aifunckit._internal.orchestrator.pipelines.for_each_loop import ForEachLoopPipeline
from aifunckit._internal.orchestrator.pipelines.loop import LoopPipeline
from aifunckit._internal.orchestrator.pipelines.parallel import ParallelPipeline
from aifunckit._internal.orchestrator.pipelines.sequential import SequentialPipeline
from aifunckit._internal.orchestrator.pipelines.timeout import TimeoutPipeline
from aifunckit._internal.orchestrator.topology_resolver import TopologyResolver, topology_resolver


# ---------------------------------------------------------------------------
# Default / empty
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("tasks", [[], (), None])
def test_resolve_empty_returns_sequential(tasks):
    assert topology_resolver.resolve(tasks) is SequentialPipeline


def test_resolve_empty_context_returns_sequential(make_context):
    assert topology_resolver.resolve(make_context(decomposed_tasks=[])) is SequentialPipeline


@pytest.mark.parametrize("task_count", [1, 2, 5])
def test_resolve_non_empty_context_returns_composite(task_count):
    ctx = SimpleNamespace(decomposed_tasks=[{"description": f"task {i}"} for i in range(task_count)])
    assert topology_resolver.resolve(ctx) is CompositePipeline


# ---------------------------------------------------------------------------
# Parallel
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("key", ["execution_type", "type"])
def test_parallel_node_dict(key):
    assert topology_resolver.resolve_node({key: "parallel"}) is ParallelPipeline


# ---------------------------------------------------------------------------
# Conditional
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("node", [{"condition_variable": "ready"}, SimpleNamespace(condition_variable="ready")])
def test_conditional_node(node):
    assert topology_resolver.resolve_node(node) is ConditionalPipeline


# ---------------------------------------------------------------------------
# Loop
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("key", ["loop_variable", "iterations", "repetitions"])
def test_loop_node_keys(key):
    assert topology_resolver.resolve_node({key: 3}) is LoopPipeline


# ---------------------------------------------------------------------------
# ForEach
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("key", ["items", "for_each", "collection"])
def test_foreach_node_keys(key):
    assert topology_resolver.resolve_node({key: [1, 2]}) is ForEachLoopPipeline


# ---------------------------------------------------------------------------
# Timeout
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("key", ["timeout", "timeout_seconds"])
def test_timeout_node_keys(key):
    assert topology_resolver.resolve_node({key: 1.0}) is TimeoutPipeline


# ---------------------------------------------------------------------------
# Object-based tasks (hasattr path)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("node", "expected"),
    [
        (SimpleNamespace(execution_type="parallel"), ParallelPipeline),
        (SimpleNamespace(condition_variable="ready"), ConditionalPipeline),
        (SimpleNamespace(iterations=2), LoopPipeline),
        (SimpleNamespace(items=[1, 2]), ForEachLoopPipeline),
        (SimpleNamespace(timeout=1), TimeoutPipeline),
        (SimpleNamespace(description="ordinary"), SequentialPipeline),
    ],
)
def test_object_nodes(node, expected):
    assert topology_resolver.resolve_node(node) is expected


# ---------------------------------------------------------------------------
# Priority: parallel > conditional (registered first)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("pipeline_type", "expected"),
    [
        ("parallel", ParallelPipeline),
        ("conditional", ConditionalPipeline),
        ("loop", LoopPipeline),
        ("for_each_loop", ForEachLoopPipeline),
        ("timeout", TimeoutPipeline),
        ("sequential", SequentialPipeline),
        ("composite", CompositePipeline),
    ],
)
def test_explicit_pipeline_type(pipeline_type, expected):
    assert topology_resolver.resolve_node({"pipeline_type": pipeline_type}) is expected


def test_unknown_explicit_type_uses_matcher():
    assert topology_resolver.resolve_node({"pipeline_type": "unknown", "timeout": 1}) is TimeoutPipeline


def test_plain_node_defaults_sequential():
    assert topology_resolver.resolve_node({"description": "do work"}) is SequentialPipeline


# ---------------------------------------------------------------------------
# Custom matchers
# ---------------------------------------------------------------------------

def test_custom_matcher_registration():
    resolver = TopologyResolver(matchers=[(lambda node: node.get("custom") is True, TimeoutPipeline)])
    assert resolver.resolve_node({"custom": True}) is TimeoutPipeline


def test_matcher_priority_is_registration_order():
    resolver = TopologyResolver(matchers=[
        (lambda node: node.get("both") is True, ParallelPipeline),
        (lambda node: node.get("both") is True, ConditionalPipeline),
    ])
    assert resolver.resolve_node({"both": True}) is ParallelPipeline


def test_broken_matcher_falls_back_sequential():
    def broken(_node):
        raise RuntimeError("broken")

    resolver = TopologyResolver(matchers=[(broken, ParallelPipeline)])
    assert resolver.resolve_node({"description": "safe"}) is SequentialPipeline


def test_custom_default_pipeline():
    resolver = TopologyResolver(matchers=[], default=ParallelPipeline)
    assert resolver.resolve_node({"description": "safe"}) is ParallelPipeline


# ---------------------------------------------------------------------------
# Context object with decomposed_tasks attribute
# ---------------------------------------------------------------------------

def test_context_object_is_unwrapped_as_composite():
    ctx = SimpleNamespace(decomposed_tasks=[{"execution_type": "parallel"}])
    assert topology_resolver.resolve(ctx) is CompositePipeline


def test_context_object_empty_gives_sequential():
    ctx = SimpleNamespace(decomposed_tasks=[])
    assert topology_resolver.resolve(ctx) is SequentialPipeline


def test_context_object_is_unwrapped():
    ctx = SimpleNamespace(decomposed_tasks=[{"execution_type": "parallel"}])
    assert topology_resolver.resolve(ctx) is CompositePipeline
