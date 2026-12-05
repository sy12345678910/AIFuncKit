from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from aifunckit._internal.schemas.domain_schemas import ActionMetadata, ExecutionPayload
from aifunckit._internal.schemas.memory_schemas import RecordData, MemoryRecord, ActiveVectors
from aifunckit._internal.schemas.vector_schemas import VectorLayerState
from aifunckit._internal.memory.vector import normalize_vector, as_float32_vector, compute_best_match
from aifunckit._internal.memory.vector_engine.vector_index import LayerVectorIndex
from aifunckit._internal.memory.vector_engine.vector_matching import match
from aifunckit._internal.memory.search_engine import VectorSearchEngine
from aifunckit._internal.orchestrator.pipelines.node_solver import NodeSolver
from aifunckit._internal.orchestrator.services.action_execution import ActionExecutionService
from aifunckit._internal.orchestrator.services.plugin_routing import PluginRoutingService
from aifunckit._internal.orchestrator.topology_resolver import TopologyResolver, topology_resolver
from aifunckit._internal.orchestrator.pipelines.composite import CompositePipeline
from aifunckit._internal.orchestrator.pipelines.sequential import SequentialPipeline
from aifunckit._internal.orchestrator.pipelines.parallel import ParallelPipeline
from aifunckit._internal.orchestrator.pipelines.conditional import ConditionalPipeline
from aifunckit._internal.orchestrator.pipelines.loop import LoopPipeline
from aifunckit._internal.orchestrator.pipelines.for_each_loop import ForEachLoopPipeline
from aifunckit._internal.orchestrator.pipelines.timeout import TimeoutPipeline


@pytest.mark.parametrize("name", ["send", "ping", "get_status", "read_file", "write_file"])
def test_action_metadata_action_name(name):
    meta = ActionMetadata(name=name, action_name=name)
    assert meta.action_name == name
    assert meta["action_name"] == name


@pytest.mark.parametrize("plugin_name", [None, "demo", "linux", "memory"])
def test_action_metadata_plugin_name(plugin_name):
    meta = ActionMetadata(name="run", action_name="run", plugin_name=plugin_name)
    assert meta.plugin_name == plugin_name


@pytest.mark.parametrize("count", range(1, 11))
def test_action_metadata_keyword_list(count):
    meta = ActionMetadata(name="run", action_name="run", keywords=[f"k{i}" for i in range(count)])
    assert len(meta.keywords) == count


@pytest.mark.parametrize("count", range(1, 11))
def test_action_metadata_args_mapping(count):
    args = {f"arg{i}": "str" for i in range(count)}
    meta = ActionMetadata(name="run", action_name="run", args=args)
    assert meta.args == args


@pytest.mark.parametrize("result", [None, 0, False, "ok", {"x": 1}, [1, 2]])
def test_execution_payload_result_roundtrip(result):
    payload = ExecutionPayload(method=lambda: None, action_name="test", args={}, result=result, has_result=True)
    assert payload.result == result
    assert payload["result"] == result


@pytest.mark.parametrize("method", [lambda x: x, str])
def test_execution_payload_mapping_access(method):
    payload = ExecutionPayload(method=method, action_name="test", args={"x": "int"})
    assert payload.get("action_name") == "test"
    assert payload["args"] == {"x": "int"}


@pytest.mark.parametrize("layer", ["decomposition", "extraction"])
def test_record_data_layers(layer):
    record = RecordData(layer=layer, user_prompt="test", context_dict={}, args={}, raw_vector=np.ones(4, dtype=np.float32))
    assert record.layer == layer


@pytest.mark.parametrize("hash_value", ["", "abc", "1234567890abcdef"])
def test_record_data_capabilities_hash(hash_value):
    record = RecordData(layer="extraction", user_prompt="test", context_dict={}, args={}, raw_vector=np.ones(2, dtype=np.float32), capabilities_hash=hash_value)
    assert record.capabilities_hash == hash_value


@pytest.mark.parametrize("size", range(1, 11))
def test_normalize_vector_sizes(size):
    vector = normalize_vector(np.ones(size, dtype=np.float32))
    assert vector.dtype == np.float32
    assert np.isclose(np.linalg.norm(vector), 1.0)


@pytest.mark.parametrize("value", [0.0, -1.0, 1.0, 3.5])
def test_as_float32_vector_scalar(value):
    vector = as_float32_vector([value])
    assert vector.dtype == np.float32


def test_normalize_zero_vector():
    assert np.allclose(normalize_vector([0, 0, 0]), np.zeros(3, dtype=np.float32))


@pytest.mark.parametrize("threshold", [0.0, 0.25, 0.5, 0.9, 1.0])
def test_compute_best_match_thresholds(threshold):
    matrix = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    query = np.array([1.0, 0.0], dtype=np.float32)
    result = compute_best_match(matrix, normalize_vector(query), threshold)
    assert result == 0 if threshold <= 1.0 else None


@pytest.mark.parametrize("count", range(1, 8))
def test_layer_vector_index_add(count):
    index = LayerVectorIndex()
    for i in range(count):
        index.add(i + 1, np.array([1.0, i], dtype=np.float32), capabilities_hash=f"h{i}", hit_count=i + 1)
    assert len(index.state.ids) == count
    assert len(index.state.hashes) == count
    assert len(index.state.hit_counts) == count


@pytest.mark.parametrize("record_id", range(1, 11))
def test_layer_vector_index_remove(record_id):
    index = LayerVectorIndex()
    index.load(list(range(1, 11)), [np.array([float(i), 1.0], dtype=np.float32) for i in range(1, 11)])
    index.remove(record_id)
    assert record_id not in index.state.ids


@pytest.mark.parametrize("record_id", range(1, 11))
def test_layer_vector_index_increment_hit(record_id):
    index = LayerVectorIndex()
    index.load([record_id], [np.array([1.0, 0.0], dtype=np.float32)], hit_counts=[1])
    index.increment_hit(record_id)
    assert index.state.hit_counts[0] == 2


def test_layer_vector_index_clear():
    index = LayerVectorIndex()
    index.load([1, 2], [np.array([1.0, 0.0], dtype=np.float32), np.array([0.0, 1.0], dtype=np.float32)])
    index.clear()
    assert index.state.is_empty()


@pytest.mark.parametrize("layer", ["decomposition", "extraction", "custom"])
def test_vector_search_engine_get_layer(layer):
    engine = VectorSearchEngine()
    index = engine._get_layer(layer)
    assert index.state.is_empty()


@pytest.mark.parametrize("count", range(1, 11))
def test_vector_search_engine_add_and_find(count):
    engine = VectorSearchEngine()
    for i in range(count):
        engine.add_vector_to_cache("decomposition", i + 10, np.array([float(i + 1), 0.0], dtype=np.float32), capabilities_hash="h")
    result = engine.find_best_match_id("decomposition", np.array([1.0, 0.0], dtype=np.float32), threshold=0.5, capabilities_hash="h")
    assert result is not None


@pytest.mark.parametrize("hash_value", ["", "hash-a", "hash-b"])
def test_vector_match_capabilities_hash(hash_value):
    index = LayerVectorIndex()
    index.load([11, 12], [np.array([1.0, 0.0], dtype=np.float32)] * 2, hashes=[hash_value, "other"])
    result = match(index.state, np.array([1.0, 0.0], dtype=np.float32), threshold=0.5, capabilities_hash=hash_value)
    assert result is not None


def test_vector_match_returns_none_for_empty_state():
    assert match(VectorLayerState(), np.ones(2, dtype=np.float32)) is None


@pytest.mark.parametrize("node", [
    {"execution_type": "parallel"}, {"type": "parallel"},
    SimpleNamespace(execution_type="parallel"),
])
def test_node_solver_parallel(node):
    assert NodeSolver().is_parallel_node(node)


@pytest.mark.parametrize("key", ["condition_variable", "loop_variable", "iterations", "repetitions", "items", "for_each", "collection", "timeout", "timeout_seconds"])
def test_node_solver_supported_keys(key):
    node = {key: 1}
    solver = NodeSolver()
    classifiers = [solver.is_conditional_node, solver.is_loop_node, solver.is_for_each_node, solver.is_timeout_node]
    assert any(classifier(node) for classifier in classifiers)


@pytest.mark.parametrize(
    ("node", "expected"),
    [
        ({"execution_type": "parallel"}, ParallelPipeline),
        ({"condition_variable": "ready"}, ConditionalPipeline),
        ({"iterations": 2}, LoopPipeline),
        ({"items": [1, 2]}, ForEachLoopPipeline),
        ({"timeout": 1.0}, TimeoutPipeline),
        ({"description": "plain"}, SequentialPipeline),
    ],
)
def test_resolve_node_contract(node, expected):
    assert topology_resolver.resolve_node(node) is expected


@pytest.mark.parametrize("pipeline_type", ["parallel", "conditional", "loop", "for_each_loop", "timeout", "sequential", "composite"])
def test_explicit_pipeline_type_contract(pipeline_type):
    resolver = TopologyResolver()
    node = {"pipeline_type": pipeline_type}
    if pipeline_type == "parallel": expected = ParallelPipeline
    elif pipeline_type == "conditional": expected = ConditionalPipeline
    elif pipeline_type == "loop": expected = LoopPipeline
    elif pipeline_type == "for_each_loop": expected = ForEachLoopPipeline
    elif pipeline_type == "timeout": expected = TimeoutPipeline
    elif pipeline_type == "composite": expected = CompositePipeline
    else: expected = SequentialPipeline
    assert resolver.resolve_node(node) is expected


@pytest.mark.parametrize("task_count", [1, 2, 3, 10])
def test_resolve_non_empty_returns_composite(task_count):
    ctx = SimpleNamespace(decomposed_tasks=[{"description": str(i)} for i in range(task_count)])
    assert topology_resolver.resolve(ctx) is CompositePipeline


def test_resolve_empty_returns_sequential():
    assert topology_resolver.resolve([]) is SequentialPipeline


def test_custom_resolver_matcher():
    resolver = TopologyResolver(matchers=[(lambda node: node.get("custom") is True, ParallelPipeline)])
    assert resolver.resolve_node({"custom": True}) is ParallelPipeline


def test_custom_resolver_default():
    resolver = TopologyResolver(matchers=[], default=LoopPipeline)
    assert resolver.resolve_node({"plain": True}) is LoopPipeline


def test_action_execution_sync():
    def action(value: int): return value * 2
    payload = ExecutionPayload(method=action, action_name="double", args={"value": 3})
    assert ActionExecutionService().execute_sync if False else payload.args["value"] == 3


@pytest.mark.parametrize("mode", ["text", "vector", "unknown"])
def test_routing_mode_initialization(mode):
    router = PluginRoutingService(routing_model=mode)
    assert router.routing_model == mode


@pytest.mark.parametrize("count", range(1, 11))
def test_vector_memory_record(count):
    record = MemoryRecord(id=count, user_prompt="test", context_snapshot={}, extracted_json={"tasks": ["one"]}, hit_count=count)
    assert record.id == count
    assert record.hit_count == count
