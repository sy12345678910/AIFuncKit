from __future__ import annotations

import asyncio

import pytest

from aifunckit._internal.engine.action_approval import ActionApprovalStrategy
from aifunckit._internal.engine.plugin_register import PluginRegisterClass
from aifunckit._internal.orchestrator.pipelines.node_solver import NodeSolver
from aifunckit._internal.orchestrator.pipelines.timeout import TimeoutPipeline
from aifunckit._internal.schemas.domain_schemas import ActionMetadata, ExecutionPayload
from aifunckit.exceptions.pipeline_exceptions import ActionApprovalRejectedException
from aifunckit.sdk import BasePlugin, describe

@pytest.mark.asyncio
@pytest.mark.parametrize("callback_result", [True, False])
async def test_sync_approval_callback(callback_result):
    strategy = ActionApprovalStrategy(lambda name, args: callback_result)
    assert await strategy.approve("action", {}, False) is callback_result

@pytest.mark.asyncio
@pytest.mark.parametrize("callback_result", [True, False])
async def test_async_approval_callback(callback_result):
    async def callback(action_name, args):
        await asyncio.sleep(0)
        return callback_result

    strategy = ActionApprovalStrategy(callback)
    assert await strategy.approve("send_alert", {"message": "hi"}, False) is callback_result


@pytest.mark.asyncio
async def test_fail_closed_without_callback():
    assert not await ActionApprovalStrategy().approve("delete_file", {}, False)


@pytest.mark.asyncio
async def test_default_true_without_callback():
    assert await ActionApprovalStrategy().approve("send_alert", {}, True)
    

@pytest.mark.parametrize("flag", [True, False])
def test_action_metadata_approval_flag(flag):
    meta = ActionMetadata(name="run", action_name="run", is_acceptable_by_default=flag)
    assert meta.is_acceptable_by_default is flag


@pytest.mark.parametrize("flag", [True, False])
def test_execution_payload_approval_flag(flag):
    payload = ExecutionPayload(method="run", action_name="run", is_acceptable_by_default=flag)
    assert payload.is_acceptable_by_default is flag


def test_standalone_action_decorator_approval_flag():
    register = PluginRegisterClass()

    @register.action("Delete temp", name="delete_temp", is_acceptable_by_default=False)
    def delete_temp():
        return None

    assert register.cached_metadata[0].is_acceptable_by_default is False


class DemoPlugin(BasePlugin):
    @describe("Send alert", is_acceptable_by_default=False)
    def send_alert(self, message: str):
        return message


def test_description_decorator_approval_flag():
    plugin = DemoPlugin()
    meta = plugin.get_methods()[0]
    assert meta.is_acceptable_by_default is False


@pytest.mark.parametrize("node", [
    {"timeout": 1},
    {"timeout_seconds": 2},
    {"task": "send", "timeout": 0.5},
])
def test_node_solver_instance_timeout(node):
    solver = NodeSolver()
    assert solver.is_timeout_node(node)


@pytest.mark.parametrize("node", [
    {"execution_type": "parallel"},
    {"type": "parallel"},
])
def test_node_solver_instance_parallel(node):
    assert NodeSolver().is_parallel_node(node)


@pytest.mark.asyncio
async def test_timeout_pipeline_records_execution_payload(make_context):
    pipeline = TimeoutPipeline()

    async def slow(task, context, plugin_meta=None):
        await asyncio.sleep(0.05)
        return None

    pipeline.step_executer._execute_task_node = slow
    ctx = make_context(decomposed_tasks=[{"task": "slow", "timeout": 0.01}])

    await pipeline.execute(ctx)

    assert len(ctx.execution_results) == 1
    assert isinstance(ctx.execution_results[0], ExecutionPayload)
    assert ctx.execution_results[0].has_result is True
    assert ctx.execution_results[0].result["status"] == "timed_out"


def test_approval_rejection_exception_exists():
    exc = ActionApprovalRejectedException("denied")
    assert "denied" in str(exc)
