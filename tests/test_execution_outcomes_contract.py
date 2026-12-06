from __future__ import annotations

import numpy as np
import pytest

from aifunckit._internal.engine.action_approval import ActionApprovalStrategy
from aifunckit._internal.engine.runtime_manager import RuntimeManager
from aifunckit._internal.orchestrator.pipelines.step_executer import StepExecuter
from aifunckit._internal.schemas.domain_schemas import ExecutionPayload


@pytest.mark.asyncio
async def test_default_allowed_action_does_not_call_callback(make_context):
    async def callback(_name, _args):
        raise AssertionError("callback must not run")

    step = StepExecuter(approval_strategy=ActionApprovalStrategy(callback))
    context = make_context(decomposed_tasks=["allowed_action"])

    async def process(*args, **kwargs):
        return ExecutionPayload(method=lambda: "ok", action_name="allowed_action", args={}, is_acceptable_by_default=True), {}, np.zeros(4, dtype=np.float32)

    async def persist(*args, **kwargs):
        return None

    step.process_task = process
    step.persist_extraction = persist

    result = await step._execute_task_node("allowed_action", context)

    assert result is not None
    assert result.has_result is True


@pytest.mark.asyncio
async def test_restricted_action_returns_rejected_outcome(make_context):
    step = StepExecuter(approval_strategy=ActionApprovalStrategy(lambda name, args: False))
    context = make_context(decomposed_tasks=["restricted_action"])

    async def process(*args, **kwargs):
        return ExecutionPayload(method=lambda: "should not execute", action_name="restricted_action", args={}, is_acceptable_by_default=False), {}, np.zeros(4, dtype=np.float32)

    step.process_task = process

    result = await step._execute_task_node("restricted_action", context)

    assert result is not None
    assert result.method is None
    assert result.result["status"] == "rejected"


@pytest.mark.asyncio
async def test_runtime_manager_returns_all_pipeline_outcomes():
    class Breaker:
        def check_status(self):
            return None

    class Register:
        def get_current_global_context(self):
            return {}

    class Pipeline:
        async def run_pipeline(self, _prompt, _context):
            return [
                ExecutionPayload(method=None, action_name="rejected_one", has_result=True, result={"status": "rejected"}),
                ExecutionPayload(method=lambda: None, action_name="allowed_one", has_result=True, result="ok"),
            ]

    runtime = object.__new__(RuntimeManager)
    runtime.orchestrator = Pipeline()
    runtime.orchestrator.breaker_circus = Breaker()
    runtime.plugin_register = Register()

    results = await runtime.run_engine("test")

    assert len(results) == 2
