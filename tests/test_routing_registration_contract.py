from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from aifunckit._internal.engine.plugin_register import PluginRegisterClass
from aifunckit._internal.orchestrator.services.plugin_routing import PluginRoutingService
from aifunckit._internal.schemas.domain_schemas import ActionMetadata
from aifunckit.sdk import BasePlugin, describe


class WorkspacePlugin(BasePlugin):
    plugin_name = "workspace"

    @describe("Lint project", is_acceptable_by_default=True)
    def lint_project(self, project_name: str):
        return project_name

    @describe("Scan projects", is_acceptable_by_default=False)
    def scan_projects(self):
        return []


def test_plugin_registration_preserves_action_name_and_aliases():
    register = PluginRegisterClass()
    plugin = WorkspacePlugin()

    register.register_plugin(plugin)

    metadata = {item.action_name: item for item in register.cached_metadata}
    assert metadata["lint_project"].plugin_name == "workspace"
    assert metadata["lint_project"].is_acceptable_by_default is True
    assert metadata["scan_projects"].is_acceptable_by_default is False

    assert "lint_project" in register.actions
    assert "workspace.lint_project" in register.actions


@pytest.mark.parametrize("task", ["lint_project", "workspace.lint_project"])
@pytest.mark.asyncio
async def test_exact_action_routing_precedes_vector(task):
    lint = ActionMetadata(
        name=lambda: None,
        action_name="lint_project",
        description="Lint project",
        plugin_name="workspace",
        is_acceptable_by_default=True,
    )

    router = PluginRoutingService(routing_model="vector")
    context = MagicMock()
    context.metadata.cached_metadata = [lint]

    router.route_vector = MagicMock(side_effect=AssertionError("vector route must not run"))

    result = await router.route(task, context)

    assert result is lint
    assert result.is_acceptable_by_default is True


@pytest.mark.asyncio
async def test_exact_scan_project_routing_preserves_false_flag():
    scan = ActionMetadata(
        name=lambda: None,
        action_name="scan_projects",
        description="Scan projects",
        plugin_name="workspace",
        is_acceptable_by_default=False,
    )

    router = PluginRoutingService(routing_model="vector")
    context = MagicMock()
    context.metadata.cached_metadata = [scan]

    result = await router.route("workspace.scan_projects", context)

    assert result is scan
    assert result.is_acceptable_by_default is False
