"""Keep the MCP tool surface deliberate: every Copilot tool is classified."""

import json
import logging
import re
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock
from urllib.parse import urlparse

import pytest
import pytest_mock
from fastapi import HTTPException
from mcp import MCPError
from mcp.client import Client
from mcp.server.auth.provider import AccessToken
from mcp.server.mcpserver import Context, MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import CallToolResult, ListToolsResult
from mcp.types.jsonrpc import METHOD_NOT_FOUND
from prisma.enums import APIKeyPermission
from starlette.routing import Match

from backend.api.external.v2.mcp_calls import TOOL_LIMITERS, starts_a_paid_run
from backend.api.external.v2.mcp_idempotency import ToolReply
from backend.api.external.v2.mcp_scopes import mcp_scopes
from backend.api.external.v2.mcp_server import (
    EXTERNAL_USE_EXCLUSIONS,
    META_KEY_REQUIRED_SCOPES,
    UNSCOPED_EXTERNAL_TOOLS,
    WELL_KNOWN_PROTECTED_RESOURCE_PATH,
    TenantedAccessToken,
    _ambiguous_credentials,
    _create_tool_handler,
    acts_on_resources,
    create_mcp_server,
    protected_resource_metadata,
)
from backend.api.external.v2.mcp_tenancy import TENANTED_ARGS
from backend.api.external.v2.mcp_tool_hints import MCP_TOOL_HINTS
from backend.api.external.v2.rate_limit import file_upload_limiter
from backend.copilot import usage_activation_fixtures
from backend.copilot.gate import gate_active
from backend.copilot.gate.classifier import Judgement
from backend.copilot.model import ChatSession
from backend.copilot.rate_limit import RateLimitUnavailable, SubscriptionTier
from backend.copilot.tools import TOOL_REGISTRY
from backend.copilot.tools import models as tool_models
from backend.copilot.tools._test_data import setup_test_data
from backend.copilot.tools.base import CARD_HINTS
from backend.copilot.tools.models import (
    AgentOutputResponse,
    ErrorResponse,
    FolderDeletedResponse,
    NoResultsResponse,
)
from backend.data import entitlement
from backend.data.tenancy import BILLING_ONLY_ORG_ROLE
from backend.util.exceptions import GraphValidationError
from backend.util.workspace_test import _make_workspace_file


def _token(*scopes: APIKeyPermission) -> TenantedAccessToken:
    return TenantedAccessToken(
        token="agpt_test",
        client_id="user-1",
        scopes=[s.value for s in scopes],
        organization_id="org-1",
        team_id="team-1",
    )


def _tool_scopes(tool_name: str) -> list[APIKeyPermission]:
    return list(TOOL_REGISTRY[tool_name].allow_external_use[1] or [])


async def _call(tool_name: str, arguments: dict[str, Any]) -> CallToolResult:
    """One `tools/call` from an in-process client, on protocol 2026-07-28."""
    async with Client(create_mcp_server()) as client:
        return await client.call_tool(tool_name, arguments)


async def _list_tools() -> ListToolsResult:
    """One `tools/list` from an in-process client, on protocol 2026-07-28."""
    async with Client(create_mcp_server()) as client:
        return await client.list_tools()


@pytest.fixture
def no_tenancy_lookups(mocker: pytest_mock.MockerFixture) -> mock.AsyncMock:
    """Calls whose ids are all in the caller's organization."""
    return mocker.patch(
        "backend.api.external.v2.mcp_server.check_ids_in_tenant",
        new_callable=mock.AsyncMock,
    )


usage_snapshot = usage_activation_fixtures.usage_snapshot
# Re-exported so pytest finds the session-scoped fixture of a user in the DB.
setup_test_data = setup_test_data


async def test_the_server_carries_every_opted_in_tool_with_its_scopes():
    """Registration goes through MCPServer's own constructor, not its internals.

    Writing into `_tool_manager._tools` worked by accident of mcp 1.26.0's
    layout; this fails the moment the supported path stops carrying the tools.
    """
    server = create_mcp_server()

    exposed = {name for name, t in TOOL_REGISTRY.items() if t.allow_external_use[0]}
    # The base listing: the subclass's own filters by the caller's scopes.
    registered = {t.name: t for t in await MCPServer.list_tools(server)}
    assert set(registered) == exposed

    for name, tool in registered.items():
        expected = [p.value for p in (TOOL_REGISTRY[name].allow_external_use[1] or [])]
        assert (tool.meta or {}).get(META_KEY_REQUIRED_SCOPES) == expected


async def test_the_instructions_name_only_tools_the_server_exposes():
    """A client adds them to every chat, so a tool they name that it can't
    call sends its model looking for one. Every snake_case word in them is
    read as a tool name, so a renamed, removed or misspelled tool fails here."""
    server = create_mcp_server()
    exposed = {t.name for t in await MCPServer.list_tools(server)}
    instructions = server.instructions or ""

    named = set(re.findall(r"\b[a-z][a-z0-9]*(?:_[a-z0-9]+)+\b", instructions))

    assert {"get_agent_building_guide", "run_agent", "view_agent_output"} <= named
    assert named <= exposed, f"named but not exposed: {sorted(named - exposed)}"


async def test_the_advertised_schema_names_required_arguments_and_nothing_extra():
    registered = {t.name: t for t in await MCPServer.list_tools(create_mcp_server())}

    move = registered["move_agents_to_folder"].input_schema
    assert move["additionalProperties"] is False
    assert move["required"] == ["agent_ids"]

    # Presets have no v2 permission, and the sandbox paths no sandbox.
    assert "preset_id" not in registered["run_agent"].input_schema["properties"]
    # A blocking wait holds a request and an event-bus connection; poll instead.
    assert "wait_for_result" not in registered["run_agent"].input_schema["properties"]
    # A dry run runs models on the platform's key the allowance doesn't meter.
    assert "dry_run" not in registered["run_agent"].input_schema["properties"]
    assert "wait_if_running" not in (
        registered["view_agent_output"].input_schema["properties"]
    )
    assert "save_to_path" not in (
        registered["read_workspace_file"].input_schema["properties"]
    )
    assert "source_path" not in (
        registered["write_workspace_file"].input_schema["properties"]
    )


async def test_the_advertised_schema_carries_none_of_the_approval_cards_hints():
    """The card's label and entity hints are for the web app, and `"entity":
    null` is not JSON Schema a client must accept."""
    for tool in await MCPServer.list_tools(create_mcp_server()):
        for name, spec in tool.input_schema["properties"].items():
            assert not CARD_HINTS & set(spec), f"{tool.name}.{name}"


@pytest.mark.parametrize(
    "tool_name, arguments",
    [
        ("create_feature_request", {"title": "Dark mode", "description": "Please"}),
        ("search_feature_requests", {"query": "dark mode"}),
        ("web_search", {"query": "weather"}),
        ("web_fetch", {"url": "https://example.com/"}),
        ("fix_agent_graph", {"agent_json": {"nodes": []}}),
    ],
)
async def test_a_tool_left_off_the_external_surface_is_neither_listed_nor_run(
    mocker: pytest_mock.MockerFixture, tool_name: str, arguments: dict[str, Any]
):
    """Otto keeps these; a client has its own, or another tool does the job."""
    assert not TOOL_REGISTRY[tool_name].allow_external_use[0]
    assert tool_name in EXTERNAL_USE_EXCLUSIONS
    listed = {t.name for t in await MCPServer.list_tools(create_mcp_server())}
    assert tool_name not in listed

    mocker.patch(
        "backend.api.external.v2.mcp_server.get_access_token",
        return_value=_token(*APIKeyPermission),
    )
    run = mocker.patch.object(type(TOOL_REGISTRY[tool_name]), "_execute")

    result = await _call(tool_name, arguments)

    run.assert_not_called()
    assert result.is_error
    assert tool_name in result.content[0].text


async def test_no_client_can_hold_a_change_stream_open():
    """Nothing here publishes tool-list or resource changes, and the SDK's
    default bus is one process's, so a stream opened on one pod would never
    hear another's: `subscriptions/listen` isn't served at all."""
    async with Client(create_mcp_server()) as client:
        with pytest.raises(MCPError) as refused:
            async with client.listen(tools_list_changed=True):
                pass

    assert refused.value.code == METHOD_NOT_FOUND


def test_the_protected_resource_document_answers_where_clients_look():
    """RFC 9728 discovery, at the URL the `WWW-Authenticate` header names.

    The SDK registers its own copy inside the `/mcp` mount, so the derived URL
    — well-known segment first, resource path after — 404s unless the root app
    serves it. This asserts against the real app, not a stand-in.
    """
    from mcp.server.auth.routes import build_resource_metadata_url

    from backend.api.rest_api import app

    metadata = protected_resource_metadata()
    derived = urlparse(str(build_resource_metadata_url(metadata.resource)))
    assert derived.path == WELL_KNOWN_PROTECTED_RESOURCE_PATH

    scope = {"type": "http", "method": "GET", "path": derived.path, "headers": []}
    assert any(
        route.matches(scope)[0] == Match.FULL for route in app.routes
    ), f"nothing on the root app answers {derived.path}"


def test_the_docs_list_every_permission_a_client_asks_for():
    """A client asks for every permission in `mcp_scopes()`, and the consent
    page refuses an app that isn't allowed one. So an app registered from the
    docs stops signing in the day a tool needs a permission they leave out:
    add it to the docs, and to every registered MCP app, before that ships."""
    docs = Path(__file__).parents[6] / "docs/platform/integrating/mcp-server.md"
    listed = re.search(
        r"every permission the server's tools need: ([^.]+)\.",
        docs.read_text(encoding="utf-8"),
    )

    assert listed, "the MCP server docs no longer list the permissions"
    assert sorted(re.split(r", | and ", listed.group(1))) == sorted(
        scope.replace("_", " ").title() for scope in mcp_scopes()
    )


async def test_a_rejected_tool_call_is_an_error_not_a_successful_denial(
    mocker: pytest_mock.MockFixture,
) -> None:
    """Returned text is reported to the client as a call that succeeded."""
    handler = _create_tool_handler(TOOL_REGISTRY["list_folders"], ["READ_GRAPH"])

    mocker.patch(
        "backend.api.external.v2.mcp_server.get_access_token", return_value=None
    )
    with pytest.raises(ToolError, match="Authentication required"):
        await handler(ctx=Context())

    mocker.patch(
        "backend.api.external.v2.mcp_server.get_access_token",
        return_value=_token(APIKeyPermission.READ_RUN),
    )
    with pytest.raises(ToolError, match="READ_GRAPH"):
        await handler(ctx=Context())


async def test_arguments_read_from_the_request_never_override_those_passed_on(
    mocker: pytest_mock.MockFixture,
) -> None:
    """The arguments the client sent only add back what a wrapper dropped:
    where the handler was passed a value too, that value is what runs."""
    mocker.patch(
        "backend.api.external.v2.mcp_server.get_access_token", return_value=_token()
    )
    mocker.patch(
        "backend.api.external.v2.mcp_server.check_ids_in_tenant",
        new_callable=mock.AsyncMock,
    )
    run_tool = mocker.patch(
        "backend.api.external.v2.mcp_server._run_tool",
        new_callable=mock.AsyncMock,
        return_value=ToolReply(text="checked"),
    )
    ctx = mock.Mock()
    ctx.request_context.params = {"arguments": {"agent_json": {"nodes": ["sent"]}}}
    handler = _create_tool_handler(TOOL_REGISTRY["validate_agent_graph"], [])

    await handler(ctx, agent_json={"nodes": ["passed on"]})

    assert run_tool.await_args.args[1] == {"agent_json": {"nodes": ["passed on"]}}


def test_every_tool_is_either_exposed_or_explicitly_excluded():
    exposed = {name for name, t in TOOL_REGISTRY.items() if t.allow_external_use[0]}
    unclassified = set(TOOL_REGISTRY) - exposed - set(EXTERNAL_USE_EXCLUSIONS)
    assert not unclassified, (
        "Tools neither opted in via allow_external_use nor listed in "
        f"EXTERNAL_USE_EXCLUSIONS: {sorted(unclassified)}"
    )


def test_exclusion_list_has_no_stale_or_contradictory_entries():
    unknown = set(EXTERNAL_USE_EXCLUSIONS) - set(TOOL_REGISTRY)
    assert not unknown, f"Excluded tools that no longer exist: {sorted(unknown)}"

    contradictory = [
        name
        for name in EXTERNAL_USE_EXCLUSIONS
        if TOOL_REGISTRY[name].allow_external_use[0]
    ]
    assert (
        not contradictory
    ), f"Tools both opted in and excluded (drop one): {sorted(contradictory)}"


@pytest.mark.asyncio
async def test_tools_list_leaves_out_tools_the_caller_has_no_scope_for(
    mocker: pytest_mock.MockerFixture,
):
    granted = {APIKeyPermission.READ_LIBRARY}
    mocker.patch(
        "backend.api.external.v2.mcp_server.get_access_token",
        return_value=SimpleNamespace(scopes=[p.value for p in granted]),
    )
    exposed = {
        name: set(perms)
        for name, t in TOOL_REGISTRY.items()
        for allowed, perms in [t.allow_external_use]
        if allowed
    }
    result = await _list_tools()

    listed = {t.name for t in result.tools}
    assert listed == {name for name, perms in exposed.items() if perms <= granted}
    assert listed < set(exposed)


async def test_tools_list_states_every_tools_title_and_hints(
    mocker: pytest_mock.MockerFixture,
):
    """Directory reviews read these from tools/list, so each hint goes on the
    wire, `false` included, rather than being left for a client to default."""
    mocker.patch(
        "backend.api.external.v2.mcp_server.get_access_token",
        return_value=SimpleNamespace(scopes=[p.value for p in APIKeyPermission]),
    )
    result = await _list_tools()

    wire = result.model_dump(by_alias=True, mode="json", exclude_none=True)
    listed = {tool["name"]: tool for tool in wire["tools"]}
    assert set(listed) == set(MCP_TOOL_HINTS)
    for name, tool in listed.items():
        hints = MCP_TOOL_HINTS[name]
        assert tool["title"] == hints.title
        assert tool["annotations"] == hints.model_dump(by_alias=True, exclude_none=True)
        assert set(tool["annotations"]) >= {
            "readOnlyHint",
            "destructiveHint",
            "idempotentHint",
            "openWorldHint",
        }


async def test_tools_list_gives_each_tool_the_description_written_for_clients(
    mocker: pytest_mock.MockerFixture,
):
    """A client shows none of Otto's cards, so a description that sends Otto
    to one is rewritten for clients, and tools/list sends that version."""
    mocker.patch(
        "backend.api.external.v2.mcp_server.get_access_token",
        return_value=SimpleNamespace(scopes=[p.value for p in APIKeyPermission]),
    )
    result = await _list_tools()

    listed = {tool.name: tool.description for tool in result.tools}
    assert listed == {name: TOOL_REGISTRY[name].external_description for name in listed}
    assert "card" in TOOL_REGISTRY["setup_agent_webhook_trigger"].description
    assert "card" not in listed["setup_agent_webhook_trigger"]


async def test_no_listed_description_names_a_tool_the_client_lacks(
    mocker: pytest_mock.MockerFixture,
):
    """A description that names a tool the server doesn't list sends the
    client's model after a call that answers "Unknown tool"."""
    mocker.patch(
        "backend.api.external.v2.mcp_server.get_access_token",
        return_value=SimpleNamespace(scopes=[p.value for p in APIKeyPermission]),
    )
    result = await _list_tools()

    listed = {tool.name: tool.description or "" for tool in result.tools}
    missing = sorted(
        f"{name} names {named}"
        for name, description in listed.items()
        for named in re.findall(r"tool:([a-z_]+)", description)
        if named not in listed
    )
    assert not missing, missing


def test_exposed_tools_declare_permissions_as_a_sequence():
    for name, tool in TOOL_REGISTRY.items():
        allowed, perms = tool.allow_external_use
        if allowed:
            assert perms is not None, f"{name} opted in without a permission list"


def test_no_tool_is_exposed_unscoped_without_a_stated_reason():
    """An empty permission list means any key can drive the tool.

    That is right for published docs and public listings and wrong for anything
    that spends platform money or acts through a platform-owned account, so the
    open set is enumerated rather than inferred.
    """
    unscoped = {
        name
        for name, tool in TOOL_REGISTRY.items()
        if tool.allow_external_use[0] and not tool.allow_external_use[1]
    }
    assert unscoped == set(UNSCOPED_EXTERNAL_TOOLS), (
        "unlisted tools exposed with no permission: "
        f"{sorted(unscoped - set(UNSCOPED_EXTERNAL_TOOLS))}; "
        "listed but no longer unscoped: "
        f"{sorted(set(UNSCOPED_EXTERNAL_TOOLS) - unscoped)}"
    )


def test_no_tool_that_spends_platform_money_is_unscoped():
    for name, tool in TOOL_REGISTRY.items():
        allowed, perms = tool.allow_external_use
        if allowed and tool.spends_platform_money:
            assert perms, f"{name} spends platform money but needs no permission"


# The tools on the organization's workflows, runs, library and schedules: a
# role that covers only billing may call none of them, as on REST.
ROLE_CHECKED_TOOLS = {
    "create_agent",
    "customize_agent",
    "edit_agent",
    "find_library_agent",
    "list_agent_triggers",
    "create_folder",
    "list_folders",
    "update_folder",
    "move_folder",
    "delete_folder",
    "move_agents_to_folder",
    "list_presets",
    "update_preset",
    "delete_preset",
    "list_schedules",
    "delete_schedule",
    "pause_schedule",
    "resume_schedule",
    "run_agent",
    "setup_agent_webhook_trigger",
    "view_agent_output",
}


def test_the_tools_on_workflows_runs_library_and_schedules_check_the_role():
    checked = {
        name
        for name, tool in TOOL_REGISTRY.items()
        if tool.allow_external_use[0]
        and acts_on_resources([p.value for p in tool.allow_external_use[1] or []])
    }

    assert checked == ROLE_CHECKED_TOOLS
    # Every tool that names one of the organization's rows is among them.
    assert set(TENANTED_ARGS) <= checked


async def test_a_role_that_covers_only_billing_cannot_call_a_tool_on_workflows(
    mocker: pytest_mock.MockerFixture, no_tenancy_lookups: mock.AsyncMock
):
    mocker.patch(
        "backend.api.external.v2.mcp_server.get_access_token",
        return_value=_token(*_tool_scopes("delete_folder")).model_copy(
            update={"role_refusal": BILLING_ONLY_ORG_ROLE}
        ),
    )
    run = mocker.patch.object(type(TOOL_REGISTRY["delete_folder"]), "_execute")

    result = await _call("delete_folder", {"folder_id": "folder-1"})

    run.assert_not_called()
    assert result.is_error
    assert BILLING_ONLY_ORG_ROLE in result.content[0].text
    no_tenancy_lookups.assert_not_awaited()


async def test_a_role_that_covers_only_billing_keeps_the_other_tools(
    mocker: pytest_mock.MockerFixture, no_tenancy_lookups: mock.AsyncMock
):
    tool = TOOL_REGISTRY["validate_agent_graph"]
    mocker.patch(
        "backend.api.external.v2.mcp_server.get_access_token",
        return_value=_token().model_copy(
            update={"role_refusal": BILLING_ONLY_ORG_ROLE}
        ),
    )
    run = mocker.patch.object(
        type(tool),
        "_execute",
        new_callable=mock.AsyncMock,
        return_value=ErrorResponse(message="stub", session_id=None),
    )

    await _call("validate_agent_graph", {"agent_json": {"nodes": [], "links": []}})

    run.assert_awaited_once()


@pytest.mark.parametrize(
    "token, refusal",
    [
        (None, "Authentication required"),
        # Without a resolved organization the call couldn't be confined to one.
        (
            AccessToken(
                token="agpt_test", client_id="user-1", scopes=["WRITE_LIBRARY"]
            ),
            "Authentication required",
        ),
        (_token(), "Missing required permission"),
    ],
)
async def test_a_call_without_the_right_credentials_reaches_the_client_as_an_error(
    mocker: pytest_mock.MockerFixture, token, refusal: str
):
    mocker.patch(
        "backend.api.external.v2.mcp_server.get_access_token", return_value=token
    )
    run = mocker.patch.object(type(TOOL_REGISTRY["delete_folder"]), "_execute")

    result = await _call("delete_folder", {"folder_id": "folder-1"})

    run.assert_not_called()
    assert result.is_error
    assert refusal in result.content[0].text


async def test_an_account_without_a_plan_cannot_call_a_tool(
    mocker: pytest_mock.MockerFixture,
    no_tenancy_lookups: mock.AsyncMock,
    paywalled_user: str,
):
    # Every call, not only one that spends platform money: the tools are
    # Otto's, and every chat turn needs a plan.
    mocker.patch(
        "backend.api.external.v2.mcp_server.get_access_token",
        return_value=_token(*_tool_scopes("delete_folder")),
    )
    run = mocker.patch.object(type(TOOL_REGISTRY["delete_folder"]), "_execute")

    result = await _call("delete_folder", {"folder_id": "folder-1"})

    run.assert_not_called()
    assert result.is_error
    assert "needs an active subscription" in result.content[0].text


@pytest.mark.parametrize(
    "arguments, unknown",
    [
        # Presets have no v2 permission.
        ({"library_agent_id": "agent-1", "preset_id": "preset-1"}, "preset_id"),
        # A dry run runs models on the platform's key the allowance doesn't meter.
        ({"library_agent_id": "agent-1", "dry_run": True}, "dry_run"),
        # Not in the schema at all; the tool's own input model has the field.
        ({"library_agent_id": "agent-1", "save_as_preset": True}, "save_as_preset"),
        # The marker the approval gate passes to a tool it already approved.
        ({"library_agent_id": "agent-1", "_gate_approved": True}, "_gate_approved"),
    ],
)
async def test_an_argument_the_tool_does_not_advertise_is_refused(
    mocker: pytest_mock.MockerFixture,
    no_tenancy_lookups: mock.AsyncMock,
    arguments: dict,
    unknown: str,
):
    mocker.patch(
        "backend.api.external.v2.mcp_server.get_access_token",
        return_value=_token(*_tool_scopes("run_agent")),
    )
    run = mocker.patch.object(type(TOOL_REGISTRY["run_agent"]), "_execute")

    result = await _call("run_agent", arguments)

    run.assert_not_called()
    assert result.is_error
    assert f"Unknown argument(s): {unknown}" in result.content[0].text


@pytest.mark.parametrize(
    "arguments, missing",
    [
        ({"library_agent_id": "agent-1", "cron": "0 9 * * *"}, "WRITE_SCHEDULE"),
        ({"library_agent_id": "agent-1", "schedule_name": "daily"}, "WRITE_SCHEDULE"),
        ({"username_agent_slug": "someone/agent"}, "WRITE_LIBRARY"),
    ],
)
async def test_a_branch_needs_the_permission_for_what_it_does(
    mocker: pytest_mock.MockerFixture,
    no_tenancy_lookups: mock.AsyncMock,
    arguments: dict,
    missing: str,
):
    mocker.patch(
        "backend.api.external.v2.mcp_server.get_access_token",
        return_value=_token(APIKeyPermission.RUN_AGENT),
    )
    run = mocker.patch.object(type(TOOL_REGISTRY["run_agent"]), "_execute")

    result = await _call("run_agent", arguments)

    run.assert_not_called()
    assert result.is_error
    assert f"Missing required permission(s): {missing}" in result.content[0].text


@pytest.mark.parametrize(
    "tool_name, scopes, missing",
    [
        ("pause_schedule", [APIKeyPermission.WRITE_SCHEDULE], None),
        ("pause_schedule", [APIKeyPermission.READ_SCHEDULE], "WRITE_SCHEDULE"),
        (
            "resume_schedule",
            [APIKeyPermission.WRITE_SCHEDULE, APIKeyPermission.RUN_AGENT],
            None,
        ),
        # A resumed schedule starts runs again, as a new one does.
        ("resume_schedule", [APIKeyPermission.WRITE_SCHEDULE], "RUN_AGENT"),
        ("resume_schedule", [APIKeyPermission.RUN_AGENT], "WRITE_SCHEDULE"),
    ],
)
async def test_pausing_and_resuming_a_schedule_need_the_permissions_for_it(
    mocker: pytest_mock.MockerFixture,
    tool_name: str,
    scopes: list[APIKeyPermission],
    missing: str | None,
):
    mocker.patch(
        "backend.api.external.v2.mcp_server.get_access_token",
        return_value=_token(*scopes),
    )
    run = mocker.patch.object(
        type(TOOL_REGISTRY[tool_name]),
        "_execute",
        new_callable=mock.AsyncMock,
        return_value=ErrorResponse(message="stub", session_id=None),
    )

    result = await _call(tool_name, {"schedule_id": "sched-1"})

    if missing is None:
        run.assert_awaited_once()
    else:
        run.assert_not_called()
        assert result.is_error
        assert f"Missing required permission(s): {missing}" in result.content[0].text


async def test_an_id_in_another_organization_stops_the_call_before_the_tool(
    mocker: pytest_mock.MockerFixture,
):
    mocker.patch(
        "backend.api.external.v2.mcp_server.get_access_token",
        return_value=_token(APIKeyPermission.WRITE_LIBRARY),
    )
    library = mocker.patch("backend.api.external.v2.mcp_tenancy.library_db")
    library.return_value.get_folder = mock.AsyncMock(
        return_value=SimpleNamespace(organization_id="org-2")
    )
    run = mocker.patch.object(type(TOOL_REGISTRY["delete_folder"]), "_execute")

    result = await _call("delete_folder", {"folder_id": "folder-1"})

    run.assert_not_called()
    assert result.is_error
    # The answer to an id that names nothing, worded as the library's own
    # folder lookup words it, so it doesn't reveal the folder exists in
    # another organization.
    assert json.loads(result.content[0].text) == {
        "type": "error",
        "message": "Folder #folder-1 not found",
        "error": "folder_not_found",
    }
    library.return_value.get_folder.assert_awaited_once_with("folder-1", "user-1")


async def test_a_list_longer_than_the_tool_takes_stops_the_call_unread(
    mocker: pytest_mock.MockerFixture,
):
    mocker.patch(
        "backend.api.external.v2.mcp_server.get_access_token",
        return_value=_token(APIKeyPermission.WRITE_LIBRARY),
    )
    library = mocker.patch("backend.api.external.v2.mcp_tenancy.library_db")
    run = mocker.patch.object(type(TOOL_REGISTRY["move_agents_to_folder"]), "_execute")

    result = await _call("move_agents_to_folder", {"agent_ids": ["agent-1"] * 101})

    run.assert_not_called()
    library.assert_not_called()
    assert result.is_error
    assert "agent_ids takes at most 100 ids" in result.content[0].text


@pytest.mark.parametrize(
    "spends", [True, False], ids=["a tool that spends", "a tool that doesn't"]
)
async def test_only_a_tool_that_spends_platform_money_checks_the_allowance(
    mocker: pytest_mock.MockerFixture, spends: bool
):
    """While usage limits can't be read, a tool that spends platform money is
    refused and one that doesn't still runs, so an outage of the limits store
    doesn't refuse every MCP call."""
    # A stand-in tool: the allowance check is the server's, not any one tool's.
    tool_type = type(TOOL_REGISTRY["get_platform_info"])
    mocker.patch.object(
        tool_type,
        "spends_platform_money",
        new_callable=mock.PropertyMock,
        return_value=spends,
    )
    mocker.patch(
        "backend.api.external.v2.mcp_server.get_access_token",
        return_value=_token(*_tool_scopes("get_platform_info")),
    )
    mocker.patch(
        "backend.api.external.v2.mcp_calls.paywall_reason",
        new_callable=mock.AsyncMock,
        return_value=None,
    )
    mocker.patch(
        "backend.api.external.v2.mcp_calls.get_global_rate_limits",
        new_callable=mock.AsyncMock,
        return_value=(1, 1, None),
    )
    mocker.patch(
        "backend.api.external.v2.mcp_calls.check_rate_limit",
        new_callable=mock.AsyncMock,
        side_effect=RateLimitUnavailable("redis down"),
    )
    run = mocker.patch.object(
        tool_type,
        "_execute",
        new_callable=mock.AsyncMock,
        return_value=ErrorResponse(message="stub", session_id=None),
    )

    result = await _call("get_platform_info", {"topic": "subscription"})

    if spends:
        run.assert_not_called()
        assert result.is_error
        assert "Usage limits are unavailable" in result.content[0].text
    else:
        run.assert_awaited_once()


async def test_an_ended_plans_refusal_on_a_tool_call_names_nobody(
    mocker: pytest_mock.MockerFixture, caplog: pytest.LogCaptureFixture
):
    """An MCP tool is no surface of the app's own: an active member is told
    to ask "its owner", whose name isn't read, so no log of the error can
    hold it either."""
    mocker.patch(
        "backend.api.external.v2.mcp_server.get_access_token",
        return_value=_token(*_tool_scopes("get_platform_info")),
    )
    mocker.patch(
        "backend.api.external.v2.mcp_calls.paywall_reason",
        new_callable=mock.AsyncMock,
        return_value="org_plan_ended",
    )
    members = SimpleNamespace(
        query_renewal_role=mock.AsyncMock(return_value="member"),
        query_owner_display_name=mock.AsyncMock(return_value="Dana"),
    )
    mocker.patch.object(entitlement, "org_plan_db", return_value=members)
    # Any tool will do: the plan is checked for every call, before the tool.
    run = mocker.patch.object(type(TOOL_REGISTRY["get_platform_info"]), "_execute")

    with caplog.at_level(logging.DEBUG):
        result = await _call("get_platform_info", {"topic": "subscription"})

    run.assert_not_called()
    assert result.is_error
    assert result.content[0].text.endswith("Ask its owner to renew it.")
    members.query_owner_display_name.assert_not_awaited()
    assert "Dana" not in caplog.text


@pytest.mark.parametrize(
    "args, paid_run",
    [
        ({}, True),
        ({"cron": "0 9 * * *"}, False),
        ({"schedule_name": "Daily"}, False),
        # Read as the tool's own model reads them: a blank cron is no schedule
        # to the tool, which starts a real run.
        ({"cron": "  "}, True),
        ({"schedule_name": " "}, True),
        ({"dry_run": True}, False),
        # Refused by the tool, so nothing starts.
        ({"cron": ["0 9 * * *"]}, True),
    ],
)
def test_a_run_agent_call_is_a_paid_run_as_the_tool_reads_it(
    args: dict[str, Any], paid_run: bool
):
    assert starts_a_paid_run(args) is paid_run


@pytest.mark.parametrize(
    "response, is_error",
    [
        (ErrorResponse(message="Folder not found", session_id=None), True),
        (
            FolderDeletedResponse(
                message="Folder deleted", folder_id="folder-1", session_id=None
            ),
            False,
        ),
    ],
)
async def test_a_refusal_reaches_the_client_as_an_error_and_a_result_does_not(
    mocker: pytest_mock.MockerFixture,
    no_tenancy_lookups: mock.AsyncMock,
    response: ErrorResponse | FolderDeletedResponse,
    is_error: bool,
):
    """A client reads a refusal from the call's status, and either way the text
    is the tool's own JSON object, as the MCP server's docs promise."""
    mocker.patch(
        "backend.api.external.v2.mcp_server.get_access_token",
        return_value=_token(*_tool_scopes("delete_folder")),
    )
    mocker.patch.object(
        type(TOOL_REGISTRY["delete_folder"]),
        "_execute",
        new_callable=mock.AsyncMock,
        return_value=response,
    )

    result = await _call("delete_folder", {"folder_id": "folder-1"})

    assert result.is_error is is_error
    reply = json.loads(result.content[0].text)
    assert (reply["type"], reply["message"]) == (response.type, response.message)


@pytest.mark.parametrize("fails", [False, True], ids=["a result", "a failure"])
async def test_a_result_leaves_out_the_session_made_for_the_call(
    mocker: pytest_mock.MockerFixture, no_tenancy_lookups: mock.AsyncMock, fails: bool
):
    """Each call runs in a session made for it, so its id would change on every
    call and mean nothing to the client."""
    mocker.patch(
        "backend.api.external.v2.mcp_server.get_access_token",
        return_value=_token(*_tool_scopes("delete_folder")),
    )

    async def answer(self, user_id, session, **kwargs):
        if fails:
            raise RuntimeError("the folder store is down")
        return FolderDeletedResponse(
            message="Folder deleted",
            folder_id="folder-1",
            session_id=session.session_id,
        )

    mocker.patch.object(type(TOOL_REGISTRY["delete_folder"]), "_execute", answer)

    result = await _call("delete_folder", {"folder_id": "folder-1"})

    reply = json.loads(result.content[0].text)
    assert reply["type"] == ("error" if fails else "folder_deleted"), reply
    assert "session_id" not in reply


async def test_a_padded_id_reaches_the_tool_as_it_was_checked(
    mocker: pytest_mock.MockerFixture, no_tenancy_lookups: mock.AsyncMock
):
    """The organization check reads an id stripped, so the tool gets it
    stripped too: a padded id would pass the check and then miss."""
    mocker.patch(
        "backend.api.external.v2.mcp_server.get_access_token",
        return_value=_token(*_tool_scopes("list_folders")),
    )
    execute = mocker.patch.object(
        type(TOOL_REGISTRY["list_folders"]),
        "_execute",
        new_callable=mock.AsyncMock,
        return_value=ErrorResponse(message="stub", session_id=None),
    )

    await _call("list_folders", {"parent_id": "  folder-1 "})

    assert no_tenancy_lookups.await_args.args[1]["parent_id"] == "folder-1"
    assert execute.await_args.kwargs["parent_id"] == "folder-1"


@pytest.mark.parametrize(
    ("tool", "args", "blank"),
    [
        (
            "move_folder",
            {"folder_id": "folder-1", "target_parent_id": "   "},
            "target_parent_id",
        ),
        (
            "move_agents_to_folder",
            {"agent_ids": ["agent-1"], "folder_id": "   "},
            "folder_id",
        ),
    ],
)
async def test_a_blank_folder_target_reaches_the_tool_as_sent(
    mocker: pytest_mock.MockerFixture,
    no_tenancy_lookups: mock.AsyncMock,
    tool: str,
    args: dict[str, Any],
    blank: str,
):
    """A blank target names no folder, and the tool looks it up and answers
    not found; stripped to "", it would read as no folder and write one."""
    mocker.patch(
        "backend.api.external.v2.mcp_server.get_access_token",
        return_value=_token(*_tool_scopes(tool)),
    )
    execute = mocker.patch.object(
        type(TOOL_REGISTRY[tool]),
        "_execute",
        new_callable=mock.AsyncMock,
        return_value=ErrorResponse(message="stub", session_id=None),
    )

    await _call(tool, args)

    assert execute.await_args.kwargs[blank] == "   "


async def test_a_client_gets_full_links_to_the_app(
    mocker: pytest_mock.MockerFixture, no_tenancy_lookups: mock.AsyncMock
):
    """A path in the app opens only inside the app, so a client gets the full
    link, in the reply's fields and in its text."""
    mocker.patch.object(tool_models._config, "frontend_base_url", "https://app.example")
    mocker.patch(
        "backend.api.external.v2.mcp_server.get_access_token",
        return_value=_token(*_tool_scopes("view_agent_output")),
    )
    mocker.patch.object(
        type(TOOL_REGISTRY["view_agent_output"]),
        "_execute",
        new_callable=mock.AsyncMock,
        return_value=AgentOutputResponse(
            message="No runs yet. Open it at /library/agents/la-1.",
            agent_name="Digest",
            agent_id="g-1",
            library_agent_link="/library/agents/la-1",
        ),
    )

    result = await _call("view_agent_output", {})

    reply = json.loads(result.content[0].text)
    assert (reply["library_agent_link"], reply["message"]) == (
        "https://app.example/library/agents/la-1",
        "No runs yet. Open it at https://app.example/library/agents/la-1.",
    )


async def test_a_page_inside_the_clients_own_query_reaches_it_as_written(
    mocker: pytest_mock.MockerFixture, no_tenancy_lookups: mock.AsyncMock
):
    """The server hands the call's own strings to the serializer, so a search
    echoed in the reply keeps the client's words, while a page the tool names
    on its own becomes a full link."""
    mocker.patch.object(tool_models._config, "frontend_base_url", "https://app.example")
    mocker.patch(
        "backend.api.external.v2.mcp_server.get_access_token",
        return_value=_token(*_tool_scopes("find_library_agent")),
    )

    async def answer(self, user_id, session, query: str = "", **kwargs):
        return NoResultsResponse(
            message=f"No workflows matching '{query}' found.",
            suggestions=["Check your library at /library"],
            session_id=None,
        )

    mocker.patch.object(type(TOOL_REGISTRY["find_library_agent"]), "_execute", answer)

    result = await _call("find_library_agent", {"query": "search /library"})

    reply = json.loads(result.content[0].text)
    assert reply["message"] == "No workflows matching 'search /library' found."
    assert reply["suggestions"] == ["Check your library at https://app.example/library"]


async def test_a_workspace_path_that_looks_like_a_page_reaches_a_client_as_written(
    mocker: pytest_mock.MockerFixture, no_tenancy_lookups: mock.AsyncMock
):
    """A workspace file tool echoes the client's own paths: a file at /library
    is not the Library page."""
    mocker.patch.object(tool_models._config, "frontend_base_url", "https://app.example")
    mocker.patch(
        "backend.api.external.v2.mcp_server.get_access_token",
        return_value=_token(*_tool_scopes("read_workspace_file")),
    )
    mocker.patch.object(
        type(TOOL_REGISTRY["read_workspace_file"]),
        "_execute",
        new_callable=mock.AsyncMock,
        return_value=ErrorResponse(
            message="File not found at path: /library", session_id=None
        ),
    )

    result = await _call("read_workspace_file", {"path": "/library"})

    reply = json.loads(result.content[0].text)
    assert reply["message"] == "File not found at path: /library"


@pytest.mark.parametrize("team_org", [False, True], ids=["personal org", "team org"])
@pytest.mark.parametrize("billing", [False, True], ids=["billing off", "billing on"])
async def test_platform_info_reaches_a_client_without_ottos_instructions(
    mocker: pytest_mock.MockerFixture,
    no_tenancy_lookups: mock.AsyncMock,
    billing: bool,
    team_org: bool,
):
    """Otto is told what to say about its model providers; a client's model
    would take that as an instruction too, so the client gets the facts alone,
    whether its key's organization is the person's own or a team one."""
    mocker.patch(
        "backend.api.external.v2.mcp_server.get_access_token",
        return_value=_token(*_tool_scopes("get_platform_info")),
    )
    mocker.patch(
        "backend.copilot.tools.platform_info.is_platform_payment_enabled",
        return_value=billing,
    )
    mocker.patch(
        "backend.copilot.tools.platform_info.get_user_tier",
        new_callable=mock.AsyncMock,
        return_value=SubscriptionTier.PRO,
    )
    # Whether the key's organization is a team one, whose plan decides.
    mocker.patch(
        "backend.copilot.tools.platform_info.org_plan_decides",
        new_callable=mock.AsyncMock,
        return_value=team_org,
    )

    result = await _call("get_platform_info", {"topic": "subscription"})

    assert not result.is_error
    reply = json.loads(result.content[0].text)
    assert reply["type"] == "platform_info", reply
    assert ("Pro plan" if billing else "Billing is not enabled") in reply["message"]
    for phrase in ("OpenRouter", "Claude SDK", "only mention", "Never direct"):
        assert phrase.lower() not in reply["message"].lower()


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize(
    "filename",
    ["notes.txt", "build_state.json"],
    ids=["a file", "a name Otto keeps for its own working file"],
)
async def test_a_file_one_mcp_call_saves_is_found_by_name_in_the_next(
    mocker: pytest_mock.MockerFixture,
    no_tenancy_lookups: mock.AsyncMock,
    setup_test_data: dict[str, Any],
    filename: str,
):
    """Each MCP call runs in a session made for it alone, so a path can't
    depend on that session: a name one call saves is the same file to the
    next, as it is to the v2 files API. The client chose the name, so it is
    listed even when Otto uses the same name for a working file."""
    user_id = setup_test_data["user"].id
    mocker.patch(
        "backend.api.external.v2.mcp_server.get_access_token",
        return_value=_token(
            APIKeyPermission.READ_FILES, APIKeyPermission.WRITE_FILES
        ).model_copy(update={"client_id": user_id}),
    )
    mocker.patch.object(
        TOOL_LIMITERS["write_workspace_file"], "check", new_callable=mock.AsyncMock
    )
    path = f"/mcp-{uuid.uuid4().hex[:8]}/{filename}"

    saved = await _call(
        "write_workspace_file",
        {"filename": filename, "path": path, "content": "kept"},
    )
    read = await _call("read_workspace_file", {"path": path})
    listed = await _call("list_workspace_files", {})
    removed = await _call("delete_workspace_file", {"path": path})
    gone = await _call("read_workspace_file", {"path": path})

    assert not saved.is_error, saved.content[0].text
    written = json.loads(saved.content[0].text)
    assert written["path"] == path
    assert not read.is_error, read.content[0].text
    assert json.loads(read.content[0].text)["content"] == "kept"
    files = json.loads(listed.content[0].text)["files"]
    assert written["file_id"] in [f["file_id"] for f in files]
    assert not removed.is_error, removed.content[0].text
    assert gone.is_error, gone.content[0].text


async def test_a_tool_called_over_mcp_runs_without_waiting_for_an_approval(
    mocker: pytest_mock.MockerFixture, no_tenancy_lookups: mock.AsyncMock
):
    """Nobody is watching an MCP call to answer an approval card.

    The session is an automation's, as a scheduled turn's is, so the gate stays
    out of it and the credential's scopes are the authorization, as in REST.
    """
    tool = TOOL_REGISTRY["delete_folder"]
    mocker.patch(
        "backend.api.external.v2.mcp_server.get_access_token",
        return_value=_token(*_tool_scopes("delete_folder")),
    )
    mocker.patch("backend.copilot.gate.get_flag_variant", return_value=True)
    mocker.patch(
        "backend.copilot.gate.supervise",
        return_value=Judgement(allowed=False, reason="Nobody asked for it."),
    )
    open_review = mocker.patch(
        "backend.copilot.gate.review_store.open_review", return_value=True
    )
    run = mocker.patch.object(
        type(tool),
        "_execute",
        new_callable=mock.AsyncMock,
        return_value=ErrorResponse(message="stub", session_id=None),
    )
    # The control: the gate is on for a chat someone watches, so only the
    # session's origin keeps it off the call, not the context the handler sets.
    assert await gate_active("user-1", ChatSession.new("user-1", dry_run=False))

    await _call("delete_folder", {"folder_id": "folder-1"})

    open_review.assert_not_called()
    run.assert_awaited_once()
    session = run.await_args.args[1]
    assert isinstance(session, ChatSession)
    assert session.metadata.origin == "automation"
    assert session.external_caller
    assert session.external_permissions == frozenset(_tool_scopes("delete_folder"))
    assert (session.organization_id, session.team_id) == ("org-1", "team-1")
    no_tenancy_lookups.assert_awaited_once_with(
        "delete_folder", {"folder_id": "folder-1"}, "user-1", "org-1"
    )


async def test_a_key_reads_its_owners_run_output_as_it_does_over_rest(
    mocker: pytest_mock.MockerFixture, no_tenancy_lookups: mock.AsyncMock
):
    """No expert stands behind a key, so its call reaches the whole workspace,
    where a run stores its output: at the root, outside any chat's folder. A
    text file comes back as its text, as REST's download serves its bytes."""
    mocker.patch(
        "backend.api.external.v2.mcp_server.get_access_token",
        return_value=_token(*_tool_scopes("read_workspace_file")),
    )
    mocker.patch(
        "backend.copilot.context.workspace_db",
        return_value=SimpleNamespace(
            get_or_create_workspace=mock.AsyncMock(
                return_value=SimpleNamespace(id="ws-1")
            )
        ),
    )
    run_output = _make_workspace_file(id="file-1", path="/transcript_out.txt")
    mocker.patch(
        "backend.util.workspace.workspace_db",
        return_value=SimpleNamespace(
            get_workspace_file=mock.AsyncMock(return_value=run_output)
        ),
    )
    mocker.patch(
        "backend.util.workspace.get_workspace_storage",
        new_callable=mock.AsyncMock,
        return_value=SimpleNamespace(retrieve=mock.AsyncMock(return_value=b"hello")),
    )

    result = await _call("read_workspace_file", {"file_id": "file-1"})

    reply = json.loads(result.content[0].text)
    assert reply["type"] == "workspace_file_content", reply
    assert reply.get("content") == "hello" and "content_base64" not in reply, reply


async def test_a_missing_credential_comes_back_as_an_error_not_a_setup_card(
    mocker: pytest_mock.MockerFixture, no_tenancy_lookups: mock.AsyncMock
):
    """Nobody can answer a setup card an MCP call puts to the user, so a run
    whose credentials have gone must fail naming what to connect."""
    mocker.patch(
        "backend.api.external.v2.mcp_server.get_access_token",
        return_value=_token(*_tool_scopes("run_agent")),
    )
    mocker.patch.object(
        TOOL_LIMITERS["run_agent"], "check", new_callable=mock.AsyncMock
    )
    mocker.patch(
        "backend.api.external.v2.mcp_calls.get_credit_model",
        new_callable=mock.AsyncMock,
        return_value=mock.Mock(get_credits=mock.AsyncMock(return_value=100)),
    )
    mocker.patch(
        "backend.copilot.tools.run_agent.build_missing_credentials_from_graph",
        return_value={"credentials": {"provider": "firecrawl"}},
    )
    graph = mock.MagicMock(id="graph-1", version=1, input_schema={})
    graph.name = "Daily Scraper"

    async def credentials_gone(self, user_id, session, **kwargs):
        return await self._handle_graph_validation_race(
            error=GraphValidationError(
                message="Graph is invalid",
                node_errors={"node": {"credentials": "These credentials are required"}},
            ),
            graph=graph,
            user_id=user_id,
            session_id=session.session_id,
            action_verb="running",
        )

    mocker.patch.object(type(TOOL_REGISTRY["run_agent"]), "_execute", credentials_gone)

    result = await _call("run_agent", {"library_agent_id": "agent-1"})

    assert result.is_error
    reply = json.loads(result.content[0].text)
    assert reply["type"] == "error"
    assert "firecrawl" in reply["message"]


async def test_a_tool_is_held_to_the_cap_of_the_rest_route_it_mirrors(
    mocker: pytest_mock.MockerFixture, no_tenancy_lookups: mock.AsyncMock
):
    """REST caps runs at 60 a minute; MCP's global 200 must not be a way round."""
    mocker.patch(
        "backend.api.external.v2.mcp_server.get_access_token",
        return_value=_token(*_tool_scopes("run_agent")),
    )
    mocker.patch.object(
        TOOL_LIMITERS["run_agent"],
        "check",
        new_callable=mock.AsyncMock,
        side_effect=HTTPException(status_code=429, detail="Rate limit exceeded"),
    )
    run = mocker.patch.object(type(TOOL_REGISTRY["run_agent"]), "_execute")

    result = await _call("run_agent", {"library_agent_id": "agent-1"})

    run.assert_not_called()
    assert result.is_error
    assert "Rate limit exceeded" in result.content[0].text


async def test_an_argument_that_writes_a_file_is_held_to_the_upload_cap(
    mocker: pytest_mock.MockerFixture, no_tenancy_lookups: mock.AsyncMock
):
    """REST caps uploads at 20 per 5 minutes; writing the file through a tool
    argument must not be a way round it."""
    tool_name = "find_library_agent"
    mocker.patch(
        "backend.api.external.v2.mcp_server.get_access_token",
        return_value=_token(*_tool_scopes(tool_name), APIKeyPermission.WRITE_FILES),
    )
    for limiter in TOOL_LIMITERS.values():
        mocker.patch.object(limiter, "check", new_callable=mock.AsyncMock)
    mocker.patch.object(
        file_upload_limiter,
        "check",
        new_callable=mock.AsyncMock,
        side_effect=HTTPException(status_code=429, detail="Rate limit exceeded"),
    )
    run = mocker.patch.object(type(TOOL_REGISTRY[tool_name]), "_execute")

    result = await _call(tool_name, {"query": "mail", "write_graph_to": "graph.json"})

    run.assert_not_called()
    assert result.is_error
    assert "Rate limit exceeded" in result.content[0].text


async def test_a_call_that_writes_no_file_is_not_charged_an_upload(
    mocker: pytest_mock.MockerFixture, no_tenancy_lookups: mock.AsyncMock
):
    mocker.patch(
        "backend.api.external.v2.mcp_server.get_access_token",
        return_value=_token(*_tool_scopes("find_library_agent")),
    )
    search = mocker.patch.object(
        TOOL_LIMITERS["find_library_agent"], "check", new_callable=mock.AsyncMock
    )
    upload = mocker.patch.object(
        file_upload_limiter, "check", new_callable=mock.AsyncMock
    )
    mocker.patch.object(
        type(TOOL_REGISTRY["find_library_agent"]),
        "_execute",
        new_callable=mock.AsyncMock,
        return_value=ErrorResponse(message="No agents found"),
    )

    await _call("find_library_agent", {"query": "mail"})

    search.assert_awaited_once()
    upload.assert_not_awaited()


async def test_a_run_on_a_zero_balance_is_refused_as_rest_refuses_it(
    mocker: pytest_mock.MockerFixture, no_tenancy_lookups: mock.AsyncMock
):
    mocker.patch(
        "backend.api.external.v2.mcp_server.get_access_token",
        return_value=_token(*_tool_scopes("run_agent")),
    )
    mocker.patch.object(
        TOOL_LIMITERS["run_agent"], "check", new_callable=mock.AsyncMock
    )
    mocker.patch(
        "backend.api.external.v2.mcp_calls.get_credit_model",
        new_callable=mock.AsyncMock,
        return_value=mock.Mock(get_credits=mock.AsyncMock(return_value=0)),
    )
    run = mocker.patch.object(type(TOOL_REGISTRY["run_agent"]), "_execute")

    result = await _call("run_agent", {"library_agent_id": "agent-1"})

    run.assert_not_called()
    assert "Insufficient balance" in result.content[0].text


async def test_a_malformed_graph_is_refused_as_such_not_as_an_internal_error(
    mocker: pytest_mock.MockerFixture, no_tenancy_lookups: mock.AsyncMock
):
    """The schema lets `agent_json` be a string, parsed only inside the tool;
    a node that isn't an object reached the validator, whose crash text came
    back to the client."""
    mocker.patch(
        "backend.api.external.v2.mcp_server.get_access_token",
        return_value=_token(*_tool_scopes("validate_agent_graph")),
    )

    result = await _call(
        "validate_agent_graph", {"agent_json": '{"nodes": [1], "links": []}'}
    )

    text = result.content[0].text
    assert "must be a list of objects" in text
    assert "attribute" not in text


@pytest.mark.parametrize(
    "headers",
    [
        [(b"authorization", b"Bearer agpt_a"), (b"x-api-key", b"agpt_b")],
        [(b"authorization", b"Bearer agpt_a"), (b"authorization", b"Bearer agpt_b")],
    ],
)
def test_a_request_naming_two_credentials_is_refused(headers: list) -> None:
    """The limiter and the MCP SDK would each pick a different one."""
    assert _ambiguous_credentials({"type": "http", "headers": headers})


def test_a_single_bearer_credential_is_accepted() -> None:
    assert not _ambiguous_credentials(
        {"type": "http", "headers": [(b"authorization", b"Bearer agpt_a")]}
    )


async def test_a_tool_that_fails_unexpectedly_returns_no_internal_text(
    mocker: pytest_mock.MockerFixture,
    no_tenancy_lookups: mock.AsyncMock,
    caplog: pytest.LogCaptureFixture,
):
    """The failure is logged here; the client gets a generic error."""
    mocker.patch(
        "backend.api.external.v2.mcp_server.get_access_token",
        return_value=_token(*_tool_scopes("get_agent_building_guide")),
    )
    mocker.patch(
        "backend.api.external.v2.mcp_calls.paywall_reason",
        new_callable=mock.AsyncMock,
        return_value=None,
    )
    mocker.patch(
        "backend.api.external.v2.mcp_server._execute_tool_sync",
        new_callable=mock.AsyncMock,
        side_effect=RuntimeError("relation /srv/internal.sql does not exist"),
    )

    with caplog.at_level(logging.ERROR):
        result = await _call("get_agent_building_guide", {})

    assert result.is_error
    assert "internal.sql" not in result.content[0].text
    assert "internal.sql" in caplog.text
