"""Every external MCP tool advertises an object outputSchema and returns
matching structuredContent on non-error calls."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any
from unittest import mock

import pytest
import pytest_mock
from jsonschema.exceptions import ValidationError as JsonSchemaValidationError
from jsonschema.validators import Draft202012Validator, validator_for
from mcp.client import Client
from mcp.types import CallToolResult, TextContent
from mcp_types._v2025_11_25 import OutputSchema as V25OutputSchema
from mcp_types._v2026_07_28 import OutputSchema as V26OutputSchema
from prisma.enums import APIKeyPermission
from referencing import Registry

from backend.api.external.v2.mcp_calls import TOOL_LIMITERS
from backend.api.external.v2.mcp_idempotency import ToolReply
from backend.api.external.v2.mcp_output_schemas import (
    MCP_TOOL_RESPONSE_MODELS,
    expected_response_types,
    output_schema,
    parse_structured_content,
)
from backend.api.external.v2.mcp_server import (
    TenantedAccessToken,
    _success_result,
    create_mcp_server,
)
from backend.copilot.tools import TOOL_REGISTRY
from backend.copilot.tools.execution_utils import NodeFailureSummary
from backend.copilot.tools.external_truncate import fit_external_json
from backend.copilot.tools.get_agent_building_guide import AgentBuildingGuideResponse
from backend.copilot.tools.list_agent_triggers import (
    AgentTriggerInfo,
    AgentTriggerListResponse,
)
from backend.copilot.tools.manage_presets import (
    PresetDeletedResponse,
    PresetListResponse,
    PresetSummary,
    PresetUpdatedResponse,
)
from backend.copilot.tools.manage_schedules import (
    ScheduleDeletedResponse,
    ScheduleListResponse,
    ScheduleSummary,
    ScheduleToggledResponse,
)
from backend.copilot.tools.models import (
    AgentDetails,
    AgentDetailsResponse,
    AgentInfo,
    AgentOutputResponse,
    AgentPreviewResponse,
    AgentSavedResponse,
    AgentsFoundResponse,
    AgentsMovedToFolderResponse,
    CredentialRejection,
    DocPageResponse,
    DocSearchResult,
    DocSearchResultsResponse,
    ErrorResponse,
    ExecutionOptions,
    ExecutionOutputInfo,
    ExecutionStartedResponse,
    FolderAgentSummary,
    FolderCreatedResponse,
    FolderDeletedResponse,
    FolderInfo,
    FolderListResponse,
    FolderMovedResponse,
    FolderTreeInfo,
    FolderUpdatedResponse,
    InputValidationErrorResponse,
    MCPCatalogSetupInfo,
    NoResultsResponse,
    PlatformInfoResponse,
    ScheduleCreatedResponse,
    SetupInfo,
    SetupRequirementsResponse,
    ToolResponseBase,
    UserReadiness,
    ValidationResultResponse,
    answering_external_caller,
)
from backend.copilot.tools.setup_agent_webhook_trigger import (
    TriggerConfigRequiredResponse,
    TriggerSetupResponse,
)
from backend.copilot.tools.share_run import RunShareResponse
from backend.copilot.tools.workspace_files import (
    WorkspaceDeleteResponse,
    WorkspaceFileContentResponse,
    WorkspaceFileInfoData,
    WorkspaceFileListResponse,
    WorkspaceFileMetadataResponse,
    WorkspaceFolderInfoData,
    WorkspaceWriteResponse,
)
from backend.data.graph import BaseGraph, GraphTriggerInfo, Link, Node
from backend.data.model import CredentialsMetaInput
from backend.integrations.providers import ProviderName


def _token(*scopes: APIKeyPermission) -> TenantedAccessToken:
    return TenantedAccessToken(
        token="agpt_test",
        client_id="user-1",
        scopes=[s.value for s in scopes],
        organization_id="org-1",
        team_id="team-1",
    )


def _text(result: CallToolResult) -> str:
    block = result.content[0]
    assert isinstance(block, TextContent)
    return block.text


def _dump_external(response: ToolResponseBase) -> dict[str, Any]:
    with answering_external_caller(True):
        return json.loads(response.model_dump_json(exclude_none=True))


def _validate(tool_name: str, payload: dict[str, Any]) -> None:
    schema = output_schema(tool_name)
    assert schema is not None, f"no output schema for {tool_name}"
    Draft202012Validator(schema, registry=Registry()).validate(payload)


def _exposed_tool_names() -> set[str]:
    return {name for name, tool in TOOL_REGISTRY.items() if tool.allow_external_use[0]}


def _sample_responses() -> dict[type[ToolResponseBase], list[ToolResponseBase]]:
    """Minimal and populated instances of every external non-error response model."""
    now = datetime(2026, 12, 28, 12, 0, tzinfo=UTC)
    folder = FolderInfo(
        id="folder-1",
        name="Ops",
        parent_id=None,
        agent_count=1,
        subfolder_count=1,
        agents=[FolderAgentSummary(id="la-1", name="Digest", description="Daily")],
    )
    folder_tree = FolderTreeInfo(
        id="folder-root",
        name="Root",
        children=[
            FolderTreeInfo(id="folder-child", name="Child", parent_id="folder-root")
        ],
    )
    graph_without_trigger = BaseGraph(
        id="graph-1",
        version=1,
        name="Digest",
        description="Summarizes mail",
        nodes=[Node(id="n-1", block_id="block-1", input_default={"k": "v"})],
        links=[
            Link(
                id="l-1",
                source_id="n-1",
                sink_id="n-2",
                source_name="out",
                sink_name="in",
            )
        ],
    )
    trigger_info_manual = GraphTriggerInfo(
        provider=ProviderName.HTTP,
        config_schema={"type": "object", "properties": {}},
        credentials_input_name=None,
    )
    trigger_info_provider = GraphTriggerInfo(
        provider=ProviderName.GITHUB,
        config_schema={"type": "object", "properties": {"repo": {"type": "string"}}},
        credentials_input_name="github_credentials",
    )
    cred_meta = CredentialsMetaInput(
        id="cred-1",
        provider=ProviderName.GITHUB,
        type="oauth2",
        title="Work GitHub",
    )
    return {
        AgentsFoundResponse: [
            AgentsFoundResponse(
                message="Found 1 workflow.",
                agents=[
                    AgentInfo(
                        id="la-1",
                        name="Digest",
                        description="Daily digest",
                        source="library",
                    )
                ],
                count=1,
                session_id="sess-1",
            ),
            AgentsFoundResponse(
                message="Found 1 workflow with graph.",
                title="Loaded workflow 'Digest'",
                agents=[
                    AgentInfo(
                        id="la-1",
                        name="Digest",
                        description="Daily digest",
                        source="library",
                        in_library=True,
                        creator="alice",
                        graph_id="graph-1",
                        graph_version=2,
                        match_score=0.92,
                        input_schema={"type": "object", "properties": {}},
                        output_schema={"type": "object", "properties": {}},
                        graph=graph_without_trigger,
                        trigger_info=trigger_info_manual,
                    )
                ],
                count=1,
                session_id="sess-1",
            ),
        ],
        NoResultsResponse: [
            NoResultsResponse(
                message="No workflows found.",
                suggestions=["Try another keyword"],
                session_id="sess-1",
            )
        ],
        FolderListResponse: [
            FolderListResponse(message="Found 0 folders.", session_id="sess-1"),
            FolderListResponse(
                message="Found 2 folders.",
                folders=[folder],
                tree=[folder_tree],
                root_agents=[FolderAgentSummary(id="la-2", name="Root flow")],
                count=2,
                session_id="sess-1",
            ),
        ],
        FolderCreatedResponse: [
            FolderCreatedResponse(
                message="Folder created.", folder=folder, session_id="sess-1"
            )
        ],
        FolderUpdatedResponse: [
            FolderUpdatedResponse(
                message="Folder updated.", folder=folder, session_id="sess-1"
            )
        ],
        FolderMovedResponse: [
            FolderMovedResponse(
                message="Folder moved.",
                folder=folder,
                target_parent_id=None,
                session_id="sess-1",
            ),
            FolderMovedResponse(
                message="Folder moved.",
                folder=folder,
                target_parent_id="folder-parent",
                session_id="sess-1",
            ),
        ],
        FolderDeletedResponse: [
            FolderDeletedResponse(
                message="Folder deleted.", folder_id="folder-1", session_id="sess-1"
            )
        ],
        AgentsMovedToFolderResponse: [
            AgentsMovedToFolderResponse(
                message="Moved workflows.",
                agent_ids=["la-1"],
                agent_names=["Digest"],
                folder_id="folder-1",
                count=1,
                session_id="sess-1",
            )
        ],
        AgentTriggerListResponse: [
            AgentTriggerListResponse(
                message="Found 2 triggers.",
                triggers=[
                    AgentTriggerInfo(
                        kind="agent",
                        id="ta-1",
                        name="Poll",
                        graph_id="g-trig",
                        is_scheduled=True,
                        next_scheduled_run=now.isoformat(),
                    ),
                    AgentTriggerInfo(
                        kind="webhook",
                        id="preset-1",
                        name="GitHub hook",
                        is_active=True,
                        webhook_id="wh-1",
                        webhook_url="https://hooks.example/wh-1",
                        provider="github",
                    ),
                ],
                session_id="sess-1",
            )
        ],
        TriggerSetupResponse: [
            TriggerSetupResponse(
                message="Trigger ready.",
                preset_id="preset-1",
                library_agent_id="la-1",
                library_agent_link="/library/agents/la-1",
                name="On push",
                is_active=True,
                provider="generic_webhook",
                manual_setup_required=True,
                webhook_url="https://hooks.example/wh-1",
                session_id="sess-1",
            )
        ],
        TriggerConfigRequiredResponse: [
            TriggerConfigRequiredResponse(
                message="Provide trigger settings.",
                missing_config=["repo"],
                config_schema={"type": "object", "required": ["repo"]},
                missing_inputs=["channel"],
                input_schema={"type": "object", "required": ["channel"]},
                graph_id="graph-1",
                graph_version=1,
                session_id="sess-1",
            )
        ],
        SetupRequirementsResponse: [
            SetupRequirementsResponse(
                message="Connect GitHub.",
                setup_info=SetupInfo(
                    agent_id="graph-1",
                    agent_name="Digest",
                    user_readiness=UserReadiness(
                        has_all_credentials=False,
                        missing_credentials={"github": {"provider": "github"}},
                        ready_to_run=False,
                    ),
                ),
                graph_id="graph-1",
                graph_version=1,
                rejection=CredentialRejection(
                    provider="github",
                    detail="Token expired",
                    status_code=401,
                    credential_id="cred-1",
                ),
                mcp_catalog=MCPCatalogSetupInfo(
                    auth_methods=["oauth2"],
                    icon_id="gh",
                ),
                session_id="sess-1",
            )
        ],
        PresetListResponse: [
            PresetListResponse(
                message="Found 1 preset.",
                presets=[
                    PresetSummary(
                        id="preset-1",
                        name="Daily",
                        graph_id="graph-1",
                        graph_version=1,
                        is_active=True,
                        webhook_id="wh-1",
                        webhook_url="https://hooks.example/wh-1",
                        provider="github",
                    )
                ],
                total_count=1,
                page=1,
                page_size=100,
                session_id="sess-1",
            )
        ],
        PresetUpdatedResponse: [
            PresetUpdatedResponse(
                message="Preset updated.",
                preset_id="preset-1",
                name="Daily",
                is_active=False,
                session_id="sess-1",
            )
        ],
        PresetDeletedResponse: [
            PresetDeletedResponse(
                message="Preset deleted.",
                preset_id="preset-1",
                name="Daily",
                session_id="sess-1",
            )
        ],
        ScheduleListResponse: [
            ScheduleListResponse(
                message="Found 1 schedule.",
                schedules=[
                    ScheduleSummary(
                        schedule_id="sched-1",
                        kind="graph",
                        name="Morning",
                        timezone="UTC",
                        next_run_time=now.isoformat(),
                        cron="0 9 * * *",
                        graph_id="graph-1",
                        graph_version=1,
                    )
                ],
                session_id="sess-1",
            )
        ],
        ScheduleDeletedResponse: [
            ScheduleDeletedResponse(
                message="Schedule deleted.",
                schedule_id="sched-1",
                session_id="sess-1",
            )
        ],
        ScheduleToggledResponse: [
            ScheduleToggledResponse(
                message="Schedule paused.",
                schedule_id="sched-1",
                paused=True,
                changed=True,
                session_id="sess-1",
            )
        ],
        RunShareResponse: [
            RunShareResponse(
                message="Run shared.",
                run_id="run-1",
                shared=True,
                share_url="https://app.example/share/tok",
                session_id="sess-1",
            ),
            RunShareResponse(
                message="Run unshared.",
                run_id="run-1",
                shared=False,
                session_id="sess-1",
            ),
        ],
        AgentOutputResponse: [
            AgentOutputResponse(
                message="No runs yet.",
                agent_name="Digest",
                agent_id="graph-1",
                session_id="sess-1",
            ),
            AgentOutputResponse(
                message="Found outputs.",
                agent_name="Digest",
                agent_id="graph-1",
                library_agent_id="la-1",
                library_agent_link="/library/agents/la-1",
                execution=ExecutionOutputInfo(
                    execution_id="run-1",
                    status="COMPLETED",
                    started_at=now,
                    ended_at=now,
                    outputs={"summary": ["hello"]},
                    inputs_summary={"topic": "mail"},
                    node_executions=[{"node_id": "n-1", "status": "COMPLETED"}],
                    nodes_failed=[
                        NodeFailureSummary(
                            node_id="n-2",
                            block_name="HTTP Request",
                            error=None,
                        ),
                        NodeFailureSummary(
                            node_id="n-3",
                            block_name="HTTP Request",
                            error="timeout",
                        ),
                    ],
                ),
                available_executions=[{"id": "run-1", "status": "COMPLETED"}],
                total_executions=1,
                check_after_seconds=10,
                session_id="sess-1",
            ),
        ],
        WorkspaceFileListResponse: [
            WorkspaceFileListResponse(
                message="Found 1 file.",
                files=[
                    WorkspaceFileInfoData(
                        file_id="f-1",
                        name="notes.txt",
                        path="/notes.txt",
                        mime_type="text/plain",
                        size_bytes=5,
                    )
                ],
                total_count=1,
                folders=[
                    WorkspaceFolderInfoData(
                        folder_id="wf-1", name="docs", parent_id=None, file_count=1
                    )
                ],
                session_id="sess-1",
            )
        ],
        WorkspaceFileContentResponse: [
            WorkspaceFileContentResponse(
                message="Read notes.txt.",
                file_id="f-1",
                name="notes.txt",
                path="/notes.txt",
                mime_type="text/plain",
                content="hello",
                session_id="sess-1",
            ),
            WorkspaceFileContentResponse(
                message="Read bin.dat.",
                file_id="f-2",
                name="bin.dat",
                path="/bin.dat",
                mime_type="application/octet-stream",
                content_base64="aGVsbG8=",
                session_id="sess-1",
            ),
        ],
        WorkspaceFileMetadataResponse: [
            WorkspaceFileMetadataResponse(
                message="File metadata.",
                file_id="f-3",
                name="report.pdf",
                path="/report.pdf",
                mime_type="application/pdf",
                size_bytes=50000,
                download_url="workspace://f-3",
                preview="Report...",
                session_id="sess-1",
            )
        ],
        WorkspaceWriteResponse: [
            WorkspaceWriteResponse(
                message="Wrote notes.txt.",
                file_id="f-1",
                name="notes.txt",
                path="/notes.txt",
                mime_type="text/plain",
                size_bytes=5,
                download_url="workspace://f-1#text/plain",
                source="content",
                content_preview="hello",
                replaced_file_id="f-0",
                is_internal=False,
                session_id="sess-1",
            )
        ],
        WorkspaceDeleteResponse: [
            WorkspaceDeleteResponse(
                message="Deleted notes.txt.",
                file_id="f-1",
                success=True,
                session_id="sess-1",
            )
        ],
        PlatformInfoResponse: [
            PlatformInfoResponse(
                message="You are on the Pro plan.",
                topic="subscription",
                tier="PRO",
                billing_url="/settings/billing",
                session_id="sess-1",
            )
        ],
        DocSearchResultsResponse: [
            DocSearchResultsResponse(
                message="Found 1 doc.",
                results=[
                    DocSearchResult(
                        title="Getting Started",
                        path="platform/getting-started.md",
                        section="Setup",
                        snippet="Install...",
                        score=0.95,
                        doc_url="https://docs.agpt.co/platform/getting-started",
                    )
                ],
                count=1,
                query="setup",
                session_id="sess-1",
            )
        ],
        DocPageResponse: [
            DocPageResponse(
                message="Retrieved doc page.",
                title="Getting Started",
                path="platform/getting-started.md",
                content="# Getting Started",
                doc_url="https://docs.agpt.co/platform/getting-started",
                session_id="sess-1",
            )
        ],
        AgentBuildingGuideResponse: [
            AgentBuildingGuideResponse(
                message="Guide loaded.",
                content="# Building Workflows",
                session_id="sess-1",
            )
        ],
        ValidationResultResponse: [
            ValidationResultResponse(
                message="Valid.",
                valid=True,
                errors=[],
                error_count=0,
                session_id="sess-1",
            )
        ],
        AgentSavedResponse: [
            AgentSavedResponse(
                message="Saved.",
                agent_id="graph-1",
                agent_name="Digest",
                graph_version=1,
                library_agent_id="la-1",
                library_agent_link="/library/agents/la-1",
                agent_page_link="/build?flowID=graph-1",
                session_id="sess-1",
            )
        ],
        AgentPreviewResponse: [
            AgentPreviewResponse(
                message="Preview ready.",
                agent_json={"nodes": [], "links": []},
                agent_name="Digest",
                description="Summarizes mail",
                node_count=1,
                link_count=0,
                session_id="sess-1",
            )
        ],
        ExecutionStartedResponse: [
            ExecutionStartedResponse(
                message="Started.",
                execution_id="run-1",
                graph_id="graph-1",
                graph_name="Digest",
                library_agent_id="la-1",
                library_agent_link="/library/agents/la-1",
                status="QUEUED",
                session_id="sess-1",
            )
        ],
        ScheduleCreatedResponse: [
            ScheduleCreatedResponse(
                message="Scheduled.",
                schedule_id="sched-1",
                next_run_time=now.isoformat(),
                is_recurring=True,
                already_scheduled=False,
                name="Daily",
                cron="0 9 * * *",
                timezone="UTC",
                graph_id="graph-1",
                graph_name="Digest",
                library_agent_id="la-1",
                library_agent_link="/library/agents/la-1",
                session_id="sess-1",
            )
        ],
        AgentDetailsResponse: [
            AgentDetailsResponse(
                message="Provide inputs.",
                agent=AgentDetails(
                    id="graph-1",
                    name="Digest",
                    description="Daily digest",
                    in_library=True,
                    inputs={"type": "object", "properties": {}},
                    credentials=[cred_meta],
                    execution_options=ExecutionOptions(
                        manual=False, scheduled=False, webhook=True
                    ),
                    trigger_info=trigger_info_provider,
                ),
                user_authenticated=True,
                graph_id="graph-1",
                graph_version=1,
                session_id="sess-1",
            )
        ],
        InputValidationErrorResponse: [
            InputValidationErrorResponse(
                message="Unknown input field.",
                unrecognized_fields=["bogus"],
                inputs={"type": "object", "properties": {"topic": {"type": "string"}}},
                graph_id="graph-1",
                graph_version=1,
                session_id="sess-1",
            )
        ],
    }


def test_every_exposed_tool_has_an_output_schema_and_nothing_else_does() -> None:
    exposed = _exposed_tool_names()
    missing = sorted(exposed - set(MCP_TOOL_RESPONSE_MODELS))
    assert not missing, f"Add these MCP tools to MCP_TOOL_RESPONSE_MODELS: {missing}"
    stale = sorted(set(MCP_TOOL_RESPONSE_MODELS) - exposed)
    assert not stale, f"MCP_TOOL_RESPONSE_MODELS lists unexposed tools: {stale}"


def test_every_output_schema_is_a_valid_object_schema_on_both_mcp_eras() -> None:
    for name in sorted(MCP_TOOL_RESPONSE_MODELS):
        schema = output_schema(name)
        assert schema is not None, name
        assert schema["type"] == "object", name
        assert "anyOf" not in schema and "oneOf" not in schema, name
        assert "session_id" not in schema.get("properties", {}), name
        assert "ResponseType" not in schema.get("$defs", {}), name
        assert "type" in schema.get("required", []), name
        assert "message" in schema.get("required", []), name

        validator_for(schema).check_schema(schema)
        V25OutputSchema.model_validate(schema)
        V26OutputSchema.model_validate(schema)


def test_every_tool_response_variant_validates_against_its_output_schema() -> None:
    samples = _sample_responses()
    for tool_name, models in MCP_TOOL_RESPONSE_MODELS.items():
        for model in models:
            assert model in samples, f"Add sample response for {model.__name__}"
            for instance in samples[model]:
                payload = _dump_external(instance)
                assert "session_id" not in payload
                _validate(tool_name, payload)


def test_output_schema_rejects_mismatched_payloads() -> None:
    schema = output_schema("delete_folder")
    assert schema is not None
    validator = Draft202012Validator(schema, registry=Registry())

    with pytest.raises(JsonSchemaValidationError):
        validator.validate({"type": "error", "message": "boom", "folder_id": "f-1"})
    with pytest.raises(JsonSchemaValidationError):
        validator.validate({"type": "folder_deleted", "message": "ok"})
    with pytest.raises(JsonSchemaValidationError):
        validator.validate(
            {"type": "folder_deleted", "message": "ok", "folder_id": 123}
        )


def test_output_schema_and_structured_content_helpers_handle_unknown_and_non_object() -> (
    None
):
    assert output_schema("unknown_mcp_tool") is None
    assert parse_structured_content("plain text") is None
    assert parse_structured_content("[1, 2, 3]") is None
    assert parse_structured_content('"just a string"') is None
    assert parse_structured_content('{"type": "ok"}') == {"type": "ok"}


@pytest.mark.parametrize("mode", ["auto", "legacy"])
async def test_tools_list_advertises_output_schema_on_both_protocol_eras(
    mocker: pytest_mock.MockerFixture, mode: str
) -> None:
    mocker.patch(
        "backend.api.external.v2.mcp_server.get_access_token",
        return_value=_token(*APIKeyPermission),
    )
    async with Client(create_mcp_server(), mode=mode) as client:  # type: ignore[arg-type]
        listed = await client.list_tools()

    wire = listed.model_dump(by_alias=True, mode="json", exclude_none=True)
    by_name = {tool["name"]: tool for tool in wire["tools"]}
    assert set(by_name) == _exposed_tool_names()
    for name, tool in by_name.items():
        assert "outputSchema" in tool, f"{name} missing outputSchema on wire"
        assert tool["outputSchema"]["type"] == "object", name
        assert tool["outputSchema"] == output_schema(name), name


@pytest.fixture
def admitted_mcp(mocker: pytest_mock.MockerFixture) -> None:
    scope_db = mock.MagicMock(
        has_live_resource_access=mock.AsyncMock(return_value=True)
    )
    mocker.patch("backend.copilot.tools.base.credit_db", return_value=scope_db)
    mocker.patch(
        "backend.api.external.v2.mcp_server.get_access_token",
        return_value=_token(*APIKeyPermission),
    )
    mocker.patch(
        "backend.api.external.v2.mcp_server.check_ids_in_tenant",
        new_callable=mock.AsyncMock,
    )
    mocker.patch(
        "backend.api.external.v2.mcp_calls.paywall_reason",
        new_callable=mock.AsyncMock,
        return_value=None,
    )
    for limiter in TOOL_LIMITERS.values():
        mocker.patch.object(limiter, "check", new_callable=mock.AsyncMock)
    mocker.patch(
        "backend.api.external.v2.mcp_calls.get_credit_model",
        new_callable=mock.AsyncMock,
        return_value=mock.Mock(get_credits=mock.AsyncMock(return_value=100)),
    )


@pytest.mark.parametrize(
    ("tool_name", "arguments", "response"),
    [
        (
            "delete_folder",
            {"folder_id": "folder-1"},
            FolderDeletedResponse(
                message="Folder deleted.", folder_id="folder-1", session_id="s-1"
            ),
        ),
        (
            "list_folders",
            {},
            FolderListResponse(
                message="Found 1 folder.",
                folders=[FolderInfo(id="f-1", name="Ops")],
                tree=[
                    FolderTreeInfo(
                        id="f-1",
                        name="Ops",
                        children=[
                            FolderTreeInfo(id="f-2", name="Sub", parent_id="f-1")
                        ],
                    )
                ],
                count=2,
                session_id="s-1",
            ),
        ),
        (
            "find_library_agent",
            {"query": "digest"},
            AgentsFoundResponse(
                message="Found 1 workflow.",
                agents=[
                    AgentInfo(
                        id="la-1",
                        name="Digest",
                        description="Daily",
                        source="library",
                    )
                ],
                count=1,
                session_id="s-1",
            ),
        ),
        (
            "find_library_agent",
            {"query": "missing"},
            NoResultsResponse(
                message="No workflows found.",
                suggestions=["Try another search"],
                session_id="s-1",
            ),
        ),
        (
            "read_workspace_file",
            {"path": "/notes.txt"},
            WorkspaceFileContentResponse(
                message="Read notes.txt.",
                file_id="f-1",
                name="notes.txt",
                path="/notes.txt",
                mime_type="text/plain",
                content="hello",
                session_id="s-1",
            ),
        ),
        (
            "read_workspace_file",
            {"path": "/report.pdf"},
            WorkspaceFileMetadataResponse(
                message="Metadata for report.pdf.",
                file_id="f-2",
                name="report.pdf",
                path="/report.pdf",
                mime_type="application/pdf",
                size_bytes=12345,
                download_url="workspace://f-2",
                session_id="s-1",
            ),
        ),
        (
            "run_agent",
            {"library_agent_id": "la-1"},
            ExecutionStartedResponse(
                message="Started.",
                execution_id="run-1",
                graph_id="g-1",
                graph_name="Digest",
                session_id="s-1",
            ),
        ),
        (
            "run_agent",
            {"library_agent_id": "la-1", "schedule_name": "Daily", "cron": "0 9 * * *"},
            ScheduleCreatedResponse(
                message="Scheduled.",
                schedule_id="sched-1",
                next_run_time="2026-12-29T09:00:00Z",
                is_recurring=True,
                session_id="s-1",
            ),
        ),
        (
            "run_agent",
            {"library_agent_id": "la-1"},
            AgentDetailsResponse(
                message="Inputs required.",
                agent=AgentDetails(id="g-1", name="Digest", description="Daily"),
                user_authenticated=True,
                session_id="s-1",
            ),
        ),
        (
            "run_agent",
            {"library_agent_id": "la-1", "inputs": {"bad": 1}},
            InputValidationErrorResponse(
                message="Unknown input.",
                unrecognized_fields=["bad"],
                inputs={"type": "object", "properties": {}},
                session_id="s-1",
            ),
        ),
        (
            "setup_agent_webhook_trigger",
            {"library_agent_id": "la-1", "name": "Hook"},
            TriggerSetupResponse(
                message="Trigger set up.",
                preset_id="p-1",
                library_agent_id="la-1",
                library_agent_link="/library/agents/la-1",
                name="Hook",
                is_active=True,
                provider="generic_webhook",
                manual_setup_required=True,
                webhook_url="https://hooks.example/wh",
                session_id="s-1",
            ),
        ),
        (
            "setup_agent_webhook_trigger",
            {"library_agent_id": "la-1", "name": "Hook"},
            TriggerConfigRequiredResponse(
                message="Need repo.",
                missing_config=["repo"],
                config_schema={"type": "object", "required": ["repo"]},
                graph_id="g-1",
                graph_version=1,
                session_id="s-1",
            ),
        ),
        (
            "setup_agent_webhook_trigger",
            {"library_agent_id": "la-1", "name": "Hook"},
            SetupRequirementsResponse(
                message="Connect GitHub.",
                setup_info=SetupInfo(agent_id="g-1", agent_name="Digest"),
                session_id="s-1",
            ),
        ),
        (
            "create_agent",
            {"agent_json": {"nodes": [], "links": []}, "save": True},
            AgentSavedResponse(
                message="Saved.",
                agent_id="g-1",
                agent_name="Digest",
                library_agent_id="la-1",
                library_agent_link="/library/agents/la-1",
                agent_page_link="/build?flowID=g-1",
                session_id="s-1",
            ),
        ),
        (
            "create_agent",
            {"agent_json": {"nodes": [], "links": []}, "save": False},
            AgentPreviewResponse(
                message="Preview.",
                agent_json={"nodes": [], "links": []},
                agent_name="Digest",
                description="Daily",
                node_count=1,
                session_id="s-1",
            ),
        ),
    ],
)
async def test_client_calls_return_valid_structured_content_alongside_text(
    mocker: pytest_mock.MockerFixture,
    admitted_mcp: None,
    tool_name: str,
    arguments: dict[str, Any],
    response: ToolResponseBase,
) -> None:
    """In-process MCP Client validates structuredContent against outputSchema."""
    mocker.patch.object(
        type(TOOL_REGISTRY[tool_name]),
        "_execute",
        new_callable=mock.AsyncMock,
        return_value=response,
    )

    async with Client(create_mcp_server()) as client:
        result = await client.call_tool(tool_name, arguments)

    assert not result.is_error
    assert result.structured_content is not None
    assert json.loads(_text(result)) == result.structured_content
    assert "session_id" not in result.structured_content
    _validate(tool_name, result.structured_content)


async def test_error_responses_bypass_output_schema_and_preserve_error_json(
    mocker: pytest_mock.MockerFixture,
    admitted_mcp: None,
) -> None:
    """Tool ErrorResponse, NotInTenant, and scope rejections return isError=True
    with no structuredContent and never crash client schema validation."""
    mocker.patch.object(
        type(TOOL_REGISTRY["delete_folder"]),
        "_execute",
        new_callable=mock.AsyncMock,
        return_value=ErrorResponse(
            message="Folder not found", error="folder_not_found", session_id="s-1"
        ),
    )

    async with Client(create_mcp_server()) as client:
        tool_err = await client.call_tool("delete_folder", {"folder_id": "missing"})

    assert tool_err.is_error
    assert tool_err.structured_content is None
    assert json.loads(_text(tool_err)) == {
        "type": "error",
        "message": "Folder not found",
        "error": "folder_not_found",
    }

    # NotInTenant refusal
    from backend.api.external.v2.mcp_tenancy import check_ids_in_tenant

    mocker.patch(
        "backend.api.external.v2.mcp_server.check_ids_in_tenant",
        new=check_ids_in_tenant,
    )
    library = mocker.patch("backend.api.external.v2.mcp_tenancy.library_db")
    library.return_value.get_folder_scope = mock.AsyncMock(return_value=("org-2", None))

    async with Client(create_mcp_server()) as client:
        tenant_err = await client.call_tool("delete_folder", {"folder_id": "folder-1"})

    assert tenant_err.is_error
    assert tenant_err.structured_content is None
    assert json.loads(_text(tenant_err))["error"] == "folder_not_found"

    # Missing scope refusal
    mocker.patch(
        "backend.api.external.v2.mcp_server.get_access_token",
        return_value=_token(),
    )
    async with Client(create_mcp_server()) as client:
        scope_err = await client.call_tool("delete_folder", {"folder_id": "folder-1"})

    assert scope_err.is_error
    assert scope_err.structured_content is None
    assert "Missing required permission" in _text(scope_err)


async def test_oversized_string_output_stays_valid_json_and_matches_output_schema(
    mocker: pytest_mock.MockerFixture,
    admitted_mcp: None,
) -> None:
    """A 150 KB doc page exceeds StreamToolOutputAvailable's 100 KB cap;
    external truncation keeps the JSON valid so structuredContent still passes
    MCP client outputSchema validation."""
    mocker.patch.object(
        type(TOOL_REGISTRY["get_doc_page"]),
        "_execute",
        new_callable=mock.AsyncMock,
        return_value=DocPageResponse(
            message="Retrieved doc page.",
            title="Huge Guide",
            path="platform/huge.md",
            content='line "quoted"\n' * 12_000,
            session_id="s-1",
        ),
    )

    async with Client(create_mcp_server()) as client:
        result = await client.call_tool("get_doc_page", {"path": "platform/huge.md"})

    assert not result.is_error
    text = _text(result)
    assert len(text) <= 100_000
    assert result.structured_content == json.loads(text)
    assert result.structured_content["type"] == "doc_page"
    assert "omitted" in result.structured_content["content"]


async def test_oversized_list_output_trims_without_breaking_item_schema(
    mocker: pytest_mock.MockerFixture,
    admitted_mcp: None,
) -> None:
    """An oversized list response trims array tails cleanly instead of inserting
    string sentinels that would fail outputSchema validation for object arrays."""
    agents = [
        AgentInfo(
            id=f"la-{i}",
            name=f"Workflow {i}",
            description="Short description",
            source="library",
        )
        for i in range(1500)
    ]
    mocker.patch.object(
        type(TOOL_REGISTRY["find_library_agent"]),
        "_execute",
        new_callable=mock.AsyncMock,
        return_value=AgentsFoundResponse(
            message="Found workflows.",
            agents=agents,
            count=len(agents),
            session_id="s-1",
        ),
    )

    async with Client(create_mcp_server()) as client:
        result = await client.call_tool("find_library_agent", {})

    assert not result.is_error
    text = _text(result)
    assert len(text) <= 100_000
    assert result.structured_content == json.loads(text)
    assert len(result.structured_content["agents"]) < len(agents)
    assert all(isinstance(a, dict) for a in result.structured_content["agents"])
    assert "omitted" in result.structured_content["message"]


async def test_oversized_nested_dict_trims_dict_without_emptying_parent_list(
    mocker: pytest_mock.MockerFixture,
    admitted_mcp: None,
) -> None:
    """An oversized freeform dict inside a 1-element list trims the dict's
    entries instead of emptying the outer list or breaking structuredContent."""
    now = datetime(2026, 12, 28, 12, 0, tzinfo=UTC)
    wide_dict = {f"metric_{i}": i for i in range(6_000)}
    mocker.patch.object(
        type(TOOL_REGISTRY["view_agent_output"]),
        "_execute",
        new_callable=mock.AsyncMock,
        return_value=AgentOutputResponse(
            message="Run completed.",
            agent_name="Digest",
            agent_id="graph-1",
            execution=ExecutionOutputInfo(
                execution_id="exec-1",
                status="COMPLETED",
                started_at=now,
                ended_at=now,
                outputs={"result": [wide_dict]},
                inputs_summary={"batch": {f"k_{i}": i for i in range(4_000)}},
            ),
            session_id="s-1",
        ),
    )

    async with Client(create_mcp_server()) as client:
        result = await client.call_tool("view_agent_output", {"execution_id": "exec-1"})

    assert not result.is_error
    text = _text(result)
    assert len(text) <= 100_000
    assert result.structured_content == json.loads(text)
    _validate("view_agent_output", result.structured_content)
    outputs = result.structured_content["execution"]["outputs"]
    assert len(outputs["result"]) == 1
    assert 0 < len(outputs["result"][0]) < len(wide_dict)
    assert "omitted" in result.structured_content["message"]


async def test_oversized_enum_options_are_never_shortened_into_invalid_values(
    mocker: pytest_mock.MockerFixture,
    admitted_mcp: None,
) -> None:
    """Dropdown enum values stay verbatim when trimming oversized schemas; tail
    options are dropped instead of mutating option strings."""
    options = [f"option-{i:04d}-" + ("x" * 500) for i in range(400)]
    single_option = "only-option-" + ("y" * 200)
    mocker.patch.object(
        type(TOOL_REGISTRY["run_agent"]),
        "_execute",
        new_callable=mock.AsyncMock,
        return_value=AgentDetailsResponse(
            message="Provide required inputs.",
            agent=AgentDetails(
                id="la-1",
                name="Dropdown Workflow",
                description="Needs a choice.",
                inputs={
                    "type": "object",
                    "properties": {
                        "choice": {"type": "string", "enum": options},
                        "fixed": {"type": "string", "enum": [single_option]},
                    },
                },
            ),
            session_id="s-1",
        ),
    )

    async with Client(create_mcp_server()) as client:
        result = await client.call_tool("run_agent", {"library_agent_id": "la-1"})

    assert not result.is_error
    text = _text(result)
    assert len(text) <= 100_000
    assert result.structured_content == json.loads(text)
    _validate("run_agent", result.structured_content)
    props = result.structured_content["agent"]["inputs"]["properties"]
    retained = props["choice"]["enum"]
    assert 0 < len(retained) < len(options)
    assert set(retained).issubset(set(options))
    assert props["fixed"]["enum"] == [single_option]


async def test_oversized_unfittable_response_returns_bounded_error_not_broken_success(
    mocker: pytest_mock.MockerFixture,
    admitted_mcp: None,
) -> None:
    """When a response still cannot fit under the 100 KB cap (e.g. a huge
    protected URL or deeply nested fixed maps), the server returns a bounded
    isError=True reply instead of a non-error reply missing structuredContent."""
    mocker.patch.object(
        type(TOOL_REGISTRY["share_run"]),
        "_execute",
        new_callable=mock.AsyncMock,
        return_value=RunShareResponse(
            message="Shared run.",
            run_id="run-1",
            shared=True,
            share_url="https://platform.agpt.co/share/" + ("a" * 110_000),
            session_id="s-1",
        ),
    )

    async with Client(create_mcp_server()) as client:
        result = await client.call_tool("share_run", {"run_id": "run-1"})

    assert result.is_error
    assert result.structured_content is None
    err = json.loads(_text(result))
    assert err["type"] == "error"
    assert "size" in err["message"].lower()


async def test_protected_urls_preserved_while_freeform_text_shrinks(
    mocker: pytest_mock.MockerFixture,
    admitted_mcp: None,
) -> None:
    """Long freeform message text shrinks while protected URLs stay verbatim."""
    long_url = "https://platform.agpt.co/share/" + ("u" * 180)
    mocker.patch.object(
        type(TOOL_REGISTRY["share_run"]),
        "_execute",
        new_callable=mock.AsyncMock,
        return_value=RunShareResponse(
            message="Shared: " + ("detail " * 20_000),
            run_id="run-1",
            shared=True,
            share_url=long_url,
            session_id="s-1",
        ),
    )

    async with Client(create_mcp_server()) as client:
        result = await client.call_tool("share_run", {"run_id": "run-1"})

    assert not result.is_error
    assert result.structured_content is not None
    assert result.structured_content["share_url"] == long_url
    assert len(_text(result)) <= 100_000


async def test_nested_small_dicts_with_leaf_lists_returns_bounded_error(
    mocker: pytest_mock.MockerFixture,
    admitted_mcp: None,
) -> None:
    """A dict-only nested payload (<=25 keys per dict) with thousands of tiny
    leaf lists just over the 100 KB cap stops in bounded work and returns a
    bounded ErrorResponse instead of looping per leaf list."""
    now = datetime(2026, 12, 28, 12, 0, tzinfo=UTC)
    nested_inputs = {
        f"a{i}": {f"b{j}": {f"c{k}": [k, k + 1] for k in range(20)} for j in range(20)}
        for i in range(20)
    }
    response = AgentOutputResponse(
        message="Run completed.",
        agent_name="Digest",
        agent_id="graph-1",
        execution=ExecutionOutputInfo(
            execution_id="exec-1",
            status="COMPLETED",
            started_at=now,
            ended_at=now,
            outputs={},
            inputs_summary=nested_inputs,
        ),
        session_id="s-1",
    )
    assert len(response.model_dump_json(exclude_none=True)) > 100_000
    mocker.patch.object(
        type(TOOL_REGISTRY["view_agent_output"]),
        "_execute",
        new_callable=mock.AsyncMock,
        return_value=response,
    )

    async with Client(create_mcp_server()) as client:
        result = await client.call_tool("view_agent_output", {"execution_id": "exec-1"})

    assert result.is_error
    assert result.structured_content is None
    err = json.loads(_text(result))
    assert err["type"] == "error"
    assert "size" in err["message"].lower()


async def test_single_oversized_enum_option_returns_error_not_empty_enum(
    mocker: pytest_mock.MockerFixture,
    admitted_mcp: None,
) -> None:
    """A single enum option larger than the cap is never dropped to enum=[]."""
    huge_option = "opt-" + ("z" * 110_000)
    mocker.patch.object(
        type(TOOL_REGISTRY["run_agent"]),
        "_execute",
        new_callable=mock.AsyncMock,
        return_value=AgentDetailsResponse(
            message="Provide required inputs.",
            agent=AgentDetails(
                id="la-1",
                name="Single Option Workflow",
                description="Needs a choice.",
                inputs={
                    "type": "object",
                    "properties": {
                        "choice": {"type": "string", "enum": [huge_option]},
                    },
                },
            ),
            session_id="s-1",
        ),
    )

    async with Client(create_mcp_server()) as client:
        result = await client.call_tool("run_agent", {"library_agent_id": "la-1"})

    assert result.is_error
    assert result.structured_content is None
    assert json.loads(_text(result))["type"] == "error"


async def test_protected_links_and_paths_preserved_while_freeform_text_shrinks(
    mocker: pytest_mock.MockerFixture,
    admitted_mcp: None,
) -> None:
    """Long freeform text shrinks while *_link and path fields stay verbatim."""
    long_link = "https://platform.agpt.co/library/agents/" + ("l" * 160)
    long_page_link = "https://platform.agpt.co/build?flowID=" + ("p" * 160)
    mocker.patch.object(
        type(TOOL_REGISTRY["create_agent"]),
        "_execute",
        new_callable=mock.AsyncMock,
        return_value=AgentSavedResponse(
            message="Saved: " + ("detail " * 20_000),
            agent_id="g-1",
            agent_name="Digest",
            library_agent_id="la-1",
            library_agent_link=long_link,
            agent_page_link=long_page_link,
            session_id="s-1",
        ),
    )

    async with Client(create_mcp_server()) as client:
        result = await client.call_tool(
            "create_agent", {"agent_json": {"nodes": [], "links": []}, "save": True}
        )

    assert not result.is_error
    assert result.structured_content is not None
    assert result.structured_content["library_agent_link"] == long_link
    assert result.structured_content["agent_page_link"] == long_page_link
    assert len(_text(result)) <= 100_000

    long_path = "platform/integrating/" + ("nested/" * 20) + "guide.md"
    mocker.patch.object(
        type(TOOL_REGISTRY["get_doc_page"]),
        "_execute",
        new_callable=mock.AsyncMock,
        return_value=DocPageResponse(
            message="Retrieved doc page.",
            title="Guide",
            path=long_path,
            content="body " * 25_000,
            session_id="s-1",
        ),
    )

    async with Client(create_mcp_server()) as client:
        doc_result = await client.call_tool("get_doc_page", {"path": long_path})

    assert not doc_result.is_error
    assert doc_result.structured_content is not None
    assert doc_result.structured_content["path"] == long_path
    assert len(_text(doc_result)) <= 100_000


def test_fit_external_json_handles_deep_recursion_non_json_and_drift_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    assert fit_external_json("not json", 100) is None
    assert fit_external_json("[1,2,3]", 100) is None

    # Deeply nested JSON triggers RecursionError and returns None cleanly.
    depth = 1_500
    deep_json = ('{"a":' * depth) + "1" + ("}" * depth)
    assert fit_external_json(deep_json, 100) is None

    # Defense-in-depth: _success_result converts non-JSON on a schema tool into isError=True.
    res = _success_result(
        ToolReply(text='{"truncated": "mid-json...', is_error=False),
        tool_name="get_doc_page",
        expected_types=expected_response_types("get_doc_page"),
    )
    assert res.is_error
    assert res.structured_content is None
    assert json.loads(_text(res))["type"] == "error"

    # Drift detection: an unmapped response type logs a warning on the server.
    with caplog.at_level("WARNING"):
        drift_res = _success_result(
            ToolReply(
                text='{"type":"unexpected_variant","message":"hi"}', is_error=False
            ),
            tool_name="get_doc_page",
            expected_types=expected_response_types("get_doc_page"),
        )
    assert not drift_res.is_error
    assert drift_res.structured_content == {
        "type": "unexpected_variant",
        "message": "hi",
    }
    assert any("unexpected_variant" in rec.message for rec in caplog.records)
