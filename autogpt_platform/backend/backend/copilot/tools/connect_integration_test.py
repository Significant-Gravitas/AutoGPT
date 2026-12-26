"""Tests for ConnectIntegrationTool."""

import json
from unittest.mock import AsyncMock, Mock, patch

import pytest

from backend.copilot.context import set_execution_context
from backend.copilot.model import ChatMessage

from ._test_data import make_session
from .connect_integration import ConnectIntegrationTool, requested_scopes
from .models import (
    ErrorResponse,
    NoResultsResponse,
    ResponseType,
    SetupRequirementsResponse,
)

_TEST_USER_ID = "test-user-connect-integration"


class TestConnectIntegrationTool:
    def _make_tool(self) -> ConnectIntegrationTool:
        return ConnectIntegrationTool()

    @pytest.mark.asyncio(loop_scope="session")
    @pytest.mark.parametrize("expert_id", [None, "developer"])
    async def test_isolated_shell_explains_github_before_setup(self, expert_id):
        session = make_session(user_id=_TEST_USER_ID, expert_id=expert_id)
        try:
            set_execution_context(_TEST_USER_ID, session, sandbox=None)
            with patch(
                "backend.copilot.tools.connect_integration.credentials_for_gaps",
                AsyncMock(return_value=[]),
            ) as credentials:
                result = await self._make_tool()._execute(
                    user_id=_TEST_USER_ID,
                    session=session,
                    provider=" GitHub ",
                    for_shell=True,
                )
            # An expected limit of the shell, not a failed call.
            assert isinstance(result, NoResultsResponse)
            assert result.type != ResponseType.ERROR
            assert result.session_id == session.session_id
            assert "network" in result.message
            assert "Local PC" in result.message
            assert "enable a cloud sandbox" in result.message
            assert "E2B_API_KEY" not in result.message
            credentials.assert_not_awaited()
            session.messages.extend(
                [
                    _connect_call('{"provider": "github", "scopes": ["read:org"]}'),
                    _connect_call(
                        '{"provider": "github", "for_shell": true, "scopes": ["workflow"]}',
                        call_id="refused",
                    ),
                    ChatMessage(
                        role="tool",
                        tool_call_id="refused",
                        content=result.model_dump_json(),
                    ),
                ]
            )
            set_execution_context(_TEST_USER_ID, session, sandbox=Mock())
            assert requested_scopes(session)["github"] == {"repo", "read:org"}
        finally:
            set_execution_context(None, None)

    @pytest.mark.asyncio(loop_scope="session")
    @pytest.mark.parametrize(
        ("sandbox", "options"),
        [(None, {}), (Mock(), {"for_shell": True})],
        ids=["standalone-without-shell", "cloud-shell"],
    )
    async def test_github_setup_card(self, sandbox, options):
        session = make_session(user_id=_TEST_USER_ID)
        try:
            set_execution_context(_TEST_USER_ID, session, sandbox=sandbox)
            with patch(
                "backend.copilot.tools.connect_integration.credentials_for_gaps",
                AsyncMock(return_value=[]),
            ):
                result = await self._make_tool()._execute(
                    user_id=_TEST_USER_ID, session=session, provider="github", **options
                )
            assert isinstance(result, SetupRequirementsResponse)
            assert json.loads(result.model_dump_json())["for_shell"] is (
                sandbox is not None
            )
            if sandbox is not None:
                session.messages.extend(
                    [
                        _connect_call('{"provider": "github", "for_shell": true}'),
                        ChatMessage(
                            role="tool",
                            tool_call_id="call-1",
                            content=result.model_dump_json(),
                        ),
                    ]
                )
                assert requested_scopes(session)["github"] == {"repo"}
            assert result.setup_info.agent_id == "connect_github"
        finally:
            set_execution_context(None, None)

    @pytest.mark.asyncio(loop_scope="session")
    async def test_unknown_provider_returns_error(self):
        tool = self._make_tool()
        session = make_session(user_id=_TEST_USER_ID)
        result = await tool._execute(
            user_id=_TEST_USER_ID, session=session, provider="nonexistent"
        )
        assert isinstance(result, ErrorResponse)
        assert result.error == "unknown_provider"
        assert "nonexistent" in result.message
        assert "github" in result.message

    @pytest.mark.asyncio(loop_scope="session")
    async def test_empty_provider_returns_error(self):
        tool = self._make_tool()
        session = make_session(user_id=_TEST_USER_ID)
        result = await tool._execute(
            user_id=_TEST_USER_ID, session=session, provider=""
        )
        assert isinstance(result, ErrorResponse)
        assert result.error == "unknown_provider"

    @pytest.mark.asyncio(loop_scope="session")
    async def test_github_provider_returns_setup_response(self):
        tool = self._make_tool()
        session = make_session(user_id=_TEST_USER_ID)
        result = await tool._execute(
            user_id=_TEST_USER_ID, session=session, provider="github"
        )
        assert isinstance(result, SetupRequirementsResponse)
        assert result.setup_info.agent_name == "GitHub"
        assert result.setup_info.agent_id == "connect_github"

    @pytest.mark.asyncio(loop_scope="session")
    async def test_github_has_missing_credentials_in_readiness(self):
        tool = self._make_tool()
        session = make_session(user_id=_TEST_USER_ID)
        result = await tool._execute(
            user_id=_TEST_USER_ID, session=session, provider="github"
        )
        assert isinstance(result, SetupRequirementsResponse)
        readiness = result.setup_info.user_readiness
        assert readiness.has_all_credentials is False
        assert readiness.ready_to_run is False
        assert "github_credentials" in readiness.missing_credentials

    @pytest.mark.asyncio(loop_scope="session")
    async def test_github_requirements_include_credential_entry(self):
        tool = self._make_tool()
        session = make_session(user_id=_TEST_USER_ID)
        result = await tool._execute(
            user_id=_TEST_USER_ID, session=session, provider="github"
        )
        assert isinstance(result, SetupRequirementsResponse)
        creds = result.setup_info.requirements["credentials"]
        assert len(creds) == 1
        assert creds[0]["provider"] == "github"
        assert creds[0]["id"] == "github_credentials"

    @pytest.mark.asyncio(loop_scope="session")
    async def test_reason_appears_in_message(self):
        tool = self._make_tool()
        session = make_session(user_id=_TEST_USER_ID)
        reason = "Needed to create a pull request."
        result = await tool._execute(
            user_id=_TEST_USER_ID, session=session, provider="github", reason=reason
        )
        assert isinstance(result, SetupRequirementsResponse)
        assert reason in result.message

    @pytest.mark.asyncio(loop_scope="session")
    async def test_session_id_propagated(self):
        tool = self._make_tool()
        session = make_session(user_id=_TEST_USER_ID)
        result = await tool._execute(
            user_id=_TEST_USER_ID, session=session, provider="github"
        )
        assert isinstance(result, SetupRequirementsResponse)
        assert result.session_id == session.session_id

    @pytest.mark.asyncio(loop_scope="session")
    async def test_provider_case_insensitive(self):
        """Provider slug is normalised to lowercase before lookup."""
        tool = self._make_tool()
        session = make_session(user_id=_TEST_USER_ID)
        result = await tool._execute(
            user_id=_TEST_USER_ID, session=session, provider="GitHub"
        )
        assert isinstance(result, SetupRequirementsResponse)

    def test_tool_name(self):
        assert ConnectIntegrationTool().name == "connect_integration"

    def test_requires_auth(self):
        assert ConnectIntegrationTool().requires_auth is True

    @pytest.mark.asyncio(loop_scope="session")
    async def test_unauthenticated_user_gets_need_login_response(self):
        """execute() with user_id=None must return NeedLoginResponse, not the setup card.

        This verifies that the requires_auth guard in BaseTool.execute() fires
        before _execute() is called, so unauthenticated callers cannot probe
        which integrations are configured.
        """
        import json

        tool = self._make_tool()
        # Session still needs a user_id string; the None is passed to execute()
        # to simulate an unauthenticated call.
        session = make_session(user_id=_TEST_USER_ID)
        result = await tool.execute(
            user_id=None,
            session=session,
            tool_call_id="test-call-id",
            provider="github",
        )
        raw = result.output
        output = json.loads(raw) if isinstance(raw, str) else raw
        assert output.get("type") == "need_login"
        assert result.success is False


def _connect_call(
    arguments: str, name: str = "connect_integration", *, call_id: str = "call-1"
) -> ChatMessage:
    return ChatMessage(
        role="assistant",
        content="",
        tool_calls=[
            {
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": arguments},
            }
        ],
    )


class TestRequestedScopes:
    @pytest.mark.parametrize(
        ("tool", "shell", "result", "expected"),
        [
            ("tool:connect_integration", True, "setup_requirements", "workflow"),
            (" TOOL:Connect_Integration ", True, "setup_requirements", "workflow"),
            ("tool:connect_integration", False, "setup_requirements", "read:org"),
            ("tool:connect_integration", False, "description", "read:org"),
            ("tool:connect_integration", True, "error", "read:org"),
            ("tool:other", True, "setup_requirements", "read:org"),
        ],
    )
    def test_baseline_shell_setup_uses_the_dispatched_card(
        self, tool, shell, result, expected
    ):
        session = make_session("user-1", guide_read=False, library_check=False)
        session.messages.extend(
            [
                _connect_call('{"provider":"github","scopes":["read:org"]}'),
                _connect_call(
                    json.dumps(
                        {
                            "id": tool,
                            "input": {
                                "provider": "github",
                                **({"for_shell": True} if shell else {}),
                                "scopes": ["workflow"],
                            },
                        }
                    ),
                    name="run_capability",
                    call_id="shell",
                ),
                ChatMessage(
                    role="tool",
                    tool_call_id="shell",
                    content=json.dumps({"type": result}),
                ),
            ]
        )
        assert requested_scopes(session)["github"] == {"repo", expected}

    def test_no_connect_call_asks_for_nothing(self):
        session = make_session("user-1", guide_read=False, library_check=False)
        assert requested_scopes(session) == {}
        assert requested_scopes(None) == {}

    @pytest.mark.parametrize(
        "name", ["connect_integration", "mcp__copilot__connect_integration"]
    )
    def test_saved_legacy_card_survives_new_standalone_setup(self, name):
        session = make_session("user-1", guide_read=False, library_check=False)
        session.messages.extend(
            [
                _connect_call(
                    '{"provider":"github","scopes":["workflow"]}',
                    name=name,
                    call_id="old",
                ),
                ChatMessage(
                    role="tool",
                    tool_call_id="old",
                    content='{"type":"setup_requirements"}',
                ),
                _connect_call(
                    '{"provider":"github","scopes":["read:org"]}',
                    name=name,
                    call_id="new",
                ),
                ChatMessage(
                    role="tool",
                    tool_call_id="new",
                    content='{"type":"setup_requirements","for_shell":false}',
                ),
            ]
        )
        assert requested_scopes(session)["github"] == {"repo", "workflow"}
        session.messages = session.messages[-2:]
        assert requested_scopes(session) == {}

    def test_sdk_standalone_card_preserves_prior_shell_scopes(self):
        session = make_session("user-1", guide_read=False, library_check=False)
        for call_id, options in [
            ("shell", {"for_shell": True, "scopes": ["workflow"]}),
            ("account", {"scopes": ["read:org"]}),
        ]:
            session.messages.extend(
                [
                    _connect_call(
                        json.dumps({"provider": "github", **options}), call_id=call_id
                    ),
                    ChatMessage(
                        role="tool",
                        tool_call_id=call_id,
                        content='{"type":"setup_requirements"}',
                    ),
                ]
            )
        assert requested_scopes(session)["github"] == {"repo", "workflow"}

    def test_scopes_include_the_provider_defaults(self):
        # The card is built from defaults + requested, so the sandbox must be too.
        session = make_session("user-1", guide_read=False, library_check=False)
        session.messages.append(
            _connect_call('{"provider": "github", "scopes": ["read:org"]}')
        )
        assert requested_scopes(session) == {"github": frozenset({"repo", "read:org"})}

    def test_latest_card_wins(self):
        session = make_session("user-1", guide_read=False, library_check=False)
        session.messages.append(
            _connect_call('{"provider": "github", "scopes": ["workflow"]}')
        )
        session.messages.append(
            _connect_call('{"provider": "GitHub", "scopes": ["read:org"]}')
        )
        assert requested_scopes(session) == {"github": frozenset({"repo", "read:org"})}

    def test_sdk_prefixed_tool_name_counts(self):
        session = make_session("user-1", guide_read=False, library_check=False)
        session.messages.append(
            _connect_call(
                '{"provider": "github", "scopes": ["read:org"]}',
                name="mcp__copilot__connect_integration",
            )
        )
        assert requested_scopes(session)["github"] == {"repo", "read:org"}

    def test_unreadable_arguments_are_skipped(self):
        session = make_session("user-1", guide_read=False, library_check=False)
        session.messages.append(
            _connect_call('{"provider": "github", "scopes": ["read:org"]}')
        )
        session.messages.append(_connect_call("{not json"))
        assert requested_scopes(session) == {"github": frozenset({"repo", "read:org"})}

    def test_flat_tool_call_shape_counts(self):
        # Some transcripts keep name and arguments at the top level.
        session = make_session("user-1", guide_read=False, library_check=False)
        session.messages.append(
            ChatMessage(
                role="assistant",
                content="",
                tool_calls=[
                    {
                        "id": "call-1",
                        "name": "connect_integration",
                        "arguments": {"provider": "github", "scopes": ["read:org"]},
                    }
                ],
            )
        )
        assert requested_scopes(session) == {"github": frozenset({"repo", "read:org"})}
