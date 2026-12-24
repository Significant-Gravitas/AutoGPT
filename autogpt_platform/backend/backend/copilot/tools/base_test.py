"""Tests for BaseTool large-output persistence in execute()."""

import asyncio
import json
import re
import uuid
from contextlib import nullcontext
from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from backend.blocks.google.gmail import GmailReadBlock
from backend.blocks.search import GetWikipediaSummaryBlock
from backend.copilot import ai_spans
from backend.copilot.gate import ALLOW
from backend.copilot.gate.reads import model_view
from backend.copilot.google_data_redaction import (
    GOOGLE_DATA_METADATA_KEY,
    REDACTED,
    redact_google_data,
)
from backend.copilot.llm_attribution import set_turn_trace_id
from backend.copilot.model import ChatSession
from backend.copilot.rate_limit import SubscriptionTier
from backend.copilot.tools import TOOL_REGISTRY
from backend.copilot.tools._test_data import mock_session
from backend.copilot.tools.base import (
    _DIGEST_PREVIEW_CHARS,
    _DIGEST_THRESHOLD,
    _LARGE_OUTPUT_THRESHOLD,
    BaseTool,
    _index_json,
    _outline,
    _persist_and_summarize,
    _record_activity,
    _summarize_binary_fields,
)
from backend.copilot.tools.models import (
    ApprovalRequiredResponse,
    BlockDetails,
    BlockDetailsResponse,
    BlockOutputResponse,
    ErrorResponse,
    NeedLoginResponse,
    ResponseType,
    ReviewRequiredResponse,
    ToolResponseBase,
)
from backend.copilot.tools.workspace_files import (
    ReadWorkspaceFileTool,
    WorkspaceFileContentResponse,
)
from backend.copilot.trial_reads import shared_trial_read, trial_reads_shared
from backend.copilot.usage_activation import get_ready_usage_state
from backend.data.acting_for import (
    ACTING_FOR_HEADER,
    ActingFor,
    acting_for_headers,
)
from backend.data.activity_event import ActivityEventDraft
from backend.data.db_accessors import (
    LiveResourceAccessGuard,
    LiveResourceAccessRevoked,
    LiveResourceAccessUnconfirmed,
)
from backend.data.pro_activation import UsageActivationState
from backend.data.subscription_trial import TrialState
from backend.data.workspace import WorkspaceFile
from backend.util.exceptions import DatabaseError


class _HugeOutputTool(BaseTool):
    """Fake tool that returns an arbitrarily large output."""

    def __init__(self, output_size: int) -> None:
        self._output_size = output_size

    @property
    def name(self) -> str:
        return "huge_output_tool"

    @property
    def description(self) -> str:
        return "Returns a huge output"

    @property
    def parameters(self) -> dict:
        return {"type": "object", "properties": {}}

    async def _execute(self, user_id, session, **kwargs) -> ToolResponseBase:
        return ToolResponseBase(
            type=ResponseType.ERROR,
            message="x" * self._output_size,
        )


class _AuthenticatedTool(_HugeOutputTool):
    @property
    def requires_auth(self) -> bool:
        return True


class _DeclaredAccessTool(_AuthenticatedTool):
    def __init__(self, access: str, additional: tuple[str, ...]) -> None:
        super().__init__(output_size=100)
        self._access, self._additional = access, additional

    @property
    def resource_access(self):
        return self._access

    def additional_resource_accesses(self, **kwargs):
        return self._additional


class _MultiAccessTool(_AuthenticatedTool):
    @property
    def resource_access(self):
        return "create"

    def additional_resource_accesses(self, **kwargs):
        return ("execute",)


# ---------------------------------------------------------------------------
# _persist_and_summarize
# ---------------------------------------------------------------------------


class TestPersistAndSummarize:
    @pytest.mark.asyncio
    async def test_returns_middle_out_preview_with_retrieval_instructions(self):
        raw = "A" * 200_000
        mock_manager = AsyncMock()

        with patch(
            "backend.copilot.tools.base.get_workspace_manager",
            new=AsyncMock(return_value=mock_manager),
        ):
            result = await _persist_and_summarize(raw, "user-1", "session-1", "tc-123")

        assert "<tool-output-truncated" in result
        assert "</tool-output-truncated>" in result
        assert "total_chars=200000" in result
        assert 'workspace_path="tool-outputs/tc-123.json"' in result
        assert "read_workspace_file" in result
        # Middle-out sentinel from truncate()
        assert "omitted" in result
        # Total result is much shorter than the raw output
        assert len(result) < len(raw)

        # Verify write_file was called with full content
        mock_manager.write_file.assert_awaited_once()
        call_kwargs = mock_manager.write_file.call_args
        assert call_kwargs.kwargs["content"] == raw.encode("utf-8")
        assert call_kwargs.kwargs["path"] == "tool-outputs/tc-123.json"
        assert call_kwargs.kwargs["metadata"] == {"purpose": "tool-output"}

    @pytest.mark.asyncio
    async def test_fallback_on_workspace_error(self):
        """If workspace write fails, return raw output for normal truncation."""
        raw = "B" * 200_000

        with patch(
            "backend.copilot.tools.base.get_workspace_manager",
            new=AsyncMock(side_effect=RuntimeError("boom")),
        ):
            result = await _persist_and_summarize(raw, "user-1", "session-1", "tc-fail")

        assert result == raw  # unchanged — fallback to normal truncation

    @pytest.mark.asyncio
    async def test_the_excerpt_envelope_is_unchanged_from_before_the_digest(self):
        """Flag off has to be byte-identical above 80K too, which is what the
        "safe to merge dark" claim rests on."""
        db_patch, mgr_patch = _workspace_patches(AsyncMock())
        with db_patch, mgr_patch:
            result = await _persist_and_summarize(
                "A" * 200_000, "user-1", "session-1", "tc-123"
            )

        assert 'workspace_path="tool-outputs/tc-123.json">' in result
        assert "format=" not in result
        assert "to read any section." in result
        assert "continue from the returned end offset" in result
        assert "To process the file" in result


# ---------------------------------------------------------------------------
# BaseTool.execute — integration with persistence
# ---------------------------------------------------------------------------


class TestBaseToolExecuteLargeOutput:
    @pytest.mark.asyncio
    async def test_small_output_not_persisted(self):
        """Outputs under the threshold go through without persistence."""
        tool = _HugeOutputTool(output_size=100)
        session = mock_session()
        session.session_id = "s-1"

        with patch(
            "backend.copilot.tools.base._persist_and_summarize",
            new_callable=AsyncMock,
        ) as persist_mock:
            result = await tool.execute("user-1", session, "tc-small")
        persist_mock.assert_not_awaited()
        assert "<tool-output-truncated" not in str(result.output)


def _scope_seen_by(tool, monkeypatch) -> tuple[list[dict[str, str]], MagicMock]:
    """Record the scope *tool*'s run names (`acting_for_headers`), in a
    session in ``org-1``/``team-1`` whose access checks all say yes: what
    each run saw, and the session to run it in."""
    seen: list[dict[str, str]] = []
    original = tool._execute

    async def execute(*args, **kwargs):
        seen.append(acting_for_headers())
        return await original(*args, **kwargs)

    tool._execute = execute
    session = mock_session(
        session_id="session-1",
        organization_id="org-1",
        team_id="team-1",
        external_caller=False,
    )
    scope_db = MagicMock(has_live_resource_access=AsyncMock(return_value=True))
    monkeypatch.setattr("backend.copilot.tools.base.credit_db", lambda: scope_db)
    return seen, session


class TestBaseToolAuthorization:
    @pytest.mark.asyncio
    async def test_anonymous_call_returns_login_without_executing(self):
        tool = _AuthenticatedTool(output_size=100)
        tool._execute = AsyncMock()
        session = mock_session(session_id="session-1")

        result = await tool.execute(None, session, "call-1")

        assert result.success is False
        assert "sign in" in str(result.output).lower()
        tool._execute.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_live_role_downgrade_blocks_tool(self, monkeypatch):
        tool = _AuthenticatedTool(output_size=100)
        tool._execute = AsyncMock()
        session = mock_session(
            session_id="session-1",
            organization_id="org-1",
            team_id="team-1",
        )
        scope_db = MagicMock(has_live_resource_access=AsyncMock(return_value=False))
        monkeypatch.setattr("backend.copilot.tools.base.credit_db", lambda: scope_db)

        result = await tool.execute("user-1", session, "call-1")

        assert result.success is False
        tool._execute.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_a_tool_acts_for_its_user_for_the_access_it_needs(self, monkeypatch):
        """What a tool writes is checked in the call that writes it: the tool
        runs acting for its user in the session's scope, for the access it
        needs (`acting_for`), and leaves no scope behind."""
        tool = _MultiAccessTool(output_size=100)
        seen, session = _scope_seen_by(tool, monkeypatch)

        await tool.execute("user-1", session, "call-1")

        scope = ActingFor(
            user_id="user-1", organization_id="org-1", team_id="team-1", access="create"
        ).model_dump_json()
        assert (seen, acting_for_headers()) == ([{ACTING_FOR_HEADER: scope}], {})

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("access", "additional", "writes_as"),
        [
            ("view", (), "execute"),
            ("view", ("create",), "create"),
            ("create", ("execute",), "create"),
            ("execute", ("delete",), "delete"),
            ("delete", (), "delete"),
        ],
        ids=[
            "a view tool",
            "a view tool that also creates",
            "a creating tool that also runs",
            "a running tool that also deletes",
            "a deleting tool",
        ],
    )
    async def test_a_tools_writes_are_checked_for_the_strictest_access(
        self,
        monkeypatch,
        access: str,
        additional: tuple[str, ...],
        writes_as: str,
    ):
        """A tool's writes are checked for the strictest of the accesses it
        declared and its turn's own, execute: a view tool's writes ask what
        the turn asks, never view alone, and an access a tool adds counts."""
        tool = _DeclaredAccessTool(access, additional)
        seen, session = _scope_seen_by(tool, monkeypatch)

        await tool.execute("user-1", session, "call-1")

        scope = ActingFor(
            user_id="user-1",
            organization_id="org-1",
            team_id="team-1",
            access=writes_as,
        ).model_dump_json()
        assert seen == [{ACTING_FOR_HEADER: scope}]

    @pytest.mark.asyncio
    async def test_additional_access_denial_blocks_tool(self, monkeypatch):
        tool = _MultiAccessTool(output_size=100)
        tool._execute = AsyncMock()
        session = mock_session(
            session_id="session-1",
            organization_id="org-1",
            team_id="team-1",
        )
        checked = []

        async def allow_create_only(*args):
            checked.append(args[-1])
            return args[-1] == "create"

        scope_db = MagicMock(
            has_live_resource_access=AsyncMock(side_effect=allow_create_only)
        )
        monkeypatch.setattr("backend.copilot.tools.base.credit_db", lambda: scope_db)

        result = await tool.execute("user-1", session, "call-1")

        assert result.success is False
        assert checked == ["create", "execute"]
        tool._execute.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_a_tool_checks_each_access_once_before_it_runs_and_once_after(
        self, monkeypatch
    ):
        """The check before a tool is its guards' own first check, not a
        second one ahead of it."""
        tool = _MultiAccessTool(output_size=100)
        session = mock_session(
            session_id="session-1",
            organization_id="org-1",
            team_id="team-1",
        )
        checked = []

        async def has_access(*args):
            checked.append(args[-1])
            return True

        scope_db = MagicMock(has_live_resource_access=AsyncMock(side_effect=has_access))
        monkeypatch.setattr("backend.copilot.tools.base.credit_db", lambda: scope_db)
        # Only the checks around the tool: no heartbeat check while it runs.
        monkeypatch.setattr(LiveResourceAccessGuard, "check_interval", 60.0)

        await tool.execute("user-1", session, "call-1")

        assert sorted(checked) == ["create", "create", "execute", "execute"]

    @pytest.mark.asyncio
    async def test_a_tool_whose_access_check_gets_no_answer_does_not_run(
        self, monkeypatch
    ):
        """No answer isn't a "no": the tool doesn't run, and its caller hears
        that access couldn't be confirmed, not the transport error."""
        tool = _AuthenticatedTool(output_size=100)
        tool._execute = AsyncMock()
        session = mock_session(
            session_id="session-1",
            organization_id="org-1",
            team_id="team-1",
        )
        scope_db = MagicMock(
            has_live_resource_access=AsyncMock(side_effect=ConnectionError("down"))
        )
        monkeypatch.setattr("backend.copilot.tools.base.credit_db", lambda: scope_db)

        with pytest.raises(LiveResourceAccessUnconfirmed):
            await tool.execute("user-1", session, "call-1")
        tool._execute.assert_not_awaited()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("revoked", ["create", "execute"])
    async def test_a_running_tool_stops_once_either_access_goes(
        self, monkeypatch, revoked
    ):
        """A running tool holds no locks, so it doesn't hold up a membership
        change. Each of its accesses is checked again every second instead,
        and the first one gone stops the tool."""
        tool = _MultiAccessTool(output_size=100)
        session = mock_session(
            session_id="session-1",
            organization_id="org-1",
            team_id="team-1",
        )
        live = {"create", "execute"}
        running = asyncio.Event()
        stopped = asyncio.Event()

        async def has_access(*args):
            return args[-1] in live

        async def execute(*args, **kwargs):
            running.set()
            try:
                await asyncio.Event().wait()
            finally:
                stopped.set()

        scope_db = MagicMock(has_live_resource_access=AsyncMock(side_effect=has_access))
        monkeypatch.setattr("backend.copilot.tools.base.credit_db", lambda: scope_db)
        monkeypatch.setattr(LiveResourceAccessGuard, "check_interval", 0.01)
        tool._execute = AsyncMock(side_effect=execute)

        call = asyncio.ensure_future(tool.execute("user-1", session, "call-1"))
        await asyncio.wait_for(running.wait(), 10)
        live.discard(revoked)

        with pytest.raises(LiveResourceAccessRevoked, match="workspace_access_revoked"):
            await asyncio.wait_for(call, 10)
        assert stopped.is_set()
        tool._execute.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_large_output_persisted(self):
        """Outputs over the threshold trigger persistence + preview."""
        tool = _HugeOutputTool(output_size=_LARGE_OUTPUT_THRESHOLD + 10_000)
        session = mock_session()
        session.session_id = "s-1"
        session.external_caller = False

        mock_manager = AsyncMock()

        with patch(
            "backend.copilot.tools.base.get_workspace_manager",
            new=AsyncMock(return_value=mock_manager),
        ):
            result = await tool.execute("user-1", session, "tc-big")

        assert "<tool-output-truncated" in str(result.output)
        assert "read_workspace_file" in str(result.output)
        mock_manager.write_file.assert_awaited_once()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("size", [55_000, 75_000, 200_000])
    async def test_output_the_cli_would_spill_reaches_the_workspace(self, size):
        """The Claude CLI moves any result over 50,000 chars to a host folder
        bash_exec can't open (SECRT-3181). The workspace copy has to come
        first, and the preview the model gets has to stay under that line."""
        tool = _HugeOutputTool(output_size=size)
        session = mock_session()
        session.session_id = "s-1"
        session.external_caller = False
        manager = AsyncMock()
        db_patch, mgr_patch = _workspace_patches(manager)

        with db_patch, mgr_patch:
            result = await tool.execute("user-1", session, "tc-spill")

        manager.write_file.assert_awaited_once()
        assert "save_to_path" in str(result.output)
        assert len(str(result.output)) < 50_000

    @pytest.mark.asyncio
    @pytest.mark.parametrize("size", [_LARGE_OUTPUT_THRESHOLD + 10_000, 200_000])
    async def test_an_external_callers_large_output_is_not_persisted(self, size):
        """An MCP client can't follow a preview to its copy; each one was a
        scanned write into the caller's workspace, counted against its quota."""
        tool = _HugeOutputTool(output_size=size)
        session = mock_session()
        session.session_id = "s-1"
        session.external_caller = True

        with patch(
            "backend.copilot.tools.base._persist_and_summarize",
            new_callable=AsyncMock,
        ) as persist_mock:
            result = await tool.execute("user-1", session, "tc-mcp")

        persist_mock.assert_not_awaited()
        assert "<tool-output-truncated" not in str(result.output)
        # Past what a result keeps, the cut says so.
        assert ("omitted" in str(result.output)) == (size > 100_000)

    @pytest.mark.asyncio
    async def test_a_non_ascii_window_reaches_the_model_as_text_in_one_result(self):
        """Read back at the length a persisted preview asks for, a non-ASCII window
        came back as base64, which a large enough window pushed past the persistence
        threshold, so the model got ``<binary, ~N bytes>`` and none of the text."""
        text = "日本語のテキスト" * 10_000
        raw = text.encode()
        now = datetime.now(UTC)
        reader = AsyncMock()
        reader.get_file_info = AsyncMock(
            return_value=WorkspaceFile(
                id="f-1",
                workspace_id="ws-1",
                created_at=now,
                updated_at=now,
                name="tc-1.json",
                path="/tool-outputs/tc-1.json",
                storage_path="local://tc-1.json",
                mime_type="application/json",
                size_bytes=len(raw),
            )
        )
        reader.read_file_head_by_id = AsyncMock(side_effect=lambda _id, n: raw[:n])
        writer = AsyncMock()
        session = mock_session(
            session_id="s-1", external_caller=False, organization_id=None, team_id=None
        )
        db_patch, mgr_patch = _workspace_patches(writer)

        with (
            db_patch,
            mgr_patch,
            patch(
                "backend.copilot.tools.workspace_files.get_workspace_manager",
                AsyncMock(return_value=reader),
            ),
        ):
            result = await ReadWorkspaceFileTool().execute(
                "user-1", session, "tc-window", file_id="f-1", offset=0, length=50_000
            )

        writer.write_file.assert_not_awaited()
        # The internal per-read cap is 30,000 bytes: 10,000 three-byte characters.
        assert json.loads(str(result.output))["content"] == text[:10_000]

    @pytest.mark.asyncio
    async def test_no_persistence_without_user_id(self):
        """Anonymous users skip persistence (no workspace)."""
        tool = _HugeOutputTool(output_size=_LARGE_OUTPUT_THRESHOLD + 10_000)
        session = mock_session()
        session.session_id = "s-1"

        # user_id=None → should not attempt persistence
        with patch(
            "backend.copilot.tools.base._persist_and_summarize",
            new_callable=AsyncMock,
        ) as persist_mock:
            result = await tool.execute(None, session, "tc-anon")
        persist_mock.assert_not_awaited()
        # Output is set but not wrapped in <tool-output-truncated> tags
        # (it will be middle-out truncated by model_post_init instead)
        assert "<tool-output-truncated" not in str(result.output)


# ---------------------------------------------------------------------------
# _summarize_binary_fields
# ---------------------------------------------------------------------------


class TestSummarizeBinaryFields:
    def test_replaces_large_content_base64(self):
        import json

        data = {"content_base64": "A" * 10_000, "name": "file.png"}
        result = json.loads(_summarize_binary_fields(json.dumps(data)))
        assert result["name"] == "file.png"
        assert "<binary" in result["content_base64"]
        assert "bytes>" in result["content_base64"]

    def test_preserves_small_content_base64(self):
        import json

        data = {"content_base64": "AQID", "name": "tiny.bin"}
        result_str = _summarize_binary_fields(json.dumps(data))
        result = json.loads(result_str)
        assert result["content_base64"] == "AQID"  # unchanged

    def test_non_json_passthrough(self):
        raw = "not json at all"
        assert _summarize_binary_fields(raw) == raw

    def test_no_binary_fields_unchanged(self):
        import json

        data = {"message": "hello", "type": "info"}
        raw = json.dumps(data)
        assert _summarize_binary_fields(raw) == raw


# ---------------------------------------------------------------------------
# Large-output digest (always on)
# ---------------------------------------------------------------------------


class _SchemaOutputTool(_HugeOutputTool):
    """Returns a block-details payload, which is what the digest exists for."""

    digest_large_output = True

    def __init__(self, output_size: int, message: str = "Block details.", **field):
        super().__init__(output_size)
        self._message = message
        self._field = field

    async def _execute(self, user_id, session, **kwargs) -> ToolResponseBase:
        return BlockDetailsResponse(
            message=self._message,
            block=BlockDetails(
                id="b-1",
                name="Wide Block",
                description="A block with many fields",
                inputs={
                    "properties": {
                        f"field_{i}": {
                            "type": "string",
                            "description": "d" * (self._output_size // 40),
                            **self._field,
                        }
                        for i in range(40)
                    },
                    "required": ["field_0"],
                },
            ),
        )


class _BinaryOutputTool(_HugeOutputTool):
    """Returns base64 payload: 1K of it tells the model nothing its size doesn't."""

    digest_large_output = True

    async def _execute(self, user_id, session, **kwargs) -> ToolResponseBase:
        return WorkspaceFileContentResponse(
            file_id="f-1",
            name="shot.png",
            path="tool-outputs/shot.png",
            mime_type="image/png",
            content_base64="A" * self._output_size,
            message="Screenshot captured.",
        )


class _RetrievalTool(ReadWorkspaceFileTool):
    """The real retrieval tool with only the workspace read stubbed out."""

    def __init__(self, text: str) -> None:
        self._text = text

    async def _execute(self, user_id, session, **kwargs) -> ToolResponseBase:
        return WorkspaceFileContentResponse(
            file_id="f-1",
            name="tc-digest.json",
            path="tool-outputs/tc-digest.json",
            mime_type="text/plain",
            content=self._text,
            message=f"Read chars 0-{len(self._text)} of {len(self._text):,} total",
        )


def _workspace_patches(manager):
    return (
        patch(
            "backend.copilot.tools.base.get_workspace_manager",
            AsyncMock(return_value=manager),
        ),
        nullcontext(),
    )


async def _execute_with_flag(tool, flag_on: bool, manager=None):
    """The digest used to sit behind a feature flag; it is now always on, so
    ``flag_on`` is kept only so the call sites read as before."""
    assert flag_on
    session = mock_session()
    session.session_id = "s-1"
    session.external_caller = False
    session.organization_id = session.team_id = None
    db_patch, mgr_patch = _workspace_patches(manager or AsyncMock())
    with db_patch, mgr_patch:
        return await tool.execute("user-1", session, "tc-digest")


class TestDigestThreshold:
    def test_the_budget_cannot_exceed_its_own_trigger(self):
        """Between 80K and 95K the legacy preview makes the context bigger;
        deriving the budget from the trigger makes that unrepresentable."""
        assert _DIGEST_PREVIEW_CHARS < _DIGEST_THRESHOLD

    @pytest.mark.asyncio
    async def test_flag_on_digests_a_mid_sized_output(self):
        manager = AsyncMock()
        tool = _SchemaOutputTool(output_size=_DIGEST_THRESHOLD * 3)
        result = await _execute_with_flag(tool, flag_on=True, manager=manager)
        output = str(result.output)

        assert 'format="outline"' in output
        assert len(output) < _DIGEST_THRESHOLD
        # Decision-grade: every property name survives, so the model can tell
        # from the digest alone whether it needs the file.
        assert all(f"field_{i}" in output for i in range(40))
        # And the way back names the tool and its arguments.
        assert 'read_workspace_file(path="tool-outputs/tc-digest.json"' in output
        assert "offset=<offset>, length=<length>" in output
        assert "continue from the returned end offset" in output
        # Without this the model reads the outline as a prefix of the output.
        assert "not a literal prefix" in output
        # A flat length= wider than the file turns one "narrow" read into a
        # full one, which is how a digest ends up costing more than it saves.
        assert "length=50000" not in output
        assert "@" in output

    @pytest.mark.asyncio
    async def test_flag_on_writes_the_full_text_to_the_workspace(self):
        manager = AsyncMock()
        tool = _SchemaOutputTool(output_size=_DIGEST_THRESHOLD * 3)
        result = await _execute_with_flag(tool, flag_on=True, manager=manager)
        written = manager.write_file.await_args.kwargs["content"].decode()
        assert len(written) > _DIGEST_THRESHOLD
        assert written == (await tool._execute("user-1", MagicMock())).model_dump_json(
            exclude_none=True
        )
        assert len(str(result.output)) < len(written)

    @pytest.mark.asyncio
    async def test_a_tool_that_does_not_opt_in_is_never_digested(self):
        """An outline is only readable back in windows, so a tool whose bulk is
        one long text (the building guide, a docs page) must not be digested."""
        tool = _HugeOutputTool(output_size=_DIGEST_THRESHOLD * 4)
        assert tool.digest_large_output is False
        result = await _execute_with_flag(tool, flag_on=True)
        expected = (await tool._execute("user-1", MagicMock())).model_dump_json(
            exclude_none=True
        )
        assert result.output == expected

    @pytest.mark.asyncio
    async def test_a_retrieved_window_is_never_digested(self):
        """The way back must fit through the door: a window past the trigger,
        digested, would come back as an outline of itself, not its text."""
        text = "R" * (_DIGEST_THRESHOLD * 2)
        result = await _execute_with_flag(_RetrievalTool(text), flag_on=True)
        payload = json.loads(str(result.output))
        assert payload["content"] == text

    @pytest.mark.asyncio
    async def test_the_outline_summarizes_binary_fields_instead_of_quoting_them(self):
        """1K of base64 is worth nothing to the model; its size is."""
        tool = _BinaryOutputTool(output_size=_DIGEST_THRESHOLD * 2)
        result = await _execute_with_flag(tool, flag_on=True)
        output = str(result.output)
        assert "<binary, ~12,000 bytes>" in output
        assert "AAAAAAAA" not in output

    @pytest.mark.asyncio
    async def test_the_outline_keeps_the_message_whole(self):
        """`message` carries the tool's own instruction to the model — on
        run_block, that credentials must not go in input_data."""
        message = "Block 'Wide Block' details. " + "Do not fabricate credentials. " * 8
        tool = _SchemaOutputTool(output_size=_DIGEST_THRESHOLD * 3, message=message)
        result = await _execute_with_flag(tool, flag_on=True)
        assert message in str(result.output)

    @pytest.mark.asyncio
    async def test_a_long_message_cannot_crowd_out_the_field_names(self):
        """`view_agent_output` interpolates raw node errors into its message,
        so an unbounded one would spend the whole outline on a stack trace."""
        tool = _SchemaOutputTool(
            output_size=_DIGEST_THRESHOLD * 3, message="E" * (_DIGEST_THRESHOLD // 2)
        )
        output = str((await _execute_with_flag(tool, flag_on=True)).output)
        # Uncapped this is 0: the message alone consumes the whole budget.
        assert sum(f"field_{i}" in output for i in range(40)) >= 10

    @pytest.mark.asyncio
    async def test_the_persisted_text_is_the_text_the_offsets_index(self):
        """pydantic and json.dumps disagree on float exponents, so persisting
        the pydantic serialisation would shift every later window by a char."""
        manager = AsyncMock()
        tool = _SchemaOutputTool(output_size=_DIGEST_THRESHOLD * 3, default=1e-7)
        result = await _execute_with_flag(tool, flag_on=True, manager=manager)
        written = manager.write_file.await_args.kwargs["content"].decode()
        window = re.search(r"required=\[…1 items @(\d+)\+(\d+)\]", str(result.output))
        assert window, result.output
        start, length = int(window[1]), int(window[2])
        assert json.loads(written[start : start + length]) == ["field_0"]


class _CardTool(_HugeOutputTool):
    """Answers with what the client mounts a card from, however large."""

    def __init__(self, response: ToolResponseBase, digest: bool = True) -> None:
        super().__init__(0)
        self._response = response
        self.digest_large_output = digest

    async def _execute(self, user_id, session, **kwargs) -> ToolResponseBase:
        return self._response


_HTML_BODY = "<p>" + "Hello. " * 1_400 + "</p>"


def _gmail_review() -> ReviewRequiredResponse:
    """A Gmail send with an HTML body: the size whose card never appeared."""
    return ReviewRequiredResponse(
        message="Block 'Gmail Send' requires human review.",
        session_id="s-1",
        block_id="gmail-send",
        block_name="Gmail Send",
        review_id="copilot-node-gmail-send:ab12cd34",
        input_data={
            "to": ["ada@example.com"],
            "subject": "Launch notes",
            "body": _HTML_BODY,
            "content_type": "text/html",
        },
    )


def _card(kind: ResponseType, size: int) -> ToolResponseBase:
    """A card output *size* chars long. The review skips its own preview, which
    would otherwise keep it short enough that nothing here gets tested."""
    if kind == ResponseType.REVIEW_REQUIRED:
        return ReviewRequiredResponse.model_construct(
            type=kind,
            message="Needs review.",
            block_id="gmail-send",
            block_name="Gmail Send",
            review_id="copilot-node-gmail-send:ab12cd34",
            input_data={"body": "b" * size},
        )
    if kind == ResponseType.APPROVAL_REQUIRED:
        return ApprovalRequiredResponse(
            message="Held for the user.",
            tool_name="send_email",
            reason="r" * size,
            review_id="copilot-node-gate-send_email:1",
        )
    return NeedLoginResponse(message="m" * size)


class TestCardOutputsReachTheClient:
    """The client mounts an approval or sign-in card from the output's own
    JSON, so a digest or preview of it is a card that never appears."""

    @pytest.mark.asyncio
    async def test_a_large_block_review_streams_as_json(self):
        manager = AsyncMock()
        result = await _execute_with_flag(
            _CardTool(_gmail_review()), flag_on=True, manager=manager
        )
        output = str(result.output)

        assert "<tool-output-truncated" not in output
        payload = json.loads(output)
        assert payload["type"] == "review_required"
        assert payload["review_id"] == "copilot-node-gmail-send:ab12cd34"
        assert payload["block_id"] == "gmail-send"
        assert payload["block_name"] == "Gmail Send"
        assert payload["session_id"] == "s-1"
        manager.write_file.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_the_stream_previews_the_input_the_card_reads_whole(self):
        result = await _execute_with_flag(_CardTool(_gmail_review()), flag_on=True)
        payload = json.loads(str(result.output))

        assert len(str(result.output)) < _DIGEST_THRESHOLD
        assert payload["input_preview"] is True
        assert payload["input_data"] == {
            "to": ["ada@example.com"],
            "subject": "Launch notes",
            "body": f"<{len(_HTML_BODY):,} chars>",
            "content_type": "text/html",
        }

    @pytest.mark.parametrize(
        "digest, size",
        [(True, _DIGEST_THRESHOLD * 2), (False, _LARGE_OUTPUT_THRESHOLD + 10_000)],
        ids=["digest", "preview"],
    )
    @pytest.mark.parametrize(
        "kind",
        [
            ResponseType.REVIEW_REQUIRED,
            ResponseType.APPROVAL_REQUIRED,
            ResponseType.NEED_LOGIN,
        ],
    )
    @pytest.mark.asyncio
    async def test_a_card_is_never_cut_however_long(
        self, kind: ResponseType, digest: bool, size: int
    ):
        manager = AsyncMock()
        result = await _execute_with_flag(
            _CardTool(_card(kind, size), digest=digest), flag_on=True, manager=manager
        )

        assert json.loads(str(result.output))["type"] == kind.value
        manager.write_file.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_a_large_block_output_is_still_digested(self):
        response = BlockOutputResponse(
            message="Done.",
            block_id="b-1",
            block_name="Wide Block",
            outputs={"result": ["r" * (_DIGEST_THRESHOLD * 2)]},
        )
        result = await _execute_with_flag(_CardTool(response), flag_on=True)

        assert 'format="outline"' in str(result.output)


def _outline_of(data, budget: int) -> tuple[str, str]:
    body, parsed, offsets = _index_json(json.dumps(data))
    return body, _outline(parsed, offsets, budget)


class TestOutline:
    def test_non_json_is_not_indexed(self):
        assert _index_json("not json at all") is None
        assert _index_json(json.dumps("a bare string")) is None

    def test_names_every_key_before_spending_the_budget_on_values(self):
        data = {"a": {"deep": {"x": "v" * 4_000}}, "b": 1, "c": [1, 2, 3]}
        _, outline = _outline_of(data, 400)
        assert "b=1" in outline
        assert "a={…1 keys" in outline
        assert "c=[…3 items @" in outline
        assert len(outline) <= 400

    def test_every_indexed_window_slices_out_exactly_that_node(self):
        """The whole point of the index: one narrow read, not the whole file."""
        data = {"block": {"inputs": {"q": {"type": "string"}}}, "n": [1, {"a": 2}]}
        body, parsed, offsets = _index_json(json.dumps(data))
        assert parsed == data
        assert json.loads(body) == data
        assert offsets["$"] == (0, len(body))
        for path, (start, length) in offsets.items():
            node = data
            for step in path[1:].replace("[", ".").replace("]", "").split(".")[1:]:
                node = node[int(step)] if isinstance(node, list) else node[step]
            assert json.loads(body[start : start + length]) == node, path

    def test_the_outline_quotes_each_node_its_real_window(self):
        """An index nothing quotes is no index: the window in the outline has
        to slice that node out of the file the model will read."""
        data = {"block": {"inputs": {"q": {"type": "string", "title": "Q"}}}}
        body, outline = _outline_of(data, 600)
        window = re.search(r"inputs=\{…1 keys @(\d+)\+(\d+)\}", outline)
        assert window, outline
        start, length = int(window[1]), int(window[2])
        assert json.loads(body[start : start + length]) == data["block"]["inputs"]

    def test_no_window_costs_more_to_read_back_than_the_whole_output(self):
        """read_workspace_file base64-encodes its slice, so a window spanning
        most of the file is a read the model must never be offered."""
        data = {"tag": "x", "record": {f"k{i}": {"v": "v" * 200} for i in range(10)}}
        body, outline = _outline_of(data, 900)
        widest = max(int(m) for m in re.findall(r"@\d+\+(\d+)", outline))
        assert widest * 4 // 3 < len(body)

    def test_an_oversized_node_gets_its_first_chunk(self):
        """A node too big to quote whole used to carry no window at all, which
        left the model nothing to read it back with."""
        data = {"tag": "x", "record": {f"k{i}": {"v": "v" * 200} for i in range(10)}}
        body, parsed, offsets = _index_json(json.dumps(data))
        outline = _outline(parsed, offsets, 900)
        node_start, node_length = offsets["$.record"]
        window = re.search(r"record=\{…10 keys @(\d+)\+(\d+)\}", outline)
        assert window, outline
        cap = len(body) * 3 // 4
        assert node_length > cap, "the fixture's node must be oversized"
        assert (int(window[1]), int(window[2])) == (node_start, cap)

    def test_a_single_long_string_still_says_something(self):
        """Structure alone leaves the budget unspent, so the scalar cap widens."""
        _, outline = _outline_of({"content": "abcdef" * 1_000}, 800)
        assert len(outline) > 400
        assert len(outline) <= 800

    def test_says_how_much_it_left_out(self):
        data = {f"k{i}": {"v": "x" * 200} for i in range(30)}
        _, outline = _outline_of(data, 600)
        assert "more nodes not shown" in outline
        assert len(outline) <= 600


class TestEnvelopeEnforcement:
    """`BaseTool.execute` must REFUSE a tool outside the turn's envelope.

    Hiding a tool from the model's schema is presentation; this is the
    boundary. Without this test the enforcement block can be deleted and the
    whole suite stays green.
    """

    @pytest.mark.asyncio
    async def test_a_tool_outside_the_envelope_is_refused_and_never_executed(
        self, monkeypatch
    ):
        from backend.copilot.context import set_execution_context
        from backend.copilot.tree import TurnEnvelope

        class _Spy(BaseTool):
            def __init__(self) -> None:
                self.ran = False

            @property
            def name(self) -> str:
                return "delete_preset"

            @property
            def description(self) -> str:
                return "spy"

            @property
            def parameters(self) -> dict:
                return {"type": "object", "properties": {}}

            async def _execute(self, user_id, session, **kwargs):
                self.ran = True
                raise AssertionError("_execute must not run for a denied tool")

        tool = _Spy()
        session = mock_session(session_id="s1")
        set_execution_context(
            "u1",
            None,
            envelope=TurnEnvelope(
                tree_id="t", depth=1, tools=frozenset({"read_workspace_file"})
            ),
        )
        try:
            result = await tool.execute("u1", session, "call-1")
        finally:
            set_execution_context(None, None, envelope=None)

        assert result.success is False
        assert tool.ran is False, "the denied tool's body executed anyway"
        # The report goes back to the turn that delegated it, which must not
        # pass a refused call on as done (SECRT-3224).
        assert "did not run" in result.output
        assert "never report that it happened" in result.output

    @pytest.mark.asyncio
    async def test_a_permitted_tool_still_runs(self, monkeypatch):
        from backend.copilot.context import set_execution_context
        from backend.copilot.tree import TurnEnvelope

        class _Ok(BaseTool):
            def __init__(self) -> None:
                self.ran = False

            @property
            def name(self) -> str:
                return "read_workspace_file"

            @property
            def description(self) -> str:
                return "ok"

            @property
            def parameters(self) -> dict:
                return {"type": "object", "properties": {}}

            async def _execute(self, user_id, session, **kwargs):
                self.ran = True
                return ErrorResponse(message="fine", session_id="s1")

        tool = _Ok()
        set_execution_context(
            "u1",
            None,
            envelope=TurnEnvelope(
                tree_id="t", depth=1, tools=frozenset({"read_workspace_file"})
            ),
        )
        try:
            await tool.execute("u1", mock_session(session_id="s1"), "call-2")
        finally:
            set_execution_context(None, None, envelope=None)
        assert tool.ran is True


class TestRefusalStatus:
    """Chat's engines hand the model a refusal as the tool's result, while an
    MCP client reads it from the call's status."""

    @pytest.mark.parametrize("external_caller", [False, True])
    @pytest.mark.asyncio
    async def test_a_refusal_fails_the_call_only_for_an_external_caller(
        self, external_caller: bool
    ):
        class _Refuses(BaseTool):
            @property
            def name(self) -> str:
                return "refusing_tool"

            @property
            def description(self) -> str:
                return "refuses"

            @property
            def parameters(self) -> dict:
                return {"type": "object", "properties": {}}

            async def _execute(self, user_id, session, **kwargs):
                return ErrorResponse(message="No", session_id=session.session_id)

        session = ChatSession.new("u1", dry_run=False, origin="automation")
        session.external_caller = external_caller

        output = await _Refuses().execute("u1", session, "call-1")

        assert output.success is not external_caller


def _response_models() -> list[type[ToolResponseBase]]:
    """Every tool response model the tools' own modules define. The registry
    imports every tool, so each module has defined its models by now."""
    assert TOOL_REGISTRY
    found: set[type[ToolResponseBase]] = set()
    pending = list(ToolResponseBase.__subclasses__())
    while pending:
        model = pending.pop()
        if model not in found:
            found.add(model)
            pending.extend(model.__subclasses__())
    return sorted(
        (model for model in found if not model.__module__.endswith("_test")),
        key=lambda model: (model.__module__, model.__name__),
    )


class TestSessionIdForTheCaller:
    """An External API client's session is made for its one call, so its id
    means nothing to the client and is left out; chat keeps it."""

    @pytest.mark.parametrize("external_caller", [False, True])
    @pytest.mark.parametrize("fails", [False, True], ids=["a result", "a failure"])
    @pytest.mark.asyncio
    async def test_only_chat_gets_the_session_id(
        self, external_caller: bool, fails: bool
    ):
        session = ChatSession.new("u1", dry_run=False, origin="automation")
        session.external_caller = external_caller

        output = await _answering_tool(fails).execute("u1", session, "call-1")

        reply = json.loads(output.output)
        assert reply["type"] == "error"
        assert reply.get("session_id") == (
            None if external_caller else session.session_id
        )

    @pytest.mark.asyncio
    async def test_after_an_external_call_a_response_names_its_session_again(self):
        session = ChatSession.new("u1", dry_run=False, origin="automation")
        session.external_caller = True
        await _answering_tool(fails=False).execute("u1", session, "call-1")

        later = ErrorResponse(message="Later", session_id="chat-1")

        assert json.loads(later.model_dump_json())["session_id"] == "chat-1"

    @pytest.mark.parametrize(
        "model", _response_models(), ids=lambda model: model.__name__
    )
    def test_a_response_keeps_its_fields_in_the_json_schema(
        self, model: type[ToolResponseBase]
    ):
        """The OpenAPI document and the frontend's types are built from it, and
        a return annotation on the serializer would replace it."""
        serialized = model.model_json_schema(mode="serialization")
        validated = model.model_json_schema(mode="validation")
        excluded = {name for name, field in model.model_fields.items() if field.exclude}

        assert set(serialized.get("properties", {})) == (
            set(validated.get("properties", {})) - excluded
        )


def _answering_tool(fails: bool) -> BaseTool:
    """A tool that answers with its session's id, or raises."""

    class _Answers(BaseTool):
        @property
        def name(self) -> str:
            return "answering_tool"

        @property
        def description(self) -> str:
            return "answers"

        @property
        def parameters(self) -> dict:
            return {"type": "object", "properties": {}}

        async def _execute(self, user_id, session, **kwargs):
            if fails:
                raise RuntimeError("the store is down")
            return ErrorResponse(message="No", session_id=session.session_id)

    return _Answers()


class TestGateEnforcement:
    """`BaseTool.execute` must consult the auto-mode gate, and must consult it
    AFTER the envelope check.

    Both are early-return refusals added at the same line by different PRs, so
    a merge can drop either without a single test going red.
    """

    @staticmethod
    def _spy_tool():
        class _Spy(BaseTool):
            def __init__(self) -> None:
                self.ran = False

            @property
            def name(self) -> str:
                return "bash_exec"

            @property
            def description(self) -> str:
                return "spy"

            @property
            def parameters(self) -> dict:
                return {"type": "object", "properties": {}}

            async def _execute(self, user_id, session, **kwargs):
                self.ran = True
                raise AssertionError("_execute must not run for a gated tool")

        return _Spy()

    @pytest.mark.asyncio
    async def test_a_gated_call_is_refused_and_never_executed(self):
        from backend.copilot.gate import Decision

        tool = self._spy_tool()
        with (
            patch(
                "backend.copilot.gate.check_action",
                new=AsyncMock(
                    return_value=Decision(
                        allowed=False, reason="needs your approval", review_id="r1"
                    )
                ),
            ),
        ):
            result = await tool.execute("u1", mock_session(session_id="s1"), "call-1")

        assert result.success is False
        assert tool.ran is False, "the gated tool's body executed anyway"

    @pytest.mark.asyncio
    async def test_the_envelope_refusal_precedes_the_gate(self):
        """A call the envelope refuses can never run, so spending a user's
        approval on it is wrong."""
        from backend.copilot.context import set_execution_context
        from backend.copilot.tree import TurnEnvelope

        tool = self._spy_tool()
        check = AsyncMock()
        set_execution_context(
            "u1",
            None,
            envelope=TurnEnvelope(
                tree_id="t", depth=1, tools=frozenset({"read_workspace_file"})
            ),
        )
        try:
            with patch("backend.copilot.gate.check_action", new=check):
                result = await tool.execute(
                    "u1", mock_session(session_id="s1"), "call-2"
                )
        finally:
            set_execution_context(None, None, envelope=None)

        assert result.success is False
        assert tool.ran is False
        check.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_a_crashing_gate_refuses_rather_than_runs(self):
        """A gate that crashes must not become a gate that passes."""
        tool = self._spy_tool()
        crash = AsyncMock(side_effect=RuntimeError("gate down"))
        with patch("backend.copilot.gate.check_action", new=crash):
            result = await tool.execute("u1", mock_session(session_id="s1"), "call-3")

        assert result.success is False
        assert tool.ran is False

    @pytest.mark.asyncio
    async def test_flag_off_writes_nothing(self):
        """Flag-off must be today's behaviour: no rule read, no review row,
        for a call every mode would otherwise stop."""
        calls: list[str] = []
        tool = self._recording_tool("post_to_chat_platform", calls)
        redis = AsyncMock()
        reviews = MagicMock()
        with (
            patch(
                "backend.copilot.gate.get_flag_variant",
                new=AsyncMock(return_value=False),
            ),
            patch("backend.copilot.gate.chat_rules.get_redis_async", new=redis),
            patch("backend.copilot.gate.review.review_db", new=reviews),
        ):
            await tool.execute("u1", ChatSession.new(user_id="u1", dry_run=False), "c")

        assert calls == ["run"]
        redis.assert_not_awaited()
        reviews.assert_not_called()

    @staticmethod
    def _recording_tool(tool_name: str, calls: list[str]):
        class _Recorder(BaseTool):
            @property
            def name(self) -> str:
                return tool_name

            @property
            def description(self) -> str:
                return "recorder"

            @property
            def parameters(self) -> dict:
                return {"type": "object", "properties": {}}

            async def _execute(self, user_id, session, **kwargs):
                calls.append("run")
                return ErrorResponse(message="ran", session_id=session.session_id)

        return _Recorder()


class TestTrialReads:
    @pytest.mark.asyncio
    async def test_a_tool_reads_the_trial_as_it_is_when_the_tool_runs(self):
        """A turn's setup shares one trial read; a tool run inside that block
        reads the trial again, so it acts on the trial as it is now."""
        at_the_start = MagicMock(spec=TrialState)
        when_the_tool_ran = MagicMock(spec=TrialState)
        read = AsyncMock(side_effect=[at_the_start, when_the_tool_ran])
        seen: list[TrialState | None] = []

        class _ReadsTheTrial(_HugeOutputTool):
            async def _execute(self, user_id, session, **kwargs) -> ToolResponseBase:
                seen.append(await shared_trial_read(user_id, read))
                return await super()._execute(user_id, session, **kwargs)

        session = mock_session()
        session.session_id = "s-1"
        with trial_reads_shared():
            assert await shared_trial_read("user-1", read) is at_the_start
            await _ReadsTheTrial(output_size=10).execute("user-1", session, "tc-trial")

        assert seen == [when_the_tool_ran]

    @pytest.mark.asyncio
    async def test_a_tool_reads_the_usage_state_as_it_is_when_the_tool_runs(self):
        """A turn's setup shares one usage-state read; a tool run inside that
        block reads it again, so a plan change mid-turn reaches the tool."""
        at_the_start = UsageActivationState(
            user_id="user-1", tier=SubscriptionTier.TRIAL, ready=True
        )
        when_the_tool_ran = UsageActivationState(
            user_id="user-1", tier=SubscriptionTier.PRO, ready=True
        )
        usage_db = MagicMock()
        usage_db.get_usage_activation_state = AsyncMock(
            side_effect=[at_the_start, when_the_tool_ran]
        )
        seen: list[UsageActivationState] = []

        class _ReadsTheUsageState(_HugeOutputTool):
            async def _execute(self, user_id, session, **kwargs) -> ToolResponseBase:
                seen.append(await get_ready_usage_state(user_id))
                return await super()._execute(user_id, session, **kwargs)

        session = mock_session()
        session.session_id = "s-1"
        with (
            patch(
                "backend.copilot.usage_activation.pro_activation_db",
                return_value=usage_db,
            ),
            trial_reads_shared(),
        ):
            assert await get_ready_usage_state("user-1") is at_the_start
            await _ReadsTheUsageState(output_size=10).execute(
                "user-1", session, "tc-usage"
            )

        assert seen == [when_the_tool_ran]


class TestPostHogToolSpans:
    """Every platform tool call, on either engine, is a PostHog ``$ai_span``
    in the reply's trace, and none carries the tool's input or output."""

    @staticmethod
    def _tool(response: ToolResponseBase | None = None, error: bool = False):
        class _Tool(BaseTool):
            @property
            def name(self) -> str:
                return "gmail_read"

            @property
            def description(self) -> str:
                return "reads mail"

            @property
            def parameters(self) -> dict:
                return {"type": "object", "properties": {}}

            async def _execute(self, user_id, session, **kwargs) -> ToolResponseBase:
                if error:
                    raise RuntimeError("could not read the inbox")
                assert response is not None
                return response

        return _Tool()

    @pytest.fixture
    def capture(self, mocker):
        set_turn_trace_id("turn-1")
        ai_spans.set_turn_span("turn-1")
        yield mocker.patch.object(ai_spans.posthog_client, "capture")
        set_turn_trace_id(None)
        ai_spans.set_turn_span(None)

    @pytest.mark.asyncio
    async def test_a_tool_call_is_a_span_without_its_input_or_output(self, capture):
        email_subject = "Subject: quarterly numbers"
        tool = self._tool(
            ToolResponseBase(type=ResponseType.NO_RESULTS, message=email_subject)
        )

        await tool.execute(
            "u1", mock_session(session_id="s1"), "call-1", query=email_subject
        )

        capture.assert_called_once()
        _, event, properties = capture.call_args.args
        assert event == "$ai_span"
        assert properties["$ai_span_name"] == "gmail_read"
        assert properties["$ai_trace_id"] == "turn-1"
        assert properties["$ai_parent_id"] == "turn-1"
        assert properties["$ai_session_id"] == "s1"
        assert properties["$ai_is_error"] is False
        assert email_subject not in repr(properties)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "error, reason",
        [
            ("missing_url", "missing_url"),
            ("No label named 'Invoices from Bob'", "ErrorResponse"),
            ("label_invoices_bob", "ErrorResponse"),
            (None, "ErrorResponse"),
        ],
    )
    async def test_a_tool_that_answers_with_an_error_failed_with_its_code_only(
        self, capture, error, reason
    ):
        """Only a code a tool declares says why it failed; anything else, even
        shaped like a code, can quote the user's mail."""
        tool = self._tool(
            ErrorResponse(message="no such label", error=error, session_id="s1")
        )

        await tool.execute("u1", mock_session(session_id="s1"), "call-1")

        properties = capture.call_args.args[2]
        assert properties["$ai_is_error"] is True
        assert properties["$ai_error"] == reason
        assert "label" not in repr(properties)

    @pytest.mark.asyncio
    async def test_a_real_tool_failing_in_its_own_words_sends_only_its_type(
        self, capture
    ):
        store = MagicMock()
        store.get_store_agents = AsyncMock(side_effect=DatabaseError("invoice_2026"))
        chat = mock_session(session_id="s1", expert_id=None)

        with patch("backend.copilot.tools.agent_search.store_db", return_value=store):
            result = await TOOL_REGISTRY["find_agent"].execute(
                "u1", chat, "call-1", query="q"
            )

        assert "invoice_2026" in result.output
        properties = capture.call_args.args[2]
        assert properties["$ai_is_error"] is True
        assert properties["$ai_error"] == "ErrorResponse"
        assert "invoice_2026" not in repr(properties)

    @pytest.mark.asyncio
    async def test_a_tool_the_session_disabled_failed_with_that_code(self, capture):
        tool = self._tool(ToolResponseBase(type=ResponseType.NO_RESULTS, message=""))

        with patch("backend.copilot.tools.base.gate_denied", return_value=True):
            result = await tool.execute("u1", mock_session(session_id="s1"), "call-1")

        assert result.success is False
        properties = capture.call_args.args[2]
        assert properties["$ai_is_error"] is True
        assert properties["$ai_error"] == "tool_disabled"

    @pytest.mark.asyncio
    async def test_a_call_waiting_for_an_approval_did_not_fail(self, capture):
        """An approval card is the user's decision to make, not the tool
        failing, so it must not count against the tool."""
        tool = self._tool(ToolResponseBase(type=ResponseType.NO_RESULTS, message=""))
        session = mock_session(session_id="s1")
        refusal = tool._refusal("call-1", session, "Needs your approval")
        with patch.object(tool, "_gate", new=AsyncMock(return_value=(refusal, False))):
            result = await tool.execute("u1", session, "call-1")

        assert result.success is False
        properties = capture.call_args.args[2]
        assert properties["$ai_is_error"] is False

    @pytest.mark.asyncio
    async def test_a_call_waiting_for_a_sign_in_did_not_fail(self, capture):
        tool = self._tool(ToolResponseBase(type=ResponseType.NO_RESULTS, message=""))

        with patch.object(
            type(tool), "requires_auth", new_callable=lambda: property(lambda _: True)
        ):
            result = await tool.execute(None, mock_session(session_id="s1"), "call-1")

        assert result.success is False
        properties = capture.call_args.args[2]
        assert properties["$ai_is_error"] is False

    @pytest.mark.asyncio
    async def test_a_tool_that_raises_failed_with_its_type_not_its_message(
        self, capture
    ):
        tool = self._tool(error=True)

        result = await tool.execute("u1", mock_session(session_id="s1"), "call-1")

        assert result.success is False
        properties = capture.call_args.args[2]
        assert properties["$ai_is_error"] is True
        assert properties["$ai_error"] == "RuntimeError"
        assert "inbox" not in repr(properties)


# ---------------------------------------------------------------------------
# The gate's traces of a Google call
# ---------------------------------------------------------------------------


class TestGateTracesOfGoogleCalls:
    """The supervisor and the content judge quote a call's arguments and
    result in prompts of their own, so for a Google call whatever they trace
    is redacted whole."""

    @staticmethod
    def _block_tool(provider: str | None, raises: bool = False):
        class _Block(BaseTool):
            @property
            def name(self) -> str:
                return "run_capability"

            @property
            def description(self) -> str:
                return "Runs a block"

            @property
            def parameters(self) -> dict:
                return {"type": "object", "properties": {}}

            async def _execute(self, user_id, session, **kwargs):
                if raises:
                    raise RuntimeError("could not read the email")
                return BlockOutputResponse(
                    message="ran",
                    block_id="b",
                    block_name="b",
                    outputs={"result": ["the email"]},
                    provider=provider,
                )

        return _Block()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "names_google_block, provider, fails, action_redacted, read_redacted",
        [
            (True, None, None, True, True),
            (False, "google", None, False, True),
            (False, None, None, False, False),
            (True, None, "running", True, True),
            (False, None, "running", False, False),
            (False, "google", "after", False, True),
        ],
        ids=[
            "names a Google block",
            "returns Google data",
            "neither",
            "names a Google block and fails",
            "fails",
            "fails after returning Google data",
        ],
    )
    async def test_redacted_while_the_gate_runs(
        self, names_google_block, provider, fails, action_redacted, read_redacted
    ):
        block = GmailReadBlock() if names_google_block else GetWikipediaSummaryBlock()
        traced: dict[str, object] = {}

        async def action(*args, **kwargs):
            traced["action"] = redact_google_data({"text": "the email"})
            return ALLOW

        async def read(*args, **kwargs):
            traced["read"] = redact_google_data({"text": "the email"})

        recorded = AsyncMock(
            side_effect=(
                RuntimeError("could not record the email") if fails == "after" else None
            )
        )
        with (
            patch("backend.copilot.gate.check_action", side_effect=action),
            patch(
                "backend.copilot.gate.reads.release_held_read",
                new=AsyncMock(return_value=None),
            ),
            patch("backend.copilot.gate.reads.screen_read", side_effect=read),
            patch("backend.copilot.tools.base._record_activity", new=recorded),
        ):
            await self._block_tool(provider, raises=fails == "running").execute(
                "u1", mock_session(session_id="s1"), "call-1", id=block.id
            )

        def expected(redacted: bool) -> dict[str, str]:
            return {"text": REDACTED if redacted else "the email"}

        assert traced == {
            "action": expected(action_redacted),
            "read": expected(read_redacted),
        }
        assert redact_google_data({"text": "the email"}) == expected(False)

    @pytest.mark.asyncio
    async def test_the_late_cut_of_a_google_output_is_redacted(self):
        """The SDK's late path cuts the output again before the model reads it."""
        seen: list[str] = []

        def cut(text: str, success: bool) -> str:
            seen.append(text[: len(text) // 2])
            return seen[-1]

        token = model_view.set(cut)
        try:
            with (
                patch(
                    "backend.copilot.gate.check_action",
                    new=AsyncMock(return_value=ALLOW),
                ),
                patch(
                    "backend.copilot.gate.reads.release_held_read",
                    new=AsyncMock(return_value=None),
                ),
                patch(
                    "backend.copilot.gate.reads.screen_read",
                    new=AsyncMock(return_value=None),
                ),
                patch("backend.copilot.tools.base._record_activity", new=AsyncMock()),
            ):
                await self._block_tool("google").execute(
                    "u1", mock_session(session_id="s1"), "call-1"
                )
        finally:
            model_view.reset(token)

        assert seen and redact_google_data({"o": seen[0]}) == {"o": REDACTED}


class TestPersistedGoogleOutputIsFlagged:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("google", [True, False])
    async def test_the_saved_file_says_whether_it_holds_google_data(self, google):
        manager = AsyncMock()
        with patch(
            "backend.copilot.tools.base.get_workspace_manager",
            new=AsyncMock(return_value=manager),
        ):
            await _persist_and_summarize(
                "A" * 200_000, "u1", "s1", "call-1", google_data=google
            )

        metadata = manager.write_file.await_args.kwargs["metadata"]
        assert metadata.get(GOOGLE_DATA_METADATA_KEY, False) is google


@pytest.mark.asyncio
async def test_each_tool_activity_event_is_keyed_by_an_id_of_its_own():
    """A tool's activity event is sent with an id minted for it, so the
    client's resend after a lost answer records it once; two events never
    share one."""
    database = AsyncMock()
    tool = MagicMock()
    tool.activity_event = MagicMock(
        side_effect=lambda **_: ActivityEventDraft(
            category="FILE", event_type="file.created", title="notes.txt"
        )
    )
    session = mock_session(session_id="s1", expert_id=None, organization_id=None)

    with patch("backend.copilot.tools.base.activity_event_db", return_value=database):
        for _ in range(2):
            await _record_activity(tool, "u1", session, MagicMock(), {})

    keys = [
        call.kwargs["event_id"]
        for call in database.create_activity_event.await_args_list
    ]
    assert len(set(keys)) == 2
    assert all(uuid.UUID(key).version == 4 for key in keys)
