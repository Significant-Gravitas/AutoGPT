"""Tests for run_sub_session + get_sub_session_result (queue-backed flow).

Sub-AutoPilots are enqueued on the copilot_execution RabbitMQ queue and
executed by any copilot_executor worker. The tools wait for completion
by subscribing to ``stream_registry`` for the sub's ChatSession. These
tests patch the three integration seams — ``enqueue_copilot_turn``,
``wait_for_session_result``, and ``stream_registry.create_session``
— to exercise the tool logic without needing RabbitMQ or Redis.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from backend.copilot import active_turns, turn_queue
from backend.copilot.constants import STREAM_ERROR_MARKER, STREAM_INCOMPLETE_MARKER
from backend.copilot.hidden_rows import HIDDEN_FROM_MODEL_KEY
from backend.copilot.legacy_first_turn_memory_test_data import (
    legacy_first_message,
    master_warm,
)
from backend.copilot.local_child_session import RUNTIME_MISMATCH
from backend.copilot.markers import append_error_marker
from backend.copilot.model import (
    ChatMessage,
    CloudExecutionTargetMetadata,
    LocalExecutionTargetMetadata,
)
from backend.copilot.permissions import CopilotPermissions
from backend.copilot.sdk.session_waiter import SessionResult
from backend.copilot.sdk.stream_accumulator import ToolCallEntry
from backend.copilot.stream_registry import CANCELLED_MESSAGE
from backend.copilot.tools import execute_tool
from backend.copilot.tools.local_pc_machine import (
    MachineNotConnectedError,
    MachineSessionBinding,
)
from backend.copilot.turn_ending import note_broke_off
from backend.data.workspace import WorkspaceFile

from ._test_data import mock_session
from .get_sub_session_result import GetSubSessionResultTool, _build_progress_snapshot
from .models import (
    DelegatedExpertInfo,
    ErrorResponse,
    SubSessionStatusResponse,
    WorkspaceFileInfoData,
)
from .run_sub_session import (
    MAX_SUB_SESSION_WAIT_SECONDS,
    RunSubSessionTool,
    apply_delegated_expert,
    list_sub_workspace_files,
    response_from_outcome,
)


def _session(
    user_id: str = "u",
    session_id: str = "s1",
    expert_id: str | None = None,
    origin: str | None = "interactive",
    organization_id: str | None = None,
    team_id: str | None = None,
) -> MagicMock:
    sess = MagicMock()
    sess.session_id = session_id
    sess.user_id = user_id
    sess.dry_run = False
    sess.organization_id = organization_id
    sess.team_id = team_id
    sess.metadata.llm_auth_provider = "platform"
    sess.metadata.llm_credential_id = None
    sess.metadata.origin = origin
    # Explicit: a bare MagicMock attribute is "not None", which would make a
    # legacy sub look like one with provenance and fail the creator check.
    sess.metadata.delegated_by_session_id = None
    sess.metadata.handed_off_from_expert_id = None
    sess.metadata.team_expert = False
    sess.expert_id = expert_id
    sess.is_multiplayer = False
    sess.external_team_id_restriction = None
    sess.messages = []
    return sess


@pytest.fixture(autouse=True)
def still_in_reach(monkeypatch):
    """Asked again after a wait. `otto_works_with_own_experts_test.py` has it say no."""
    for module in ("get_sub_session_result",):
        monkeypatch.setattr(
            f"backend.copilot.tools.{module}.still_reaches",
            AsyncMock(return_value=True),
        )


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def mock_queue(monkeypatch):
    """Patch the enqueue helpers + the stream-registry session creator at
    the source modules (session_waiter / get_sub_session_result) so tests
    don't need RabbitMQ or Redis. Returns a dict of the mocks so
    individual tests can assert on them.
    """
    enqueue_turn = AsyncMock()
    enqueue_cancel = AsyncMock()
    create_session = AsyncMock()
    monkeypatch.setattr(
        "backend.copilot.tools.get_sub_session_result.cancel_background_subtasks",
        AsyncMock(),
    )

    # run_sub_session reaches enqueue_copilot_turn / create_session via
    # session_waiter.run_copilot_turn_via_queue → schedule_turn → dispatch_turn.
    # Patch at the source modules (executor.utils for the queue publish,
    # stream_registry for the session-meta write) since neither
    # session_waiter nor schedule_turn holds a re-bound reference anymore.
    monkeypatch.setattr(
        "backend.copilot.executor.utils.enqueue_copilot_turn",
        enqueue_turn,
    )
    monkeypatch.setattr(
        "backend.copilot.tools.get_sub_session_result.enqueue_cancel_task",
        enqueue_cancel,
    )
    monkeypatch.setattr(
        "backend.copilot.stream_registry.create_session",
        create_session,
    )
    monkeypatch.setattr(
        "backend.copilot.executor.utils.chat_db",
        lambda: MagicMock(record_chat_session_turn=AsyncMock(return_value=True)),
    )
    return {
        "enqueue_turn": enqueue_turn,
        "enqueue_cancel": enqueue_cancel,
        "create_session": create_session,
    }


@pytest.fixture
def mock_waiter(monkeypatch):
    """Patch the queue-backed primitive and the lightweight waiter so
    tests can drive outcome + result deterministically. Returns the
    ``run_copilot_turn_via_queue`` mock (used by run_sub_session) and
    the ``wait_for_session_result`` mock (used by get_sub_session_result)
    wired to return ``("running", SessionResult())`` by default."""

    turn_mock = AsyncMock(return_value=("running", SessionResult()))
    result_mock = AsyncMock(return_value=("running", SessionResult()))
    monkeypatch.setattr(
        "backend.copilot.tools.run_sub_session.run_copilot_turn_via_queue",
        turn_mock,
    )
    monkeypatch.setattr(
        "backend.copilot.tools.get_sub_session_result.wait_for_session_result",
        result_mock,
    )
    # Single handle with both attrs for tests that only care about one.
    turn_mock.result_mock = result_mock
    return turn_mock


@pytest.fixture(autouse=True)
def stub_workspace_listing(monkeypatch):
    """Stub the authoritative sub workspace-file listing for every test.

    Default return is ``None`` so completed paths fall back to tool-call mining
    and never touch the workspace DB. Tests that exercise the listing override
    ``return_value``. A single mock backs both tool-module bindings so an
    override applies wherever the listing is read.
    """
    listing = AsyncMock(return_value=None)
    monkeypatch.setattr(
        "backend.copilot.tools.run_sub_session.list_sub_workspace_files",
        listing,
    )
    monkeypatch.setattr(
        "backend.copilot.tools.get_sub_session_result.list_sub_workspace_files",
        listing,
    )
    return listing


@pytest.fixture
def mock_model(monkeypatch):
    """Patch the model-layer helpers the tools call for session CRUD +
    ownership checks. The create side returns a fake ChatSession with a
    fresh uuid each call."""
    created: list[MagicMock] = []

    async def fake_create(
        user_id: str,
        *,
        dry_run: bool,
        organization_id: str | None = None,
        team_id: str | None = None,
        llm_auth_provider: str = "platform",
        llm_credential_id: str | None = None,
        expert_id: str | None = None,
        origin: str = "interactive",
        delegated_by_expert_id: str | None = None,
        delegated_by_session_id: str | None = None,
        inherited_autopilot_mode: str | None = None,
        text_only_result: bool = False,
        session_id: str | None = None,
        execution_target=None,
        for_workflow: bool = False,
    ):
        sess = MagicMock()
        sess.session_id = session_id or f"inner-{len(created) + 1}"
        sess.metadata.execution_target = execution_target
        sess.metadata.for_workflow = for_workflow
        sess.inherited_autopilot_mode = inherited_autopilot_mode
        sess.metadata.origin = origin
        sess.metadata.delegated_by_expert_id = delegated_by_expert_id
        sess.metadata.delegated_by_session_id = delegated_by_session_id
        sess.metadata.handed_off_from_expert_id = None
        sess.user_id = user_id
        sess.dry_run = dry_run
        sess.organization_id = organization_id
        sess.team_id = team_id
        sess.metadata.llm_auth_provider = llm_auth_provider
        sess.metadata.llm_credential_id = llm_credential_id
        sess.expert_id = expert_id
        sess.messages = []
        created.append(sess)
        return sess

    async def fake_get(session_id: str):
        for s in created:
            if s.session_id == session_id:
                return s
        return None

    # The tool modules bind these names at import time, so patch the
    # local module bindings (not the source in backend.copilot.model).
    monkeypatch.setattr(
        "backend.copilot.tools.run_sub_session.create_chat_session", fake_create
    )
    monkeypatch.setattr(
        "backend.copilot.tools.run_sub_session.get_chat_session", fake_get
    )
    for module in ("get_sub_session_result", "stopped_sub_session"):
        monkeypatch.setattr(
            f"backend.copilot.tools.{module}.get_chat_session", fake_get
        )
    return {"created": created, "get": fake_get}


def _local_target(grant: str = "parent-grant") -> LocalExecutionTargetMetadata:
    return LocalExecutionTargetMetadata(
        machine_id="machine-1",
        directory_ref="dir-1",
        allowed_root="/work",
        root_fingerprint="a" * 64,
        root_grant=grant,
        revision=1,
    )


@pytest.fixture
def computer(monkeypatch):
    """The parent's computer, answering a child's attach with its own grant."""
    mod = "backend.copilot.local_child_session"

    async def attach(presence, *, session_id, parent_session_id, parent_root_grant):
        assert parent_root_grant == "parent-grant"
        return MachineSessionBinding(
            session_id=session_id,
            allowed_root="/work",
            fingerprint="a" * 64,
            revision=1,
            root_grant=f"grant-for-{session_id}",
        )

    detach = AsyncMock()
    monkeypatch.setattr(
        f"{mod}.is_local_executor_enabled", AsyncMock(return_value=True)
    )
    presence = MagicMock()
    presence.hello = {"capabilities": ["directory_browse", "attach_from_parent"]}
    monkeypatch.setattr(f"{mod}.get_machine_presence", AsyncMock(return_value=presence))
    monkeypatch.setattr(f"{mod}.attach_child_machine_session", attach)
    monkeypatch.setattr(f"{mod}.detach_machine_session", detach)
    monkeypatch.setattr(f"{mod}.require_computers", AsyncMock())
    monkeypatch.setattr(f"{mod}.delete_chat_session", AsyncMock())
    monkeypatch.setattr(
        f"{mod}.get_chat_session_metadata", AsyncMock(return_value=None)
    )
    return MagicMock(detach=detach)


# ---------------------------------------------------------------------------
# RunSubSessionTool
# ---------------------------------------------------------------------------


class TestRunSubSession:
    @pytest.mark.asyncio
    async def test_missing_prompt_returns_error(self):
        r = await RunSubSessionTool()._execute(
            user_id="u", session=_session(), prompt=""
        )
        assert isinstance(r, ErrorResponse)

    @pytest.mark.asyncio
    async def test_no_user_returns_error(self):
        r = await RunSubSessionTool()._execute(
            user_id=None, session=_session(), prompt="hi"
        )
        assert isinstance(r, ErrorResponse)

    @pytest.mark.asyncio
    async def test_resume_with_other_users_session_id_rejected(
        self, monkeypatch, mock_queue, mock_waiter
    ):
        """Ownership must be re-verified when the caller passes a resume id."""
        foreign = MagicMock(session_id="alien-sess", user_id="not-caller", messages=[])

        async def fake_get(session_id: str):
            if session_id == "alien-sess":
                return foreign
            return None

        monkeypatch.setattr(
            "backend.copilot.tools.run_sub_session.get_chat_session", fake_get
        )

        r = await RunSubSessionTool()._execute(
            user_id="alice",
            session=_session("alice"),
            prompt="continue",
            sub_autopilot_session_id="alien-sess",
        )
        assert isinstance(r, ErrorResponse)
        assert "is not a session you own" in r.message
        mock_queue["enqueue_turn"].assert_not_awaited()

    @pytest.mark.asyncio
    async def test_the_result_carries_the_tree_state(
        self, monkeypatch, mock_queue, mock_waiter, mock_model
    ):
        """The parent decides its next spawn from numbers, not a guess."""
        monkeypatch.setattr(
            "backend.copilot.tools.run_sub_session.build_spawn_state_note",
            AsyncMock(return_value=" TREE-STATE"),
        )
        r = await RunSubSessionTool()._execute(
            user_id="alice",
            session=_session("alice"),
            prompt="hi",
            wait_for_result=0,
        )
        assert r.message.endswith(" TREE-STATE")

    @pytest.mark.asyncio
    async def test_propagates_dry_run_to_sub(self, mock_queue, mock_waiter, mock_model):
        """Fresh sub-session must inherit the parent's dry_run flag."""
        parent = _session("alice")
        parent.dry_run = True
        await RunSubSessionTool()._execute(
            user_id="alice",
            session=parent,
            prompt="hi",
            wait_for_result=0,  # skip the wait helper for this assertion
        )
        assert mock_model["created"], "create_chat_session was never awaited"
        assert mock_model["created"][0].dry_run is True

    @pytest.mark.asyncio
    @pytest.mark.parametrize("parent_origin", ["automation", "interactive"])
    async def test_fresh_sub_is_always_an_automation(
        self, parent_origin, mock_queue, mock_waiter, mock_model
    ):
        """A sub is machine-driven whatever opened it.

        Its prompt is written by the parent model, not typed by the user, and
        nothing restricts which tools it may call — so inheriting an
        ``interactive`` origin would let a parent that read attacker-supplied
        content reach the staffing tools one hop from the gate that refuses
        them directly.
        """
        await RunSubSessionTool()._execute(
            user_id="alice",
            session=_session("alice", origin=parent_origin),
            prompt="hi",
            wait_for_result=0,
        )
        assert mock_model["created"], "create_chat_session was never awaited"
        assert mock_model["created"][0].metadata.origin == "automation"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("for_workflow", [True, False])
    async def test_fresh_sub_of_a_workflows_chat_is_one_too(
        self, for_workflow, mock_queue, mock_waiter, mock_model
    ):
        parent = _session("alice")
        parent.metadata.for_workflow = for_workflow
        await RunSubSessionTool()._execute(
            user_id="alice", session=parent, prompt="hi", wait_for_result=0
        )
        assert mock_model["created"][0].metadata.for_workflow is for_workflow

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "parent_mode, source_platform, expected",
        [
            ("ask_first", None, "ask_first"),
            ("unsupervised", None, "unsupervised"),
            (None, None, "auto"),
            # A linked chat's gate runs in auto, whatever it stored.
            ("ask_first", "telegram", "auto"),
        ],
    )
    async def test_fresh_sub_starts_in_the_mode_its_parent_s_gate_enforces(
        self,
        parent_mode,
        source_platform,
        expected,
        mock_queue,
        mock_waiter,
        mock_model,
    ):
        """A sub starts in the mode its parent's gate enforces."""
        parent = _session("alice")
        parent.metadata.autopilot_mode = parent_mode
        parent.metadata.source_platform = source_platform
        await RunSubSessionTool()._execute(
            user_id="alice", session=parent, prompt="hi", wait_for_result=0
        )
        assert mock_model["created"][0].inherited_autopilot_mode == expected

    @pytest.mark.asyncio
    async def test_fresh_sub_inherits_expert_scope(
        self, mock_queue, mock_waiter, mock_model
    ):
        parent = _session("alice", expert_id="expert-a")

        await RunSubSessionTool()._execute(
            user_id="alice",
            session=parent,
            prompt="hi",
            wait_for_result=0,
        )

        assert mock_model["created"][0].expert_id == "expert-a"

    @pytest.mark.asyncio
    async def test_resume_rejects_different_expert_scope(
        self, monkeypatch, mock_queue, mock_waiter
    ):
        other_scope = _session("alice", "other-session", expert_id="expert-b")

        async def fake_get(_session_id: str):
            return other_scope

        monkeypatch.setattr(
            "backend.copilot.tools.run_sub_session.get_chat_session", fake_get
        )

        result = await RunSubSessionTool()._execute(
            user_id="alice",
            session=_session("alice", expert_id="expert-a"),
            prompt="continue",
            sub_autopilot_session_id="other-session",
        )

        assert isinstance(result, ErrorResponse)
        assert "current memory scope" in result.message
        mock_queue["enqueue_turn"].assert_not_awaited()

    @pytest.mark.asyncio
    async def test_resume_rejects_mismatched_origin(
        self, monkeypatch, mock_queue, mock_waiter
    ):
        """Resuming must hold the line the fresh-sub branch holds.

        Subs are created as automations, so only a sub may be resumed as one.
        Naming an interactive session the caller happens to own would run the
        machine-authored prompt under the origin
        ``autopilot_session_guard`` lets reach the staffing tools.
        """
        interactive_sub = _session("alice", "other-session", origin="interactive")
        # Passes the creator check so the origin check is what refuses.
        interactive_sub.metadata.delegated_by_session_id = "s1"

        async def fake_get(_session_id: str):
            return interactive_sub

        monkeypatch.setattr(
            "backend.copilot.tools.run_sub_session.get_chat_session", fake_get
        )

        result = await RunSubSessionTool()._execute(
            user_id="alice",
            session=_session("alice", origin="interactive"),
            prompt="continue",
            sub_autopilot_session_id="other-session",
        )

        assert isinstance(result, ErrorResponse)
        assert "started by a person" in result.message
        mock_queue["enqueue_turn"].assert_not_awaited()

    @pytest.mark.asyncio
    async def test_resume_accepts_legacy_sub_without_origin(
        self, monkeypatch, mock_queue, mock_waiter
    ):
        """A sub started before ``origin`` shipped reads back as ``None``.

        Every parent that stored a sub session id and re-feeds it holds one of
        those, so refusing an unknown origin here would break live sub-sessions
        to close a hole they never opened — the staffing guard is where an
        unknown origin fails closed instead.
        """
        legacy_sub = _session("alice", "other-session", origin=None)
        legacy_sub.messages = []
        # Deliberately no provenance: this is the pre-provenance sub the
        # resume path has to keep accepting at deploy.
        assert legacy_sub.metadata.delegated_by_session_id is None

        async def fake_get(_session_id: str):
            return legacy_sub

        monkeypatch.setattr(
            "backend.copilot.tools.run_sub_session.get_chat_session", fake_get
        )

        result = await RunSubSessionTool()._execute(
            user_id="alice",
            session=_session("alice", origin="automation"),
            prompt="continue",
            sub_autopilot_session_id="other-session",
            wait_for_result=0,
        )

        assert not isinstance(result, ErrorResponse)
        assert mock_waiter.await_args.kwargs["session_id"] == "other-session"

    @pytest.mark.asyncio
    async def test_resume_requires_the_creating_session(
        self, monkeypatch, mock_queue, mock_waiter
    ):
        """Same scope is not enough: a sibling (or the sub itself) must not be
        able to queue a prompt into a sub it did not open."""
        someone_elses_sub = _session("alice", "other-session", origin="automation")
        someone_elses_sub.metadata.delegated_by_session_id = "sibling-session"

        async def fake_get(_session_id: str):
            return someone_elses_sub

        monkeypatch.setattr(
            "backend.copilot.tools.run_sub_session.get_chat_session", fake_get
        )

        result = await RunSubSessionTool()._execute(
            user_id="alice",
            session=_session("alice", "s1", origin="automation"),
            prompt="continue",
            sub_autopilot_session_id="other-session",
        )

        assert isinstance(result, ErrorResponse)
        assert "not started by this session" in result.message
        mock_queue["enqueue_turn"].assert_not_awaited()

    @pytest.mark.asyncio
    async def test_fresh_sub_records_its_creator(
        self, mock_queue, mock_waiter, mock_model
    ):
        await RunSubSessionTool()._execute(
            user_id="alice",
            session=_session("alice", "s1", expert_id="expert-a"),
            prompt="do it",
            wait_for_result=0,
        )
        created = mock_model["created"][0]
        assert created.metadata.delegated_by_session_id == "s1"
        assert created.metadata.delegated_by_expert_id == "expert-a"

    @pytest.mark.asyncio
    async def test_forwards_parent_permissions_to_queue(
        self, monkeypatch, mock_queue, mock_waiter, mock_model
    ):
        """The parent's CopilotPermissions must be passed through to the
        queue primitive so the worker applies the same filter, less
        render_ui: the parent keeps only the sub's text."""

        perms = CopilotPermissions(
            tools=["run_block", "render_ui"], tools_exclude=False
        )
        monkeypatch.setattr(
            "backend.copilot.tools.run_sub_session.get_current_permissions",
            lambda: perms,
        )
        await RunSubSessionTool()._execute(
            user_id="alice",
            session=_session("alice"),
            prompt="hi",
            wait_for_result=0,
        )
        mock_waiter.assert_awaited_once()
        assert mock_waiter.await_args.kwargs["permissions"] == CopilotPermissions(
            tools=["run_block"], tools_exclude=False
        )

    @pytest.mark.asyncio
    async def test_sub_message_carries_parent_provenance(
        self, mock_queue, mock_waiter, mock_model
    ):
        """A plain Otto parent stamps its session with no expert, so the
        sub's thread can link back and label the sender as Otto."""
        await RunSubSessionTool()._execute(
            user_id="alice",
            session=_session("alice", session_id="s-parent"),
            prompt="hi",
            wait_for_result=0,
        )
        assert mock_waiter.await_args.kwargs["message_metadata"] == {
            "from_session_id": "s-parent",
            "from_expert_id": None,
        }

    @pytest.mark.asyncio
    async def test_wait_for_result_zero_returns_running(
        self, mock_queue, mock_waiter, mock_model
    ):
        """wait_for_result=0 still dispatches the job (so the sub starts)
        but the primitive returns 'running' immediately because timeout=0,
        and the tool surfaces that to the caller."""
        r = await RunSubSessionTool()._execute(
            user_id="alice",
            session=_session("alice"),
            prompt="hi",
            wait_for_result=0,
        )
        assert isinstance(r, SubSessionStatusResponse)
        assert r.status == "running"
        assert r.sub_session_id == r.sub_autopilot_session_id == "inner-1"
        assert r.sub_autopilot_session_link == (
            "/copilot?organizationId=__personal__&teamId=__org_home__&sessionId=inner-1"
        )
        mock_waiter.assert_awaited_once()
        assert mock_waiter.await_args.kwargs["timeout"] == 0

    @pytest.mark.asyncio
    async def test_wait_for_result_completed_returns_final_response(
        self, mock_queue, mock_waiter, mock_model
    ):
        """When the queue primitive returns 'completed' + a SessionResult,
        the tool surfaces response_text directly — no DB round-trip
        needed for the content."""

        res = SessionResult()
        res.response_text = "the answer"
        res.tool_calls = [
            ToolCallEntry(
                tool_call_id="tc-1",
                tool_name="foo",
                input={"x": 1},
                output="ok",
                success=True,
            )
        ]
        mock_waiter.return_value = ("completed", res)

        r = await RunSubSessionTool()._execute(
            user_id="alice",
            session=_session("alice"),
            prompt="hi",
            wait_for_result=60,
        )
        assert isinstance(r, SubSessionStatusResponse)
        assert r.status == "completed"
        assert r.response == "the answer"
        assert r.sub_tool_call_count == 1
        mock_waiter.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_a_large_sub_tool_output_does_not_come_back(
        self, mock_queue, mock_waiter, mock_model
    ):
        """``BaseTool.execute`` serialises this whole model into the parent's
        context, so the hand-back's serialised size is the thing to pin."""
        res = SessionResult()
        res.response_text = "read the schema, wrote the graph"
        res.tool_calls = [
            ToolCallEntry(
                tool_call_id="tc-1",
                tool_name="get_block_schema",
                input={"block_id": "b-1"},
                output="SCHEMA_BODY_" + ("x" * 200_000),
                success=True,
            )
        ]
        mock_waiter.return_value = ("completed", res)

        r = await RunSubSessionTool()._execute(
            user_id="alice",
            session=_session("alice"),
            prompt="build it",
            wait_for_result=60,
        )
        assert isinstance(r, SubSessionStatusResponse)
        assert r.status == "completed"
        serialised = r.model_dump_json(exclude_none=True)
        assert "SCHEMA_BODY_" not in serialised
        assert len(serialised) < 2_000, f"hand-back grew to {len(serialised)} chars"
        assert r.sub_tool_call_count == 1

    @pytest.mark.asyncio
    async def test_a_completed_run_with_no_tool_calls_reports_zero(
        self, mock_queue, mock_waiter, mock_model
    ):
        """``BaseTool.execute`` serialises with ``exclude_none=True``, so a
        None count would drop the field and read as "not applicable" rather
        than "the sub used no tools"."""
        res = SessionResult()
        res.response_text = "answered from what I already knew"
        res.tool_calls = []
        mock_waiter.return_value = ("completed", res)

        r = await RunSubSessionTool()._execute(
            user_id="alice",
            session=_session("alice"),
            prompt="what is 2+2",
            wait_for_result=60,
        )
        assert isinstance(r, SubSessionStatusResponse)
        assert r.status == "completed"
        assert r.sub_tool_call_count == 0
        assert "sub_tool_call_count" in r.model_dump_json(exclude_none=True)

    @pytest.mark.asyncio
    async def test_completed_surfaces_workspace_file_manifest(
        self, mock_queue, mock_waiter, mock_model, stub_workspace_listing
    ):
        """On completion run_sub_session reads the authoritative workspace
        listing for the sub and surfaces it as sub_workspace_files."""

        res = SessionResult()
        res.response_text = "delivered in the docs, what's next?"
        mock_waiter.return_value = ("completed", res)
        stub_workspace_listing.return_value = [
            WorkspaceFileInfoData(
                file_id="file-1",
                name="PLAN.md",
                path="/sessions/inner-1/PLAN.md",
                mime_type="text/markdown",
                size_bytes=14563,
            )
        ]

        r = await RunSubSessionTool()._execute(
            user_id="alice",
            session=_session("alice"),
            prompt="audit the platform",
            wait_for_result=60,
        )
        assert isinstance(r, SubSessionStatusResponse)
        assert r.status == "completed"
        stub_workspace_listing.assert_awaited_once_with("alice", "inner-1")
        assert r.sub_workspace_files is not None
        assert r.sub_workspace_files[0].path == "/sessions/inner-1/PLAN.md"
        assert "workspace file" in (r.message or "")

    @pytest.mark.asyncio
    async def test_queued_outcome_surfaces_queued_status(
        self, mock_queue, mock_waiter, mock_model
    ):
        """When the shared primitive reports the target session already has
        a turn running, the tool surfaces ``status='queued'`` so the LLM can
        decide whether to poll or move on."""

        queued_res = SessionResult(queued=True, pending_buffer_length=2)
        mock_waiter.return_value = ("queued", queued_res)

        r = await RunSubSessionTool()._execute(
            user_id="alice",
            session=_session("alice"),
            prompt="please do another thing",
            wait_for_result=0,
        )
        assert isinstance(r, SubSessionStatusResponse)
        assert r.status == "queued"
        assert r.sub_session_id == "inner-1"
        assert "queued" in (r.message or "").lower()

    @pytest.mark.asyncio
    async def test_wait_clamps_above_maximum(self, mock_queue, mock_waiter, mock_model):
        """wait_for_result values above the cap are clamped before being
        passed to the queue primitive."""
        await RunSubSessionTool()._execute(
            user_id="alice",
            session=_session("alice"),
            prompt="hi",
            wait_for_result=MAX_SUB_SESSION_WAIT_SECONDS + 999,
        )
        mock_waiter.assert_awaited_once()
        assert mock_waiter.await_args.kwargs["timeout"] == MAX_SUB_SESSION_WAIT_SECONDS


# ---------------------------------------------------------------------------
# GetSubSessionResultTool
# ---------------------------------------------------------------------------


_TEAM = ("org-1", "team-1")
_HOME = ("org-1", None)
_PERSONAL = ("alices-org", "alices-team")


class TestSubSessionRuntime:
    """A helper chat runs on the computer and in the folder of the chat that
    started it, and is never opened in the cloud instead."""

    @pytest.mark.asyncio
    async def test_a_local_parent_starts_its_helper_in_the_same_folder(
        self, mock_queue, mock_waiter, mock_model, computer
    ):
        parent = _session("alice")
        parent.metadata.execution_target = _local_target()
        await RunSubSessionTool()._execute(
            user_id="alice", session=parent, prompt="hi", wait_for_result=0
        )
        child = mock_model["created"][0]
        target = child.metadata.execution_target
        assert isinstance(target, LocalExecutionTargetMetadata)
        assert target.machine_id == "machine-1"
        assert target.allowed_root == "/work"
        assert target.root_grant == f"grant-for-{child.session_id}"
        assert child.session_id != "inner-1"  # the id the computer attached
        # The helper's turn is queued on the id the computer knows.
        assert mock_waiter.await_args.kwargs["session_id"] == (child.session_id)
        computer.detach.assert_awaited_once()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("background", [False, True])
    async def test_otto_is_told_which_folders_the_helper_lacks(
        self, monkeypatch, mock_queue, mock_waiter, mock_model, computer, background
    ):
        module = "backend.copilot.tools.run_sub_session"
        note = AsyncMock(return_value=" LACKS /data")
        monkeypatch.setattr(f"{module}.missing_folders_note", note)
        monkeypatch.setattr(
            f"{module}.start_background_subtask",
            AsyncMock(
                return_value=MagicMock(
                    outcome=None, child_session_id="inner-1", id="task-1"
                )
            ),
        )
        parent = _session("alice")
        result = await RunSubSessionTool()._execute(
            user_id="alice",
            session=parent,
            prompt="hi",
            wait_for_result=0,
            background=background,
        )
        assert result.message.endswith(" LACKS /data")
        assert note.await_args is not None
        assert note.await_args.args[:2] == ("alice", parent)

    @pytest.mark.asyncio
    async def test_a_cloud_parent_starts_its_helper_in_the_cloud(
        self, mock_queue, mock_waiter, mock_model, computer
    ):
        await RunSubSessionTool()._execute(
            user_id="alice", session=_session("alice"), prompt="hi", wait_for_result=0
        )
        assert mock_model["created"][0].metadata.execution_target is None
        computer.detach.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_an_offline_computer_refuses_and_starts_nothing_in_the_cloud(
        self, monkeypatch, mock_queue, mock_waiter, mock_model, computer
    ):
        monkeypatch.setattr(
            "backend.copilot.local_child_session.get_machine_presence",
            AsyncMock(side_effect=MachineNotConnectedError("OFFLINE", "off")),
        )
        parent = _session("alice")
        parent.metadata.execution_target = _local_target()
        result = await RunSubSessionTool()._execute(
            user_id="alice", session=parent, prompt="hi", wait_for_result=0
        )
        assert isinstance(result, ErrorResponse)
        assert "isn't connected" in result.message
        assert mock_model["created"] == []
        mock_waiter.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("parent_target", "helper_target"),
        [
            (_local_target(), None),
            (_local_target(), CloudExecutionTargetMetadata()),
            (None, _local_target()),
        ],
    )
    async def test_a_helper_from_another_runtime_cannot_be_resumed(
        self, monkeypatch, mock_queue, mock_waiter, parent_target, helper_target
    ):
        helper = _session("alice", "helper-1", origin="automation")
        helper.metadata.delegated_by_session_id = "s1"
        helper.metadata.execution_target = helper_target

        async def fake_get(_session_id: str):
            return helper

        monkeypatch.setattr(
            "backend.copilot.tools.run_sub_session.get_chat_session", fake_get
        )
        parent = _session("alice", "s1", origin="automation")
        parent.metadata.execution_target = parent_target
        result = await RunSubSessionTool()._execute(
            user_id="alice",
            session=parent,
            prompt="continue",
            sub_autopilot_session_id="helper-1",
        )
        assert isinstance(result, ErrorResponse)
        assert result.message == RUNTIME_MISMATCH
        mock_waiter.assert_not_called()


class TestGetSubSessionResult:
    @pytest.mark.asyncio
    async def test_missing_id_returns_error(self):
        r = await GetSubSessionResultTool()._execute(
            user_id="u", session=_session(), sub_session_id=""
        )
        assert isinstance(r, ErrorResponse)

    @pytest.mark.asyncio
    async def test_unknown_id_returns_error(self, monkeypatch):
        async def none_get(_sid):
            return None

        monkeypatch.setattr(
            "backend.copilot.tools.get_sub_session_result.get_chat_session",
            none_get,
        )
        r = await GetSubSessionResultTool()._execute(
            user_id="u", session=_session(), sub_session_id="missing"
        )
        assert isinstance(r, ErrorResponse)
        assert "No sub-session with id missing" in r.message

    @pytest.mark.asyncio
    async def test_other_user_cannot_access(self, monkeypatch):
        """Cross-user lookups are indistinguishable from 'not found'."""
        foreign = MagicMock(
            user_id="bob",
            organization_id=None,
            team_id=None,
            expert_id=None,
            messages=[],
        )

        async def foreign_get(_sid):
            return foreign

        monkeypatch.setattr(
            "backend.copilot.tools.get_sub_session_result.get_chat_session",
            foreign_get,
        )
        r = await GetSubSessionResultTool()._execute(
            user_id="alice", session=_session("alice"), sub_session_id="bobs-sess"
        )
        assert isinstance(r, ErrorResponse)
        assert "No sub-session" in r.message

    @pytest.mark.asyncio
    async def test_other_expert_scope_cannot_access(self, monkeypatch):
        other_scope = _session("alice", "expert-b-session", expert_id="expert-b")
        other_scope.messages = []

        async def fake_get(_sid):
            return other_scope

        monkeypatch.setattr(
            "backend.copilot.tools.get_sub_session_result.get_chat_session",
            fake_get,
        )

        result = await GetSubSessionResultTool()._execute(
            user_id="alice",
            session=_session("alice", expert_id="expert-a"),
            sub_session_id="expert-b-session",
        )

        assert isinstance(result, ErrorResponse)
        assert "No sub-session" in result.message

    @pytest.mark.asyncio
    async def test_wait_returns_running(self, monkeypatch, mock_waiter):
        sub = MagicMock(
            user_id="alice",
            organization_id=None,
            team_id=None,
            expert_id=None,
            messages=[],
        )
        sub.metadata.delegated_by_session_id = None
        sub.metadata.team_expert = False

        async def fake_get(_sid):
            return sub

        async def no_active_session(_sid):
            return None

        monkeypatch.setattr(
            "backend.copilot.tools.get_sub_session_result.get_chat_session",
            fake_get,
        )
        monkeypatch.setattr(
            "backend.copilot.tools.get_sub_session_result.stream_registry.get_session",
            no_active_session,
        )

        r = await GetSubSessionResultTool()._execute(
            user_id="alice",
            session=_session("alice"),
            sub_session_id="inner-7",
            wait_if_running=30,
        )
        assert isinstance(r, SubSessionStatusResponse)
        assert r.status == "running"
        assert r.sub_session_id == "inner-7"
        mock_waiter.result_mock.assert_awaited_once()
        assert "Nothing wakes this chat" in (r.message or "")
        assert "wait_if_running" in (r.message or "")

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("kwargs", "expected"),
        [
            ({}, 60),
            ({"wait_if_running": 30}, 30),
            ({"wait_for_result": 25}, 25),
            ({"wait_for_result": 25, "wait_if_running": 10}, 10),
            ({"wait_for_result": 0}, 0),
            # As text, which a model may send.
            ({"wait_for_result": "25"}, 25),
            ({"wait_if_running": "0", "wait_for_result": "25"}, 0),
            ({"wait_for_result": "a minute"}, 60),
            ({"wait_for_result": ""}, 60),
            ({"wait_for_result": "nan"}, 60),
            ({"wait_if_running": [], "wait_for_result": 25}, 25),
            ({"wait_if_running": {"seconds": 5}}, 60),
            # Too large for a float, or for the limits.
            ({"wait_if_running": 10**400}, None),
            ({"wait_if_running": -(10**400)}, 0),
            ({"wait_if_running": "1e400"}, None),
            ({"wait_if_running": "-1e400"}, 0),
            ({"wait_for_result": MAX_SUB_SESSION_WAIT_SECONDS + 999}, None),
        ],
    )
    async def test_wait_argument_and_its_alias(
        self, monkeypatch, mock_waiter, kwargs, expected
    ):
        """wait_for_result (the name run_sub_session and delegate_to_expert
        use) is honoured instead of silently ignored; wait_if_running wins
        when both are given; the default stays 60; the cap still applies."""
        sub = mock_session(
            user_id="alice",
            expert_id=None,
            organization_id=None,
            team_id=None,
            messages=[],
        )
        sub.metadata.delegated_by_session_id = None
        sub.metadata.handed_off_from_expert_id = None

        async def fake_get(_sid):
            return sub

        async def no_active_session(_sid):
            return None

        monkeypatch.setattr(
            "backend.copilot.tools.get_sub_session_result.get_chat_session",
            fake_get,
        )
        monkeypatch.setattr(
            "backend.copilot.tools.get_sub_session_result.stream_registry.get_session",
            no_active_session,
        )

        await GetSubSessionResultTool()._execute(
            user_id="alice",
            session=_session("alice"),
            sub_session_id="inner-7",
            **kwargs,
        )
        if expected == 0:
            # A zero wait is a pure status check: the waiter is skipped.
            mock_waiter.result_mock.assert_not_awaited()
            return
        mock_waiter.result_mock.assert_awaited_once()
        want = MAX_SUB_SESSION_WAIT_SECONDS if expected is None else expected
        assert mock_waiter.result_mock.await_args.kwargs["timeout"] == want

    @pytest.mark.parametrize(
        "sub_session_id, alias, expected",
        [
            ("", " inner-7 ", "inner-7"),
            # A blank sub_session_id doesn't hide a valid alias.
            ("   ", "inner-7", "inner-7"),
            # Given both, sub_session_id wins.
            ("inner-7", "inner-other", "inner-7"),
            # A model may send null for the name it doesn't use.
            (None, "inner-7", "inner-7"),
            ("inner-7", None, "inner-7"),
        ],
    )
    @pytest.mark.asyncio
    async def test_the_sub_can_be_named_the_way_run_sub_session_returns_it(
        self, monkeypatch, mock_waiter, sub_session_id, alias, expected
    ):
        """#17260: run_sub_session hands the id back as sub_autopilot_session_id,
        and the description says that name works here too, so a model copying
        it into the poll must reach the sub rather than get 'required'."""
        sub = MagicMock(
            user_id="alice",
            organization_id=None,
            team_id=None,
            expert_id=None,
            messages=[],
        )
        sub.metadata.delegated_by_session_id = None
        sub.metadata.team_expert = False
        looked_up: list[str] = []

        async def fake_get(sid):
            looked_up.append(sid)
            return sub

        async def no_active_session(_sid):
            return None

        monkeypatch.setattr(
            "backend.copilot.tools.get_sub_session_result.get_chat_session",
            fake_get,
        )
        monkeypatch.setattr(
            "backend.copilot.tools.get_sub_session_result.stream_registry.get_session",
            no_active_session,
        )

        r = await GetSubSessionResultTool()._execute(
            user_id="alice",
            session=_session("alice"),
            sub_session_id=sub_session_id,
            sub_autopilot_session_id=alias,
            wait_if_running=30,
        )

        assert isinstance(r, SubSessionStatusResponse)
        assert r.sub_session_id == expected
        assert looked_up == [expected]

    @pytest.mark.asyncio
    async def test_null_under_both_names_asks_for_the_id(self):
        r = await GetSubSessionResultTool()._execute(
            user_id="alice",
            session=_session("alice"),
            sub_session_id=None,
            sub_autopilot_session_id=None,
        )

        assert isinstance(r, ErrorResponse)
        assert r.message == "sub_session_id is required"

    @pytest.mark.parametrize("name", ["sub_session_id", "sub_autopilot_session_id"])
    @pytest.mark.parametrize(
        "caller_in, owner, sub_in, readable",
        [
            pytest.param(_TEAM, "alice", _TEAM, True, id="same-team"),
            pytest.param(_TEAM, "alice", ("org-1", "team-2"), False, id="another-team"),
            pytest.param(_TEAM, "alice", ("org-1", None), False, id="the-orgs-home"),
            pytest.param(_TEAM, "alice", ("org-2", "team-3"), False, id="another-org"),
            pytest.param(_TEAM, "alice", _PERSONAL, False, id="personal-from-a-team"),
            pytest.param(_TEAM, "alice", (None, None), False, id="no-org"),
            pytest.param(_TEAM, "bob", _TEAM, False, id="a-teammates"),
            pytest.param(_HOME, "alice", _HOME, True, id="orgs-home"),
            # Neither is in a team, so only the organization tells them apart.
            pytest.param(_HOME, "alice", ("org-2", None), False, id="another-home"),
            pytest.param(_PERSONAL, "alice", _PERSONAL, True, id="personal"),
            pytest.param(_PERSONAL, "alice", _TEAM, False, id="a-teams-from-personal"),
        ],
    )
    @pytest.mark.asyncio
    async def test_either_name_reads_only_the_callers_own_workspace(
        self,
        monkeypatch,
        mock_waiter,
        name,
        caller_in,
        owner,
        sub_in,
        readable,
    ):
        """A sub in another workspace than the chat's, or somebody else's,
        answers as one that doesn't exist, whichever name its id comes under,
        and is not cancelled."""
        sub = _session(owner, "inner-7", organization_id=sub_in[0], team_id=sub_in[1])
        cancel = AsyncMock()
        monkeypatch.setattr(
            "backend.copilot.tools.get_sub_session_result.get_chat_session",
            AsyncMock(return_value=sub),
        )
        monkeypatch.setattr(
            "backend.copilot.tools.get_sub_session_result.stream_registry.get_session",
            AsyncMock(return_value=None),
        )
        monkeypatch.setattr(
            "backend.copilot.tools.get_sub_session_result.enqueue_cancel_task", cancel
        )
        caller = _session("alice", organization_id=caller_in[0], team_id=caller_in[1])

        read = await GetSubSessionResultTool()._execute(
            user_id="alice", session=caller, wait_if_running=30, **{name: "inner-7"}
        )

        if readable:
            assert isinstance(read, SubSessionStatusResponse)
            assert read.sub_session_id == "inner-7"
            return
        assert isinstance(read, ErrorResponse)
        assert "No sub-session with id inner-7" in read.message
        stopped = await GetSubSessionResultTool()._execute(
            user_id="alice", session=caller, cancel=True, **{name: "inner-7"}
        )
        assert isinstance(stopped, ErrorResponse)
        cancel.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_the_alias_reaches_the_sub_through_run_capability(
        self, monkeypatch, mock_waiter
    ):
        """The tool is deferred, so the model polls it through run_capability
        with only the id run_sub_session returned (#17260)."""
        sub = MagicMock(
            user_id="alice",
            organization_id=None,
            team_id=None,
            expert_id=None,
            messages=[],
        )
        sub.metadata.delegated_by_session_id = None
        sub.metadata.team_expert = False
        looked_up: list[str] = []

        async def fake_get(sid):
            looked_up.append(sid)
            return sub

        async def no_active_session(_sid):
            return None

        monkeypatch.setattr(
            "backend.copilot.tools.get_sub_session_result.get_chat_session",
            fake_get,
        )
        monkeypatch.setattr(
            "backend.copilot.tools.get_sub_session_result.stream_registry.get_session",
            no_active_session,
        )

        # Whether a read is screened first is the gate's own test's subject.
        monkeypatch.setattr(
            "backend.copilot.gate.reads.release_held_read", AsyncMock(return_value=None)
        )

        result = await execute_tool(
            tool_name="run_capability",
            parameters={
                "id": "tool:get_sub_session_result",
                "input": {"sub_autopilot_session_id": "inner-7", "wait_if_running": 0},
            },
            user_id="alice",
            session=_session("alice"),
            tool_call_id="call-1",
            disabled_groups=(),
            disabled_tools=(),
        )

        assert result.success is True
        assert looked_up == ["inner-7"]
        assert isinstance(result.output, str)
        answer = SubSessionStatusResponse.model_validate_json(result.output)
        assert (answer.status, answer.sub_session_id) == ("running", "inner-7")

    @pytest.mark.asyncio
    async def test_a_poll_can_use_both_of_run_sub_sessions_own_names(
        self, monkeypatch, mock_waiter
    ):
        """A model that copies the id and the wait under the names
        run_sub_session uses reaches that sub, for the time it asked, and hears
        what it may promise the user."""
        sub = mock_session(
            user_id="alice",
            organization_id=None,
            team_id=None,
            expert_id=None,
            messages=[],
        )
        sub.metadata.delegated_by_session_id = None
        get_sub = AsyncMock(return_value=sub)
        for name, stub in (
            ("get_chat_session", get_sub),
            ("stream_registry.get_session", AsyncMock(return_value=None)),
        ):
            monkeypatch.setattr(
                f"backend.copilot.tools.get_sub_session_result.{name}", stub
            )
        # Whether a read is screened first is the gate's own test's subject.
        monkeypatch.setattr(
            "backend.copilot.gate.reads.release_held_read", AsyncMock(return_value=None)
        )

        result = await execute_tool(
            tool_name="run_capability",
            parameters={
                "id": "tool:get_sub_session_result",
                "input": {"sub_autopilot_session_id": "inner-7", "wait_for_result": 25},
            },
            user_id="alice",
            session=_session("alice"),
            tool_call_id="call-1",
            disabled_groups=(),
            disabled_tools=(),
        )

        assert result.success is True
        get_sub.assert_awaited_once_with("inner-7")
        mock_waiter.result_mock.assert_awaited_once()
        assert mock_waiter.result_mock.await_args.kwargs["session_id"] == "inner-7"
        assert mock_waiter.result_mock.await_args.kwargs["timeout"] == 25
        polled = json.loads(result.output)
        assert polled["status"] == "running"
        assert "report the result here when they next write" in polled["message"]

    @pytest.mark.asyncio
    async def test_progress_reads_an_old_sub_without_its_stored_memory_block(
        self, monkeypatch, mock_waiter
    ):
        """A sub that began before warm context became query-only still holds
        its first turn's memory block in its first message. The preview goes
        back to the model, so it shows that message without the block, and a
        fact forgotten since stays out of it."""
        forgotten = "the Nova recovery password is violet-913"
        first = legacy_first_message(
            master_warm((forgotten,)), skills=False, rest="look into Nova"
        )
        sub = MagicMock(
            user_id="alice",
            organization_id=None,
            team_id=None,
            expert_id=None,
            messages=[ChatMessage(role="user", content=first, sequence=0)],
        )
        sub.metadata.delegated_by_session_id = None
        sub.metadata.team_expert = False

        async def fake_get(_sid):
            return sub

        async def no_active_session(_sid):
            return None

        monkeypatch.setattr(
            "backend.copilot.tools.get_sub_session_result.get_chat_session",
            fake_get,
        )
        monkeypatch.setattr(
            "backend.copilot.tools.get_sub_session_result.stream_registry.get_session",
            no_active_session,
        )

        r = await GetSubSessionResultTool()._execute(
            user_id="alice",
            session=_session("alice"),
            sub_session_id="inner-old",
            wait_if_running=30,
            include_progress=True,
        )

        assert isinstance(r, SubSessionStatusResponse)
        assert r.status == "running" and r.progress is not None
        assert r.progress.last_messages == [
            {"role": "user", "content": "look into Nova"}
        ]
        assert "Nothing wakes this chat" in (r.message or "")
        assert forgotten not in r.model_dump_json()
        assert "memory_context" not in r.model_dump_json()
        # The stored message is left as it is; the backfill cleans storage.
        assert sub.messages[0].content == first

    @pytest.mark.asyncio
    async def test_wait_returns_completed_with_response(self, monkeypatch, mock_waiter):
        """'completed' outcome surfaces the SessionResult directly."""

        sub = MagicMock(
            user_id="alice",
            organization_id=None,
            team_id=None,
            expert_id=None,
            messages=[],
        )  # not terminal-looking
        sub.metadata.delegated_by_session_id = None
        sub.metadata.team_expert = False

        async def fake_get(_sid):
            return sub

        async def no_active_session(_sid):
            return None

        monkeypatch.setattr(
            "backend.copilot.tools.get_sub_session_result.get_chat_session",
            fake_get,
        )
        monkeypatch.setattr(
            "backend.copilot.tools.get_sub_session_result.stream_registry.get_session",
            no_active_session,
        )

        res = SessionResult()
        res.response_text = "done"
        mock_waiter.result_mock.return_value = ("completed", res)

        r = await GetSubSessionResultTool()._execute(
            user_id="alice",
            session=_session("alice"),
            sub_session_id="inner-3",
            wait_if_running=30,
        )
        assert isinstance(r, SubSessionStatusResponse)
        assert r.status == "completed"
        assert r.response == "done"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("waits", [False, True])
    @pytest.mark.parametrize(
        "ended_with, status, response",
        [
            (CANCELLED_MESSAGE, "cancelled", "Looking\n\nFound one so far"),
            (f"{CANCELLED_MESSAGE} by upstream", "error", None),
            ("The model is overloaded", "error", None),
        ],
    )
    async def test_a_sub_that_ended_on_a_marker_is_not_completed(
        self, ended_with, status, response, waits, monkeypatch, mock_waiter
    ):
        """Its last row is the marker of the card in its own chat, which is no
        answer to hand back. A stopped one gives back what it had written, also
        to a parent that was already waiting for it."""
        sub = MagicMock(
            session_id="inner-stopped",
            user_id="alice",
            organization_id=None,
            team_id=None,
            expert_id=None,
            messages=[
                ChatMessage(role="user", content="an earlier task"),
                ChatMessage(role="assistant", content="An earlier answer"),
                ChatMessage(role="user", content="look into Nova"),
                ChatMessage(
                    role="assistant", content="Looking", tool_calls=[{"id": "a"}]
                ),
                ChatMessage(role="tool", content="{}", tool_call_id="a"),
                ChatMessage(role="assistant", content="Found one so far"),
            ],
        )
        sub.metadata.delegated_by_session_id = None
        sub.metadata.team_expert = False
        ended = sub.messages.copy()
        append_error_marker(MagicMock(messages=ended), ended_with, retryable=False)

        async def ends(**_):
            sub.messages = ended
            return "failed", SessionResult()

        mock_waiter.result_mock.side_effect = ends
        if not waits:
            sub.messages = ended
        tools = "backend.copilot.tools"
        load = AsyncMock(return_value=sub)
        monkeypatch.setattr(f"{tools}.get_sub_session_result.get_chat_session", load)
        reread = AsyncMock(return_value=sub)
        monkeypatch.setattr(f"{tools}.stopped_sub_session.get_chat_session", reread)
        registered = MagicMock(status="running") if waits else None
        monkeypatch.setattr(
            f"{tools}.get_sub_session_result.stream_registry.get_session",
            AsyncMock(return_value=registered),
        )

        r = await GetSubSessionResultTool()._execute(
            user_id="alice",
            session=_session("alice"),
            sub_session_id="inner-stopped",
            wait_if_running=30,
        )

        assert isinstance(r, SubSessionStatusResponse)
        assert (r.status, r.response) == (status, response)
        assert ("was stopped" in r.message) is (status == "cancelled")
        assert "COPILOT" not in r.model_dump_json()
        assert mock_waiter.result_mock.await_count == int(waits)
        # Read again only after a wait: a new message can arrive meanwhile.
        assert reread.await_count == int(waits)

    @pytest.mark.asyncio
    async def test_a_stop_after_a_wait_in_the_queue_is_told_as_one(
        self, monkeypatch, mock_waiter
    ):
        """The queue took the sub before its new task was in the chat, which
        still ended on the answer to the one before."""
        sub = _session("alice", "inner-queued")
        sub.chat_status = "queued"
        sub.messages = [
            ChatMessage(role="user", content="one"),
            ChatMessage(role="assistant", content="The first answer"),
        ]

        async def stopped(**_):
            sub.messages += [
                ChatMessage(role="user", content="two"),
                ChatMessage(role="assistant", content="Half an answer"),
            ]
            append_error_marker(sub, CANCELLED_MESSAGE, retryable=False)
            return "failed", SessionResult()

        tools = "backend.copilot.tools"
        load = AsyncMock(return_value=sub)
        monkeypatch.setattr(f"{tools}.get_sub_session_result.get_chat_session", load)
        monkeypatch.setattr(f"{tools}.stopped_sub_session.get_chat_session", load)
        monkeypatch.setattr(
            f"{tools}.get_sub_session_result.wait_for_queued_session", stopped
        )
        monkeypatch.setattr(
            f"{tools}.get_sub_session_result.stream_registry.get_session",
            AsyncMock(return_value=None),
        )

        r = await GetSubSessionResultTool()._execute(
            user_id="alice",
            session=_session("alice"),
            sub_session_id="inner-queued",
            wait_if_running=30,
        )

        assert isinstance(r, SubSessionStatusResponse)
        assert (r.status, r.response) == ("cancelled", "Half an answer")

    @pytest.mark.asyncio
    @pytest.mark.parametrize("notice", [STREAM_ERROR_MARKER, STREAM_INCOMPLETE_MARKER])
    async def test_a_sub_whose_stream_broke_off_is_not_completed(
        self, notice, monkeypatch, mock_waiter
    ):
        sub = _session("alice", "inner-broken")
        sub.messages = [
            ChatMessage(role="user", content="look into Nova"),
            ChatMessage(role="assistant", content="Looking"),
            ChatMessage(role="assistant", content=notice),
        ]
        tool = "backend.copilot.tools.get_sub_session_result"
        monkeypatch.setattr(f"{tool}.get_chat_session", AsyncMock(return_value=sub))
        monkeypatch.setattr(
            f"{tool}.stopped_while_waiting", AsyncMock(return_value=None)
        )
        monkeypatch.setattr(
            f"{tool}.stream_registry.get_session", AsyncMock(return_value=None)
        )

        r = await GetSubSessionResultTool()._execute(
            user_id="alice",
            session=_session("alice"),
            sub_session_id="inner-broken",
            wait_if_running=30,
        )

        assert isinstance(r, SubSessionStatusResponse)
        assert (r.status, r.response) == ("error", None)
        assert notice not in r.message

    @pytest.mark.asyncio
    async def test_a_background_sub_that_ran_out_of_time_is_not_called_stopped(
        self, monkeypatch, mock_waiter
    ):
        """It can end on the same marker; its record knows which it was."""
        sub = _session("alice", "inner-background")
        sub.messages = [ChatMessage(role="user", content="look into Nova")]

        async def times_out(**_):
            append_error_marker(sub, CANCELLED_MESSAGE, retryable=False)
            return "failed", SessionResult()

        mock_waiter.result_mock.side_effect = times_out
        tools = "backend.copilot.tools"
        load = AsyncMock(return_value=sub)
        monkeypatch.setattr(f"{tools}.get_sub_session_result.get_chat_session", load)
        monkeypatch.setattr(f"{tools}.stopped_sub_session.get_chat_session", load)
        monkeypatch.setattr(
            f"{tools}.get_sub_session_result.stream_registry.get_session",
            AsyncMock(return_value=MagicMock(status="running")),
        )
        records = MagicMock(
            background_child_result=AsyncMock(return_value=MagicMock(outcome=None))
        )
        monkeypatch.setattr(
            f"{tools}.get_sub_session_result.background_task_db", lambda: records
        )

        r = await GetSubSessionResultTool()._execute(
            user_id="alice",
            session=_session("alice"),
            sub_session_id="inner-background",
            wait_if_running=30,
        )

        assert isinstance(r, SubSessionStatusResponse)
        assert r.status == "error"
        assert "stopped" not in r.message

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "outcome, told",
        [("cancelled", "Subtask cancelled"), ("timed_out", "Subtask timed out")],
    )
    async def test_a_background_subs_record_says_how_it_ended(
        self, outcome, told, monkeypatch, mock_waiter
    ):
        """Its record comes before its chat, which ends on the same marker after
        a Stop and, on the SDK engine, after running out of time."""
        sub = _session("alice", "inner-background")
        sub.messages = [
            ChatMessage(role="user", content="look into Nova"),
            ChatMessage(role="assistant", content="Looking"),
        ]
        append_error_marker(sub, CANCELLED_MESSAGE, retryable=False)
        tool = "backend.copilot.tools.get_sub_session_result"
        monkeypatch.setattr(f"{tool}.get_chat_session", AsyncMock(return_value=sub))
        monkeypatch.setattr(
            f"{tool}.stream_registry.get_session", AsyncMock(return_value=None)
        )
        record = MagicMock(outcome=outcome)
        monkeypatch.setattr(
            f"{tool}.background_task_db",
            lambda: MagicMock(background_child_result=AsyncMock(return_value=record)),
        )

        r = await GetSubSessionResultTool()._execute(
            user_id="alice",
            session=_session("alice"),
            sub_session_id="inner-background",
            wait_if_running=30,
        )

        assert isinstance(r, SubSessionStatusResponse)
        assert (r.status, r.response) == ("error", None)
        assert r.message.startswith(f"{told} before it could report a result")

    @pytest.mark.asyncio
    async def test_progress_leaves_the_marker_of_an_earlier_stop_out(self, monkeypatch):
        sub = MagicMock(messages=[ChatMessage(role="user", content="look into Nova")])
        append_error_marker(sub, CANCELLED_MESSAGE, retryable=False)
        sub.messages.append(ChatMessage(role="user", content="only the pricing"))
        tool = "backend.copilot.tools.get_sub_session_result"
        monkeypatch.setattr(f"{tool}.get_chat_session", AsyncMock(return_value=sub))

        progress = await _build_progress_snapshot("inner-restarted")

        assert progress is not None
        assert [row["content"] for row in progress.last_messages] == [
            "look into Nova",
            "only the pricing",
        ]

    @pytest.mark.asyncio
    async def test_already_terminal_skips_waiter(self, monkeypatch, mock_waiter):
        """If the sub's last message is already terminal AND no turn is
        in flight, the tool returns 'completed' without ever calling
        wait_for_session_result — it rebuilds the response from the
        persisted message instead."""
        sub = MagicMock(
            user_id="alice", organization_id=None, team_id=None, expert_id=None
        )
        sub.metadata.delegated_by_session_id = None
        sub.metadata.team_expert = False
        assistant = MagicMock()
        assistant.metadata = None
        assistant.role = "assistant"
        assistant.content = "already done"
        assistant.tool_calls = None
        sub.messages = [assistant]

        async def fake_get(_sid):
            return sub

        async def no_active_session(_sid):
            return None

        monkeypatch.setattr(
            "backend.copilot.tools.get_sub_session_result.get_chat_session",
            fake_get,
        )
        monkeypatch.setattr(
            "backend.copilot.tools.get_sub_session_result.stream_registry.get_session",
            no_active_session,
        )

        r = await GetSubSessionResultTool()._execute(
            user_id="alice",
            session=_session("alice"),
            sub_session_id="inner-9",
            wait_if_running=30,
        )
        assert isinstance(r, SubSessionStatusResponse)
        assert r.status == "completed"
        assert r.response == "already done"
        mock_waiter.result_mock.assert_not_awaited()

    @pytest.mark.parametrize(
        "prior_metadata",
        [None, {turn_queue._REFUSED_KEY: True}],
        ids=["stale-result", "stale-refusal"],
    )
    @pytest.mark.asyncio
    async def test_resume_turn_in_flight_does_not_return_stale(
        self, monkeypatch, mock_waiter, prior_metadata
    ):
        """Regression for sentry r3105409601: on a resumed session whose
        stream_registry status is 'running' (new turn is mid-flight) the
        tool must NOT short-circuit to the prior turn's terminal message,
        nor to a refusal that closed an earlier queued turn. It subscribes
        to the stream like a normal running-session poll."""
        # DB state reflects the PREVIOUS turn's last assistant message.
        prior = MagicMock()
        prior.metadata = prior_metadata
        prior.role = "assistant"
        prior.content = "OLD stale result"
        prior.tool_calls = None
        sub = MagicMock(
            user_id="alice",
            organization_id=None,
            team_id=None,
            expert_id=None,
            messages=[prior],
        )
        sub.metadata.delegated_by_session_id = None
        sub.metadata.team_expert = False

        async def fake_get(_sid):
            return sub

        running_meta = MagicMock(status="running")

        async def active_registry(_sid):
            return running_meta

        monkeypatch.setattr(
            "backend.copilot.tools.get_sub_session_result.get_chat_session",
            fake_get,
        )
        monkeypatch.setattr(
            "backend.copilot.tools.get_sub_session_result.stream_registry.get_session",
            active_registry,
        )

        r = await GetSubSessionResultTool()._execute(
            user_id="alice",
            session=_session("alice"),
            sub_session_id="inner-11",
            wait_if_running=30,
        )
        # The waiter must have been awaited — stale short-circuit was skipped.
        mock_waiter.result_mock.assert_awaited_once()
        assert isinstance(r, SubSessionStatusResponse)
        # Default mock_waiter.result_mock.return_value = ("running", SessionResult())
        assert r.status == "running"
        # And crucially NOT the stale content.
        assert r.response is None or r.response == ""

    @pytest.mark.asyncio
    async def test_a_turn_that_ended_without_a_reply_is_not_called_cancelled(
        self, mock_waiter
    ):
        """Idle with the user's message last and no stream left: only a cancel
        that wrote its note says "cancelled"; this one reaches the waiter."""
        asked = MagicMock(metadata=None, role="user", content="do it", tool_calls=None)
        sub = MagicMock(
            user_id="alice",
            organization_id=None,
            team_id=None,
            expert_id=None,
            messages=[asked],
            chat_status="idle",
        )
        sub.metadata.delegated_by_session_id = None
        sub.metadata.team_expert = False
        mock_waiter.result_mock.return_value = ("failed", SessionResult())

        with (
            patch(
                "backend.copilot.tools.stopped_sub_session.get_chat_session",
                AsyncMock(return_value=sub),
            ),
            patch(
                "backend.copilot.tools.get_sub_session_result.get_chat_session",
                AsyncMock(return_value=sub),
            ),
            patch(
                "backend.copilot.tools.get_sub_session_result.stream_registry.get_session",
                AsyncMock(return_value=None),
            ),
        ):
            r = await GetSubSessionResultTool()._execute(
                user_id="alice",
                session=_session("alice"),
                sub_session_id="inner-12",
                wait_if_running=30,
            )

        mock_waiter.result_mock.assert_awaited_once()
        assert isinstance(r, SubSessionStatusResponse)
        assert turn_queue.TURN_CANCELLED not in (r.message or "")

    @pytest.mark.asyncio
    @pytest.mark.parametrize("wait", [{}, {"wait_if_running": []}])
    async def test_cancel_publishes_cancel_event(
        self, monkeypatch, mock_queue, mock_waiter, wait
    ):
        """cancel=true fans out a CancelCoPilotEvent and returns 'cancelled'
        without waiting for the sub to finish (the worker will finalise). A wait
        it can't read doesn't stand in the way."""
        sub = MagicMock(
            user_id="alice",
            organization_id=None,
            team_id=None,
            expert_id=None,
            messages=[],
        )
        sub.metadata.delegated_by_session_id = None
        sub.metadata.team_expert = False

        async def fake_get(_sid):
            return sub

        monkeypatch.setattr(
            "backend.copilot.tools.get_sub_session_result.get_chat_session",
            fake_get,
        )

        r = await GetSubSessionResultTool()._execute(
            user_id="alice",
            session=_session("alice"),
            sub_session_id="inner-5",
            cancel=True,
            **wait,
        )
        assert isinstance(r, SubSessionStatusResponse)
        assert r.status == "cancelled"
        mock_queue["enqueue_cancel"].assert_awaited_once_with("inner-5")
        mock_waiter.result_mock.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_terminal_path_surfaces_files_from_listing(
        self, monkeypatch, mock_waiter, stub_workspace_listing
    ):
        """SECRT-2377 terminal-path fix: when the sub already finished (cold
        poll, last message terminal) the waiter is skipped and the tool-call
        log only holds the last message — yet the file manifest is still
        populated from the authoritative workspace listing."""

        sub = MagicMock(
            user_id="alice", organization_id=None, team_id=None, expert_id=None
        )
        sub.metadata.delegated_by_session_id = None
        sub.metadata.team_expert = False
        assistant = MagicMock()
        assistant.metadata = None
        assistant.role = "assistant"
        assistant.content = "done — see the docs I wrote"
        assistant.tool_calls = None  # no write calls on the last message
        sub.messages = [assistant]

        async def fake_get(_sid):
            return sub

        async def no_active_session(_sid):
            return None

        monkeypatch.setattr(
            "backend.copilot.tools.get_sub_session_result.get_chat_session",
            fake_get,
        )
        monkeypatch.setattr(
            "backend.copilot.tools.get_sub_session_result.stream_registry.get_session",
            no_active_session,
        )
        stub_workspace_listing.return_value = [
            WorkspaceFileInfoData(
                file_id="file-1",
                name="AUDIT.md",
                path="/sessions/inner-9/AUDIT.md",
                mime_type="text/markdown",
                size_bytes=16170,
            )
        ]

        r = await GetSubSessionResultTool()._execute(
            user_id="alice",
            session=_session("alice"),
            sub_session_id="inner-9",
            wait_if_running=30,
        )
        assert isinstance(r, SubSessionStatusResponse)
        assert r.status == "completed"
        # Waiter skipped (terminal short-circuit) — the tool-call log is stale.
        mock_waiter.result_mock.assert_not_awaited()
        # ...but the manifest is still populated, from the workspace listing.
        stub_workspace_listing.assert_awaited_once_with("alice", "inner-9")
        assert r.sub_workspace_files is not None
        assert r.sub_workspace_files[0].path == "/sessions/inner-9/AUDIT.md"
        assert "workspace file" in (r.message or "")


class TestSubSessionTenantScope:
    @pytest.mark.asyncio
    async def test_fresh_sub_inherits_exact_org_team(
        self, mock_queue, mock_waiter, mock_model
    ):
        parent = _session("alice", organization_id="org-1", team_id="team-1")

        await RunSubSessionTool()._execute(
            user_id="alice", session=parent, prompt="work", wait_for_result=0
        )

        created = mock_model["created"][0]
        assert (created.organization_id, created.team_id) == ("org-1", "team-1")

    @pytest.mark.asyncio
    async def test_resume_rejects_same_user_sub_from_another_team(
        self, mock_queue, mock_waiter, mock_model
    ):
        original = _session("alice", organization_id="org-1", team_id="team-2")
        await RunSubSessionTool()._execute(
            user_id="alice", session=original, prompt="work", wait_for_result=0
        )

        response = await RunSubSessionTool()._execute(
            user_id="alice",
            session=_session("alice", organization_id="org-1", team_id="team-1"),
            prompt="continue",
            sub_autopilot_session_id="inner-1",
            wait_for_result=0,
        )

        assert isinstance(response, ErrorResponse)
        assert "current memory scope" in response.message

    @pytest.mark.asyncio
    async def test_poll_rejects_same_user_sub_from_another_team(
        self, monkeypatch, mock_waiter
    ):
        sub = _session(
            "alice",
            session_id="inner-1",
            organization_id="org-1",
            team_id="team-2",
        )

        async def fake_get(_session_id):
            return sub

        monkeypatch.setattr(
            "backend.copilot.tools.get_sub_session_result.get_chat_session",
            fake_get,
        )
        response = await GetSubSessionResultTool()._execute(
            user_id="alice",
            session=_session("alice", organization_id="org-1", team_id="team-1"),
            sub_session_id="inner-1",
            wait_if_running=0,
        )

        assert isinstance(response, ErrorResponse)
        mock_waiter.result_mock.assert_not_awaited()


# ---------------------------------------------------------------------------
# SECRT-2377 — hollow response after delivering work via workspace files
# ---------------------------------------------------------------------------


class TestHollowResponseRepro:
    """Deterministic repro for SECRT-2377.

    A sub-Otto that does its real work into workspace files and then
    returns a short "delivered in three docs, what's next?" message finishes
    ``COMPLETED`` with a hollow body. ``response_from_outcome`` surfaces only
    ``response_text`` plus a raw tool-call log to the parent — it carries no
    discoverable manifest of the files the sub wrote, and those files are
    scoped to the sub's own session, so the parent silently loses the work
    and re-does it.

    The test exercises the pure ``response_from_outcome`` function (no queue,
    Redis, or DB) and asserts the fixed contract: the completed response
    exposes ``sub_workspace_files`` — a manifest of the files the sub created,
    each with a cross-session ``read_path`` — so the parent can retrieve them.
    """

    @staticmethod
    def _hollow_completed_result():
        """A completed SessionResult mirroring the incident: 3 large files
        written to the workspace, then a 227-token hollow final message."""

        def _write_call(idx: int, name: str, size: int) -> ToolCallEntry:
            # write_workspace_file's stream output is a WorkspaceWriteResponse
            # JSON string carrying only a 200-char content_preview — never the
            # full body. Its `path` is already session-qualified (the workspace
            # manager resolves it on write). This is all the parent could mine
            # from the tool log, and it is not the findings.
            return ToolCallEntry(
                tool_call_id=f"tc-{idx}",
                tool_name="write_workspace_file",
                input={"filename": name},
                output=json.dumps(
                    {
                        "type": "workspace_file_written",
                        "file_id": f"file-{idx}",
                        "name": name,
                        "path": f"/sessions/inner-1/{name}",
                        "size_bytes": size,
                        "content_preview": "A" * 200,
                    }
                ),
                success=True,
            )

        res = SessionResult()
        res.response_text = (
            "Since the comprehensive audit has been completed and delivered "
            "in three workspace documents, I'm ready to assist with the next "
            "phase. What would you like me to do next?"
        )
        res.tool_calls = [
            _write_call(1, "ANTHROPIC_MODEL_AUDIT_claude-opus-4-8.md", 16170),
            _write_call(2, "MODEL_CHANGES_QUICK_REFERENCE.md", 6528),
            _write_call(3, "EXACT_CODE_SNIPPETS.md", 14563),
        ]
        res.total_tokens = 22667
        res.completion_tokens = 227
        return res

    def test_completed_status_is_surfaced(self):
        """Sanity: the hollow result still reports COMPLETED — the failure
        mode is invisible, which is exactly why it wastes tokens silently."""
        r = response_from_outcome(
            outcome="completed",
            result=self._hollow_completed_result(),
            inner_session_id="inner-1",
            parent_session_id="parent-1",
            elapsed=12.3,
        )
        assert isinstance(r, SubSessionStatusResponse)
        assert r.status == "completed"
        # The body the parent reads is the hollow summary, nothing more.
        assert "next phase" in (r.response or "")

    def test_completed_response_exposes_workspace_files_written(self):
        r = response_from_outcome(
            outcome="completed",
            result=self._hollow_completed_result(),
            inner_session_id="inner-1",
            parent_session_id="parent-1",
            elapsed=12.3,
        )
        # Fixed contract: the parent can discover the 3 files the sub wrote
        # without scraping the raw tool log. Each path is session-qualified and
        # ready to hand straight to read_workspace_file.
        manifest = r.sub_workspace_files
        assert manifest, "no workspace-file manifest surfaced to the parent"
        by_path = {f.path: f for f in manifest}
        assert set(by_path) == {
            "/sessions/inner-1/ANTHROPIC_MODEL_AUDIT_claude-opus-4-8.md",
            "/sessions/inner-1/MODEL_CHANGES_QUICK_REFERENCE.md",
            "/sessions/inner-1/EXACT_CODE_SNIPPETS.md",
        }
        audit = by_path["/sessions/inner-1/ANTHROPIC_MODEL_AUDIT_claude-opus-4-8.md"]
        assert audit.size_bytes == 16170
        # The message nudges the parent toward the files so a hollow `response`
        # isn't mistaken for an empty run.
        assert "workspace file" in (r.message or "")

    def test_manifest_from_the_tool_log_leaves_out_working_files(self):
        """The fallback reads the tool log, which carries no mark; the sub's
        build scratchpad must still stay out, as it does from the listing."""
        res = self._hollow_completed_result()
        scratchpad = res.tool_calls[0].model_copy(
            update={
                "tool_call_id": "tc-state",
                "output": json.dumps(
                    {
                        "file_id": "file-state",
                        "name": "build_state.json",
                        "path": "/sessions/inner-1/build_state.json",
                        "size_bytes": 43,
                    }
                ),
            }
        )
        res.tool_calls = [*res.tool_calls, scratchpad]

        r = response_from_outcome(
            outcome="completed",
            result=res,
            inner_session_id="inner-1",
            parent_session_id="parent-1",
            elapsed=12.3,
        )

        names = {f.name for f in r.sub_workspace_files or []}
        assert "build_state.json" not in names
        assert "EXACT_CODE_SNIPPETS.md" in names

    def test_no_manifest_when_sub_returned_inline(self):
        """A sub that answered inline (no file writes) must not grow an empty
        or noisy manifest — sub_workspace_files stays None."""

        res = SessionResult()
        res.response_text = "Here is the full answer, inline."
        res.tool_calls = [
            ToolCallEntry(
                tool_call_id="tc-1",
                tool_name="web_search",
                input={"q": "x"},
                output="some results",
                success=True,
            )
        ]
        r = response_from_outcome(
            outcome="completed",
            result=res,
            inner_session_id="inner-2",
            parent_session_id="parent-1",
            elapsed=1.0,
        )
        assert r.sub_workspace_files is None
        assert "workspace file" not in (r.message or "")


# ---------------------------------------------------------------------------
# actor parameter — response_from_outcome builds the message once instead of
# relying on a post-hoc string substitution against its own wording.
# ---------------------------------------------------------------------------


def test_a_sub_refused_at_the_inflight_cap_is_told_to_wait(monkeypatch):
    monkeypatch.setattr(active_turns, "get_inflight_turn_limit", lambda: 15)
    r = response_from_outcome(
        outcome="rejected_concurrent_turn_cap",
        result=SessionResult(),
        inner_session_id="inner-1",
        parent_session_id="parent-1",
        elapsed=1.0,
    )
    assert r.message is not None
    assert "already has 15 tasks running or waiting to start" in r.message


def test_a_sub_waiting_for_a_slot_is_reported_queued_with_its_handle():
    r = response_from_outcome(
        outcome="queued_for_slot",
        result=SessionResult(queued=True),
        inner_session_id="inner-1",
        parent_session_id="parent-1",
        elapsed=1.0,
    )
    assert (r.status, r.sub_session_id) == ("queued", "inner-1")
    assert "starts on its own when one frees" in (r.message or "")


def _running(**kwargs):
    return response_from_outcome(
        outcome="running",
        result=SessionResult(),
        inner_session_id="inner-1",
        parent_session_id="parent-1",
        elapsed=3.0,
        **kwargs,
    )


def test_a_running_foreground_sub_says_nothing_wakes_the_chat():
    message = _running().message or ""
    assert "Nothing wakes this chat" in message
    assert "keep polling" in message
    # What to promise when the turn has to end first: the result comes from
    # this chat, once the user writes, never from the subtask's own chat.
    assert "you'll report the result here when they next write" in message
    assert "Never send them to another chat to get it" in message


def test_a_running_background_sub_says_the_chat_is_woken():
    message = _running(wakes_chat=True).message or ""
    assert "Nothing wakes this chat" not in message
    assert "this chat is woken" in message
    assert "you can end your turn" in message
    assert "when they next write" not in message


class TestActorParameter:
    def test_default_actor_is_sub_autopilot(self):
        r = response_from_outcome(
            outcome="completed",
            result=SessionResult(),
            inner_session_id="inner-1",
            parent_session_id="parent-1",
            elapsed=1.0,
        )
        assert r.message is not None and r.message.startswith("Subtask completed")

    @pytest.mark.parametrize(
        "outcome,expected_prefix",
        [
            ("running", "Bea is still running"),
            ("failed", "Bea failed"),
            ("completed", "Bea completed"),
        ],
    )
    def test_actor_names_the_delegate_in_every_terminal_message(
        self, outcome, expected_prefix
    ):
        r = response_from_outcome(
            outcome=outcome,
            result=SessionResult(),
            inner_session_id="inner-1",
            parent_session_id="parent-1",
            elapsed=1.0,
            actor="Bea",
        )
        assert r.message is not None and r.message.startswith(expected_prefix)

    @pytest.mark.parametrize(
        "expert_name", ["Bea", "Subtask Reviewer", "Senior Subtask Analyst", "Subtask"]
    )
    def test_apply_delegated_expert_is_a_no_op_once_actor_was_set(self, expert_name):
        """Attaching metadata preserves the message even when the expert's
        name contains the default actor label."""
        response = response_from_outcome(
            outcome="completed",
            result=SessionResult(),
            inner_session_id="inner-1",
            parent_session_id="parent-1",
            elapsed=1.0,
            actor=expert_name,
        )
        expert = DelegatedExpertInfo(
            id="expert-b",
            name=expert_name,
            role="Ops lead",
            avatar_url=None,
            color="violet",
        )
        result = apply_delegated_expert(response, expert)
        assert result.message == response.message
        assert result.expert == expert


class TestSpawnEnvelopeArguments:
    """The spawn shape each tool asks for is a security property, not a
    detail: flipping shares_memory to False silently regrants an isolate
    memory_store under the parent's identity, and allow_queue=True lets a
    prompt run under another turn's envelope. Neither was asserted anywhere.
    """

    @pytest.mark.asyncio
    async def test_run_sub_session_spawns_a_memory_sharing_isolate_and_never_queues(
        self, mock_queue, mock_waiter, mock_model
    ):
        await RunSubSessionTool()._execute(
            user_id="alice",
            session=_session("alice", "s1"),
            prompt="do it",
            wait_for_result=0,
        )
        kwargs = mock_waiter.await_args.kwargs
        assert kwargs["allow_queue"] is False
        assert kwargs["spawn"].shares_memory is True
        assert kwargs["spawn"].may_spawn is True


@pytest.mark.asyncio
class TestRefusedSpawnCleanup:
    """A refusal arrives after the sub's session row exists. Without cleanup
    the user's history fills with empty threads for turns that never ran.
    """

    async def test_a_refused_spawn_deletes_the_thread_it_opened(
        self, mock_queue, mock_waiter, mock_model, monkeypatch
    ):
        deleted = AsyncMock()
        monkeypatch.setattr(
            "backend.copilot.tools.run_sub_session.delete_chat_session", deleted
        )
        mock_waiter.return_value = ("refused", SessionResult(refusal="over budget"))

        await RunSubSessionTool()._execute(
            user_id="alice", session=_session("alice", "s1"), prompt="do it"
        )

        deleted.assert_awaited_once_with("inner-1", "alice")

    async def test_a_refused_spawn_returns_no_handle_to_the_deleted_thread(
        self, mock_queue, mock_waiter, mock_model, monkeypatch
    ):
        monkeypatch.setattr(
            "backend.copilot.tools.run_sub_session.delete_chat_session", AsyncMock()
        )
        mock_waiter.return_value = ("refused", SessionResult(refusal="over budget"))

        result = await RunSubSessionTool()._execute(
            user_id="alice", session=_session("alice", "s1"), prompt="do it"
        )

        assert isinstance(result, ErrorResponse)
        assert "over budget" in result.message
        assert "inner-1" not in result.model_dump_json()

    async def test_a_failed_turn_keeps_its_thread(
        self, mock_queue, mock_waiter, mock_model, monkeypatch
    ):
        deleted = AsyncMock()
        monkeypatch.setattr(
            "backend.copilot.tools.run_sub_session.delete_chat_session", deleted
        )
        # The turn ran and errored, so the thread is the only record of it.
        mock_waiter.return_value = ("failed", SessionResult())

        await RunSubSessionTool()._execute(
            user_id="alice", session=_session("alice", "s1"), prompt="do it"
        )

        deleted.assert_not_awaited()

    @pytest.mark.parametrize("reload_fails", [False, True])
    async def test_a_sub_stopped_while_its_parent_waits(
        self, reload_fails, mock_queue, mock_waiter, mock_model, monkeypatch
    ):
        async def stopped(**_):
            [sub] = mock_model["created"]
            sub.messages = [
                ChatMessage(role="user", content="do it"),
                ChatMessage(role="assistant", content="Half an answer"),
            ]
            append_error_marker(sub, CANCELLED_MESSAGE, retryable=False)
            return "failed", SessionResult()

        mock_waiter.side_effect = stopped
        if reload_fails:
            monkeypatch.setattr(
                "backend.copilot.tools.stopped_sub_session.get_chat_session",
                AsyncMock(side_effect=ConnectionError("down")),
            )

        r = await RunSubSessionTool()._execute(
            user_id="alice", session=_session("alice", "s1"), prompt="do it"
        )

        assert isinstance(r, SubSessionStatusResponse)
        assert r.sub_session_id == "inner-1"
        assert (r.status, r.response) == (
            ("error", None) if reload_fails else ("cancelled", "Half an answer")
        )

    async def test_a_refused_resume_keeps_the_prior_thread(
        self, mock_queue, mock_waiter, mock_model, monkeypatch
    ):
        deleted = AsyncMock()
        monkeypatch.setattr(
            "backend.copilot.tools.run_sub_session.delete_chat_session", deleted
        )
        parent = _session("alice", "s1")
        await RunSubSessionTool()._execute(
            user_id="alice", session=parent, prompt="first", wait_for_result=0
        )
        mock_waiter.return_value = ("refused", SessionResult(refusal="over budget"))

        await RunSubSessionTool()._execute(
            user_id="alice",
            session=parent,
            prompt="again",
            sub_autopilot_session_id="inner-1",
        )

        deleted.assert_not_awaited()


class TestAThreadNothingReached:
    """A send that raised at the publish leaves an empty, idle thread with no
    stream meta. Polling it must say so, not report "running" forever: the
    hand-off tells Otto to check this thread before sending again (Sentry)."""

    def _empty_thread(self, monkeypatch, age: timedelta):
        sub = MagicMock(
            user_id="alice",
            organization_id=None,
            team_id=None,
            expert_id=None,
            messages=[],
        )
        sub.chat_status = "idle"
        sub.started_at = datetime.now(UTC) - age
        sub.metadata.delegated_by_session_id = None
        sub.metadata.team_expert = False

        async def fake_get(_sid):
            return sub

        async def no_stream(_sid):
            return None

        monkeypatch.setattr(
            "backend.copilot.tools.get_sub_session_result.get_chat_session",
            fake_get,
        )
        monkeypatch.setattr(
            "backend.copilot.tools.get_sub_session_result.stream_registry.get_session",
            no_stream,
        )

    @pytest.mark.parametrize(
        "age", [timedelta(seconds=20), timedelta(minutes=10), timedelta(days=2)]
    )
    @pytest.mark.asyncio
    async def test_an_empty_thread_is_unconfirmed_and_never_resent(
        self, monkeypatch, mock_waiter, age
    ):
        """From an empty thread alone a task the broker never got cannot be
        told from one it still holds (a lost confirm, a stopped executor), so
        whatever its age it is "unconfirmed", never "safe to send again", and
        never "queued", whose live view turns an idle session into
        "completed" (CodeRabbit)."""
        self._empty_thread(monkeypatch, age)
        r = await GetSubSessionResultTool()._execute(
            user_id="alice",
            session=_session("alice"),
            sub_session_id="inner-7",
            wait_if_running=30,
        )
        assert isinstance(r, SubSessionStatusResponse)
        assert r.status == "unconfirmed"
        assert "Don't send it again" in r.message
        assert "safe to send" not in r.message
        mock_waiter.result_mock.assert_not_awaited()


@pytest.mark.asyncio
async def test_the_sub_manifest_can_be_restricted_to_a_window(monkeypatch):
    """A recorded background result lists only the files written in its
    turn's window, so a later turn's files in the child's chat stay out; the
    window reaches the query, ahead of the manifest limit, so those files
    cannot crowd the turn's own out either."""
    launch = datetime(2026, 11, 4, 6, 0, tzinfo=UTC)

    def _file(file_id: str, written_at: datetime) -> WorkspaceFile:
        return WorkspaceFile(
            id=file_id,
            workspace_id="w",
            created_at=written_at,
            updated_at=written_at,
            name=f"{file_id}.png",
            path=f"/sessions/inner-1/{file_id}.png",
            storage_path="s",
            mime_type="image/png",
            size_bytes=1,
        )

    manager = MagicMock()
    manager.list_files = AsyncMock(
        return_value=[_file("during", launch + timedelta(minutes=1))]
    )
    monkeypatch.setattr(
        "backend.copilot.tools.run_sub_session.get_workspace_manager",
        AsyncMock(return_value=manager),
    )

    files = await list_sub_workspace_files(
        "alice",
        "inner-1",
        written_from=launch,
        written_until=launch + timedelta(minutes=5),
    )

    assert [f.file_id for f in files or []] == ["during"]
    kwargs = manager.list_files.await_args.kwargs
    assert (kwargs["created_after"], kwargs["created_before"]) == (
        launch,
        launch + timedelta(minutes=5),
    )


@pytest.mark.asyncio
async def test_no_files_are_looked_up_among_none(monkeypatch):
    look_up = AsyncMock()
    monkeypatch.setattr(
        "backend.copilot.tools.run_sub_session.get_workspace_manager", look_up
    )

    assert await list_sub_workspace_files("alice", "inner-1", among=set()) == []
    look_up.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("wait_if_running", [0, 30])
@pytest.mark.parametrize("ends_on", ["its text", "a tool's result", "a thought"])
async def test_a_sub_that_broke_off_without_a_marker_is_not_completed(
    ends_on, wait_if_running, monkeypatch, mock_waiter
):
    written = {
        "its text": [ChatMessage(role="assistant", content="Half an answer")],
        "a tool's result": [
            ChatMessage(role="assistant", content="Looking", tool_calls=[{"id": "a"}]),
            ChatMessage(role="tool", content="{}", tool_call_id="a"),
        ],
        "a thought": [
            ChatMessage(role="assistant", content="Half an answer"),
            ChatMessage(role="reasoning", content="hm"),
        ],
    }[ends_on]
    note_broke_off(written)

    told = await _poll_own_sub(monkeypatch, written, wait_if_running)

    assert (told.status, told.response) == ("error", None)
    mock_waiter.result_mock.assert_not_awaited()


_THOUGHT = ChatMessage(role="reasoning", content="hm")
_NOTICE = ChatMessage(
    role="assistant",
    content="A run was skipped",
    metadata={HIDDEN_FROM_MODEL_KEY: True},
)


@pytest.mark.asyncio
@pytest.mark.parametrize("wait_if_running", [0, 30])
@pytest.mark.parametrize(
    "registered, after, duration_ms, status",
    [
        # The rows say so.
        (None, [], 5, "completed"),
        (None, [_THOUGHT, _NOTICE], 5, "completed"),
        ("failed", [_THOUGHT], 5, "completed"),
        # They don't, and the registry does.
        ("completed", [_THOUGHT], None, "completed"),
        ("failed", [], None, "error"),
        ("failed", [_THOUGHT], None, "error"),
        # Nothing does: rows of before the note end on the answer.
        (None, [], None, "completed"),
    ],
)
async def test_a_sub_that_is_over_is_told_by_how_it_ended(
    registered, after, duration_ms, status, wait_if_running, monkeypatch, mock_waiter
):
    said = ChatMessage(role="assistant", content="Its words", duration_ms=duration_ms)

    told = await _poll_own_sub(
        monkeypatch, [said, *after], wait_if_running, registered=registered
    )

    assert told.status == status
    assert told.response == ("Its words" if status == "completed" else None)
    mock_waiter.result_mock.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_sub_whose_ending_nothing_tells_is_waited_for(monkeypatch, mock_waiter):
    mock_waiter.result_mock.return_value = ("failed", SessionResult())
    said = ChatMessage(role="assistant", content="Half an answer")

    told = await _poll_own_sub(monkeypatch, [said, _THOUGHT], 30)

    assert (told.status, told.response) == ("error", None)
    mock_waiter.result_mock.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_stop_the_loaded_copy_does_not_show_is_told(monkeypatch, mock_waiter):
    """The registry has the end of the turn, and the marker was saved since."""
    said = ChatMessage(role="assistant", content="Half an answer")
    saved = MagicMock(
        session_id="inner-1", organization_id=None, team_id=None, messages=[said]
    )
    append_error_marker(saved, CANCELLED_MESSAGE, retryable=False)

    told = await _poll_own_sub(
        monkeypatch, [said], 30, registered="failed", saved_since=saved
    )

    assert told.status == "cancelled"


@pytest.mark.asyncio
async def test_a_turn_that_runs_is_waited_for_after_one_that_broke_off(
    monkeypatch, mock_waiter
):
    half = [ChatMessage(role="assistant", content="Half an answer")]
    note_broke_off(half)
    mock_waiter.result_mock.return_value = (
        "completed",
        SessionResult(response_text="The answer"),
    )

    told = await _poll_own_sub(monkeypatch, half, 30, registered="running")

    assert (told.status, told.response) == ("completed", "The answer")


async def _poll_own_sub(
    monkeypatch: pytest.MonkeyPatch,
    written: list[ChatMessage],
    wait_if_running: int,
    *,
    registered: str | None = None,
    saved_since: MagicMock | None = None,
) -> SubSessionStatusResponse:
    """Ask for a subtask whose last turn that is over wrote *written*."""
    sub = MagicMock(
        session_id="inner-1",
        user_id="alice",
        organization_id=None,
        team_id=None,
        expert_id=None,
        messages=[ChatMessage(role="user", content="look into Nova"), *written],
    )
    sub.metadata.delegated_by_session_id = None
    sub.metadata.team_expert = False
    monkeypatch.setattr(
        "backend.copilot.tools.stopped_sub_session.get_chat_session",
        AsyncMock(return_value=saved_since or sub),
    )
    poll = "backend.copilot.tools.get_sub_session_result"
    monkeypatch.setattr(f"{poll}.get_chat_session", AsyncMock(return_value=sub))
    monkeypatch.setattr(
        f"{poll}.stream_registry.get_session",
        AsyncMock(return_value=registered and MagicMock(status=registered)),
    )
    told = await GetSubSessionResultTool()._execute(
        user_id="alice",
        session=_session("alice"),
        sub_session_id="inner-1",
        wait_if_running=wait_if_running,
    )
    assert isinstance(told, SubSessionStatusResponse)
    return told
