"""Tests for AutoPilotBlock: recursion guard, streaming, validation, and error paths."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from backend.blocks.autopilot import (
    AUTOPILOT_BLOCK_ID,
    AutoPilotBlock,
    SubAgentRecursionError,
    _autopilot_recursion_depth,
    _autopilot_recursion_limit,
    _check_recursion,
    _enqueue_for_recovery,
    _inherited_permissions,
    _reset_recursion,
)
from backend.copilot.permissions import ALL_TOOL_NAMES, CopilotPermissions
from backend.data.execution import ExecutionContext
from backend.util.exceptions import BlockExecutionError


@pytest.fixture(autouse=True)
def _allow_live_resource_access(monkeypatch):
    credit_client = SimpleNamespace(
        has_live_resource_access=AsyncMock(return_value=True)
    )
    monkeypatch.setattr("backend.blocks.autopilot.credit_db", lambda: credit_client)


def _make_context(user_id: str = "test-user-123") -> ExecutionContext:
    """Helper to build an ExecutionContext for tests."""
    return ExecutionContext(
        user_id=user_id,
        graph_id="graph-1",
        graph_exec_id="gexec-1",
        graph_version=1,
        node_id="node-1",
        node_exec_id="nexec-1",
    )


# ---------------------------------------------------------------------------
# Recursion guard unit tests
# ---------------------------------------------------------------------------


class TestCheckRecursion:
    """Unit tests for _check_recursion / _reset_recursion."""

    def test_first_call_increments_depth(self):
        tokens = _check_recursion(3)
        try:
            assert _autopilot_recursion_depth.get() == 1
            assert _autopilot_recursion_limit.get() == 3
        finally:
            _reset_recursion(tokens)

    def test_reset_restores_previous_values(self):
        assert _autopilot_recursion_depth.get() == 0
        assert _autopilot_recursion_limit.get() is None
        tokens = _check_recursion(5)
        _reset_recursion(tokens)
        assert _autopilot_recursion_depth.get() == 0
        assert _autopilot_recursion_limit.get() is None

    def test_exceeding_limit_raises(self):
        t1 = _check_recursion(2)
        try:
            t2 = _check_recursion(2)
            try:
                with pytest.raises(SubAgentRecursionError):
                    _check_recursion(2)
            finally:
                _reset_recursion(t2)
        finally:
            _reset_recursion(t1)

    def test_nested_calls_respect_inherited_limit(self):
        """Inner call with higher max_depth still respects outer limit."""
        t1 = _check_recursion(2)  # sets limit=2
        try:
            t2 = _check_recursion(10)  # inner wants 10, but inherited is 2
            try:
                # depth is now 2, limit is min(10, 2) = 2 → should raise
                with pytest.raises(SubAgentRecursionError):
                    _check_recursion(10)
            finally:
                _reset_recursion(t2)
        finally:
            _reset_recursion(t1)

    def test_limit_of_one_blocks_immediately_on_second_call(self):
        t1 = _check_recursion(1)
        try:
            with pytest.raises(SubAgentRecursionError):
                _check_recursion(1)
        finally:
            _reset_recursion(t1)


# ---------------------------------------------------------------------------
# AutoPilotBlock.run() validation tests
# ---------------------------------------------------------------------------


class TestRunValidation:
    """Tests for input validation in AutoPilotBlock.run()."""

    @pytest.fixture
    def block(self):
        return AutoPilotBlock()

    @pytest.mark.asyncio
    async def test_empty_prompt_yields_error(self, block):
        block.Input  # ensure schema is accessible
        input_data = block.Input(prompt="   ", max_recursion_depth=3)
        ctx = _make_context()
        outputs = {}
        async for name, value in block.run(input_data, execution_context=ctx):
            outputs[name] = value
        assert outputs.get("error") == "Prompt cannot be empty."
        assert "response" not in outputs

    @pytest.mark.asyncio
    async def test_missing_user_id_yields_error(self, block):
        input_data = block.Input(prompt="hello", max_recursion_depth=3)
        ctx = _make_context(user_id="")
        outputs = {}
        async for name, value in block.run(input_data, execution_context=ctx):
            outputs[name] = value
        assert "authenticated user" in outputs.get("error", "")

    @pytest.mark.asyncio
    async def test_successful_run_yields_all_outputs(self, block):
        """With execute_copilot mocked, run() should yield all 5 success outputs."""
        mock_result = (
            "Hello world",
            [],
            '[{"role":"user","content":"hi"}]',
            "sess-abc",
            {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        )
        block.execute_copilot = AsyncMock(return_value=mock_result)
        block.create_session = AsyncMock(return_value="sess-abc")

        input_data = block.Input(prompt="hi", max_recursion_depth=3)
        ctx = _make_context()
        outputs = {}
        async for name, value in block.run(input_data, execution_context=ctx):
            outputs[name] = value

        assert outputs["response"] == "Hello world"
        assert outputs["tool_calls"] == []
        assert outputs["session_id"] == "sess-abc"
        assert outputs["token_usage"]["total_tokens"] == 15
        assert "error" not in outputs

    @pytest.mark.asyncio
    async def test_exception_yields_error(self, block):
        """On unexpected failure, run() should yield an error output."""
        block.execute_copilot = AsyncMock(side_effect=RuntimeError("boom"))
        block.create_session = AsyncMock(return_value="sess-fail")

        input_data = block.Input(prompt="do something", max_recursion_depth=3)
        ctx = _make_context()
        outputs = {}
        with patch("backend.blocks.autopilot._enqueue_for_recovery", new=AsyncMock()):
            async for name, value in block.run(input_data, execution_context=ctx):
                outputs[name] = value

        assert outputs["session_id"] == "sess-fail"
        assert "boom" in outputs.get("error", "")

    @pytest.mark.asyncio
    async def test_cancelled_error_yields_error_and_reraises(self, block):
        """CancelledError should yield error, then re-raise."""
        block.execute_copilot = AsyncMock(side_effect=asyncio.CancelledError())
        block.create_session = AsyncMock(return_value="sess-cancel")

        input_data = block.Input(prompt="do something", max_recursion_depth=3)
        ctx = _make_context()
        outputs = {}
        with pytest.raises(asyncio.CancelledError):
            async for name, value in block.run(input_data, execution_context=ctx):
                outputs[name] = value

        assert outputs["session_id"] == "sess-cancel"
        assert "cancelled" in outputs.get("error", "").lower()

    @pytest.mark.asyncio
    async def test_dry_run_inherited_from_execution_context(self, block):
        """execution_context.dry_run=True must be OR-ed into create_session dry_run
        so that nested AutoPilot sessions simulate even when input_data.dry_run=False.
        """
        mock_result = (
            "ok",
            [],
            "[]",
            "sess-dry",
            {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        )
        block.execute_copilot = AsyncMock(return_value=mock_result)
        block.create_session = AsyncMock(return_value="sess-dry")

        input_data = block.Input(prompt="test", max_recursion_depth=3, dry_run=False)
        ctx = _make_context()
        ctx.dry_run = True  # outer execution is dry_run
        async for _ in block.run(input_data, execution_context=ctx):
            pass

        block.create_session.assert_called_once_with(
            ctx.user_id,
            dry_run=True,
            organization_id=None,
            team_id=None,
            expert_id=None,
            llm_auth_provider="platform",
            llm_credential_id=None,
        )

    @pytest.mark.asyncio
    async def test_existing_session_id_skips_create(self, block):
        """When session_id is provided, create_session should not be called."""
        mock_result = (
            "ok",
            [],
            "[]",
            "existing-sid",
            {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        )
        block.execute_copilot = AsyncMock(return_value=mock_result)
        block.create_session = AsyncMock()

        input_data = block.Input(
            prompt="test", session_id="existing-sid", max_recursion_depth=3
        )
        ctx = _make_context()
        session = SimpleNamespace(
            organization_id=None,
            team_id=None,
            expert_id=None,
            metadata=SimpleNamespace(
                origin="automation",
                for_workflow=True,
                llm_auth_provider="platform",
                llm_credential_id=None,
            ),
        )
        with patch(
            "backend.copilot.model.get_chat_session_metadata",
            new=AsyncMock(return_value=session),
        ):
            async for _ in block.run(input_data, execution_context=ctx):
                pass

        block.create_session.assert_not_called()
        block.execute_copilot.assert_awaited_once()


# ---------------------------------------------------------------------------
# Block registration / ID tests
# ---------------------------------------------------------------------------


class TestExpertScope:
    """A session the block opens or resumes acts as the run's expert, so the
    expert's grants and tool limits follow the graph run into the chat."""

    _RESULT = (
        "ok",
        [],
        "[]",
        "sess-x",
        {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    )

    @pytest.fixture
    def block(self):
        block = AutoPilotBlock()
        block.execute_copilot = AsyncMock(return_value=self._RESULT)
        return block

    def _context(self, expert_id: str | None) -> ExecutionContext:
        ctx = _make_context()
        ctx.expert_id = expert_id
        return ctx

    @pytest.mark.asyncio
    async def test_a_new_session_is_opened_for_the_runs_expert(self, block):
        create_session = AsyncMock(return_value="sess-x")
        block.create_session = create_session
        input_data = block.Input(prompt="hi", max_recursion_depth=3)
        async for _ in block.run(input_data, execution_context=self._context("e-1")):
            pass
        assert create_session.await_args is not None
        assert create_session.await_args.kwargs["expert_id"] == "e-1"

    @pytest.mark.asyncio
    async def test_create_session_hands_the_expert_to_the_chat(self, block):
        create = AsyncMock(
            return_value=SimpleNamespace(
                session_id="sess-x",
                organization_id=None,
                team_id=None,
                expert_id="e-1",
            )
        )
        with (
            patch("backend.copilot.model.create_chat_session", create),
            patch(
                "backend.blocks.autopilot.credit_db",
                return_value=_access_allowed(),
            ),
        ):
            assert (
                await block.create_session("user-1", dry_run=False, expert_id="e-1")
                == "sess-x"
            )
        assert create.await_args is not None
        assert create.await_args.kwargs["expert_id"] == "e-1"
        assert create.await_args.kwargs["origin"] == "automation"

    @pytest.mark.asyncio
    async def test_create_session_asks_for_create_access_and_stops_without_it(
        self, block
    ):
        """A check of the user's access to create there: without it no session
        is made, and the session's own call checks again."""
        create = AsyncMock()
        access = MagicMock(has_live_resource_access=AsyncMock(return_value=False))
        with (
            patch("backend.copilot.model.create_chat_session", create),
            patch("backend.blocks.autopilot.credit_db", return_value=access),
            pytest.raises(BlockExecutionError, match="no longer available"),
        ):
            await block.create_session(
                "user-1", dry_run=False, organization_id="org-1", team_id="team-1"
            )
        access.has_live_resource_access.assert_awaited_once_with(
            "user-1", "org-1", "team-1", "create"
        )
        create.assert_not_awaited()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("session_expert", "run_expert", "resumes"),
        [
            ("e-1", "e-1", True),
            (None, None, True),
            ("e-1", None, False),
            ("e-2", "e-1", False),
            (None, "e-1", False),
        ],
        ids=[
            "same expert",
            "both personal",
            "expert session, personal run",
            "another expert's session",
            "personal session, expert run",
        ],
    )
    async def test_a_session_is_resumed_only_by_a_run_of_its_own_expert(
        self, block, session_expert, run_expert, resumes
    ):
        existing = SimpleNamespace(
            # The run's own workspace, so only the expert can differ.
            organization_id=None,
            team_id=None,
            expert_id=session_expert,
            metadata=SimpleNamespace(
                origin="automation",
                for_workflow=True,
                llm_auth_provider="platform",
                llm_credential_id=None,
            ),
        )
        input_data = block.Input(
            prompt="continue", session_id="sess-x", max_recursion_depth=3
        )
        with patch(
            "backend.copilot.model.get_chat_session_metadata",
            new=AsyncMock(return_value=existing),
        ):
            outputs = {
                name: value
                async for name, value in block.run(
                    input_data, execution_context=self._context(run_expert)
                )
            }
        if resumes:
            assert "error" not in outputs
            block.execute_copilot.assert_awaited_once()
        else:
            assert "different assistant" in outputs["error"]
            block.execute_copilot.assert_not_awaited()


class TestBlockRegistration:
    def test_block_id_matches_constant(self):
        block = AutoPilotBlock()
        assert block.id == AUTOPILOT_BLOCK_ID

    def test_max_recursion_depth_has_upper_bound(self):
        """Schema should enforce le=10."""
        schema = AutoPilotBlock.Input.model_json_schema()
        max_rec = schema["properties"]["max_recursion_depth"]
        assert (
            max_rec.get("maximum") == 10 or max_rec.get("exclusiveMaximum", 999) <= 11
        )

    def test_output_schema_has_no_duplicate_error_field(self):
        """Output should inherit error from BlockSchemaOutput, not redefine it."""
        # The field should exist (inherited) but there should be no explicit
        # redefinition. We verify by checking the class __annotations__ directly.
        assert "error" not in AutoPilotBlock.Output.__annotations__


# ---------------------------------------------------------------------------
# Recovery enqueue integration tests
# ---------------------------------------------------------------------------


class TestRecoveryEnqueue:
    """Tests that run() enqueues orphaned sessions for recovery on failure."""

    @pytest.fixture
    def block(self):
        return AutoPilotBlock()

    @pytest.mark.asyncio
    async def test_recovery_enqueued_on_transient_exception(self, block):
        """A generic exception should trigger _enqueue_for_recovery."""
        block.execute_copilot = AsyncMock(side_effect=RuntimeError("network error"))
        block.create_session = AsyncMock(return_value="sess-recover")

        input_data = block.Input(
            prompt="do work",
            max_recursion_depth=3,
            tools=["web_fetch"],
            tools_exclude=False,
        )
        ctx = _make_context()

        with patch("backend.blocks.autopilot._enqueue_for_recovery") as mock_enqueue:
            mock_enqueue.return_value = None
            outputs = {}
            async for name, value in block.run(input_data, execution_context=ctx):
                outputs[name] = value

        assert "network error" in outputs.get("error", "")
        mock_enqueue.assert_awaited_once_with(
            "sess-recover",
            ctx.user_id,
            "do work",
            False,
            None,
            None,
            None,
            permissions=CopilotPermissions(tools=["web_fetch"], tools_exclude=False),
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "own_tools, outer, tools_left, web_requests_allowed",
        [
            (
                ["web_fetch", "bash_exec"],
                CopilotPermissions(
                    tools=["web_fetch", "web_search"], tools_exclude=False
                ),
                {"web_fetch"},
                True,
            ),
            (
                ["web_fetch"],
                CopilotPermissions(tools=["web_search"], tools_exclude=False),
                set(),
                True,
            ),
            (
                [],
                CopilotPermissions(blocks=["SendWebRequestBlock"]),
                ALL_TOOL_NAMES,
                False,
            ),
        ],
        ids=["shared-tools", "no-shared-tool", "outer-block-filter"],
    )
    async def test_recovery_stays_under_an_outer_blocks_ceiling(
        self, block, own_tools, outer, tools_left, web_requests_allowed
    ):
        """A block nested in another one's turn re-runs under both filters,
        as its first run did, in the form the executor queue carries."""
        block.execute_copilot = AsyncMock(side_effect=RuntimeError("network error"))
        block.create_session = AsyncMock(return_value="sess-nested")
        input_data = block.Input(
            prompt="do work",
            max_recursion_depth=3,
            tools=own_tools,
            tools_exclude=not own_tools,
        )
        token = _inherited_permissions.set(outer)
        try:
            with patch(
                "backend.blocks.autopilot._enqueue_for_recovery"
            ) as mock_enqueue:
                mock_enqueue.return_value = None
                async for _ in block.run(input_data, execution_context=_make_context()):
                    pass
        finally:
            _inherited_permissions.reset(token)

        sent = CopilotPermissions.model_validate_json(
            mock_enqueue.call_args.kwargs["permissions"].model_dump_json()
        )
        assert sent.effective_allowed_tools(ALL_TOOL_NAMES) == tools_left
        assert (
            sent.is_block_allowed(
                "6595ae1f-b924-42cb-9a41-551a0611c4b4", "SendWebRequestBlock"
            )
            is web_requests_allowed
        )

    @pytest.mark.asyncio
    async def test_recovery_not_enqueued_for_recursion_limit(self, block):
        """Recursion limit errors are deliberate — no recovery enqueue."""
        block.execute_copilot = AsyncMock(
            side_effect=SubAgentRecursionError(
                "AutoPilot recursion depth limit reached (3). "
                "The autopilot has called itself too many times."
            )
        )
        block.create_session = AsyncMock(return_value="sess-rec-limit")

        input_data = block.Input(prompt="recurse", max_recursion_depth=3)
        ctx = _make_context()

        with patch("backend.blocks.autopilot._enqueue_for_recovery") as mock_enqueue:
            async for _ in block.run(input_data, execution_context=ctx):
                pass

        mock_enqueue.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_recovery_not_enqueued_for_dry_run(self, block):
        """dry_run=True sessions must not be enqueued (no real consumers)."""
        block.execute_copilot = AsyncMock(side_effect=RuntimeError("transient"))
        block.create_session = AsyncMock(return_value="sess-dry-fail")

        input_data = block.Input(prompt="test", max_recursion_depth=3, dry_run=True)
        ctx = _make_context()

        with patch("backend.blocks.autopilot._enqueue_for_recovery") as mock_enqueue:
            mock_enqueue.return_value = None
            async for _ in block.run(input_data, execution_context=ctx):
                pass

        # _enqueue_for_recovery is called with dry_run=True,
        # so the inner guard returns early without publishing to the queue.
        mock_enqueue.assert_awaited_once()
        positional = mock_enqueue.call_args_list[0][0]
        assert positional[3] is True  # dry_run=True

    @pytest.mark.asyncio
    async def test_recovery_enqueue_failure_does_not_mask_original_error(self, block):
        """If _enqueue_for_recovery itself raises, the original error is still yielded."""
        block.execute_copilot = AsyncMock(side_effect=ValueError("original"))
        block.create_session = AsyncMock(return_value="sess-enq-fail")

        input_data = block.Input(prompt="hello", max_recursion_depth=3)
        ctx = _make_context()

        async def _failing_enqueue(*args, **kwargs):
            raise OSError("rabbitmq down")

        with patch(
            "backend.blocks.autopilot._enqueue_for_recovery",
            side_effect=_failing_enqueue,
        ):
            outputs = {}
            async for name, value in block.run(input_data, execution_context=ctx):
                outputs[name] = value

        # Original error must still be surfaced despite the enqueue failure
        assert outputs.get("error") == "original"
        assert outputs.get("session_id") == "sess-enq-fail"

    @pytest.mark.asyncio
    async def test_recovery_uses_dry_run_from_context(self, block):
        """execution_context.dry_run=True is OR-ed into the dry_run arg."""
        block.execute_copilot = AsyncMock(side_effect=RuntimeError("fail"))
        block.create_session = AsyncMock(return_value="sess-ctx-dry")

        input_data = block.Input(prompt="test", max_recursion_depth=3, dry_run=False)
        ctx = _make_context()
        ctx.dry_run = True  # outer execution is dry_run

        with patch("backend.blocks.autopilot._enqueue_for_recovery") as mock_enqueue:
            mock_enqueue.return_value = None
            async for _ in block.run(input_data, execution_context=ctx):
                pass

        mock_enqueue.assert_awaited_once()
        positional = mock_enqueue.call_args_list[0][0]
        assert positional[3] is True  # dry_run=True

    @pytest.mark.asyncio
    async def test_recovery_uses_effective_prompt_with_system_context(self, block):
        """When system_context is set, _enqueue_for_recovery receives the
        effective_prompt (system_context prepended) so the dedup check in
        maybe_append_user_message passes on replay."""
        block.execute_copilot = AsyncMock(side_effect=RuntimeError("e2b timeout"))
        block.create_session = AsyncMock(return_value="sess-sys-ctx")

        input_data = block.Input(
            prompt="do work",
            system_context="Be concise.",
            max_recursion_depth=3,
        )
        ctx = _make_context()

        with patch("backend.blocks.autopilot._enqueue_for_recovery") as mock_enqueue:
            mock_enqueue.return_value = None
            async for _ in block.run(input_data, execution_context=ctx):
                pass

        mock_enqueue.assert_awaited_once()
        positional = mock_enqueue.call_args_list[0][0]
        assert positional[2] == "[System Context: Be concise.]\n\ndo work"

    @pytest.mark.asyncio
    async def test_recovery_cancelled_error_still_yields_error(self, block):
        """CancelledError during _enqueue_for_recovery still yields the error output."""
        block.execute_copilot = AsyncMock(side_effect=RuntimeError("e2b stall"))
        block.create_session = AsyncMock(return_value="sess-cancel")

        async def _cancelled_enqueue(*args, **kwargs):
            raise asyncio.CancelledError

        outputs = {}
        with patch(
            "backend.blocks.autopilot._enqueue_for_recovery",
            side_effect=_cancelled_enqueue,
        ):
            with pytest.raises(asyncio.CancelledError):
                async for name, value in block.run(
                    block.Input(prompt="do work", max_recursion_depth=3),
                    execution_context=_make_context(),
                ):
                    outputs[name] = value

        # error must be yielded even when recovery raises CancelledError
        assert outputs.get("error") == "e2b stall"
        assert outputs.get("session_id") == "sess-cancel"


def _access_allowed() -> MagicMock:
    """Answers the block's checks of the user's access to the workspace it
    runs in; no database manager runs here to answer them."""
    return MagicMock(has_live_resource_access=AsyncMock(return_value=True))


@pytest.mark.asyncio
async def test_a_recovery_for_a_user_who_lost_access_starts_nothing(monkeypatch):
    """Checked before the recovered turn is scheduled: without the user's
    access to the workspace any more, nothing is scheduled; the turn would
    check again when it started."""
    schedule_turn = AsyncMock()
    denied = SimpleNamespace(has_live_resource_access=AsyncMock(return_value=False))
    monkeypatch.setattr("backend.blocks.autopilot.credit_db", lambda: denied)
    session = AsyncMock(
        return_value=SimpleNamespace(
            organization_id="org-1",
            team_id="team-1",
            expert_id=None,
            metadata=SimpleNamespace(
                llm_auth_provider="platform", llm_credential_id=None
            ),
        )
    )
    with (
        patch("backend.copilot.executor.utils.schedule_turn", schedule_turn),
        patch("backend.copilot.model.get_chat_session", session),
    ):
        await _enqueue_for_recovery(
            "sess-1",
            "user-1",
            "resume",
            dry_run=False,
            organization_id="org-1",
            team_id="team-1",
            expert_id=None,
            permissions=None,
        )

    schedule_turn.assert_not_awaited()
    denied.has_live_resource_access.assert_awaited_once_with(
        "user-1", "org-1", "team-1", "execute"
    )


@pytest.mark.asyncio
async def test_a_recovered_turn_starts_like_any_turn_under_the_blocks_filter():
    """Through ``schedule_turn``, which applies the turn cap, and with the
    filter the first run had, ``render_ui`` still withheld."""
    schedule_turn = AsyncMock()
    session = AsyncMock(
        return_value=SimpleNamespace(
            organization_id="org-1",
            team_id="team-1",
            expert_id=None,
            metadata=SimpleNamespace(
                llm_auth_provider="platform", llm_credential_id=None
            ),
        )
    )
    with (
        patch("backend.copilot.executor.utils.schedule_turn", schedule_turn),
        patch("backend.copilot.model.get_chat_session", session),
        patch("backend.blocks.autopilot.credit_db", return_value=_access_allowed()),
    ):
        await _enqueue_for_recovery(
            "sess-1",
            "user-1",
            "resume",
            dry_run=False,
            organization_id="org-1",
            team_id="team-1",
            expert_id=None,
            permissions=CopilotPermissions(tools=["web_fetch"], tools_exclude=False),
        )
    call = schedule_turn.await_args
    assert call is not None
    assert call.kwargs["session_id"] == "sess-1"
    assert call.kwargs["organization_id"] == "org-1"
    assert call.kwargs["team_id"] == "team-1"
    assert call.kwargs["permissions"].tools == ["web_fetch"]
    assert call.kwargs["permissions"].tools_exclude is False
