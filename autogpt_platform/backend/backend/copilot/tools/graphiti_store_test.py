"""Tests for MemoryStoreTool."""

import json
from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from backend.copilot.graphiti import rollout
from backend.copilot.graphiti.ingest import MAX_EPISODE_BODY_BYTES
from backend.copilot.graphiti.scope import MemoryScope
from backend.copilot.model import ChatSession
from backend.copilot.tools.graphiti_store import MemoryStoreTool
from backend.copilot.tools.models import ErrorResponse, MemoryStoreResponse


@pytest.fixture(autouse=True)
def _enable_shared_memory_rollout(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(rollout, "SHARED_MEMORY", True)
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")


def _make_session(
    session_id: str = "test-session", *, expert_id: str | None = None
) -> ChatSession:
    return ChatSession(
        session_id=session_id,
        user_id="test-user",
        title=None,
        messages=[],
        usage=[],
        credentials={},
        started_at=datetime.now(UTC),
        updated_at=datetime.now(UTC),
        expert_id=expert_id,
    )


def _org_session(
    session_id: str = "test-session",
    org_id: str | None = "org-1",
    team_id: str | None = None,
) -> ChatSession:
    return ChatSession(
        session_id=session_id,
        user_id="test-user",
        title=None,
        messages=[],
        usage=[],
        credentials={},
        started_at=datetime.now(UTC),
        updated_at=datetime.now(UTC),
        organization_id=org_id,
        team_id=team_id,
    )


@pytest.fixture(autouse=True)
def _memory_is_set_up():
    """The keys memory needs are present unless a test says otherwise."""
    ok = MagicMock(status="ok", message=None)
    with (
        patch("backend.copilot.tools.graphiti_store.setup_problem", return_value=None),
        patch(
            "backend.copilot.tools.graphiti_store.probe_embedder",
            new=AsyncMock(return_value=ok),
        ),
    ):
        yield


@pytest.fixture(autouse=True)
def _display_name():
    with patch(
        "backend.copilot.tools.graphiti_store.resolve_user_name",
        new_callable=AsyncMock,
        return_value="Alice",
    ):
        yield


class TestMemoryStoreTool:
    """Tests for MemoryStoreTool._execute."""

    @pytest.mark.asyncio
    async def test_store_names_the_user_as_subject(self):
        """A JSON episode has no speaker, so the envelope must name the user
        for the extractor to have a second entity to relate the fact to."""
        tool = MemoryStoreTool()
        mock_enqueue = AsyncMock(return_value=True)

        with (
            patch(
                "backend.copilot.tools.graphiti_store.enqueue_episode",
                mock_enqueue,
            ),
        ):
            await tool._execute(
                user_id="user-1",
                session=_make_session(),
                name="crm_is_hubspot",
                content="CRM used is HubSpot.",
            )

        envelope = json.loads(mock_enqueue.await_args.kwargs["episode_body"])
        assert envelope["user"] == "Alice"

    @pytest.mark.asyncio
    async def test_store_no_user_returns_error(self):
        tool = MemoryStoreTool()
        session = _make_session()

        result = await tool._execute(
            user_id=None,
            session=session,
            name="pref",
            content="likes python",
        )

        assert isinstance(result, ErrorResponse)
        assert "Authentication required" in result.message
        assert result.session_id == "test-session"

    @pytest.mark.asyncio
    async def test_store_does_not_depend_on_a_flag_provider(self):
        tool = MemoryStoreTool()
        session = _make_session()

        with (
            patch(
                "backend.util.feature_flag.is_feature_enabled",
                new=AsyncMock(side_effect=RuntimeError("provider unavailable")),
            ) as flags,
            patch(
                "backend.copilot.tools.graphiti_store.enqueue_episode",
                new=AsyncMock(return_value=True),
            ) as enqueue,
        ):
            result = await tool._execute(
                user_id="user-1",
                session=session,
                name="pref",
                content="likes python",
            )

        assert isinstance(result, MemoryStoreResponse)
        enqueue.assert_awaited_once()
        flags.assert_not_called()

    @pytest.mark.asyncio
    async def test_store_missing_name_returns_error(self):
        tool = MemoryStoreTool()
        session = _make_session()

        result = await tool._execute(
            user_id="user-1",
            session=session,
            name="",
            content="likes python",
        )

        assert isinstance(result, ErrorResponse)
        assert "'name' and 'content' are required" in result.message

    @pytest.mark.asyncio
    async def test_store_missing_content_returns_error(self):
        tool = MemoryStoreTool()
        session = _make_session()

        result = await tool._execute(
            user_id="user-1",
            session=session,
            name="pref",
            content="",
        )

        assert isinstance(result, ErrorResponse)
        assert "'name' and 'content' are required" in result.message

    @pytest.mark.asyncio
    async def test_store_missing_both_name_and_content_returns_error(self):
        tool = MemoryStoreTool()
        session = _make_session()

        result = await tool._execute(
            user_id="user-1",
            session=session,
            name="",
            content="",
        )

        assert isinstance(result, ErrorResponse)
        assert "'name' and 'content' are required" in result.message

    @pytest.mark.asyncio
    async def test_store_success_enqueues_episode(self):
        tool = MemoryStoreTool()
        session = _make_session()

        mock_enqueue = AsyncMock()

        with (
            patch(
                "backend.copilot.tools.graphiti_store.enqueue_episode",
                mock_enqueue,
            ),
        ):
            result = await tool._execute(
                user_id="user-1",
                session=session,
                name="user_prefers_python",
                content="The user prefers Python over JavaScript.",
                source_description="Direct statement",
            )

        assert isinstance(result, MemoryStoreResponse)
        assert result.memory_name == "user_prefers_python"
        assert "queued for storage" in result.message
        assert result.session_id == "test-session"

        mock_enqueue.assert_awaited_once()
        call_kwargs = mock_enqueue.await_args.kwargs
        assert call_kwargs["name"] == "user_prefers_python"
        assert call_kwargs["source_description"] == "Direct statement"
        assert call_kwargs["is_json"] is True
        envelope = json.loads(call_kwargs["episode_body"])
        assert envelope["content"] == "The user prefers Python over JavaScript."
        assert envelope["memory_kind"] == "fact"

    @pytest.mark.asyncio
    async def test_store_success_uses_default_source_description(self):
        tool = MemoryStoreTool()
        session = _make_session()

        mock_enqueue = AsyncMock()

        with (
            patch(
                "backend.copilot.tools.graphiti_store.enqueue_episode",
                mock_enqueue,
            ),
        ):
            result = await tool._execute(
                user_id="user-1",
                session=session,
                name="some_fact",
                content="A fact worth remembering.",
            )

        assert isinstance(result, MemoryStoreResponse)
        mock_enqueue.assert_awaited_once()
        call_kwargs = mock_enqueue.await_args.kwargs
        assert call_kwargs["name"] == "some_fact"
        assert call_kwargs["source_description"] == "Conversation memory"
        assert call_kwargs["is_json"] is True
        envelope = json.loads(call_kwargs["episode_body"])
        assert envelope["content"] == "A fact worth remembering."

    @pytest.mark.asyncio
    async def test_store_expert_session_enqueues_in_expert_scope(self):
        tool = MemoryStoreTool()
        session = _make_session(expert_id="expert-1")
        mock_enqueue = AsyncMock(return_value=True)

        with (
            patch(
                "backend.copilot.tools.graphiti_store.enqueue_episode",
                mock_enqueue,
            ),
        ):
            result = await tool._execute(
                user_id="user-1",
                session=session,
                name="private_fact",
                content="Only this expert should remember this.",
            )

        assert isinstance(result, MemoryStoreResponse)
        assert mock_enqueue.await_args.args[0] == MemoryScope.for_expert(
            "user-1", "expert-1"
        )

    @pytest.mark.asyncio
    async def test_store_rejects_an_invalid_memory_scope_before_enqueue(self):
        tool = MemoryStoreTool()
        mock_enqueue = AsyncMock(return_value=True)

        with (
            patch(
                "backend.copilot.tools.graphiti_store.enqueue_episode",
                mock_enqueue,
            ),
        ):
            result = await tool._execute(
                user_id="not a valid id",
                session=_make_session(),
                name="some_fact",
                content="A fact worth remembering.",
            )

        assert isinstance(result, ErrorResponse)
        assert result.message == "Invalid user ID for memory operations."
        mock_enqueue.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_store_invalid_source_kind_falls_back(self):
        """Invalid enum values should fall back to defaults, not crash."""
        tool = MemoryStoreTool()
        session = _make_session()

        mock_enqueue = AsyncMock()

        with (
            patch(
                "backend.copilot.tools.graphiti_store.enqueue_episode",
                mock_enqueue,
            ),
        ):
            result = await tool._execute(
                user_id="user-1",
                session=session,
                name="some_fact",
                content="A fact.",
                source_kind="INVALID_SOURCE",
                memory_kind="INVALID_KIND",
            )

        assert isinstance(result, MemoryStoreResponse)
        envelope = json.loads(mock_enqueue.await_args.kwargs["episode_body"])
        assert envelope["source_kind"] == "user_asserted"
        assert envelope["memory_kind"] == "fact"

    @pytest.mark.asyncio
    async def test_store_valid_enum_values_preserved(self):
        tool = MemoryStoreTool()
        session = _make_session()

        mock_enqueue = AsyncMock()

        with (
            patch(
                "backend.copilot.tools.graphiti_store.enqueue_episode",
                mock_enqueue,
            ),
        ):
            result = await tool._execute(
                user_id="user-1",
                session=session,
                name="rule_1",
                content="Always CC Sarah.",
                source_kind="user_asserted",
                memory_kind="rule",
            )

        assert isinstance(result, MemoryStoreResponse)
        envelope = json.loads(mock_enqueue.await_args.kwargs["episode_body"])
        assert envelope["source_kind"] == "user_asserted"
        assert envelope["memory_kind"] == "rule"

    @pytest.mark.asyncio
    async def test_store_with_a_rejected_key_says_so_and_queues_nothing(self):
        """A key that is set but refused would fail later in the worker, so
        the chat hears it now."""
        mock_enqueue = AsyncMock(return_value=True)
        rejected = MagicMock(status="rejected", message="Memory: key rejected.")
        with (
            patch(
                "backend.copilot.tools.graphiti_store.probe_embedder",
                new=AsyncMock(return_value=rejected),
            ),
            patch("backend.copilot.tools.graphiti_store.enqueue_episode", mock_enqueue),
        ):
            result = await MemoryStoreTool()._execute(
                user_id="user-1",
                session=_make_session(),
                name="pref",
                content="likes python",
            )

        assert isinstance(result, ErrorResponse)
        assert result.message == "Memory: key rejected."
        mock_enqueue.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_store_without_a_key_says_so_and_queues_nothing(self):
        """No key means the background worker would drop the memory later,
        so the chat is told now and nothing is queued."""
        mock_enqueue = AsyncMock(return_value=True)
        with (
            patch(
                "backend.copilot.tools.graphiti_store.setup_problem",
                return_value="Memory is not set up: no key.",
            ),
            patch("backend.copilot.tools.graphiti_store.enqueue_episode", mock_enqueue),
        ):
            result = await MemoryStoreTool()._execute(
                user_id="user-1",
                session=_make_session(),
                name="pref",
                content="likes python",
            )

        assert isinstance(result, ErrorResponse)
        assert result.message == "Memory is not set up: no key."
        mock_enqueue.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_store_queue_full_returns_retryable_error(self):
        tool = MemoryStoreTool()
        session = _make_session()

        with (
            patch(
                "backend.copilot.tools.graphiti_store.enqueue_episode",
                new_callable=AsyncMock,
                return_value=False,
            ),
        ):
            result = await tool._execute(
                user_id="user-1",
                session=session,
                name="pref",
                content="likes python",
            )

        assert isinstance(result, ErrorResponse)
        assert "queue" in result.message.lower()
        assert "try again" in result.message.lower()

    @pytest.mark.asyncio
    async def test_store_oversized_content_returns_split_guidance_without_enqueueing(
        self,
    ):
        """An envelope over the 64KB ingest cap is a permanent rejection.
        The tool must tell the LLM to split the content — not surface the
        retryable queue-full message that invites an identical retry —
        and must never hand the oversized body to the ingest queue."""
        tool = MemoryStoreTool()
        session = _make_session()

        mock_enqueue = AsyncMock()

        with (
            patch(
                "backend.copilot.tools.graphiti_store.enqueue_episode",
                mock_enqueue,
            ),
        ):
            result = await tool._execute(
                user_id="user-1",
                session=session,
                name="giant_memory",
                content="x" * (MAX_EPISODE_BODY_BYTES + 1),
            )

        assert isinstance(result, ErrorResponse)
        assert "too large" in result.message.lower()
        assert "split" in result.message.lower()
        assert "queue" not in result.message.lower()
        assert "try again" not in result.message.lower()
        mock_enqueue.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_store_size_check_measures_full_envelope_not_just_content(self):
        """The cap applies to the serialized MemoryEnvelope (what is
        actually enqueued), so content just under the cap is still
        rejected once the envelope's metadata pushes it over."""
        tool = MemoryStoreTool()
        session = _make_session()

        mock_enqueue = AsyncMock()

        with (
            patch(
                "backend.copilot.tools.graphiti_store.enqueue_episode",
                mock_enqueue,
            ),
        ):
            result = await tool._execute(
                user_id="user-1",
                session=session,
                name="barely_oversized_memory",
                content="x" * (MAX_EPISODE_BODY_BYTES - 10),
            )

        assert isinstance(result, ErrorResponse)
        assert "too large" in result.message.lower()
        mock_enqueue.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_store_with_scope(self):
        tool = MemoryStoreTool()
        session = _make_session()

        mock_enqueue = AsyncMock()

        with (
            patch(
                "backend.copilot.tools.graphiti_store.enqueue_episode",
                mock_enqueue,
            ),
        ):
            result = await tool._execute(
                user_id="user-1",
                session=session,
                name="project_note",
                content="CRM uses PostgreSQL.",
                scope="project:crm",
            )

        assert isinstance(result, MemoryStoreResponse)
        envelope = json.loads(mock_enqueue.await_args.kwargs["episode_body"])
        assert envelope["scope"] == "project:crm"


class TestMemoryStoreTierGovernance:
    """Shared-tier writes route to the tier's group and land active or
    tentative per the writer's role + the org hold-buffer setting."""

    def _patches(
        self,
        *,
        is_org_admin=None,
        can_write_org_memory=None,
        hold_buffer=None,
        resolve_store_team=None,
    ):
        from contextlib import ExitStack

        stack = ExitStack()

        enqueue = stack.enter_context(
            patch(
                "backend.copilot.tools.graphiti_store.enqueue_episode",
                new_callable=AsyncMock,
                return_value=True,
            )
        )
        if can_write_org_memory is not None:
            stack.enter_context(
                patch(
                    "backend.copilot.tools.graphiti_store.can_write_org_memory",
                    new_callable=AsyncMock,
                    return_value=can_write_org_memory,
                )
            )
        if is_org_admin is not None:
            stack.enter_context(
                patch(
                    "backend.copilot.tools.graphiti_store.is_org_admin",
                    new_callable=AsyncMock,
                    return_value=is_org_admin,
                )
            )
        if hold_buffer is not None:
            stack.enter_context(
                patch(
                    "backend.copilot.tools.graphiti_store.hold_buffer_enabled",
                    new_callable=AsyncMock,
                    return_value=hold_buffer,
                )
            )
        if resolve_store_team is not None:
            stack.enter_context(
                patch(
                    "backend.copilot.tools.graphiti_store.resolve_store_team",
                    resolve_store_team,
                )
            )
        return stack, enqueue

    @pytest.mark.asyncio
    async def test_org_store_as_admin_lands_active(self) -> None:
        tool = MemoryStoreTool()
        stack, enqueue = self._patches(
            is_org_admin=True, can_write_org_memory=True, hold_buffer=True
        )
        with stack:
            result = await tool._execute(
                user_id="user-1",
                session=_org_session(),
                name="policy",
                content="Refunds within 30 days.",
                tier="org",
            )

        assert isinstance(result, MemoryStoreResponse)
        kwargs = enqueue.await_args.kwargs
        assert kwargs["group_id"] == "org_org-1"
        assert kwargs["edge_metadata"]["status"] == "active"
        envelope = json.loads(kwargs["episode_body"])
        assert envelope["status"] == "active"
        assert "queued for storage in org memory" in result.message

    @pytest.mark.asyncio
    async def test_org_store_non_member_rejected(self) -> None:
        # A revoked/stale org membership must be blocked at the write path.
        tool = MemoryStoreTool()
        stack, enqueue = self._patches(can_write_org_memory=False, hold_buffer=True)
        with stack:
            result = await tool._execute(
                user_id="user-1",
                session=_org_session(),
                name="policy",
                content="Refunds within 30 days.",
                tier="org",
            )

        assert isinstance(result, ErrorResponse)
        assert "resource access" in result.message
        enqueue.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_org_store_as_member_lands_tentative(self) -> None:
        tool = MemoryStoreTool()
        stack, enqueue = self._patches(
            is_org_admin=False, can_write_org_memory=True, hold_buffer=True
        )
        with stack:
            result = await tool._execute(
                user_id="user-1",
                session=_org_session(),
                name="policy",
                content="Refunds within 30 days.",
                tier="org",
            )

        assert isinstance(result, MemoryStoreResponse)
        kwargs = enqueue.await_args.kwargs
        assert kwargs["group_id"] == "org_org-1"
        assert kwargs["edge_metadata"]["status"] == "tentative"
        envelope = json.loads(kwargs["episode_body"])
        assert envelope["status"] == "tentative"
        assert "pending admin review" in result.message

    @pytest.mark.asyncio
    async def test_org_store_member_active_when_hold_buffer_disabled(self) -> None:
        tool = MemoryStoreTool()
        stack, enqueue = self._patches(
            is_org_admin=False, can_write_org_memory=True, hold_buffer=False
        )
        with stack:
            result = await tool._execute(
                user_id="user-1",
                session=_org_session(),
                name="policy",
                content="Refunds within 30 days.",
                tier="org",
            )

        assert isinstance(result, MemoryStoreResponse)
        assert enqueue.await_args.kwargs["edge_metadata"]["status"] == "active"
        assert "pending admin review" not in result.message

    @pytest.mark.asyncio
    async def test_org_store_without_org_context_errors(self) -> None:
        tool = MemoryStoreTool()
        stack, enqueue = self._patches(is_org_admin=True, hold_buffer=True)
        with stack:
            result = await tool._execute(
                user_id="user-1",
                session=_org_session(org_id=None),
                name="policy",
                content="Refunds within 30 days.",
                tier="org",
            )

        assert isinstance(result, ErrorResponse)
        assert "organization" in result.message.lower()
        enqueue.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_team_store_as_team_admin_lands_active(self) -> None:
        tool = MemoryStoreTool()
        from types import SimpleNamespace

        resolve = AsyncMock(
            return_value=SimpleNamespace(team_id="team-1", is_admin=True)
        )
        stack, enqueue = self._patches(hold_buffer=True, resolve_store_team=resolve)
        with stack:
            result = await tool._execute(
                user_id="user-1",
                session=_org_session(team_id="team-1"),
                name="convention",
                content="Deploys go out Tuesdays.",
                tier="team",
            )

        assert isinstance(result, MemoryStoreResponse)
        kwargs = enqueue.await_args.kwargs
        assert kwargs["group_id"] == "team_team-1"
        assert kwargs["edge_metadata"]["status"] == "active"
        assert "queued for storage in team memory" in result.message

    @pytest.mark.asyncio
    async def test_team_store_as_non_admin_member_lands_tentative(self) -> None:
        tool = MemoryStoreTool()
        from types import SimpleNamespace

        resolve = AsyncMock(
            return_value=SimpleNamespace(team_id="team-1", is_admin=False)
        )
        stack, enqueue = self._patches(hold_buffer=True, resolve_store_team=resolve)
        with stack:
            result = await tool._execute(
                user_id="user-1",
                session=_org_session(team_id="team-1"),
                name="convention",
                content="Deploys go out Tuesdays.",
                tier="team",
            )

        assert isinstance(result, MemoryStoreResponse)
        assert enqueue.await_args.kwargs["edge_metadata"]["status"] == "tentative"
        assert "pending admin review" in result.message

    @pytest.mark.asyncio
    async def test_team_store_when_not_a_member_errors_clearly(self) -> None:
        from backend.copilot.graphiti.tiers import TierError

        tool = MemoryStoreTool()
        resolve = AsyncMock(
            side_effect=TierError(
                "You are not an active member of the specified team, so you "
                "cannot store to its team memory."
            )
        )
        stack, enqueue = self._patches(hold_buffer=True, resolve_store_team=resolve)
        with stack:
            result = await tool._execute(
                user_id="user-1",
                session=_org_session(team_id="team-1"),
                name="convention",
                content="Deploys go out Tuesdays.",
                tier="team",
            )

        assert isinstance(result, ErrorResponse)
        assert "not an active member" in result.message
        enqueue.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_personal_tier_stamps_scope_metadata(self) -> None:
        tool = MemoryStoreTool()
        stack, enqueue = self._patches()
        with stack:
            result = await tool._execute(
                user_id="user-1",
                session=_org_session(org_id="org-1", team_id="team-1"),
                name="pref",
                content="likes python",
            )

        assert isinstance(result, MemoryStoreResponse)
        kwargs = enqueue.await_args.kwargs
        assert kwargs["group_id"] is None  # personal path
        assert kwargs["edge_metadata"]["status"] == "active"
        assert kwargs["edge_metadata"]["scope"] == "real:global"
        assert kwargs["edge_metadata"]["source_kind"] == "user_asserted"
        assert "queued for storage" in result.message
