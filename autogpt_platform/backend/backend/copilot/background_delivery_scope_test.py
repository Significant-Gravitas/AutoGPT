"""A finished background subtask's follow-up is queued as every queued turn
is: its owner's access to the parent chat's workspace is checked, then the
follow-up is queued acting for them there, so the database manager checks it
in the call that queues it (`backend.data.acting_for`). Refused either way, it
waits for the next sweep."""

from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from backend.copilot import background_delivery
from backend.data.acting_for import ACTING_FOR_HEADER, ActingFor, acting_for_headers
from backend.data.scoped_writes import ScopedWriteRefused


@asynccontextmanager
async def _locked(_session_id):
    yield True


@pytest.fixture
def deps(monkeypatch):
    sent: list[dict[str, str]] = []
    queued: list[BaseException | str] = ["queued"]

    async def enqueue(*_args):
        sent.append(acting_for_headers())
        answer = queued[0]
        if isinstance(answer, BaseException):
            raise answer
        return answer

    chats = MagicMock()
    chats.get_chat_session_metadata = AsyncMock(
        return_value=SimpleNamespace(organization_id="org-1", team_id="team-1")
    )
    chats.get_chat_session_status = AsyncMock(return_value="idle")
    tasks = MagicMock(enqueue_background_followup=AsyncMock(side_effect=enqueue))
    access = MagicMock(has_live_resource_access=AsyncMock(return_value=True))
    dispatch = AsyncMock()
    monkeypatch.setattr(background_delivery, "chat_db", lambda: chats)
    monkeypatch.setattr(background_delivery, "background_task_db", lambda: tasks)
    monkeypatch.setattr(background_delivery, "credit_db", lambda: access)
    monkeypatch.setattr(background_delivery, "_get_session_lock", _locked)
    monkeypatch.setattr(background_delivery, "task_metadata", lambda *_args: {})
    monkeypatch.setattr(background_delivery, "invalidate_session_cache", AsyncMock())
    monkeypatch.setattr(background_delivery, "dispatch_next_for_user", dispatch)
    return SimpleNamespace(
        sent=sent, queued=queued, access=access, tasks=tasks, dispatch=dispatch
    )


def _chat():
    """The follow-up's chat, as the sweep read it."""
    return SimpleNamespace(organization_id="org-1", team_id="team-1")


def _task():
    return SimpleNamespace(
        id="task-1",
        user_id="user-1",
        parent_session_id="parent-1",
        child_session_id="child-1",
        outcome="completed",
        context=SimpleNamespace(envelope=MagicMock()),
    )


@pytest.mark.asyncio
async def test_a_followup_is_queued_acting_for_its_owner(deps):
    await background_delivery._deliver(_task(), _chat())

    scope = ActingFor(
        user_id="user-1", organization_id="org-1", team_id="team-1", access="execute"
    ).model_dump_json()
    deps.access.has_live_resource_access.assert_awaited_once_with(
        "user-1", "org-1", "team-1", "execute"
    )
    assert (deps.sent, acting_for_headers()) == ([{ACTING_FOR_HEADER: scope}], {})
    deps.dispatch.assert_awaited_once_with("user-1")


@pytest.mark.asyncio
async def test_a_followup_whose_owner_has_no_access_waits(deps):
    deps.access.has_live_resource_access.return_value = False

    await background_delivery._deliver(_task(), _chat())

    deps.tasks.enqueue_background_followup.assert_not_awaited()
    deps.dispatch.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_followup_refused_in_its_call_waits_quietly(deps):
    """Its owner lost access between the check and the call: the call refuses
    it, and it waits for the next sweep, as one refused by the check does,
    rather than fail the sweep's pass over it."""
    deps.queued[0] = ScopedWriteRefused("workspace_access_revoked")

    await background_delivery._deliver(_task(), _chat())

    assert len(deps.sent) == 1
    deps.dispatch.assert_not_awaited()
