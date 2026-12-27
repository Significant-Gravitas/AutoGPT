"""Two steps of the send path no end-to-end scenario can reach: both
attachment lookups failing at once, and a refusal shaped like the queue's
"no running turn" coming from elsewhere. The lookups and the queue are stood
in for; the steps around them are the service's own."""

import asyncio
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest
import pytest_mock

from backend.copilot.chats import attempt, send
from backend.copilot.chats.attempt import SendAttempt
from backend.copilot.chats.models import ChatCaller, OutgoingMessage
from backend.copilot.chats.refusals import ChatRefusal
from backend.copilot.pending_message_helpers import NoTurnRunning


def _attempt(request: OutgoingMessage) -> SendAttempt:
    session: Any = SimpleNamespace(
        expert_id=None, organization_id="org-1", team_id=None
    )
    return SendAttempt(
        ChatCaller.web("user-1", "org-1"),
        "chat-1",
        request,
        session,
        arrived_at=0.0,
        message=request.message,
        interview_plan=None,
    )


async def test_a_refused_file_answers_before_a_failed_folder_lookup(
    mocker: pytest_mock.MockerFixture,
) -> None:
    """The folder lookup fails first; the file's refusal is the answer."""

    async def refuse_the_file(*_: Any, **__: Any) -> list[Any]:
        await asyncio.sleep(0)
        raise ChatRefusal("attachment_not_allowed", 400, "Not your file")

    mocker.patch.object(
        send, "resolve_attachments_for_http", new=AsyncMock(side_effect=refuse_the_file)
    )
    mocker.patch.object(
        send,
        "resolve_attachable_workspace_folders",
        new=AsyncMock(side_effect=RuntimeError("folders unreadable")),
    )
    sending = _attempt(
        OutgoingMessage(message="Read these", file_ids=["f-1"], folder_ids=["d-1"])
    )

    with pytest.raises(ChatRefusal) as refused:
        await send._attach_files(sending)

    assert (refused.value.code, refused.value.detail) == (
        "attachment_not_allowed",
        "Not your file",
    )


async def test_only_the_queues_no_running_turn_starts_a_new_turn(
    mocker: pytest_mock.MockerFixture,
) -> None:
    queue = mocker.patch.object(
        attempt, "queue_pending_for_http", new=AsyncMock(side_effect=NoTurnRunning())
    )
    sending = _attempt(OutgoingMessage(message="More"))

    assert await sending.queue_follow_up() is False

    # The same code from elsewhere, as a turn that started meanwhile answers:
    # the send's answer, never a new turn.
    queue.side_effect = ChatRefusal("send_again", 409, "Another reply started")
    with pytest.raises(ChatRefusal) as refused:
        await sending.queue_follow_up()
    assert refused.value.detail == "Another reply started"
