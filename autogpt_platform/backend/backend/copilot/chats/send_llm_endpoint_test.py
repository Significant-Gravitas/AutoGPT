"""When a send saves the endpoint it picked."""

from datetime import UTC, datetime
from unittest.mock import AsyncMock

import pytest
import pytest_mock
from fastapi import HTTPException

from backend.copilot.chats import llm_endpoint_pick, send
from backend.copilot.chats.attempt import SendAttempt
from backend.copilot.chats.models import ChatCaller, OutgoingMessage, SendOutcome
from backend.copilot.llm_endpoints import LlmEndpoint
from backend.copilot.model import ChatSessionInfo

USER_ID = "3e53486c-cf57-477e-ba2a-cb02dc828e1a"


@pytest.fixture(autouse=True)
def registry(mocker: pytest_mock.MockerFixture) -> None:
    mocker.patch(
        "backend.copilot.llm_endpoints._registered",
        return_value=[
            LlmEndpoint(
                id="ollama",
                name="Ollama",
                base_url="http://localhost:11434/v1",
                models=("llama3.1",),
            )
        ],
    )


@pytest.fixture
def persist(mocker: pytest_mock.MockerFixture) -> AsyncMock:
    return mocker.patch.object(
        llm_endpoint_pick,
        "update_session_llm_endpoint",
        new=AsyncMock(return_value=True),
    )


def _admitted(mocker: pytest_mock.MockerFixture, **fields) -> OutgoingMessage:
    now = datetime.now(UTC)
    session = ChatSessionInfo(
        session_id="sess-1",
        user_id=USER_ID,
        usage=[],
        started_at=now,
        updated_at=now,
    )
    request = OutgoingMessage(llm_endpoint_id="ollama", **{"message": "hi", **fields})
    attempt = SendAttempt(
        ChatCaller(user_id=USER_ID, organization_id="org-1"),
        "sess-1",
        request,
        session,
        arrived_at=0,
        message=request.message,
        interview_plan=None,
    )
    mocker.patch.object(send, "_admit", new=AsyncMock(return_value=attempt))
    mocker.patch.object(
        send, "wait_for_stopped_turn", new=AsyncMock(return_value=False)
    )
    mocker.patch.object(send.admission, "enforce_platform_allowance", new=AsyncMock())
    return request


async def _send(request: OutgoingMessage) -> SendOutcome:
    caller = ChatCaller(user_id=USER_ID, organization_id="org-1")
    return await send.send_message(caller, "sess-1", request)


@pytest.mark.asyncio
async def test_the_pick_is_saved_before_the_turn_starts(
    mocker: pytest_mock.MockerFixture, persist: AsyncMock
):
    request = _admitted(mocker)

    async def start_turn(attempt: SendAttempt) -> SendOutcome:
        persist.assert_awaited_once_with("sess-1", USER_ID, "ollama", "llama3.1")
        return SendOutcome(delivery="started", chat=attempt.session, turn_id="t")

    mocker.patch.object(send, "start_turn", new=start_turn)

    assert (await _send(request)).delivery == "started"


@pytest.mark.asyncio
async def test_a_send_refused_for_allowance_leaves_the_chats_endpoint(
    mocker: pytest_mock.MockerFixture, persist: AsyncMock
):
    request = _admitted(mocker)
    mocker.patch.object(
        send.admission,
        "enforce_platform_allowance",
        new=AsyncMock(side_effect=HTTPException(status_code=429)),
    )

    with pytest.raises(HTTPException):
        await _send(request)

    persist.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_message_with_no_text_cannot_redirect_a_running_turn(
    mocker: pytest_mock.MockerFixture, persist: AsyncMock
):
    request = _admitted(mocker, message="", is_user_message=False)
    mocker.patch.object(send, "is_turn_in_flight", new=AsyncMock(return_value=True))

    with pytest.raises(HTTPException) as exc:
        await _send(request)

    assert exc.value.detail == "llm_endpoint_change_while_turn_in_flight"
    persist.assert_not_awaited()
