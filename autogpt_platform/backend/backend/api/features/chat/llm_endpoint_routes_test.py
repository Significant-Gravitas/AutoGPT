"""Tests for the per-chat LLM endpoint pick on the chat routes."""

from datetime import UTC, datetime
from unittest.mock import AsyncMock, patch

import fastapi
import fastapi.testclient
import pytest
import pytest_mock
from fastapi import HTTPException

from backend.api.features.chat import routes as chat_routes
from backend.api.features.chat.routes import StreamChatRequest
from backend.copilot.chats import llm_endpoint_pick
from backend.copilot.chats.llm_endpoint_pick import (
    check_llm_endpoint_pick,
    save_llm_endpoint_pick,
)
from backend.copilot.chats.team_expert import MODEL_IS_FIXED
from backend.copilot.llm_endpoints import LlmEndpoint
from backend.copilot.model import (
    ChatSessionInfo,
    ChatSessionMetadata,
    LocalExecutionTargetMetadata,
)
from backend.copilot.onboarding_interview import (
    INTERVIEW_NO_CONNECTION_CHANGE,
    ONBOARDING_INTERVIEW_KIND,
)
from backend.util.exceptions import RedisError

USER_ID = "3e53486c-cf57-477e-ba2a-cb02dc828e1a"

ENDPOINTS = [
    LlmEndpoint(
        id="ollama",
        name="Ollama",
        base_url="http://localhost:11434/v1",
        api_key="secret-key",  # type: ignore[arg-type]
        models=("llama3.1", "qwen3"),
    ),
]


def _session(**metadata) -> ChatSessionInfo:
    now = datetime.now(UTC)
    return ChatSessionInfo(
        session_id="sess-1",
        user_id=USER_ID,
        usage=[],
        started_at=now,
        updated_at=now,
        metadata=ChatSessionMetadata(**metadata),
    )


def _request(**fields) -> StreamChatRequest:
    return StreamChatRequest(message="hi", **fields)


async def _apply_llm_endpoint(
    session, user_id, request, *, turn_in_flight: bool = False
) -> None:
    """A check and its save, as a send that is taken runs them."""
    pick = check_llm_endpoint_pick(
        session, user_id, request, turn_in_flight=turn_in_flight
    )
    await save_llm_endpoint_pick(session, user_id, pick)


@pytest.fixture(autouse=True)
def registry():
    with patch("backend.copilot.llm_endpoints._registered", return_value=ENDPOINTS):
        yield


@pytest.fixture
def persist(mocker: pytest_mock.MockerFixture) -> AsyncMock:
    return mocker.patch.object(
        llm_endpoint_pick,
        "update_session_llm_endpoint",
        new=AsyncMock(return_value=True),
    )


@pytest.mark.asyncio
async def test_unset_field_leaves_the_choice_alone(persist):
    session = _session(llm_endpoint_id="ollama", llm_endpoint_model="qwen3")
    await _apply_llm_endpoint(session, USER_ID, _request())
    persist.assert_not_awaited()
    assert session.metadata.llm_endpoint_id == "ollama"


@pytest.mark.asyncio
async def test_pick_is_saved_with_first_model_by_default(persist):
    session = _session()
    await _apply_llm_endpoint(session, USER_ID, _request(llm_endpoint_id="ollama"))
    persist.assert_awaited_once_with("sess-1", USER_ID, "ollama", "llama3.1")
    assert session.metadata.llm_endpoint_id == "ollama"
    assert session.metadata.llm_endpoint_model == "llama3.1"


@pytest.mark.asyncio
async def test_pick_with_model(persist):
    session = _session()
    await _apply_llm_endpoint(
        session,
        USER_ID,
        _request(llm_endpoint_id="ollama", llm_endpoint_model="qwen3"),
    )
    persist.assert_awaited_once_with("sess-1", USER_ID, "ollama", "qwen3")


@pytest.mark.asyncio
async def test_same_pick_is_not_written_again(persist):
    session = _session(llm_endpoint_id="ollama", llm_endpoint_model="qwen3")
    await _apply_llm_endpoint(
        session,
        USER_ID,
        _request(llm_endpoint_id="ollama", llm_endpoint_model="qwen3"),
    )
    persist.assert_awaited_once_with("sess-1", USER_ID, "ollama", "qwen3")


@pytest.mark.asyncio
async def test_null_resets_to_default(persist):
    session = _session(llm_endpoint_id="ollama", llm_endpoint_model="qwen3")
    await _apply_llm_endpoint(session, USER_ID, _request(llm_endpoint_id=None))
    persist.assert_awaited_once_with("sess-1", USER_ID, None, None)
    assert session.metadata.llm_endpoint_id is None
    assert session.metadata.llm_endpoint_model is None


@pytest.mark.asyncio
async def test_a_participant_cannot_change_the_owners_endpoint(persist):
    session = _session(llm_endpoint_id="ollama", llm_endpoint_model="qwen3")
    with pytest.raises(HTTPException) as exc:
        await _apply_llm_endpoint(session, "other-user", _request(llm_endpoint_id=None))
    assert exc.value.status_code == 403
    assert exc.value.detail == "llm_endpoint_owner_only"
    persist.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_participant_may_resend_the_pick_the_chat_already_uses(persist):
    session = _session(llm_endpoint_id="ollama", llm_endpoint_model="qwen3")
    await _apply_llm_endpoint(
        session,
        "other-user",
        _request(llm_endpoint_id="ollama", llm_endpoint_model="qwen3"),
    )
    persist.assert_not_awaited()


@pytest.mark.asyncio
async def test_an_interview_cannot_be_pointed_at_an_endpoint(persist):
    session = _session(kind=ONBOARDING_INTERVIEW_KIND)
    with pytest.raises(HTTPException) as exc:
        await _apply_llm_endpoint(
            session,
            USER_ID,
            _request(llm_endpoint_id="ollama", llm_endpoint_model="qwen3"),
        )
    assert exc.value.status_code == 409
    assert exc.value.detail == INTERVIEW_NO_CONNECTION_CHANGE
    persist.assert_not_awaited()
    assert session.metadata.llm_endpoint_id is None


@pytest.mark.asyncio
async def test_a_pick_is_refused_while_a_turn_is_in_flight(persist):
    session = _session()
    with pytest.raises(HTTPException) as exc:
        await _apply_llm_endpoint(
            session,
            USER_ID,
            _request(llm_endpoint_id="ollama"),
            turn_in_flight=True,
        )
    assert exc.value.status_code == 409
    assert exc.value.detail == "llm_endpoint_change_while_turn_in_flight"
    persist.assert_not_awaited()
    assert session.metadata.llm_endpoint_id is None


@pytest.mark.asyncio
async def test_a_reset_is_refused_while_a_turn_is_in_flight(persist):
    session = _session(llm_endpoint_id="ollama", llm_endpoint_model="qwen3")
    with pytest.raises(HTTPException) as exc:
        await _apply_llm_endpoint(
            session, USER_ID, _request(llm_endpoint_id=None), turn_in_flight=True
        )
    assert exc.value.status_code == 409
    persist.assert_not_awaited()
    assert session.metadata.llm_endpoint_id == "ollama"


@pytest.mark.asyncio
async def test_resending_the_current_pick_in_flight_is_fine(persist):
    session = _session(llm_endpoint_id="ollama", llm_endpoint_model="qwen3")
    await _apply_llm_endpoint(
        session,
        USER_ID,
        _request(llm_endpoint_id="ollama", llm_endpoint_model="qwen3"),
        turn_in_flight=True,
    )
    persist.assert_awaited_once_with("sess-1", USER_ID, "ollama", "qwen3")


@pytest.mark.asyncio
async def test_a_retried_reset_rewrites_the_cached_endpoint(persist):
    """The database can already say default while Redis holds the old pick."""
    await _apply_llm_endpoint(_session(), USER_ID, _request(llm_endpoint_id=None))
    persist.assert_awaited_once_with("sess-1", USER_ID, None, None)


@pytest.mark.asyncio
async def test_a_retried_reset_in_flight_is_not_refused(persist):
    await _apply_llm_endpoint(
        _session(), USER_ID, _request(llm_endpoint_id=None), turn_in_flight=True
    )
    persist.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_team_experts_chat_cannot_be_pointed_at_an_endpoint(persist):
    with pytest.raises(HTTPException) as exc:
        await _apply_llm_endpoint(
            _session(team_expert=True), USER_ID, _request(llm_endpoint_id="ollama")
        )
    assert exc.value.status_code == 409
    assert exc.value.detail == MODEL_IS_FIXED
    persist.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_busy_session_lock_is_a_retryable_503(
    mocker: pytest_mock.MockerFixture,
):
    mocker.patch.object(
        llm_endpoint_pick,
        "update_session_llm_endpoint",
        new=AsyncMock(side_effect=RedisError("no lock")),
    )
    with pytest.raises(HTTPException) as exc:
        await _apply_llm_endpoint(
            _session(), USER_ID, _request(llm_endpoint_id="ollama")
        )
    assert exc.value.status_code == 503


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "fields, code",
    [
        ({"llm_endpoint_id": "nope"}, "llm_endpoint_not_found"),
        (
            {"llm_endpoint_id": "ollama", "llm_endpoint_model": "gpt-9"},
            "llm_endpoint_model_not_found",
        ),
    ],
)
async def test_unknown_endpoint_or_model_is_422(persist, fields, code):
    with pytest.raises(HTTPException) as exc:
        await _apply_llm_endpoint(_session(), USER_ID, _request(**fields))
    assert exc.value.status_code == 422
    assert exc.value.detail == code
    persist.assert_not_awaited()


@pytest.mark.asyncio
async def test_local_pc_chat_can_pick_an_endpoint(persist):
    session = _session(
        execution_target=LocalExecutionTargetMetadata(
            machine_id="m",
            directory_ref="d",
            allowed_root="/tmp",
            root_fingerprint="0" * 64,
            root_grant="g",
        )
    )
    await _apply_llm_endpoint(session, USER_ID, _request(llm_endpoint_id="ollama"))
    assert session.metadata.llm_endpoint_id == "ollama"
    persist.assert_awaited_once()


@pytest.mark.asyncio
async def test_non_platform_auth_chat_is_refused(persist):
    session = _session(llm_auth_provider="codex")
    with pytest.raises(HTTPException) as exc:
        await _apply_llm_endpoint(session, USER_ID, _request(llm_endpoint_id="ollama"))
    assert exc.value.detail == "llm_endpoint_unsupported_with_codex"


@pytest.mark.asyncio
async def test_missing_session_row_is_404(mocker: pytest_mock.MockerFixture):
    mocker.patch.object(
        llm_endpoint_pick,
        "update_session_llm_endpoint",
        new=AsyncMock(return_value=False),
    )
    with pytest.raises(HTTPException) as exc:
        await _apply_llm_endpoint(
            _session(), USER_ID, _request(llm_endpoint_id="ollama")
        )
    assert exc.value.status_code == 404


def test_request_distinguishes_null_from_unset():
    assert "llm_endpoint_id" not in _request().model_fields_set
    assert "llm_endpoint_id" in _request(llm_endpoint_id=None).model_fields_set


def test_list_route_returns_labels_and_models_only():
    from autogpt_libs.auth.dependencies import requires_user

    app = fastapi.FastAPI()
    app.include_router(chat_routes.router)
    app.dependency_overrides[requires_user] = lambda: None
    response = fastapi.testclient.TestClient(app).get("/llm-endpoints")
    assert response.status_code == 200
    assert response.json() == {
        "endpoints": [
            {"id": "ollama", "name": "Ollama", "models": ["llama3.1", "qwen3"]}
        ]
    }
    assert "secret-key" not in response.text
    assert "localhost" not in response.text
