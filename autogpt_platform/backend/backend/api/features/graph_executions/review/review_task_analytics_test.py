"""An answer to approval cards reaches the task events with where it was
given, once the answers are stored, and never fails the answer."""

import datetime
from collections.abc import AsyncGenerator
from types import SimpleNamespace

import httpx
import pytest
import pytest_asyncio
import pytest_mock
from autogpt_libs.auth import get_request_context
from prisma.enums import ReviewStatus

from backend.api.rest_api import app

from .model import PendingHumanReviewModel, ReviewItem
from .routes import _live_review_action_dependency
from .service import ReviewOutcome, process_reviews

_SERVICE = "backend.api.features.graph_executions.review.service"
_ROUTES = "backend.api.features.graph_executions.review.routes"
_REVIEW = "copilot-node-blk:ab12"
_PAYLOAD = {"tool": "send_email", "tool_call_id": "call-1"}

pytestmark = pytest.mark.asyncio(loop_scope="session")


@pytest_asyncio.fixture(loop_scope="session")
async def client(server, mock_jwt_user) -> AsyncGenerator[httpx.AsyncClient, None]:
    """The route with the caller's reviews found in the scope it checks live:
    only what the route hands on is under test."""
    from autogpt_libs.auth.jwt_utils import get_jwt_payload

    async def reviews_in_scope():
        yield {_REVIEW: _review(mock_jwt_user["user_id"], ReviewStatus.WAITING)}

    app.dependency_overrides[get_jwt_payload] = mock_jwt_user["get_jwt_payload"]
    app.dependency_overrides[get_request_context] = mock_jwt_user["get_request_context"]
    app.dependency_overrides[_live_review_action_dependency] = reviews_in_scope
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as http_client:
        yield http_client
    app.dependency_overrides.pop(get_jwt_payload, None)
    app.dependency_overrides.pop(get_request_context, None)
    app.dependency_overrides.pop(_live_review_action_dependency, None)


_PARKED_AT = datetime.datetime(2026, 12, 1, tzinfo=datetime.timezone.utc)


def _review(user_id: str, status: ReviewStatus) -> PendingHumanReviewModel:
    return PendingHumanReviewModel(
        node_exec_id=_REVIEW,
        node_id="copilot-node-blk",
        user_id=user_id,
        session_id="chat-1",
        payload=_PAYLOAD,
        editable=True,
        status=status,
        created_at=_PARKED_AT,
    )


def _chat_answer(mocker: pytest_mock.MockerFixture, user_id: str):
    """Everything an answer to a chat card touches, but the task events."""
    mocker.patch(
        f"{_SERVICE}.get_reviews_by_node_exec_ids",
        return_value={_REVIEW: _review(user_id, ReviewStatus.WAITING)},
    )
    mocker.patch(f"{_SERVICE}._refuse_removed_chat")
    mocker.patch(
        f"{_SERVICE}.finish_step_cards",
        return_value=SimpleNamespace(answered=[], failed=False),
    )
    mocker.patch(f"{_SERVICE}.wake_for_held_calls", return_value=True)
    return mocker.patch(f"{_SERVICE}.track_review_answers")


async def test_stored_answers_reach_the_task_events_with_their_surface(
    mocker: pytest_mock.MockerFixture, test_user_id: str
) -> None:
    track = _chat_answer(mocker, test_user_id)
    mocker.patch(
        f"{_SERVICE}.process_all_reviews_for_execution",
        return_value={_REVIEW: _review(test_user_id, ReviewStatus.REJECTED)},
    )

    await process_reviews(
        test_user_id, [ReviewItem(node_exec_id=_REVIEW, approved=False)], surface="home"
    )

    track.assert_awaited_once_with(
        test_user_id,
        surface="home",
        payloads={_REVIEW: _PAYLOAD},
        approved={_REVIEW: False},
        parked_at={_REVIEW: _PARKED_AT},
    )


async def test_an_answer_that_lost_to_another_surface_sends_nothing(
    mocker: pytest_mock.MockerFixture, test_user_id: str
) -> None:
    track = _chat_answer(mocker, test_user_id)
    mocker.patch(
        f"{_SERVICE}.process_all_reviews_for_execution",
        side_effect=ValueError("already processed with status APPROVED"),
    )

    with pytest.raises(ValueError):
        await process_reviews(
            test_user_id,
            [ReviewItem(node_exec_id=_REVIEW, approved=False)],
            surface="chat",
        )

    track.assert_not_awaited()


@pytest.mark.parametrize("surface", ["home", "chat", "email", None])
async def test_the_route_passes_where_the_answer_was_given(
    client: httpx.AsyncClient,
    mocker: pytest_mock.MockerFixture,
    surface: str | None,
) -> None:
    process = mocker.patch(
        f"{_ROUTES}.process_reviews",
        return_value=ReviewOutcome(
            graph_exec_id=None,
            approved_count=1,
            rejected_count=0,
            auto_approval_failed_count=0,
        ),
    )
    body: dict = {"reviews": [{"node_exec_id": _REVIEW, "approved": True}]}
    if surface:
        body["surface"] = surface

    response = await client.post("/api/review/action", json=body)

    assert response.status_code == 200
    assert process.await_args.kwargs["surface"] == surface
