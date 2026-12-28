import datetime
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import AsyncGenerator
from unittest.mock import AsyncMock, patch

import fastapi
import httpx
import pytest
import pytest_asyncio
import pytest_mock
from autogpt_libs.auth import RequestContext, get_request_context
from fastapi import HTTPException
from prisma.actions import AgentNodeExecutionActions
from prisma.enums import ReviewStatus
from pytest_snapshot.plugin import Snapshot

from backend.api.features.library import db as library_db
from backend.api.features.orgs.db import get_user_default_team
from backend.api.rest_api import app
from backend.blocks.github._auth import TEST_CREDENTIALS
from backend.blocks.github.issues import GithubMakeIssueBlock
from backend.blocks.helpers.review import HITLReviewHelper
from backend.copilot.constants import step_card_id
from backend.copilot.gate import review as review_store
from backend.copilot.gate.held import HeldCall
from backend.copilot.gate.held_db_test import (
    _hold,
    _new_session,
    _Post,
    _resolved,
    _row,
)
from backend.data.execution import (
    ExecutionContext,
    ExecutionStatus,
    GraphExecutionEntry,
    create_graph_execution,
    update_graph_execution_stats,
)
from backend.data.graph import (
    Graph,
    GraphSettings,
    Node,
    create_graph,
    make_graph_model,
)
from backend.data.human_review import (
    ProcessedReviews,
    check_approval,
    get_pending_reviews_for_execution,
)
from backend.util.exceptions import BlockExecutionError

from . import routes as routes_mod
from . import service as service_mod
from .model import PendingHumanReviewModel, ReviewItem, ReviewRequest
from .service import process_reviews

# Using a fixed timestamp for reproducible tests
FIXED_NOW = datetime.datetime(2023, 1, 1, 0, 0, 0, tzinfo=datetime.timezone.utc)


@pytest_asyncio.fixture(loop_scope="session")
async def client(
    server,
    mock_jwt_user,
    mocker: pytest_mock.MockerFixture,
) -> AsyncGenerator[httpx.AsyncClient, None]:
    """Create async HTTP client with auth overrides"""
    from autogpt_libs.auth.jwt_utils import get_jwt_payload

    # Override get_jwt_payload dependency to return our test user
    app.dependency_overrides[get_jwt_payload] = mock_jwt_user["get_jwt_payload"]
    app.dependency_overrides[get_request_context] = mock_jwt_user["get_request_context"]

    @asynccontextmanager
    async def allow_live_scope(*_args, **_kwargs):
        yield True

    async def action_dependency(request: ReviewRequest):
        node_ids = {review.node_exec_id for review in request.reviews}
        if not node_ids:
            raise fastapi.HTTPException(
                status_code=400,
                detail="At least one review must be provided",
            )
        # The read the tests stub: the service's, which acts on the reviews.
        reviews = await service_mod.get_reviews_by_node_exec_ids(
            list(node_ids), mock_jwt_user["user_id"]
        )
        missing_ids = node_ids - set(reviews)
        if missing_ids:
            raise fastapi.HTTPException(
                status_code=404,
                detail=f"Review(s) not found: {', '.join(missing_ids)}",
            )
        yield reviews

    mocker.patch.object(routes_mod, "live_resource_access_barrier", allow_live_scope)
    mocker.patch.object(
        routes_mod,
        "get_graph_execution_exact_scope",
        new=AsyncMock(
            return_value=SimpleNamespace(
                status=ExecutionStatus.REVIEW,
                organization_id="test-org",
                team_id="test-team",
            )
        ),
    )
    app.dependency_overrides[routes_mod._live_review_action_dependency] = (
        action_dependency
    )

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
    ) as http_client:
        yield http_client

    # Clean up overrides
    app.dependency_overrides.pop(get_jwt_payload, None)
    app.dependency_overrides.pop(get_request_context, None)
    app.dependency_overrides.pop(routes_mod._live_review_action_dependency, None)


def _processed_reviews(
    reviews: dict[str, PendingHumanReviewModel],
    *,
    should_resume: bool = False,
) -> ProcessedReviews:
    return ProcessedReviews(reviews, should_resume=should_resume)


@pytest.fixture
def sample_pending_review(test_user_id: str) -> PendingHumanReviewModel:
    """Create a sample pending review for testing"""
    return PendingHumanReviewModel(
        node_exec_id="test_node_123",
        node_id="test_node_def_456",
        user_id=test_user_id,
        graph_exec_id="test_graph_exec_456",
        graph_id="test_graph_789",
        graph_version=1,
        payload={"data": "test payload", "value": 42},
        instructions="Please review this data",
        editable=True,
        status=ReviewStatus.WAITING,
        review_message=None,
        was_edited=None,
        processed=False,
        organization_id="test-org",
        team_id="test-team",
        created_at=FIXED_NOW,
        updated_at=None,
        reviewed_at=None,
    )


@pytest.mark.asyncio(loop_scope="session")
async def test_get_pending_reviews_empty(
    client: httpx.AsyncClient,
    mocker: pytest_mock.MockerFixture,
    snapshot: Snapshot,
    test_user_id: str,
) -> None:
    """Test getting pending reviews when none exist"""
    mock_get_reviews = mocker.patch(
        "backend.api.features.graph_executions.review.routes.get_pending_reviews_for_user"
    )
    mock_get_reviews.return_value = []

    response = await client.get("/api/review/pending")

    assert response.status_code == 200
    assert response.json() == []
    mock_get_reviews.assert_called_once_with(
        test_user_id,
        1,
        25,
        organization_id="test-org",
        team_ids=["test-team"],
        team_id_restriction="test-team",
    )


@pytest.mark.asyncio(loop_scope="session")
async def test_get_pending_reviews_with_data(
    client: httpx.AsyncClient,
    mocker: pytest_mock.MockerFixture,
    sample_pending_review: PendingHumanReviewModel,
    snapshot: Snapshot,
    test_user_id: str,
) -> None:
    """Test getting pending reviews with data"""
    mock_get_reviews = mocker.patch(
        "backend.api.features.graph_executions.review.routes.get_pending_reviews_for_user"
    )
    mock_get_reviews.return_value = [sample_pending_review]

    response = await client.get("/api/review/pending?page=2&page_size=10")

    assert response.status_code == 200
    data = response.json()
    assert len(data) == 1
    assert data[0]["node_exec_id"] == "test_node_123"
    assert data[0]["status"] == "WAITING"
    mock_get_reviews.assert_called_once_with(
        test_user_id,
        2,
        10,
        organization_id="test-org",
        team_ids=["test-team"],
        team_id_restriction="test-team",
    )


@pytest.mark.asyncio(loop_scope="session")
async def test_get_pending_reviews_for_execution_success(
    client: httpx.AsyncClient,
    mocker: pytest_mock.MockerFixture,
    sample_pending_review: PendingHumanReviewModel,
    snapshot: Snapshot,
    test_user_id: str,
) -> None:
    """Test getting pending reviews for specific execution"""
    mock_get_graph_execution = mocker.patch(
        "backend.api.features.graph_executions.review.routes.get_graph_execution_meta"
    )
    mock_get_graph_execution.return_value = SimpleNamespace(
        id="test_graph_exec_456",
        user_id=test_user_id,
        organization_id="test-org",
        team_id="test-team",
    )

    mock_get_reviews = mocker.patch(
        "backend.api.features.graph_executions.review.routes.get_pending_reviews_for_execution"
    )
    mock_get_reviews.return_value = [sample_pending_review]

    response = await client.get("/api/review/execution/test_graph_exec_456")

    assert response.status_code == 200
    data = response.json()
    assert len(data) == 1
    assert data[0]["graph_exec_id"] == "test_graph_exec_456"


@pytest.mark.asyncio(loop_scope="session")
async def test_get_pending_reviews_for_execution_not_available(
    client: httpx.AsyncClient,
    mocker: pytest_mock.MockerFixture,
) -> None:
    """Test access denied when user doesn't own the execution"""
    mock_get_graph_execution = mocker.patch(
        "backend.api.features.graph_executions.review.routes.get_graph_execution_meta"
    )
    mock_get_graph_execution.return_value = None

    response = await client.get("/api/review/execution/test_graph_exec_456")

    assert response.status_code == 404
    assert "not found" in response.json()["detail"]


_ROUTES = "backend.api.features.graph_executions.review.routes"
_SERVICE = "backend.api.features.graph_executions.review.service"


def _chat_review(user_id: str, status: ReviewStatus) -> PendingHumanReviewModel:
    return PendingHumanReviewModel(
        node_exec_id="copilot-node-blk:ab12",
        node_id="copilot-node-blk",
        user_id=user_id,
        session_id="chat-1",
        payload={"path": "/reports"},
        editable=True,
        status=status,
        created_at=FIXED_NOW,
    )


# The request context the client fixture sends.
_IN_SCOPE = {"organization_id": "test-org", "team_id": "test-team"}


def _chat_in(mocker: pytest_mock.MockerFixture, **scope: str | None):
    """The caller's chat, stored in the given organization and team."""
    return mocker.patch(
        f"{_ROUTES}.get_chat_session_metadata",
        return_value=SimpleNamespace(**scope),
    )


@pytest.mark.asyncio(loop_scope="session")
async def test_get_pending_reviews_for_chat_session(
    client: httpx.AsyncClient,
    mocker: pytest_mock.MockerFixture,
    test_user_id: str,
) -> None:
    _chat_in(mocker, **_IN_SCOPE)
    lookup = mocker.patch(
        f"{_ROUTES}.get_pending_reviews_for_chat_session",
        return_value=[_chat_review(test_user_id, ReviewStatus.WAITING)],
    )

    response = await client.get("/api/review/session/chat-1")

    assert response.status_code == 200
    [review] = response.json()
    assert review["session_id"] == "chat-1"
    assert review["graph_exec_id"] is None
    lookup.assert_awaited_once_with(
        "chat-1", test_user_id, **_IN_SCOPE, enforce_scope=True
    )


@pytest.mark.asyncio(loop_scope="session")
async def test_old_synthetic_execution_id_is_answered_from_the_chat(
    client: httpx.AsyncClient,
    mocker: pytest_mock.MockerFixture,
    test_user_id: str,
) -> None:
    _chat_in(mocker, **_IN_SCOPE)
    by_session = mocker.patch(
        f"{_ROUTES}.get_pending_reviews_for_chat_session", return_value=[]
    )
    by_execution = mocker.patch(f"{_ROUTES}.get_pending_reviews_for_execution")
    graph_exec_meta = mocker.patch(f"{_ROUTES}.get_graph_execution_meta")

    response = await client.get("/api/review/execution/copilot-session-chat-1")

    assert response.status_code == 200
    by_session.assert_awaited_once_with(
        "chat-1", test_user_id, **_IN_SCOPE, enforce_scope=True
    )
    by_execution.assert_not_called()
    graph_exec_meta.assert_not_called()


@pytest.mark.asyncio(loop_scope="session")
async def test_another_users_chat_lists_no_reviews(
    client: httpx.AsyncClient,
    mocker: pytest_mock.MockerFixture,
) -> None:
    mocker.patch(f"{_ROUTES}.get_chat_session_metadata", return_value=None)
    pending = mocker.patch(f"{_ROUTES}.get_pending_reviews_for_chat_session")
    answered = mocker.patch(f"{_ROUTES}.held_answered_cards")

    listed = await client.get("/api/review/session/chat-1")
    listed_answered = await client.get("/api/review/session/chat-1/answered")

    assert (listed.status_code, listed.json()) == (200, [])
    assert (listed_answered.status_code, listed_answered.json()) == (200, [])
    pending.assert_not_called()
    answered.assert_not_called()


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize(
    "method, path",
    [
        ("GET", "/api/review/session/chat-1"),
        ("GET", "/api/review/session/chat-1/answered"),
        ("GET", "/api/review/execution/copilot-session-chat-1"),
        ("POST", "/api/review/session/chat-1/continue"),
    ],
)
@pytest.mark.parametrize(
    "scope",
    [
        {"organization_id": "other-org", "team_id": None},
        {"organization_id": "test-org", "team_id": "other-team"},
    ],
    ids=["other-org", "other-team"],
)
async def test_a_chat_outside_the_request_scope_is_not_found(
    client: httpx.AsyncClient,
    mocker: pytest_mock.MockerFixture,
    method: str,
    path: str,
    scope: dict,
) -> None:
    _chat_in(mocker, **scope)
    pending = mocker.patch(f"{_ROUTES}.get_pending_reviews_for_chat_session")
    answered = mocker.patch(f"{_ROUTES}.held_answered_cards")
    wake = mocker.patch(f"{_ROUTES}.wake_for_held_calls")

    response = await client.request(method, path)

    assert response.status_code == 404
    pending.assert_not_called()
    answered.assert_not_called()
    wake.assert_not_called()


@pytest.mark.asyncio(loop_scope="session")
async def test_approving_a_chat_review_resumes_no_graph_and_scopes_auto_approval(
    client: httpx.AsyncClient,
    mocker: pytest_mock.MockerFixture,
    test_user_id: str,
) -> None:
    waiting = _chat_review(test_user_id, ReviewStatus.WAITING)
    mocker.patch(
        f"{_SERVICE}.get_reviews_by_node_exec_ids",
        return_value={waiting.node_exec_id: waiting},
    )
    mocker.patch(
        f"{_SERVICE}.process_all_reviews_for_execution",
        return_value={
            waiting.node_exec_id: _chat_review(test_user_id, ReviewStatus.APPROVED)
        },
    )
    auto_approve = mocker.patch(f"{_SERVICE}.create_auto_approval_record")
    graph_exec_meta = mocker.patch(f"{_SERVICE}.get_graph_execution_meta")
    resume = mocker.patch(f"{_SERVICE}.add_graph_execution")

    response = await client.post(
        "/api/review/action",
        json={
            "reviews": [
                {
                    "node_exec_id": waiting.node_exec_id,
                    "approved": True,
                    "auto_approve_future": True,
                }
            ]
        },
    )

    assert response.status_code == 200
    assert response.json()["approved_count"] == 1
    graph_exec_meta.assert_not_called()
    resume.assert_not_called()
    auto_approve.assert_awaited_once()
    kwargs = auto_approve.await_args.kwargs
    assert (kwargs["chat_session_id"], kwargs["graph_exec_id"]) == ("chat-1", None)
    assert kwargs["node_id"] == "copilot-node-blk"


@pytest.mark.parametrize(
    "other",
    [
        {"session_id": None, "graph_exec_id": "ge-1", "graph_id": "g-1"},
        {"session_id": "chat-2"},
    ],
    ids=["chat-and-graph", "two-chats"],
)
@pytest.mark.asyncio(loop_scope="session")
async def test_one_request_cannot_act_on_reviews_from_two_scopes(
    client: httpx.AsyncClient,
    mocker: pytest_mock.MockerFixture,
    test_user_id: str,
    other: dict,
) -> None:
    chat = _chat_review(test_user_id, ReviewStatus.WAITING)
    second = chat.model_copy(update={"node_exec_id": "second", **other})
    mocker.patch(
        f"{_SERVICE}.get_reviews_by_node_exec_ids",
        return_value={chat.node_exec_id: chat, second.node_exec_id: second},
    )
    process = mocker.patch(f"{_SERVICE}.process_all_reviews_for_execution")

    response = await client.post(
        "/api/review/action",
        json={
            "reviews": [
                {"node_exec_id": chat.node_exec_id, "approved": True},
                {"node_exec_id": "second", "approved": True},
            ]
        },
    )

    assert response.status_code == 409
    process.assert_not_called()


@pytest.mark.asyncio(loop_scope="session")
async def test_a_run_pinned_request_cannot_act_on_a_chat_review(
    mocker: pytest_mock.MockerFixture,
    test_user_id: str,
) -> None:
    chat = _chat_review(test_user_id, ReviewStatus.WAITING)
    mocker.patch(
        f"{_SERVICE}.get_reviews_by_node_exec_ids",
        return_value={chat.node_exec_id: chat},
    )
    mocker.patch(f"{_SERVICE}._assert_awaiting_review")
    process = mocker.patch(f"{_SERVICE}.process_all_reviews_for_execution")

    with pytest.raises(HTTPException) as exc:
        await process_reviews(
            test_user_id,
            [ReviewItem(node_exec_id=chat.node_exec_id, approved=True)],
            graph_exec_id="ge-1",
        )

    assert exc.value.status_code == 404
    process.assert_not_called()


@pytest.mark.asyncio(loop_scope="session")
async def test_process_review_action_approve_success(
    client: httpx.AsyncClient,
    mocker: pytest_mock.MockerFixture,
    sample_pending_review: PendingHumanReviewModel,
    test_user_id: str,
) -> None:
    """Test successful review approval"""
    # Mock the route functions

    # Mock get_reviews_by_node_exec_ids (called to find the graph_exec_id)
    mock_get_reviews_for_user = mocker.patch(
        "backend.api.features.graph_executions.review.service.get_reviews_by_node_exec_ids"
    )
    mock_get_reviews_for_user.return_value = {"test_node_123": sample_pending_review}

    mock_get_reviews_for_execution = mocker.patch(
        "backend.api.features.graph_executions.review.routes.get_pending_reviews_for_execution"
    )
    mock_get_reviews_for_execution.return_value = [sample_pending_review]

    mock_process_all_reviews = mocker.patch(
        "backend.api.features.graph_executions.review.service.process_all_reviews_for_execution"
    )
    # Create approved review for return
    approved_review = PendingHumanReviewModel(
        node_exec_id="test_node_123",
        user_id=test_user_id,
        graph_exec_id="test_graph_exec_456",
        graph_id="test_graph_789",
        graph_version=1,
        payload={"data": "modified payload", "value": 50},
        instructions="Please review this data",
        editable=True,
        status=ReviewStatus.APPROVED,
        review_message="Looks good",
        was_edited=True,
        processed=False,
        created_at=FIXED_NOW,
        updated_at=FIXED_NOW,
        reviewed_at=FIXED_NOW,
    )
    mock_process_all_reviews.return_value = _processed_reviews(
        {"test_node_123": approved_review}
    )

    # Mock get_graph_execution_meta to return execution in REVIEW status
    mock_get_graph_exec = mocker.patch(
        "backend.api.features.graph_executions.review.service.get_graph_execution_meta"
    )
    mock_graph_exec_meta = mocker.Mock(expert_id=None)
    mock_graph_exec_meta.status = ExecutionStatus.REVIEW
    mock_get_graph_exec.return_value = mock_graph_exec_meta

    mocker.patch(
        "backend.api.features.graph_executions.review.service.has_pending_reviews_for_graph_exec",
        return_value=False,
    )

    mocker.patch(
        "backend.api.features.graph_executions.review.service.add_graph_execution"
    )

    request_data = {
        "reviews": [
            {
                "node_exec_id": "test_node_123",
                "approved": True,
                "message": "Looks good",
                "reviewed_data": {"data": "modified payload", "value": 50},
            }
        ]
    }

    response = await client.post("/api/review/action", json=request_data)

    assert response.status_code == 200
    data = response.json()
    assert data["approved_count"] == 1
    assert data["rejected_count"] == 0
    assert data["failed_count"] == 0
    assert data["error"] is None


@pytest.mark.asyncio(loop_scope="session")
async def test_process_review_action_reject_success(
    client: httpx.AsyncClient,
    mocker: pytest_mock.MockerFixture,
    sample_pending_review: PendingHumanReviewModel,
    test_user_id: str,
) -> None:
    """Test successful review rejection"""
    # Mock the route functions

    # Mock get_reviews_by_node_exec_ids (called to find the graph_exec_id)
    mock_get_reviews_for_user = mocker.patch(
        "backend.api.features.graph_executions.review.service.get_reviews_by_node_exec_ids"
    )
    mock_get_reviews_for_user.return_value = {"test_node_123": sample_pending_review}

    # Mock get_graph_execution_meta to return execution in REVIEW status
    mock_get_graph_exec = mocker.patch(
        "backend.api.features.graph_executions.review.service.get_graph_execution_meta"
    )
    mock_graph_exec_meta = mocker.Mock(expert_id=None)
    mock_graph_exec_meta.status = ExecutionStatus.REVIEW
    mock_get_graph_exec.return_value = mock_graph_exec_meta

    mock_get_reviews_for_execution = mocker.patch(
        "backend.api.features.graph_executions.review.routes.get_pending_reviews_for_execution"
    )
    mock_get_reviews_for_execution.return_value = [sample_pending_review]

    mock_process_all_reviews = mocker.patch(
        "backend.api.features.graph_executions.review.service.process_all_reviews_for_execution"
    )
    rejected_review = PendingHumanReviewModel(
        node_exec_id="test_node_123",
        user_id=test_user_id,
        graph_exec_id="test_graph_exec_456",
        graph_id="test_graph_789",
        graph_version=1,
        payload={"data": "test payload"},
        instructions="Please review",
        editable=True,
        status=ReviewStatus.REJECTED,
        review_message="Rejected by user",
        was_edited=False,
        processed=False,
        created_at=FIXED_NOW,
        updated_at=None,
        reviewed_at=FIXED_NOW,
    )
    mock_process_all_reviews.return_value = _processed_reviews(
        {"test_node_123": rejected_review}
    )

    mocker.patch(
        "backend.api.features.graph_executions.review.service.has_pending_reviews_for_graph_exec"
    )

    request_data = {
        "reviews": [
            {
                "node_exec_id": "test_node_123",
                "approved": False,
                "message": None,
            }
        ]
    }

    response = await client.post("/api/review/action", json=request_data)

    assert response.status_code == 200
    data = response.json()
    assert data["approved_count"] == 0
    assert data["rejected_count"] == 1
    assert data["failed_count"] == 0
    assert data["error"] is None


@pytest.mark.asyncio(loop_scope="session")
async def test_process_review_action_mixed_success(
    client: httpx.AsyncClient,
    mocker: pytest_mock.MockerFixture,
    sample_pending_review: PendingHumanReviewModel,
    test_user_id: str,
) -> None:
    """Test mixed approve/reject operations"""
    # Create a second review
    second_review = PendingHumanReviewModel(
        node_exec_id="test_node_456",
        user_id=test_user_id,
        graph_exec_id="test_graph_exec_456",
        graph_id="test_graph_789",
        graph_version=1,
        payload={"data": "second payload"},
        instructions="Second review",
        editable=False,
        status=ReviewStatus.WAITING,
        review_message=None,
        was_edited=None,
        processed=False,
        created_at=FIXED_NOW,
        updated_at=None,
        reviewed_at=None,
    )

    # Mock the route functions

    # Mock get_reviews_by_node_exec_ids (called to find the graph_exec_id)
    mock_get_reviews_for_user = mocker.patch(
        "backend.api.features.graph_executions.review.service.get_reviews_by_node_exec_ids"
    )
    mock_get_reviews_for_user.return_value = {
        "test_node_123": sample_pending_review,
        "test_node_456": second_review,
    }

    mock_get_reviews_for_execution = mocker.patch(
        "backend.api.features.graph_executions.review.routes.get_pending_reviews_for_execution"
    )
    mock_get_reviews_for_execution.return_value = [sample_pending_review, second_review]

    mock_process_all_reviews = mocker.patch(
        "backend.api.features.graph_executions.review.service.process_all_reviews_for_execution"
    )
    # Create approved version of first review
    approved_review = PendingHumanReviewModel(
        node_exec_id="test_node_123",
        user_id=test_user_id,
        graph_exec_id="test_graph_exec_456",
        graph_id="test_graph_789",
        graph_version=1,
        payload={"data": "modified"},
        instructions="Please review",
        editable=True,
        status=ReviewStatus.APPROVED,
        review_message="Approved",
        was_edited=True,
        processed=False,
        created_at=FIXED_NOW,
        updated_at=None,
        reviewed_at=FIXED_NOW,
    )
    # Create rejected version of second review
    rejected_review = PendingHumanReviewModel(
        node_exec_id="test_node_456",
        user_id=test_user_id,
        graph_exec_id="test_graph_exec_456",
        graph_id="test_graph_789",
        graph_version=1,
        payload={"data": "second payload"},
        instructions="Second review",
        editable=False,
        status=ReviewStatus.REJECTED,
        review_message="Rejected by user",
        was_edited=False,
        processed=False,
        created_at=FIXED_NOW,
        updated_at=None,
        reviewed_at=FIXED_NOW,
    )
    mock_process_all_reviews.return_value = _processed_reviews(
        {
            "test_node_123": approved_review,
            "test_node_456": rejected_review,
        }
    )

    # Mock get_graph_execution_meta to return execution in REVIEW status
    mock_get_graph_exec = mocker.patch(
        "backend.api.features.graph_executions.review.service.get_graph_execution_meta"
    )
    mock_graph_exec_meta = mocker.Mock(expert_id=None)
    mock_graph_exec_meta.status = ExecutionStatus.REVIEW
    mock_get_graph_exec.return_value = mock_graph_exec_meta

    mocker.patch(
        "backend.api.features.graph_executions.review.service.has_pending_reviews_for_graph_exec",
        return_value=False,
    )

    request_data = {
        "reviews": [
            {
                "node_exec_id": "test_node_123",
                "approved": True,
                "message": "Approved",
                "reviewed_data": {"data": "modified"},
            },
            {
                "node_exec_id": "test_node_456",
                "approved": False,
                "message": None,
            },
        ]
    }

    response = await client.post("/api/review/action", json=request_data)

    assert response.status_code == 200
    data = response.json()
    assert data["approved_count"] == 1
    assert data["rejected_count"] == 1
    assert data["failed_count"] == 0
    assert data["error"] is None


@pytest.mark.asyncio(loop_scope="session")
async def test_process_review_action_empty_request(
    client: httpx.AsyncClient,
    mocker: pytest_mock.MockerFixture,
    test_user_id: str,
) -> None:
    """Test error when no reviews provided"""
    request_data = {"reviews": []}

    response = await client.post("/api/review/action", json=request_data)

    assert response.status_code == 422
    response_data = response.json()
    # Pydantic validation error format
    assert isinstance(response_data["detail"], list)
    assert len(response_data["detail"]) > 0
    assert "At least one review must be provided" in response_data["detail"][0]["msg"]


@pytest.mark.asyncio(loop_scope="session")
async def test_process_review_action_review_not_found(
    client: httpx.AsyncClient,
    mocker: pytest_mock.MockerFixture,
    sample_pending_review: PendingHumanReviewModel,
    test_user_id: str,
) -> None:
    """Test error when review is not found"""
    # Mock get_reviews_by_node_exec_ids (called to find the graph_exec_id)
    mock_get_reviews_for_user = mocker.patch(
        "backend.api.features.graph_executions.review.service.get_reviews_by_node_exec_ids"
    )
    # Return empty dict to simulate review not found
    mock_get_reviews_for_user.return_value = {}

    # Mock get_graph_execution_meta to return execution in REVIEW status
    mock_get_graph_exec = mocker.patch(
        "backend.api.features.graph_executions.review.service.get_graph_execution_meta"
    )
    mock_graph_exec_meta = mocker.Mock(expert_id=None)
    mock_graph_exec_meta.status = ExecutionStatus.REVIEW
    mock_get_graph_exec.return_value = mock_graph_exec_meta

    # Mock the functions that extract graph execution ID from the request
    mock_get_reviews_for_execution = mocker.patch(
        "backend.api.features.graph_executions.review.routes.get_pending_reviews_for_execution"
    )
    mock_get_reviews_for_execution.return_value = []  # No reviews found

    # Mock process_all_reviews to simulate not finding reviews
    mock_process_all_reviews = mocker.patch(
        "backend.api.features.graph_executions.review.service.process_all_reviews_for_execution"
    )
    # This should raise a ValueError with "Reviews not found" message based on the data/human_review.py logic
    mock_process_all_reviews.side_effect = ValueError(
        "Reviews not found or access denied for IDs: nonexistent_node"
    )

    request_data = {
        "reviews": [
            {
                "node_exec_id": "nonexistent_node",
                "approved": True,
                "message": "Test",
            }
        ]
    }

    response = await client.post("/api/review/action", json=request_data)

    assert response.status_code == 404
    assert "Review(s) not found" in response.json()["detail"]


@pytest.mark.asyncio(loop_scope="session")
async def test_process_review_action_partial_failure(
    client: httpx.AsyncClient,
    mocker: pytest_mock.MockerFixture,
    sample_pending_review: PendingHumanReviewModel,
    test_user_id: str,
) -> None:
    """Test handling of partial failures in review processing"""
    # Mock get_reviews_by_node_exec_ids (called to find the graph_exec_id)
    mock_get_reviews_for_user = mocker.patch(
        "backend.api.features.graph_executions.review.service.get_reviews_by_node_exec_ids"
    )
    mock_get_reviews_for_user.return_value = {"test_node_123": sample_pending_review}

    # Mock get_graph_execution_meta to return execution in REVIEW status
    mock_get_graph_exec = mocker.patch(
        "backend.api.features.graph_executions.review.service.get_graph_execution_meta"
    )
    mock_graph_exec_meta = mocker.Mock(expert_id=None)
    mock_graph_exec_meta.status = ExecutionStatus.REVIEW
    mock_get_graph_exec.return_value = mock_graph_exec_meta

    # Mock the route functions
    mock_get_reviews_for_execution = mocker.patch(
        "backend.api.features.graph_executions.review.routes.get_pending_reviews_for_execution"
    )
    mock_get_reviews_for_execution.return_value = [sample_pending_review]

    # Mock partial failure in processing
    mock_process_all_reviews = mocker.patch(
        "backend.api.features.graph_executions.review.service.process_all_reviews_for_execution"
    )
    mock_process_all_reviews.side_effect = ValueError("Some reviews failed validation")

    request_data = {
        "reviews": [
            {
                "node_exec_id": "test_node_123",
                "approved": True,
                "message": "Test",
            }
        ]
    }

    response = await client.post("/api/review/action", json=request_data)

    assert response.status_code == 400
    assert "Some reviews failed validation" in response.json()["detail"]


@pytest.mark.asyncio(loop_scope="session")
async def test_process_review_action_invalid_node_exec_id(
    client: httpx.AsyncClient,
    mocker: pytest_mock.MockerFixture,
    sample_pending_review: PendingHumanReviewModel,
    test_user_id: str,
) -> None:
    """Test failure when trying to process review with invalid node execution ID"""
    # Mock get_reviews_by_node_exec_ids (called to find the graph_exec_id)
    mock_get_reviews_for_user = mocker.patch(
        "backend.api.features.graph_executions.review.service.get_reviews_by_node_exec_ids"
    )
    # Return empty dict to simulate review not found
    mock_get_reviews_for_user.return_value = {}

    # Mock get_graph_execution_meta to return execution in REVIEW status
    mock_get_graph_exec = mocker.patch(
        "backend.api.features.graph_executions.review.service.get_graph_execution_meta"
    )
    mock_graph_exec_meta = mocker.Mock(expert_id=None)
    mock_graph_exec_meta.status = ExecutionStatus.REVIEW
    mock_get_graph_exec.return_value = mock_graph_exec_meta

    request_data = {
        "reviews": [
            {
                "node_exec_id": "invalid-node-format",
                "approved": True,
                "message": "Test",
            }
        ]
    }

    response = await client.post("/api/review/action", json=request_data)

    # Returns 404 when review is not found
    assert response.status_code == 404
    assert "Review(s) not found" in response.json()["detail"]


@pytest.mark.asyncio(loop_scope="session")
async def test_process_review_action_auto_approve_creates_auto_approval_records(
    client: httpx.AsyncClient,
    mocker: pytest_mock.MockerFixture,
    sample_pending_review: PendingHumanReviewModel,
    test_user_id: str,
) -> None:
    """Test that auto_approve_future_actions flag creates auto-approval records"""
    # Mock get_reviews_by_node_exec_ids (called to find the graph_exec_id)
    mock_get_reviews_for_user = mocker.patch(
        "backend.api.features.graph_executions.review.service.get_reviews_by_node_exec_ids"
    )
    mock_get_reviews_for_user.return_value = {"test_node_123": sample_pending_review}

    # Mock process_all_reviews
    mock_process_all_reviews = mocker.patch(
        "backend.api.features.graph_executions.review.service.process_all_reviews_for_execution"
    )
    approved_review = PendingHumanReviewModel(
        node_exec_id="test_node_123",
        user_id=test_user_id,
        graph_exec_id="test_graph_exec_456",
        graph_id="test_graph_789",
        graph_version=1,
        payload={"data": "test payload"},
        instructions="Please review",
        editable=True,
        status=ReviewStatus.APPROVED,
        review_message="Approved",
        was_edited=False,
        processed=False,
        created_at=FIXED_NOW,
        updated_at=FIXED_NOW,
        reviewed_at=FIXED_NOW,
    )
    mock_process_all_reviews.return_value = _processed_reviews(
        {"test_node_123": approved_review}, should_resume=True
    )

    # Mock the node_exec_id -> node_id lookup
    mocker.patch(
        "backend.api.features.graph_executions.review.service.get_node_ids_by_node_exec_id",
        return_value={"test_node_123": "test_node_def_456"},
    )

    # Mock create_auto_approval_record
    mock_create_auto_approval = mocker.patch(
        "backend.api.features.graph_executions.review.service.create_auto_approval_record"
    )

    # Mock get_graph_execution_meta to return execution in REVIEW status
    mock_get_graph_exec = mocker.patch(
        "backend.api.features.graph_executions.review.service.get_graph_execution_meta"
    )
    mock_graph_exec_meta = mocker.Mock(expert_id=None)
    mock_graph_exec_meta.status = ExecutionStatus.REVIEW
    mock_get_graph_exec.return_value = mock_graph_exec_meta

    # Mock has_pending_reviews_for_graph_exec
    mocker.patch(
        "backend.api.features.graph_executions.review.service.has_pending_reviews_for_graph_exec",
        return_value=False,
    )

    # Mock get_graph_settings to return custom settings
    mock_get_settings = mocker.patch(
        "backend.api.features.graph_executions.review.service.get_graph_settings"
    )
    mock_get_settings.return_value = GraphSettings(
        human_in_the_loop_safe_mode=True,
    )

    # Mock get_user_by_id to prevent database access
    mock_get_user = mocker.patch(
        "backend.api.features.graph_executions.review.service.get_user_by_id"
    )
    mock_user = mocker.Mock()
    mock_user.timezone = "UTC"
    mock_get_user.return_value = mock_user

    # Mock add_graph_execution
    mock_add_execution = mocker.patch(
        "backend.api.features.graph_executions.review.service.add_graph_execution"
    )

    request_data = {
        "reviews": [
            {
                "node_exec_id": "test_node_123",
                "approved": True,
                "message": "Approved",
                "auto_approve_future": True,
            }
        ],
    }

    response = await client.post("/api/review/action", json=request_data)

    assert response.status_code == 200

    # Verify process_all_reviews_for_execution was called (without auto_approve param)
    mock_process_all_reviews.assert_called_once()

    # Verify create_auto_approval_record was called for the approved review
    mock_create_auto_approval.assert_called_once_with(
        user_id=test_user_id,
        graph_exec_id="test_graph_exec_456",
        graph_id="test_graph_789",
        graph_version=1,
        chat_session_id=None,
        node_id="test_node_def_456",
        payload={"data": "test payload"},
    )

    # Verify get_graph_settings was called with correct parameters
    mock_get_settings.assert_called_once_with(
        user_id=test_user_id,
        graph_id="test_graph_789",
        graph_version=1,
        organization_id=None,
        team_id=None,
    )

    # Verify add_graph_execution was called with proper ExecutionContext
    mock_add_execution.assert_called_once()
    call_kwargs = mock_add_execution.call_args.kwargs
    execution_context = call_kwargs["execution_context"]

    assert isinstance(execution_context, ExecutionContext)
    assert execution_context.human_in_the_loop_safe_mode is True


@pytest.mark.asyncio(loop_scope="session")
async def test_process_review_action_without_auto_approve_still_loads_settings(
    client: httpx.AsyncClient,
    mocker: pytest_mock.MockerFixture,
    sample_pending_review: PendingHumanReviewModel,
    test_user_id: str,
) -> None:
    """Test that execution context is created with settings even without auto-approve"""
    # Mock get_reviews_by_node_exec_ids (called to find the graph_exec_id)
    mock_get_reviews_for_user = mocker.patch(
        "backend.api.features.graph_executions.review.service.get_reviews_by_node_exec_ids"
    )
    mock_get_reviews_for_user.return_value = {"test_node_123": sample_pending_review}

    # Mock process_all_reviews
    mock_process_all_reviews = mocker.patch(
        "backend.api.features.graph_executions.review.service.process_all_reviews_for_execution"
    )
    approved_review = PendingHumanReviewModel(
        node_exec_id="test_node_123",
        user_id=test_user_id,
        graph_exec_id="test_graph_exec_456",
        graph_id="test_graph_789",
        graph_version=1,
        payload={"data": "test payload"},
        instructions="Please review",
        editable=True,
        status=ReviewStatus.APPROVED,
        review_message="Approved",
        was_edited=False,
        processed=False,
        created_at=FIXED_NOW,
        updated_at=FIXED_NOW,
        reviewed_at=FIXED_NOW,
    )
    mock_process_all_reviews.return_value = _processed_reviews(
        {"test_node_123": approved_review}, should_resume=True
    )

    # Mock create_auto_approval_record - should NOT be called when auto_approve is False
    mock_create_auto_approval = mocker.patch(
        "backend.api.features.graph_executions.review.service.create_auto_approval_record"
    )

    # Mock get_graph_execution_meta to return execution in REVIEW status
    mock_get_graph_exec = mocker.patch(
        "backend.api.features.graph_executions.review.service.get_graph_execution_meta"
    )
    mock_graph_exec_meta = mocker.Mock(expert_id=None)
    mock_graph_exec_meta.status = ExecutionStatus.REVIEW
    mock_get_graph_exec.return_value = mock_graph_exec_meta

    # Mock has_pending_reviews_for_graph_exec
    mocker.patch(
        "backend.api.features.graph_executions.review.service.has_pending_reviews_for_graph_exec",
        return_value=False,
    )

    # Mock get_graph_settings with the Human In The Loop safe mode off
    mock_get_settings = mocker.patch(
        "backend.api.features.graph_executions.review.service.get_graph_settings"
    )
    mock_get_settings.return_value = GraphSettings(
        human_in_the_loop_safe_mode=False,
    )

    # Mock get_user_by_id to prevent database access
    mock_get_user = mocker.patch(
        "backend.api.features.graph_executions.review.service.get_user_by_id"
    )
    mock_user = mocker.Mock()
    mock_user.timezone = "UTC"
    mock_get_user.return_value = mock_user

    # Mock add_graph_execution
    mock_add_execution = mocker.patch(
        "backend.api.features.graph_executions.review.service.add_graph_execution"
    )

    # Request WITHOUT auto_approve_future (defaults to False)
    request_data = {
        "reviews": [
            {
                "node_exec_id": "test_node_123",
                "approved": True,
                "message": "Approved",
                # auto_approve_future defaults to False
            }
        ],
    }

    response = await client.post("/api/review/action", json=request_data)

    assert response.status_code == 200

    # Verify process_all_reviews_for_execution was called
    mock_process_all_reviews.assert_called_once()

    # Verify create_auto_approval_record was NOT called (auto_approve_future=False)
    mock_create_auto_approval.assert_not_called()

    # Verify settings were loaded
    mock_get_settings.assert_called_once()

    # Verify ExecutionContext has proper settings
    mock_add_execution.assert_called_once()
    call_kwargs = mock_add_execution.call_args.kwargs
    execution_context = call_kwargs["execution_context"]

    assert isinstance(execution_context, ExecutionContext)
    assert execution_context.human_in_the_loop_safe_mode is False


@pytest.mark.asyncio(loop_scope="session")
async def test_process_review_action_auto_approve_only_applies_to_approved_reviews(
    client: httpx.AsyncClient,
    mocker: pytest_mock.MockerFixture,
    test_user_id: str,
) -> None:
    """Test that auto_approve record is created only for approved reviews"""
    # Create two reviews - one approved, one rejected
    approved_review = PendingHumanReviewModel(
        node_exec_id="node_exec_approved",
        user_id=test_user_id,
        graph_exec_id="test_graph_exec_456",
        graph_id="test_graph_789",
        graph_version=1,
        payload={"data": "approved"},
        instructions="Review",
        editable=True,
        status=ReviewStatus.APPROVED,
        review_message=None,
        was_edited=False,
        processed=False,
        created_at=FIXED_NOW,
        updated_at=FIXED_NOW,
        reviewed_at=FIXED_NOW,
    )
    rejected_review = PendingHumanReviewModel(
        node_exec_id="node_exec_rejected",
        user_id=test_user_id,
        graph_exec_id="test_graph_exec_456",
        graph_id="test_graph_789",
        graph_version=1,
        payload={"data": "rejected"},
        instructions="Review",
        editable=True,
        status=ReviewStatus.REJECTED,
        review_message="Rejected",
        was_edited=False,
        processed=False,
        created_at=FIXED_NOW,
        updated_at=FIXED_NOW,
        reviewed_at=FIXED_NOW,
    )

    # Mock get_reviews_by_node_exec_ids (called to find the graph_exec_id)
    mock_get_reviews_for_user = mocker.patch(
        "backend.api.features.graph_executions.review.service.get_reviews_by_node_exec_ids"
    )
    # Need to return both reviews in WAITING state (before processing)
    approved_review_waiting = PendingHumanReviewModel(
        node_exec_id="node_exec_approved",
        user_id=test_user_id,
        graph_exec_id="test_graph_exec_456",
        graph_id="test_graph_789",
        graph_version=1,
        payload={"data": "approved"},
        instructions="Review",
        editable=True,
        status=ReviewStatus.WAITING,
        review_message=None,
        was_edited=False,
        processed=False,
        created_at=FIXED_NOW,
    )
    rejected_review_waiting = PendingHumanReviewModel(
        node_exec_id="node_exec_rejected",
        user_id=test_user_id,
        graph_exec_id="test_graph_exec_456",
        graph_id="test_graph_789",
        graph_version=1,
        payload={"data": "rejected"},
        instructions="Review",
        editable=True,
        status=ReviewStatus.WAITING,
        review_message=None,
        was_edited=False,
        processed=False,
        created_at=FIXED_NOW,
    )
    mock_get_reviews_for_user.return_value = {
        "node_exec_approved": approved_review_waiting,
        "node_exec_rejected": rejected_review_waiting,
    }

    # Mock process_all_reviews
    mock_process_all_reviews = mocker.patch(
        "backend.api.features.graph_executions.review.service.process_all_reviews_for_execution"
    )
    mock_process_all_reviews.return_value = _processed_reviews(
        {
            "node_exec_approved": approved_review,
            "node_exec_rejected": rejected_review,
        },
        should_resume=True,
    )

    # Mock the node_exec_id -> node_id lookup
    mock_get_node_ids = mocker.patch(
        "backend.api.features.graph_executions.review.service.get_node_ids_by_node_exec_id",
        return_value={"node_exec_approved": "test_node_def_approved"},
    )

    # Mock create_auto_approval_record
    mock_create_auto_approval = mocker.patch(
        "backend.api.features.graph_executions.review.service.create_auto_approval_record"
    )

    # Mock get_graph_execution_meta to return execution in REVIEW status
    mock_get_graph_exec = mocker.patch(
        "backend.api.features.graph_executions.review.service.get_graph_execution_meta"
    )
    mock_graph_exec_meta = mocker.Mock(expert_id=None)
    mock_graph_exec_meta.status = ExecutionStatus.REVIEW
    mock_get_graph_exec.return_value = mock_graph_exec_meta

    # Mock has_pending_reviews_for_graph_exec
    mocker.patch(
        "backend.api.features.graph_executions.review.service.has_pending_reviews_for_graph_exec",
        return_value=False,
    )

    # Mock get_graph_settings
    mock_get_settings = mocker.patch(
        "backend.api.features.graph_executions.review.service.get_graph_settings"
    )
    mock_get_settings.return_value = GraphSettings()

    # Mock get_user_by_id to prevent database access
    mock_get_user = mocker.patch(
        "backend.api.features.graph_executions.review.service.get_user_by_id"
    )
    mock_user = mocker.Mock()
    mock_user.timezone = "UTC"
    mock_get_user.return_value = mock_user

    # Mock add_graph_execution
    mock_add_execution = mocker.patch(
        "backend.api.features.graph_executions.review.service.add_graph_execution"
    )

    request_data = {
        "reviews": [
            {
                "node_exec_id": "node_exec_approved",
                "approved": True,
                "auto_approve_future": True,
            },
            {
                "node_exec_id": "node_exec_rejected",
                "approved": False,
                "auto_approve_future": True,  # Should be ignored since rejected
            },
        ],
    }

    response = await client.post("/api/review/action", json=request_data)

    assert response.status_code == 200

    # Verify process_all_reviews_for_execution was called
    mock_process_all_reviews.assert_called_once()

    # Verify create_auto_approval_record was called ONLY for the approved review
    # (not for the rejected one)
    mock_create_auto_approval.assert_called_once_with(
        user_id=test_user_id,
        graph_exec_id="test_graph_exec_456",
        graph_id="test_graph_789",
        graph_version=1,
        chat_session_id=None,
        node_id="test_node_def_approved",
        payload={"data": "approved"},
    )

    # Verify only the auto-approved review's node execution was looked up
    mock_get_node_ids.assert_called_once_with(
        "test_graph_exec_456", ["node_exec_approved"]
    )

    # Verify ExecutionContext was created (auto-approval is now DB-based)
    call_kwargs = mock_add_execution.call_args.kwargs
    execution_context = call_kwargs["execution_context"]
    assert isinstance(execution_context, ExecutionContext)


@pytest.mark.asyncio(loop_scope="session")
async def test_process_review_action_per_review_auto_approve_granularity(
    client: httpx.AsyncClient,
    mocker: pytest_mock.MockerFixture,
    sample_pending_review: PendingHumanReviewModel,
    test_user_id: str,
) -> None:
    """Test that auto-approval can be set per-review (granular control)"""
    # Mock get_reviews_by_node_exec_ids - return different reviews based on node_exec_id
    mock_get_reviews_for_user = mocker.patch(
        "backend.api.features.graph_executions.review.service.get_reviews_by_node_exec_ids"
    )

    # Create a mapping of node_exec_id to review
    review_map = {
        "node_1_auto": PendingHumanReviewModel(
            node_exec_id="node_1_auto",
            user_id=test_user_id,
            graph_exec_id="test_graph_exec",
            graph_id="test_graph",
            graph_version=1,
            payload={"data": "node1"},
            instructions="Review 1",
            editable=True,
            status=ReviewStatus.WAITING,
            review_message=None,
            was_edited=False,
            processed=False,
            created_at=FIXED_NOW,
        ),
        "node_2_manual": PendingHumanReviewModel(
            node_exec_id="node_2_manual",
            user_id=test_user_id,
            graph_exec_id="test_graph_exec",
            graph_id="test_graph",
            graph_version=1,
            payload={"data": "node2"},
            instructions="Review 2",
            editable=True,
            status=ReviewStatus.WAITING,
            review_message=None,
            was_edited=False,
            processed=False,
            created_at=FIXED_NOW,
        ),
        "node_3_auto": PendingHumanReviewModel(
            node_exec_id="node_3_auto",
            user_id=test_user_id,
            graph_exec_id="test_graph_exec",
            graph_id="test_graph",
            graph_version=1,
            payload={"data": "node3"},
            instructions="Review 3",
            editable=True,
            status=ReviewStatus.WAITING,
            review_message=None,
            was_edited=False,
            processed=False,
            created_at=FIXED_NOW,
        ),
    }

    # Return the review map dict (batch function returns all requested reviews)
    mock_get_reviews_for_user.return_value = review_map

    # Mock process_all_reviews - return 3 approved reviews
    mock_process_all_reviews = mocker.patch(
        "backend.api.features.graph_executions.review.service.process_all_reviews_for_execution"
    )
    mock_process_all_reviews.return_value = _processed_reviews(
        {
            "node_1_auto": PendingHumanReviewModel(
                node_exec_id="node_1_auto",
                user_id=test_user_id,
                graph_exec_id="test_graph_exec",
                graph_id="test_graph",
                graph_version=1,
                payload={"data": "node1"},
                instructions="Review 1",
                editable=True,
                status=ReviewStatus.APPROVED,
                review_message=None,
                was_edited=False,
                processed=False,
                created_at=FIXED_NOW,
                updated_at=FIXED_NOW,
                reviewed_at=FIXED_NOW,
            ),
            "node_2_manual": PendingHumanReviewModel(
                node_exec_id="node_2_manual",
                user_id=test_user_id,
                graph_exec_id="test_graph_exec",
                graph_id="test_graph",
                graph_version=1,
                payload={"data": "node2"},
                instructions="Review 2",
                editable=True,
                status=ReviewStatus.APPROVED,
                review_message=None,
                was_edited=False,
                processed=False,
                created_at=FIXED_NOW,
                updated_at=FIXED_NOW,
                reviewed_at=FIXED_NOW,
            ),
            "node_3_auto": PendingHumanReviewModel(
                node_exec_id="node_3_auto",
                user_id=test_user_id,
                graph_exec_id="test_graph_exec",
                graph_id="test_graph",
                graph_version=1,
                payload={"data": "node3"},
                instructions="Review 3",
                editable=True,
                status=ReviewStatus.APPROVED,
                review_message=None,
                was_edited=False,
                processed=False,
                created_at=FIXED_NOW,
                updated_at=FIXED_NOW,
                reviewed_at=FIXED_NOW,
            ),
        },
        should_resume=True,
    )

    # Mock the node_exec_id -> node_id lookup for the auto-approved reviews
    mocker.patch(
        "backend.api.features.graph_executions.review.service.get_node_ids_by_node_exec_id",
        return_value={
            node_exec_id: f"node_def_{node_exec_id}"
            for node_exec_id in ["node_1_auto", "node_3_auto"]
        },
    )

    # Mock create_auto_approval_record
    mock_create_auto_approval = mocker.patch(
        "backend.api.features.graph_executions.review.service.create_auto_approval_record"
    )

    # Mock get_graph_execution_meta
    mock_get_graph_exec = mocker.patch(
        "backend.api.features.graph_executions.review.service.get_graph_execution_meta"
    )
    mock_graph_exec_meta = mocker.Mock(expert_id=None)
    mock_graph_exec_meta.status = ExecutionStatus.REVIEW
    mock_get_graph_exec.return_value = mock_graph_exec_meta

    # Mock has_pending_reviews_for_graph_exec
    mocker.patch(
        "backend.api.features.graph_executions.review.service.has_pending_reviews_for_graph_exec",
        return_value=False,
    )

    # Mock settings and execution
    mock_get_settings = mocker.patch(
        "backend.api.features.graph_executions.review.service.get_graph_settings"
    )
    mock_get_settings.return_value = GraphSettings(human_in_the_loop_safe_mode=False)

    mocker.patch(
        "backend.api.features.graph_executions.review.service.add_graph_execution"
    )
    mocker.patch("backend.api.features.graph_executions.review.service.get_user_by_id")

    # Request with granular auto-approval:
    # - node_1_auto: auto_approve_future=True
    # - node_2_manual: auto_approve_future=False (explicit)
    # - node_3_auto: auto_approve_future=True
    request_data = {
        "reviews": [
            {
                "node_exec_id": "node_1_auto",
                "approved": True,
                "auto_approve_future": True,
            },
            {
                "node_exec_id": "node_2_manual",
                "approved": True,
                "auto_approve_future": False,  # Don't auto-approve this one
            },
            {
                "node_exec_id": "node_3_auto",
                "approved": True,
                "auto_approve_future": True,
            },
        ],
    }

    response = await client.post("/api/review/action", json=request_data)

    assert response.status_code == 200

    # Verify create_auto_approval_record was called ONLY for reviews with auto_approve_future=True
    assert mock_create_auto_approval.call_count == 2

    # Check that it was called for node_1 and node_3, but NOT node_2
    call_args_list = [call.kwargs for call in mock_create_auto_approval.call_args_list]
    node_ids_with_auto_approval = [args["node_id"] for args in call_args_list]

    assert "node_def_node_1_auto" in node_ids_with_auto_approval
    assert "node_def_node_3_auto" in node_ids_with_auto_approval
    assert "node_def_node_2_manual" not in node_ids_with_auto_approval


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize(
    "graph_exec_id, session_id, woken, started",
    [
        (None, "s1", "s1", True),
        (None, "s1", "s1", False),
        ("test_graph_exec_456", None, None, False),
    ],
)
@pytest.mark.parametrize("wait", [True, False])
async def test_an_answer_on_a_chat_card_wakes_that_chat(
    client: httpx.AsyncClient,
    mocker: pytest_mock.MockerFixture,
    sample_pending_review: PendingHumanReviewModel,
    test_user_id: str,
    graph_exec_id: str | None,
    session_id: str | None,
    woken: str | None,
    started: bool,
    wait: bool,
) -> None:
    """A held call finishes on the chat's next turn, from the chat's own queue
    once its last card is answered; the page is told when the answer waits."""
    review = sample_pending_review.model_copy(
        update={"graph_exec_id": graph_exec_id, "session_id": session_id}
    )
    routes = _SERVICE
    mocker.patch(
        f"{routes}.get_reviews_by_node_exec_ids",
        return_value={"test_node_123": review},
    )
    meta = mocker.Mock(expert_id=None)
    meta.status = ExecutionStatus.REVIEW
    mocker.patch(f"{routes}.get_graph_execution_meta", return_value=meta)
    mocker.patch(
        f"{routes}.process_all_reviews_for_execution",
        return_value=_processed_reviews(
            {
                "test_node_123": review.model_copy(
                    update={"status": ReviewStatus.APPROVED}
                )
            }
        ),
    )
    mocker.patch(f"{routes}.has_pending_reviews_for_graph_exec", return_value=True)
    wake = mocker.patch(f"{routes}.wake_for_held_calls", return_value=started)

    response = await client.post(
        "/api/review/action",
        json={
            "reviews": [{"node_exec_id": "test_node_123", "approved": True}],
            "wait_for_other_cards": wait,
        },
    )

    assert response.status_code == 200
    if woken:
        wake.assert_awaited_once()
        assert wake.await_args.args[:2] == (test_user_id, woken)
        assert [r.node_exec_id for r in wake.await_args.args[2]] == ["test_node_123"]
        assert wake.await_args.kwargs == {"until_last": wait}
        assert response.json()["awaiting_other_cards"] is not started
    else:
        wake.assert_not_called()
        assert response.json()["awaiting_other_cards"] is False


@pytest.mark.asyncio(loop_scope="session")
async def test_continue_wakes_the_chat_without_waiting_for_its_other_cards(
    client: httpx.AsyncClient,
    mocker: pytest_mock.MockerFixture,
    test_user_id: str,
) -> None:
    routes = "backend.api.features.graph_executions.review.routes"
    _chat_in(mocker, **_IN_SCOPE)
    wake = mocker.patch(f"{routes}.wake_for_held_calls", return_value=True)

    response = await client.post("/api/review/session/s1/continue")

    assert response.status_code == 204
    wake.assert_awaited_once_with(test_user_id, "s1")


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize("scope", ["chat", "expert", "team"])
@pytest.mark.parametrize(
    "tool, rule_key",
    [
        ("run_capability", "mcp:h/t"),
        # A bare tool's card rules on the tool itself.
        ("create_agent", "create_agent"),
    ],
)
async def test_an_approved_chat_card_sets_the_rule_it_asked_for(
    client: httpx.AsyncClient,
    mocker: pytest_mock.MockerFixture,
    sample_pending_review: PendingHumanReviewModel,
    test_user_id: str,
    scope: str,
    tool: str,
    rule_key: str,
) -> None:
    """The rule lands on the subject the gate stored with the held call."""
    card = {"subject": {"key": rule_key}}
    review = sample_pending_review.model_copy(
        update={"graph_exec_id": None, "session_id": "s1", "payload": card}
    )
    held_call = HeldCall(
        review_id="test_node_123",
        tool_name=tool,
        tool_call_id="c",
        args={},
        rule_key=rule_key,
    )
    # The turn the answer wakes claims the held call, so it is gone afterwards.
    held_calls = {"test_node_123": held_call}
    mocker.patch(
        "backend.copilot.gate.held._held", side_effect=lambda _: dict(held_calls)
    )
    routes = _SERVICE
    mocker.patch(
        f"{routes}.get_reviews_by_node_exec_ids",
        return_value={"test_node_123": review},
    )
    approved = review.model_copy(update={"status": ReviewStatus.APPROVED})

    async def process_and_claim(**_):
        held_calls.clear()
        return {"test_node_123": approved}

    mocker.patch(
        f"{routes}.process_all_reviews_for_execution", side_effect=process_and_claim
    )
    mocker.patch(f"{routes}.wake_for_held_calls")
    set_rule = mocker.patch("backend.copilot.gate.chat_rules.set_rule")
    set_scoped_rule = mocker.patch("backend.copilot.gate.chat_rules.set_scoped_rule")
    mocker.patch(
        "backend.copilot.gate.chat_rules.get_chat_session_metadata",
        return_value=SimpleNamespace(
            expert_id="frankie", metadata=SimpleNamespace(team_expert=False)
        ),
    )

    response = await client.post(
        "/api/review/action",
        json={
            "reviews": [
                {
                    "node_exec_id": "test_node_123",
                    "approved": True,
                    "chat_rule": "allow",
                    "chat_rule_scope": scope,
                }
            ]
        },
    )

    assert response.status_code == 200
    set_rule.assert_awaited_once_with("s1", test_user_id, rule_key, "allow")
    if scope == "chat":
        set_scoped_rule.assert_not_called()
    else:
        expert = "frankie" if scope == "expert" else None
        set_scoped_rule.assert_awaited_once_with(
            scope, test_user_id, expert, rule_key, "allow"
        )


@pytest.mark.asyncio(loop_scope="session")
async def test_a_rejected_step_never_runs_when_the_run_resumes(
    client: httpx.AsyncClient,
    mocker: pytest_mock.MockerFixture,
    test_user_id: str,
) -> None:
    """#15300 through the real route and review rows.

    The node paused for a review before steps stopped asking, the user rejects
    it through ``POST /api/review/action``, and the resume the route publishes
    is replayed through ``Block.execute`` with that entry's context, as the
    executor replays a step it dispatches again from REVIEW. Only the queue,
    the outbound GitHub call and the user's safe-mode setting are stubbed.
    Without the identity pin the resumed context has no ``graph_exec_id``, the
    stored answer is skipped and the issue is created anyway.
    """
    block = GithubMakeIssueBlock()
    create_issue = mocker.patch.object(
        GithubMakeIssueBlock,
        "create_issue",
        new=mocker.AsyncMock(
            return_value=(1, "https://github.com/owner/repo/issues/1")
        ),
    )
    queue = mocker.AsyncMock()
    mocker.patch(
        "backend.executor.utils.get_async_execution_queue",
        new=mocker.AsyncMock(return_value=queue),
    )

    graph = make_graph_model(
        Graph(
            name="Rejected GitHub step",
            description="",
            nodes=[Node(block_id=block.id)],
            links=[],
        ),
        test_user_id,
    )
    graph.reassign_ids(user_id=test_user_id, reassign_graph_id=True)
    workspace = await _save_to_library(graph, test_user_id)
    mocker.patch(
        "backend.api.features.graph_executions.review.service.get_graph_settings",
        new=mocker.AsyncMock(return_value=GraphSettings()),
    )

    node_id = graph.nodes[0].id
    input_data = dict(block.test_input)
    graph_exec = await create_graph_execution(
        graph_id=graph.id,
        graph_version=graph.version,
        starting_nodes_input=[(node_id, input_data)],
        inputs={},
        user_id=test_user_id,
        **workspace,
    )
    node_exec_id = graph_exec.node_executions[0].node_exec_id

    async def run_node(context: ExecutionContext) -> list:
        return [
            output
            async for output in block.execute(
                input_data,
                execution_context=context.model_copy(
                    update={"node_id": node_id, "node_exec_id": node_exec_id}
                ),
                credentials=TEST_CREDENTIALS,
                user_id=test_user_id,
                node_id=node_id,
                node_exec_id=node_exec_id,
                graph_exec_id=graph_exec.id,
                graph_id=graph.id,
                graph_version=graph.version,
                resumed_from_review=True,
            )
        ]

    await _park_for_review(
        block, input_data, test_user_id, graph_exec.id, graph, (node_id, node_exec_id)
    )
    assert await update_graph_execution_stats(
        graph_exec_id=graph_exec.id, status=ExecutionStatus.REVIEW
    )

    response = await client.post(
        "/api/review/action",
        json={
            "reviews": [
                {"node_exec_id": node_exec_id, "approved": False, "message": "No"}
            ]
        },
    )
    assert response.status_code == 200
    assert response.json()["rejected_count"] == 1

    queue.publish_message.assert_awaited_once()
    resumed = GraphExecutionEntry.model_validate_json(
        queue.publish_message.call_args.kwargs["message"]
    ).execution_context
    assert resumed.graph_exec_id == graph_exec.id

    with pytest.raises(BlockExecutionError, match="rejected by reviewer"):
        await run_node(resumed)
    create_issue.assert_not_awaited()


async def _save_to_library(graph: Graph, user_id: str) -> dict[str, str | None]:
    """Saves *graph* in the user's own workspace with its library entry, which
    a run needs here, and returns that workspace for the run."""
    organization_id, team_id = await get_user_default_team(user_id)
    created = await create_graph(
        graph, user_id=user_id, organization_id=organization_id, team_id=team_id
    )
    await library_db.create_library_agent(
        created, user_id, organization_id=organization_id, team_id=team_id
    )
    return {"organization_id": organization_id, "team_id": team_id}


async def _park_for_review(
    block: GithubMakeIssueBlock,
    input_data: dict,
    user_id: str,
    graph_exec_id: str,
    graph: Graph,
    step: tuple[str, str],
) -> None:
    """The step paused for a review the way steps did before they stopped
    asking: a waiting review row, and the step's own status REVIEW."""
    node_id, node_exec_id = step
    decision = await HITLReviewHelper.handle_review_decision(
        input_data=input_data,
        user_id=user_id,
        node_id=node_id,
        node_exec_id=node_exec_id,
        graph_exec_id=graph_exec_id,
        graph_id=graph.id,
        graph_version=graph.version,
        block_name=block.name,
        editable=True,
    )
    assert decision is None


async def _paused_issue_run(mocker, test_user_id: str, nodes: int):
    """A run of ``nodes`` GitHub steps whose first step paused for a review
    before steps stopped asking, as in the test above; returns what the tests
    below drive."""
    block = GithubMakeIssueBlock()
    create_issue = mocker.patch.object(
        GithubMakeIssueBlock,
        "create_issue",
        new=mocker.AsyncMock(
            return_value=(1, "https://github.com/owner/repo/issues/1")
        ),
    )
    queue = mocker.AsyncMock()
    mocker.patch(
        "backend.executor.utils.get_async_execution_queue",
        new=mocker.AsyncMock(return_value=queue),
    )
    graph = make_graph_model(
        Graph(
            name="Reviewed GitHub steps",
            description="",
            nodes=[Node(block_id=block.id) for _ in range(nodes)],
            links=[],
        ),
        test_user_id,
    )
    graph.reassign_ids(user_id=test_user_id, reassign_graph_id=True)
    workspace = await _save_to_library(graph, test_user_id)
    mocker.patch(
        "backend.api.features.graph_executions.review.service.get_graph_settings",
        new=mocker.AsyncMock(return_value=GraphSettings()),
    )
    input_data = dict(block.test_input)
    graph_exec = await create_graph_execution(
        graph_id=graph.id,
        graph_version=graph.version,
        starting_nodes_input=[(node.id, input_data) for node in graph.nodes],
        inputs={},
        user_id=test_user_id,
        **workspace,
    )
    steps = [(ne.node_id, ne.node_exec_id) for ne in graph_exec.node_executions]

    async def run_step(
        context: ExecutionContext, step: tuple[str, str], resumed: bool = False
    ) -> list:
        node_id, node_exec_id = step
        return [
            output
            async for output in block.execute(
                input_data,
                execution_context=context.model_copy(
                    update={"node_id": node_id, "node_exec_id": node_exec_id}
                ),
                credentials=TEST_CREDENTIALS,
                user_id=test_user_id,
                node_id=node_id,
                node_exec_id=node_exec_id,
                graph_exec_id=graph_exec.id,
                graph_id=graph.id,
                graph_version=graph.version,
                resumed_from_review=resumed,
            )
        ]

    await _park_for_review(
        block, input_data, test_user_id, graph_exec.id, graph, steps[0]
    )
    assert await update_graph_execution_stats(
        graph_exec_id=graph_exec.id, status=ExecutionStatus.REVIEW
    )
    return input_data, steps, run_step, create_issue, queue, graph_exec


def _resumed_context(queue) -> ExecutionContext:
    queue.publish_message.assert_awaited_once()
    return GraphExecutionEntry.model_validate_json(
        queue.publish_message.call_args.kwargs["message"]
    ).execution_context


@pytest.mark.asyncio(loop_scope="session")
async def test_an_edited_card_runs_only_the_edited_input_when_the_run_resumes(
    client: httpx.AsyncClient,
    mocker: pytest_mock.MockerFixture,
    test_user_id: str,
) -> None:
    input_data, steps, run_step, create_issue, queue, _ = await _paused_issue_run(
        mocker, test_user_id, nodes=1
    )
    edited = {**input_data, "title": "Title the reviewer wrote"}

    response = await client.post(
        "/api/review/action",
        json={
            "reviews": [
                {
                    "node_exec_id": steps[0][1],
                    "approved": True,
                    "reviewed_data": edited,
                }
            ]
        },
    )
    assert response.status_code == 200

    await run_step(_resumed_context(queue), steps[0], resumed=True)
    create_issue.assert_awaited_once()
    sent = create_issue.await_args
    assert "Title the reviewer wrote" in [*sent.args, *sent.kwargs.values()]
    assert input_data["title"] not in [*sent.args, *sent.kwargs.values()]


@pytest.mark.asyncio(loop_scope="session")
async def test_a_later_step_runs_without_asking_after_the_run_resumes(
    client: httpx.AsyncClient,
    mocker: pytest_mock.MockerFixture,
    test_user_id: str,
) -> None:
    """Only the step that paused keeps its review: the send after it, which
    once paused on its own card, now runs, and nothing new waits."""
    _, steps, run_step, create_issue, queue, graph_exec = await _paused_issue_run(
        mocker, test_user_id, nodes=2
    )

    response = await client.post(
        "/api/review/action",
        json={"reviews": [{"node_exec_id": steps[0][1], "approved": True}]},
    )
    assert response.status_code == 200
    resumed = _resumed_context(queue)
    assert resumed.graph_exec_id == graph_exec.id

    await run_step(resumed, steps[0], resumed=True)
    create_issue.assert_awaited_once()
    assert await run_step(resumed, steps[1]) != []
    assert create_issue.await_count == 2
    assert await get_pending_reviews_for_execution(graph_exec.id, test_user_id) == []


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize("auto_approve_future", [True, False])
async def test_approving_a_card_reads_only_its_own_node_execution(
    client: httpx.AsyncClient,
    mocker: pytest_mock.MockerFixture,
    test_user_id: str,
    auto_approve_future: bool,
) -> None:
    """The card's node id is read from the card's own row, with nothing joined."""
    _, steps, _, _, _, graph_exec = await _paused_issue_run(
        mocker, test_user_id, nodes=3
    )
    node_id, node_exec_id = steps[0]
    find_many = mocker.spy(AgentNodeExecutionActions, "find_many")
    find_first = mocker.spy(AgentNodeExecutionActions, "find_first")

    response = await client.post(
        "/api/review/action",
        json={
            "reviews": [
                {
                    "node_exec_id": node_exec_id,
                    "approved": True,
                    "auto_approve_future": auto_approve_future,
                }
            ]
        },
    )
    assert response.status_code == 200
    assert response.json()["failed_count"] == 0

    if auto_approve_future:
        # The record is kept under the card's node: its next execution is approved.
        approval = await check_approval(
            node_exec_id="a-later-execution-of-the-node",
            node_id=node_id,
            user_id=test_user_id,
            graph_exec_id=graph_exec.id,
        )
        assert approval is not None and approval.status == ReviewStatus.APPROVED

    assert find_many.await_count > 0
    for read in find_many.await_args_list:
        assert read.kwargs["where"].get("id") == {"in": [node_exec_id]}
    for read in find_many.await_args_list + find_first.await_args_list:
        assert "GraphExecution" not in (read.kwargs.get("include") or {})


@pytest.mark.asyncio(loop_scope="session")
async def test_a_burst_answered_through_the_route_starts_one_turn_past_a_step_card(
    client: httpx.AsyncClient, setup_test_user: str, test_user_id: str
) -> None:
    """A workflow step's card waiting in the same chat holds no turn back: its
    answer resumes the run, not the chat, and it can leave from the run page."""
    session = await _new_session(test_user_id)
    post = _Post()
    with (
        patch("backend.copilot.gate.get_flag_variant", AsyncMock(return_value=True)),
        patch("backend.copilot.tools.get_tool", return_value=post),
    ):
        cards = [await _hold(session, test_user_id, text) for text in "abc"]
        step = step_card_id(test_user_id, f"step-{session.session_id}")
        assert await review_store.open_review_row(
            step, test_user_id, session, {}, "Run a workflow step"
        )
        dispatch = AsyncMock()
        with patch("backend.copilot.executor.utils.dispatch_turn", dispatch):
            waits = []
            for card in cards:
                response = await client.post(
                    "/api/review/action",
                    json={
                        "reviews": [{"node_exec_id": card, "approved": True}],
                        "wait_for_other_cards": True,
                    },
                )
                assert response.status_code == 200
                waits.append(response.json()["awaiting_other_cards"])
        delivered = await _resolved(test_user_id, session)

    assert waits == [True, True, False]
    dispatch.assert_awaited_once()
    assert len(delivered) == 3
    assert sorted(run["text"] for run in post.runs) == ["a", "b", "c"]
    step_row = await _row(step, test_user_id)
    assert step_row is not None and step_row.status == ReviewStatus.WAITING


@pytest.mark.asyncio(loop_scope="session")
async def test_an_answer_from_outside_the_chat_starts_its_turn_at_once(
    client: httpx.AsyncClient, setup_test_user: str, test_user_id: str
) -> None:
    """/home and the Expert page cannot continue a chat, so an answer there
    never waits for the chat's other cards."""
    session = await _new_session(test_user_id)
    with patch("backend.copilot.gate.get_flag_variant", AsyncMock(return_value=True)):
        answered, waiting = [await _hold(session, test_user_id, t) for t in "ab"]
        dispatch = AsyncMock()
        with patch("backend.copilot.executor.utils.dispatch_turn", dispatch):
            response = await client.post(
                "/api/review/action",
                json={"reviews": [{"node_exec_id": answered, "approved": True}]},
            )

    assert response.status_code == 200
    assert response.json()["awaiting_other_cards"] is False
    dispatch.assert_awaited_once()
    row = await _row(waiting, test_user_id)
    assert row is not None and row.status == ReviewStatus.WAITING


@pytest.mark.asyncio(loop_scope="session")
async def test_a_chat_lists_its_answered_cards_until_their_calls_run(
    client: httpx.AsyncClient, setup_test_user: str, test_user_id: str
) -> None:
    """What lets the chat's box show an answer it waits on after a reload."""
    session = await _new_session(test_user_id)
    # The chat's lists are read in the organization and team it lives in.
    app.dependency_overrides[get_request_context] = lambda: RequestContext(
        user_id=test_user_id,
        org_id=session.organization_id,
        team_id=session.team_id,
        is_org_owner=True,
        is_org_admin=True,
        is_org_billing_manager=False,
        is_team_admin=True,
        is_team_billing_manager=False,
        seat_status="ACTIVE",
    )
    with (
        patch("backend.copilot.gate.get_flag_variant", AsyncMock(return_value=True)),
        patch("backend.copilot.tools.get_tool", return_value=_Post()),
    ):
        answered, waiting = [await _hold(session, test_user_id, t) for t in "ab"]
        response = await client.post(
            "/api/review/action",
            json={
                "reviews": [{"node_exec_id": answered, "approved": True}],
                "wait_for_other_cards": True,
            },
        )
        assert response.json()["awaiting_other_cards"] is True

        listed = await client.get(f"/api/review/session/{session.session_id}/answered")
        pending = await client.get(f"/api/review/session/{session.session_id}")
        # The next turn runs the answered call, which takes it off the list.
        await _resolved(test_user_id, session)
        after = await client.get(f"/api/review/session/{session.session_id}/answered")

    assert [(r["node_exec_id"], r["status"]) for r in listed.json()] == [
        (answered, "APPROVED")
    ]
    assert [r["node_exec_id"] for r in pending.json()] == [waiting]
    assert after.json() == []
