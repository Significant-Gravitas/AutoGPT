import datetime
import json
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock

import fastapi.testclient
import pytest
import pytest_asyncio
import pytest_mock
from autogpt_libs.auth.dependencies import get_request_context
from autogpt_libs.auth.models import RequestContext
from autogpt_libs.auth.permissions import OrgAction, TeamAction
from pytest_snapshot.plugin import Snapshot

from backend.api.rest_api import app as rest_app
from backend.data.entitlement import enforce_payment_paywall
from backend.data.execution import GraphExecutionMeta
from backend.data.onboarding_steps import OnboardingStep
from backend.util.exceptions import (
    ExpertRunPausedError,
    MissingConfigError,
    NotAuthorizedError,
    WebhookRegistrationError,
    WebhookSetupUnavailableError,
)
from backend.util.models import MAX_PAGE, Pagination

from . import model as library_model
from .db import MAX_PRESETS_PER_PAGE
from .routes import router as library_router
from .routes.presets import PRESET_CREDENTIALS_CHANGED

# The preset routes leave error mapping to the app-wide handlers.
app = fastapi.FastAPI(exception_handlers=rest_app.exception_handlers)
app.include_router(library_router)

client = fastapi.testclient.TestClient(app)

FIXED_NOW = datetime.datetime(2023, 1, 1, 0, 0, 0)


@pytest_asyncio.fixture(scope="session", loop_scope="session")
async def server():
    yield None


@pytest_asyncio.fixture(scope="session", loop_scope="session", autouse=True)
async def graph_cleanup():
    yield


def test_create_expert_preset_missing_workspace_returns_503(
    mocker: pytest_mock.MockFixture,
) -> None:
    mocker.patch(
        "backend.api.features.library.routes.presets.experts_db.resolve_expert_for_graph",
        new_callable=AsyncMock,
        return_value="expert-1",
    )
    mocker.patch(
        "backend.api.features.library.routes.presets.db.create_preset",
        new_callable=AsyncMock,
        side_effect=MissingConfigError(
            "Your expert workspace is still being set up. Try again shortly."
        ),
    )

    response = client.post(
        "/presets",
        json={
            "graph_id": "graph-1",
            "graph_version": 1,
            "inputs": {},
            "credentials": {},
            "name": "Preset",
            "description": "",
            "is_active": True,
        },
    )

    assert response.status_code == 503
    assert (
        response.json()["detail"]
        == "Your expert workspace is still being set up. Try again shortly."
    )


def test_create_expert_preset_with_a_key_the_expert_was_never_granted_returns_400(
    mocker: pytest_mock.MockFixture,
) -> None:
    """Its every run would be refused for that key, so it isn't saved (#17376)."""
    mocker.patch(
        "backend.api.features.library.routes.presets.experts_db.resolve_expert_for_graph",
        new_callable=AsyncMock,
        return_value="expert-1",
    )
    mocker.patch(
        "backend.executor.utils.get_experts_db",
        return_value=mocker.MagicMock(
            expert_allowed_credential_ids=AsyncMock(return_value=["cred-granted"])
        ),
    )
    create = mocker.patch(
        "backend.api.features.library.routes.presets.db.create_preset",
        new_callable=AsyncMock,
    )

    response = client.post(
        "/presets",
        json={
            "graph_id": "graph-1",
            "graph_version": 1,
            "inputs": {},
            "credentials": {
                "notion_credentials": {
                    "id": "cred-own",
                    "provider": "notion",
                    "type": "api_key",
                }
            },
            "name": "Preset",
            "description": "",
            "is_active": True,
        },
    )

    assert response.status_code == 400
    assert "Grant them on the expert's page" in response.json()["detail"]
    create.assert_not_awaited()


def test_create_preset_from_run_without_saved_credentials_returns_400(
    mocker: pytest_mock.MockFixture,
) -> None:
    mocker.patch(
        "backend.api.features.library.db.get_graph_execution",
        new_callable=AsyncMock,
        return_value=mocker.MagicMock(
            credential_inputs=None, organization_id="test-org", team_id="test-team"
        ),
    )
    mocker.patch(
        "backend.api.features.library.db.graph_db.get_graph",
        new_callable=AsyncMock,
        return_value=mocker.MagicMock(
            regular_credentials_inputs={"credentials": mocker.MagicMock()}
        ),
    )

    response = client.post(
        "/presets",
        json={"graph_execution_id": "exec-1", "name": "Preset", "description": ""},
    )

    assert response.status_code == 400
    assert "can't be turned into a preset" in response.json()["detail"]


def test_execute_rejects_a_new_preset_override_for_saved_step_keys(
    mocker: pytest_mock.MockFixture,
) -> None:
    app.dependency_overrides[enforce_payment_paywall] = lambda: None
    routes = "backend.api.features.library.routes.presets"
    mocker.patch(
        f"{routes}.db.get_preset",
        new_callable=AsyncMock,
        return_value=_team_preset(
            organization_id="test-org",
            team_id="test-team",
            credentials={"llm": {"id": "new", "provider": "openai", "type": "api_key"}},
        ),
    )
    mocker.patch(f"{routes}.require_role_where_resource_lives", new_callable=AsyncMock)
    add = mocker.patch(f"{routes}.add_graph_execution", new_callable=AsyncMock)

    response = client.post(
        "/presets/p-1/execute", json={"step_credential_fields": ["llm"]}
    )

    assert response.status_code == 409
    detail = response.json()["detail"]
    assert detail["code"] == PRESET_CREDENTIALS_CHANGED
    assert "Template credentials changed" in detail["message"]
    add.assert_not_awaited()


def test_execute_paused_expert_preserves_the_pause_reason(
    mocker: pytest_mock.MockFixture,
) -> None:
    app.dependency_overrides[enforce_payment_paywall] = lambda: None
    routes = "backend.api.features.library.routes.presets"
    mocker.patch(
        f"{routes}.db.get_preset",
        new_callable=AsyncMock,
        return_value=_team_preset(organization_id="test-org", team_id="test-team"),
    )
    mocker.patch(f"{routes}.require_role_where_resource_lives", new_callable=AsyncMock)
    message = "The expert has reached its weekly budget."
    mocker.patch(
        f"{routes}.add_graph_execution",
        new_callable=AsyncMock,
        side_effect=ExpertRunPausedError(message, expert_id="expert-1"),
    )
    response = client.post(
        "/presets/p-1/execute", json={"step_credential_fields": ["llm"]}
    )
    assert response.status_code == 409
    assert response.json()["detail"] == message


def test_execute_a_webhook_triggered_preset_returns_400(
    mocker: pytest_mock.MockFixture,
) -> None:
    """Its trigger node only gets a payload from a delivery."""
    app.dependency_overrides[enforce_payment_paywall] = lambda: None
    now = datetime.datetime.now(tz=datetime.timezone.utc)
    mocker.patch(
        "backend.api.features.library.routes.presets.db.get_preset",
        new_callable=AsyncMock,
        return_value=library_model.LibraryAgentPreset.model_validate(
            {
                "id": "p-1",
                "user_id": "test-user-id",
                "graph_id": "graph-1",
                "graph_version": 1,
                "name": "Preset",
                "description": "",
                "inputs": {},
                "credentials": {},
                "created_at": now,
                "updated_at": now,
                "webhook_id": "hook-1",
                "webhook": None,
                # The preset sits in the caller's scope, so only its trigger
                # can refuse the run.
                "organization_id": "test-org",
                "team_id": "test-team",
            }
        ),
    )
    add = mocker.patch(
        "backend.api.features.library.routes.presets.add_graph_execution",
        new_callable=AsyncMock,
    )

    response = client.post("/presets/p-1/execute", json={})

    assert response.status_code == 400
    assert "can't be run directly" in response.json()["detail"]
    add.assert_not_awaited()


def test_a_trigger_update_the_provider_refuses_returns_400(
    mocker: pytest_mock.MockFixture,
) -> None:
    """A webhook the provider wouldn't register, or confirm in time, is a bad
    request on update as it is at setup, not a server error."""
    app.dependency_overrides[enforce_payment_paywall] = lambda: None
    mocker.patch(
        "backend.api.features.library.routes.presets.update_triggered_preset",
        new_callable=AsyncMock,
        side_effect=WebhookRegistrationError(
            "Could not update trigger configuration: the provider took too long "
            "to confirm the change. Try again."
        ),
    )

    response = client.patch("/presets/p-1", json={})

    assert response.status_code == 400
    assert response.json()["detail"] == (
        "Could not update trigger configuration: the provider took too long "
        "to confirm the change. Try again."
    )


def test_a_trigger_update_whose_setup_is_out_of_reach_returns_503(
    mocker: pytest_mock.MockFixture,
) -> None:
    """Setup that is out of reach for now, such as its lock in Redis, is a
    503 the person can try again on, on update as it is at setup."""
    app.dependency_overrides[enforce_payment_paywall] = lambda: None
    mocker.patch(
        "backend.api.features.library.routes.presets.update_triggered_preset",
        new_callable=AsyncMock,
        side_effect=WebhookSetupUnavailableError(
            "Could not safely lock Telegram webhook setup"
        ),
    )

    response = client.patch("/presets/p-1", json={})

    assert (response.status_code, response.json()["detail"]) == (
        503,
        "Trigger update is temporarily unavailable: "
        "Could not safely lock Telegram webhook setup",
    )


def test_a_trigger_setup_the_provider_refuses_says_what_failed_once(
    mocker: pytest_mock.MockFixture,
) -> None:
    """The refusal's own message says what failed, so the answer is that
    message, not another "Could not ..." before it."""
    app.dependency_overrides[enforce_payment_paywall] = lambda: None
    presets = "backend.api.features.library.routes.presets"
    mocker.patch(
        f"{presets}.graph_db.get_graph", new_callable=AsyncMock, return_value=object()
    )
    mocker.patch(
        f"{presets}.experts_db.resolve_expert_for_graph",
        new_callable=AsyncMock,
        return_value=None,
    )
    mocker.patch(
        f"{presets}.setup_triggered_preset",
        new_callable=AsyncMock,
        side_effect=WebhookRegistrationError(
            "Could not set up webhook: the provider took too long to confirm "
            "the change. Try again."
        ),
    )

    response = client.post(
        "/presets/setup-trigger",
        json={
            "name": "On push",
            "graph_id": "graph-1",
            "graph_version": 1,
            "trigger_config": {},
        },
    )

    assert (response.status_code, response.json()["detail"]) == (
        400,
        "Could not set up webhook: the provider took too long to confirm the "
        "change. Try again.",
    )


def test_a_trigger_setup_a_provider_refuses_says_it_was_the_setup(
    mocker: pytest_mock.MockFixture,
) -> None:
    """A provider's own refusal doesn't say whether setup or update failed,
    so the answer leads with it."""
    app.dependency_overrides[enforce_payment_paywall] = lambda: None
    presets = "backend.api.features.library.routes.presets"
    mocker.patch(
        f"{presets}.graph_db.get_graph", new_callable=AsyncMock, return_value=object()
    )
    mocker.patch(
        f"{presets}.experts_db.resolve_expert_for_graph",
        new_callable=AsyncMock,
        return_value=None,
    )
    mocker.patch(
        f"{presets}.setup_triggered_preset",
        new_callable=AsyncMock,
        side_effect=WebhookRegistrationError(
            "This Telegram bot already has a webhook in another tenancy"
        ),
    )

    response = client.post(
        "/presets/setup-trigger",
        json={
            "name": "On push",
            "graph_id": "graph-1",
            "graph_version": 1,
            "trigger_config": {},
        },
    )

    assert (response.status_code, response.json()["detail"]) == (
        400,
        "Could not set up the trigger: "
        "This Telegram bot already has a webhook in another tenancy",
    )


def test_a_trigger_update_a_provider_refuses_says_it_was_the_update(
    mocker: pytest_mock.MockFixture,
) -> None:
    """As at setup: a provider's own refusal is led by what failed."""
    app.dependency_overrides[enforce_payment_paywall] = lambda: None
    mocker.patch(
        "backend.api.features.library.routes.presets.update_triggered_preset",
        new_callable=AsyncMock,
        side_effect=WebhookRegistrationError(
            "Failed to register webhook: repository not found"
        ),
    )

    response = client.patch("/presets/p-1", json={})

    assert (response.status_code, response.json()["detail"]) == (
        400,
        "Could not update the trigger: "
        "Failed to register webhook: repository not found",
    )


@pytest.mark.parametrize(
    "page,page_size,refused",
    [
        (MAX_PAGE, MAX_PRESETS_PER_PAGE, False),
        (MAX_PAGE + 1, 10, True),
        (1, MAX_PRESETS_PER_PAGE + 1, True),
    ],
)
def test_list_presets_refuses_a_page_past_its_bounds_before_the_query(
    page: int, page_size: int, refused: bool, mocker: pytest_mock.MockFixture
) -> None:
    list_presets = mocker.patch(
        "backend.api.features.library.routes.presets.db.list_presets",
        new_callable=AsyncMock,
        return_value=library_model.LibraryAgentPresetResponse(
            presets=[],
            pagination=Pagination(
                total_items=0, total_pages=0, current_page=page, page_size=page_size
            ),
        ),
    )

    response = client.get(
        "/presets",
        params={"graph_id": "graph-1", "page": page, "page_size": page_size},
    )

    assert response.status_code == (422 if refused else 200)
    assert list_presets.await_count == (0 if refused else 1)
    if not refused:
        assert list_presets.await_args.kwargs["page"] == page
        assert list_presets.await_args.kwargs["page_size"] == page_size


@pytest.fixture(autouse=True)
def setup_app_auth(mock_jwt_user, monkeypatch):
    """Setup auth overrides for all tests in this module"""
    from autogpt_libs.auth.dependencies import get_request_context
    from autogpt_libs.auth.jwt_utils import get_jwt_payload

    app.dependency_overrides[get_jwt_payload] = mock_jwt_user["get_jwt_payload"]
    app.dependency_overrides[get_request_context] = mock_jwt_user["get_request_context"]

    @asynccontextmanager
    async def allow(*_args, **_kwargs):
        yield True

    monkeypatch.setattr(
        "backend.api.features.library.routes.live.live_resource_permission_barrier",
        allow,
    )
    monkeypatch.setattr(
        "backend.api.live_auth.live_resource_permission_barrier",
        allow,
    )
    yield
    app.dependency_overrides.clear()


@pytest.mark.asyncio
async def test_get_library_agents_success(
    mocker: pytest_mock.MockFixture,
    snapshot: Snapshot,
    test_user_id: str,
) -> None:
    mocked_value = library_model.LibraryAgentResponse(
        agents=[
            library_model.LibraryAgent(
                id="test-agent-1",
                graph_id="test-agent-1",
                graph_version=1,
                name="Test Agent 1",
                description="Test Description 1",
                image_url=None,
                creator_name="Test Creator",
                creator_image_url="",
                input_schema={"type": "object", "properties": {}},
                output_schema={"type": "object", "properties": {}},
                credentials_input_schema={"type": "object", "properties": {}},
                has_external_trigger=False,
                has_human_in_the_loop=False,
                status=library_model.LibraryAgentStatus.COMPLETED,
                recommended_schedule_cron=None,
                new_output=False,
                can_access_graph=True,
                is_latest_version=True,
                is_favorite=False,
                organization_id="test-org",
                team_id="test-team",
                created_at=datetime.datetime(2023, 1, 1, 0, 0, 0),
                updated_at=datetime.datetime(2023, 1, 1, 0, 0, 0),
            ),
            library_model.LibraryAgent(
                id="test-agent-2",
                graph_id="test-agent-2",
                graph_version=1,
                name="Test Agent 2",
                description="Test Description 2",
                image_url=None,
                creator_name="Test Creator",
                creator_image_url="",
                input_schema={"type": "object", "properties": {}},
                output_schema={"type": "object", "properties": {}},
                credentials_input_schema={"type": "object", "properties": {}},
                has_external_trigger=False,
                has_human_in_the_loop=False,
                status=library_model.LibraryAgentStatus.COMPLETED,
                recommended_schedule_cron=None,
                new_output=False,
                can_access_graph=False,
                is_latest_version=True,
                is_favorite=False,
                created_at=datetime.datetime(2023, 1, 1, 0, 0, 0),
                updated_at=datetime.datetime(2023, 1, 1, 0, 0, 0),
            ),
        ],
        pagination=Pagination(
            total_items=2, total_pages=1, current_page=1, page_size=50
        ),
    )
    mock_db_call = mocker.patch("backend.api.features.library.db.list_library_agents")
    mock_db_call.return_value = mocked_value

    response = client.get("/agents?search_term=test")
    assert response.status_code == 200

    data = library_model.LibraryAgentResponse.model_validate(response.json())
    assert len(data.agents) == 2
    assert data.agents[0].graph_id == "test-agent-1"
    assert data.agents[0].can_access_graph is True
    # Team tenancy surfaced for list badges/filters (SECRT-2488).
    assert data.agents[0].team_id == "test-team"
    assert data.agents[0].organization_id == "test-org"
    assert data.agents[1].graph_id == "test-agent-2"
    assert data.agents[1].can_access_graph is False

    snapshot.snapshot_dir = "snapshots"
    snapshot.assert_match(json.dumps(response.json(), indent=2), "lib_agts_search")

    mock_db_call.assert_called_once_with(
        user_id=test_user_id,
        search_term="test",
        sort_by=library_model.LibraryAgentSort.UPDATED_AT,
        page=1,
        page_size=15,
        folder_id=None,
        include_root_only=False,
        is_hidden=None,
        organization_id="test-org",
        team_id_restriction="test-team",
        exact_place=False,
    )


@pytest.mark.asyncio
async def test_get_favorite_library_agents_success(
    mocker: pytest_mock.MockFixture,
    test_user_id: str,
) -> None:
    mocked_value = library_model.LibraryAgentResponse(
        agents=[
            library_model.LibraryAgent(
                id="test-agent-1",
                graph_id="test-agent-1",
                graph_version=1,
                name="Favorite Agent 1",
                description="Test Favorite Description 1",
                image_url=None,
                creator_name="Test Creator",
                creator_image_url="",
                input_schema={"type": "object", "properties": {}},
                output_schema={"type": "object", "properties": {}},
                credentials_input_schema={"type": "object", "properties": {}},
                has_external_trigger=False,
                has_human_in_the_loop=False,
                status=library_model.LibraryAgentStatus.COMPLETED,
                recommended_schedule_cron=None,
                new_output=False,
                can_access_graph=True,
                is_latest_version=True,
                is_favorite=True,
                created_at=datetime.datetime(2023, 1, 1, 0, 0, 0),
                updated_at=datetime.datetime(2023, 1, 1, 0, 0, 0),
            ),
        ],
        pagination=Pagination(
            total_items=1, total_pages=1, current_page=1, page_size=15
        ),
    )
    mock_db_call = mocker.patch(
        "backend.api.features.library.db.list_favorite_library_agents"
    )
    mock_db_call.return_value = mocked_value

    response = client.get("/agents/favorites")
    assert response.status_code == 200

    data = library_model.LibraryAgentResponse.model_validate(response.json())
    assert len(data.agents) == 1
    assert data.agents[0].is_favorite is True
    assert data.agents[0].name == "Favorite Agent 1"

    mock_db_call.assert_called_once_with(
        user_id=test_user_id,
        search_term=None,
        page=1,
        page_size=15,
        organization_id="test-org",
        team_id_restriction="test-team",
    )


def test_get_favorite_library_agents_passes_search_term(
    mocker: pytest_mock.MockFixture,
    test_user_id: str,
) -> None:
    mock_db_call = mocker.patch(
        "backend.api.features.library.db.list_favorite_library_agents"
    )
    mock_db_call.return_value = library_model.LibraryAgentResponse(
        agents=[],
        pagination=Pagination(
            total_items=0, total_pages=0, current_page=2, page_size=10
        ),
    )

    response = client.get(
        "/agents/favorites", params={"search_term": "foo", "page": 2, "page_size": 10}
    )
    assert response.status_code == 200

    mock_db_call.assert_called_once_with(
        user_id=test_user_id,
        search_term="foo",
        page=2,
        page_size=10,
        organization_id="test-org",
        team_id_restriction="test-team",
    )


def test_add_agent_to_library_success(
    mocker: pytest_mock.MockFixture, test_user_id: str
):
    mock_library_agent = library_model.LibraryAgent(
        id="test-library-agent-id",
        graph_id="test-agent-1",
        graph_version=1,
        name="Test Agent 1",
        description="Test Description 1",
        image_url=None,
        creator_name="Test Creator",
        creator_image_url="",
        input_schema={"type": "object", "properties": {}},
        output_schema={"type": "object", "properties": {}},
        credentials_input_schema={"type": "object", "properties": {}},
        has_external_trigger=False,
        has_human_in_the_loop=False,
        status=library_model.LibraryAgentStatus.COMPLETED,
        new_output=False,
        can_access_graph=True,
        is_latest_version=True,
        is_favorite=False,
        created_at=FIXED_NOW,
        updated_at=FIXED_NOW,
    )

    mock_db_call = mocker.patch(
        "backend.api.features.library.db.add_store_agent_to_library"
    )
    mock_db_call.return_value = mock_library_agent
    mock_complete_onboarding = mocker.patch(
        "backend.api.features.library.routes.agents.complete_onboarding_step",
        new_callable=AsyncMock,
    )

    response = client.post(
        "/agents", json={"store_listing_version_id": "test-version-id"}
    )
    assert response.status_code == 201

    # Verify the response contains the library agent data
    data = library_model.LibraryAgent.model_validate(response.json())
    assert data.id == "test-library-agent-id"
    assert data.graph_id == "test-agent-1"

    mock_db_call.assert_called_once_with(
        store_listing_version_id="test-version-id",
        user_id=test_user_id,
        organization_id="test-org",
        team_id="test-team",
    )
    mock_complete_onboarding.assert_awaited_once_with(
        test_user_id, OnboardingStep.MARKETPLACE_ADD_AGENT
    )


@pytest.mark.asyncio
async def test_list_trigger_agents_route(
    mocker: pytest_mock.MockFixture, test_user_id: str
) -> None:
    """GET /agents/{id}/triggers delegates to db.list_trigger_agents
    and returns the serialized LibraryAgent list."""
    trigger_agent = library_model.LibraryAgent(
        id="trigger-1",
        graph_id="trigger-graph",
        graph_version=1,
        name="Email Watcher",
        description="Watches the inbox",
        image_url=None,
        creator_name="",
        creator_image_url="",
        input_schema={"type": "object", "properties": {}},
        output_schema={"type": "object", "properties": {}},
        credentials_input_schema={"type": "object", "properties": {}},
        has_external_trigger=False,
        has_human_in_the_loop=False,
        status=library_model.LibraryAgentStatus.COMPLETED,
        new_output=False,
        can_access_graph=True,
        is_latest_version=True,
        is_favorite=False,
        is_hidden=True,
        created_at=FIXED_NOW,
        updated_at=FIXED_NOW,
    )
    mock_db_call = mocker.patch("backend.api.features.library.db.list_trigger_agents")
    mock_db_call.return_value = [trigger_agent]

    response = client.get("/agents/parent-id/triggers")
    assert response.status_code == 200

    data = [library_model.LibraryAgent.model_validate(a) for a in response.json()]
    assert len(data) == 1
    assert data[0].id == "trigger-1"
    assert data[0].is_hidden is True

    mock_db_call.assert_called_once_with(
        user_id=test_user_id,
        library_agent_id="parent-id",
        organization_id="test-org",
        team_id="test-team",
        enforce_scope=True,
    )


# ---------------------------------------------------------------------------
# Fork + folder create honor the caller's active team context (SECRT-2488)
#
# mock_jwt_user's ctx has org_id="test-org", team_id="test-team". Both create
# paths must thread that tenancy to the db layer so an explicit X-Team-Id
# lands the fork / new folder in that team instead of the default team.
# ---------------------------------------------------------------------------
def _library_agent(agent_id: str = "forked-1") -> library_model.LibraryAgent:
    return library_model.LibraryAgent(
        id=agent_id,
        graph_id="g-forked",
        graph_version=1,
        name="Forked Agent",
        description="A fork",
        image_url=None,
        creator_name="",
        creator_image_url="",
        input_schema={"type": "object", "properties": {}},
        output_schema={"type": "object", "properties": {}},
        credentials_input_schema={"type": "object", "properties": {}},
        has_external_trigger=False,
        has_human_in_the_loop=False,
        status=library_model.LibraryAgentStatus.COMPLETED,
        new_output=False,
        can_access_graph=True,
        is_latest_version=True,
        is_favorite=False,
        created_at=FIXED_NOW,
        updated_at=FIXED_NOW,
    )


@pytest.mark.asyncio
async def test_fork_library_agent_threads_ctx_tenancy(
    mocker: pytest_mock.MockFixture,
) -> None:
    """Forking passes the caller's active org/team (X-Team-Id) to the db."""
    fork_mock = mocker.patch(
        "backend.api.features.library.db.fork_library_agent",
        new=AsyncMock(return_value=_library_agent()),
    )

    response = client.post("/agents/lib-agent-1/fork")

    assert response.status_code == 200
    assert fork_mock.await_args.kwargs["organization_id"] == "test-org"
    assert fork_mock.await_args.kwargs["team_id"] == "test-team"


@pytest.mark.asyncio
async def test_create_folder_threads_ctx_tenancy(
    mocker: pytest_mock.MockFixture, test_user_id: str
) -> None:
    """Creating a folder passes the caller's active org/team to the db, and
    the response surfaces the team_id field for badges."""
    folder = library_model.LibraryFolder(
        id="folder-1",
        user_id=test_user_id,
        name="My Folder",
        created_at=FIXED_NOW,
        updated_at=FIXED_NOW,
        organization_id="test-org",
        team_id="test-team",
    )
    create_mock = mocker.patch(
        "backend.api.features.library.db.create_folder",
        new=AsyncMock(return_value=folder),
    )

    response = client.post("/folders", json={"name": "My Folder"})

    assert response.status_code == 201
    assert create_mock.await_args.kwargs["organization_id"] == "test-org"
    assert create_mock.await_args.kwargs["team_id"] == "test-team"
    assert response.json()["team_id"] == "test-team"


def test_bulk_move_agents_unknown_id_returns_404(
    mocker: pytest_mock.MockFixture,
) -> None:
    library_agents = mocker.MagicMock()
    library_agents.find_many = AsyncMock(return_value=[])
    library_agents.update_many = AsyncMock()
    mocker.patch("prisma.models.LibraryAgent.prisma", return_value=library_agents)

    response = client.post(
        "/folders/agents/bulk-move",
        json={"agent_ids": ["unknown-agent-id"], "folder_id": None},
    )

    assert response.status_code == 404
    assert "unknown-agent-id" in response.json()["detail"]
    library_agents.update_many.assert_not_called()


@pytest.mark.parametrize(
    "path, body, db_call",
    [
        ("/folders/folder-1/move", {"target_parent_id": ""}, "move_folder"),
        (
            "/folders/agents/bulk-move",
            {"agent_ids": ["agent-1"], "folder_id": ""},
            "bulk_move_agents_to_folder",
        ),
    ],
    ids=["move folder", "bulk move workflows"],
)
def test_an_empty_target_folder_is_a_422(
    mocker: pytest_mock.MockFixture, path: str, body: dict, db_call: str
) -> None:
    """Only null moves to the root; "" names no folder."""
    move = mocker.patch(f"backend.api.features.library.db.{db_call}", new=AsyncMock())

    response = client.post(path, json=body)

    assert response.status_code == 422
    move.assert_not_called()


def _team_preset(**overrides) -> library_model.LibraryAgentPreset:
    now = datetime.datetime.now(tz=datetime.UTC)
    return library_model.LibraryAgentPreset.model_validate(
        {
            "id": "p-1",
            "user_id": "test-user-id",
            "graph_id": "graph-1",
            "graph_version": 1,
            "name": "Preset",
            "description": "",
            "inputs": {},
            "credentials": {},
            "created_at": now,
            "updated_at": now,
            "webhook_id": None,
            "webhook": None,
            "organization_id": "org-1",
            "team_id": "team-1",
            **overrides,
        }
    )


@pytest.mark.parametrize("body", [{}, {"step_credential_fields": ["llm"]}])
def test_executing_a_preset_checks_the_role_where_the_preset_lives(
    mocker: pytest_mock.MockFixture, test_user_id: str, body: dict
) -> None:
    """The run lands in the preset's own org and team, so the role there must
    allow it."""
    app.dependency_overrides[enforce_payment_paywall] = lambda: None
    app.dependency_overrides[get_request_context] = lambda: RequestContext(
        user_id=test_user_id,
        org_id="org-1",
        team_id="team-1",
        is_org_owner=False,
        is_org_admin=False,
        is_org_billing_manager=False,
        is_team_admin=False,
        is_team_billing_manager=False,
        seat_status="ACTIVE",
    )
    mocker.patch(
        "backend.api.features.library.routes.presets.db.get_preset",
        new_callable=AsyncMock,
        return_value=_team_preset(
            credentials={
                "llm": {"id": "saved", "provider": "openai", "type": "api_key"}
            }
        ),
    )
    role_check = mocker.patch(
        "backend.api.features.library.routes.presets.require_role_where_resource_lives",
        new_callable=AsyncMock,
        side_effect=NotAuthorizedError(
            "Your role in this workspace doesn't allow this."
        ),
    )
    add = mocker.patch(
        "backend.api.features.library.routes.presets.add_graph_execution",
        new_callable=AsyncMock,
    )

    response = client.post("/presets/p-1/execute", json=body)

    assert response.status_code == 403
    role_check.assert_awaited_once_with(
        test_user_id,
        "org-1",
        "team-1",
        OrgAction.EXECUTE_RESOURCES,
        TeamAction.EXECUTE_AGENTS,
    )
    add.assert_not_awaited()


@pytest.mark.parametrize(
    "organization_id,team_id",
    [(None, None), ("org-1", "team-1")],
    ids=["untagged", "another-team"],
)
def test_a_preset_outside_the_requested_scope_is_not_found_and_not_run(
    mocker: pytest_mock.MockFixture, organization_id: str | None, team_id: str | None
) -> None:
    """A preset runs only in its own org and team: from a scope that doesn't
    hold it, untagged ones included, it is not found, and nothing runs in the
    request's scope instead."""
    app.dependency_overrides[enforce_payment_paywall] = lambda: None
    mocker.patch(
        "backend.api.features.library.routes.presets.db.get_preset",
        new_callable=AsyncMock,
        return_value=_team_preset(organization_id=organization_id, team_id=team_id),
    )
    role_check = mocker.patch(
        "backend.api.features.library.routes.presets.require_role_where_resource_lives",
        new_callable=AsyncMock,
    )
    add = mocker.patch(
        "backend.api.features.library.routes.presets.add_graph_execution",
        new_callable=AsyncMock,
    )

    response = client.post("/presets/p-1/execute", json={})

    assert response.status_code == 404, response.text
    role_check.assert_not_awaited()
    add.assert_not_awaited()


@pytest.mark.parametrize("body", [{}, {"step_credential_fields": ["llm"]}])
def test_executing_a_preset_in_the_request_scope_runs_with_its_stored_keys(
    mocker: pytest_mock.MockFixture,
    body: dict,
) -> None:
    """Naming step-bound fields doesn't drop the preset's own stored keys."""
    app.dependency_overrides[enforce_payment_paywall] = lambda: None
    preset = _team_preset(
        organization_id="test-org",
        team_id="test-team",
        credentials={
            "search": {"id": "saved", "provider": "firecrawl", "type": "api_key"}
        },
    )
    mocker.patch(
        "backend.api.features.library.routes.presets.db.get_preset",
        new_callable=AsyncMock,
        return_value=preset,
    )
    role_check = mocker.patch(
        "backend.api.features.library.routes.presets.require_role_where_resource_lives",
        new_callable=AsyncMock,
    )
    add = mocker.patch(
        "backend.api.features.library.routes.presets.add_graph_execution",
        new_callable=AsyncMock,
        return_value=GraphExecutionMeta.model_validate(
            {
                "id": "run-1",
                "user_id": "test-user-id",
                "graph_id": "graph-1",
                "graph_version": 1,
                "inputs": {},
                "credential_inputs": None,
                "nodes_input_masks": None,
                "preset_id": "p-1",
                "status": "QUEUED",
                "stats": None,
            }
        ),
    )

    response = client.post("/presets/p-1/execute", json=body)

    assert response.status_code == 200, response.text
    add.assert_awaited_once()
    assert add.await_args.kwargs["graph_credentials_inputs"] == preset.credentials
    assert role_check.await_args.args[1:3] == ("test-org", "test-team")
    assert add.await_args.kwargs["organization_id"] == "test-org"
    assert add.await_args.kwargs["team_id"] == "test-team"


def test_someone_who_only_views_a_team_runs_none_of_its_presets(
    mocker: pytest_mock.MockFixture,
) -> None:
    """A billing manager is a member like any other there (`resource_roles_db_test.py`)."""
    app.dependency_overrides[enforce_payment_paywall] = lambda: None
    app.dependency_overrides[get_request_context] = lambda: RequestContext(
        user_id="test-user-id",
        org_id="test-org",
        team_id="team-1",
        is_org_owner=False,
        is_org_admin=True,
        is_org_billing_manager=True,
        is_team_admin=False,
        is_team_billing_manager=True,
        seat_status="ACTIVE",
        team_view_only=True,
    )
    preset = mocker.patch(
        "backend.api.features.library.routes.presets.db.get_preset",
        new_callable=AsyncMock,
    )

    response = client.post("/presets/p-1/execute", json={})

    assert response.status_code == 403
    preset.assert_not_awaited()


@pytest.mark.parametrize("billing_role", [None, "org", "team"])
def test_a_fork_lands_in_the_organization_and_team_it_is_made_in(
    mocker: pytest_mock.MockFixture, billing_role: str | None
) -> None:
    """Forked from inside a team org, the copy is that team's, where it runs.
    A billing manager is a member like any other there
    (`resource_roles_db_test.py`), so their fork lands there too."""
    app.dependency_overrides[enforce_payment_paywall] = lambda: None
    app.dependency_overrides[get_request_context] = lambda: RequestContext(
        user_id="test-user-id",
        org_id="test-org",
        team_id="test-team",
        is_org_owner=False,
        is_org_admin=False,
        is_org_billing_manager=billing_role == "org",
        is_team_admin=False,
        is_team_billing_manager=billing_role == "team",
        seat_status="ACTIVE",
    )
    fork = mocker.patch(
        "backend.api.features.library.routes.agents.library_db.fork_library_agent",
        new_callable=AsyncMock,
        return_value=library_model.LibraryAgent(
            id="la-copy",
            graph_id="graph-copy",
            graph_version=1,
            name="Copy",
            description="",
            image_url=None,
            creator_name="",
            creator_image_url="",
            input_schema={"type": "object", "properties": {}},
            output_schema={"type": "object", "properties": {}},
            credentials_input_schema={"type": "object", "properties": {}},
            has_external_trigger=False,
            has_human_in_the_loop=False,
            status=library_model.LibraryAgentStatus.COMPLETED,
            recommended_schedule_cron=None,
            new_output=False,
            can_access_graph=True,
            is_latest_version=True,
            is_favorite=False,
            created_at=FIXED_NOW,
            updated_at=FIXED_NOW,
        ),
    )

    response = client.post("/agents/la-1/fork")

    assert response.status_code == 200, response.text
    kwargs = fork.await_args.kwargs
    assert (kwargs["organization_id"], kwargs["team_id"]) == ("test-org", "test-team")


def test_create_preset_for_a_workflow_of_no_expert_reads_no_grants(
    mocker: pytest_mock.MockFixture,
) -> None:
    """Grants bind an expert's workflows only: any other preset is saved on
    the user's key as before."""
    mocker.patch(
        "backend.api.features.library.routes.presets.experts_db.resolve_expert_for_graph",
        new_callable=AsyncMock,
        return_value=None,
    )
    grants = mocker.patch(
        "backend.executor.utils.get_experts_db",
        return_value=mocker.MagicMock(
            expert_allowed_credential_ids=AsyncMock(return_value=[])
        ),
    )
    key = {"id": "cred-own", "provider": "notion", "type": "api_key"}
    create = mocker.patch(
        "backend.api.features.library.routes.presets.db.create_preset",
        new_callable=AsyncMock,
        return_value=library_model.LibraryAgentPreset.model_validate(
            {
                "id": "preset-1",
                "user_id": "test-user-id",
                "graph_id": "graph-1",
                "graph_version": 1,
                "inputs": {},
                "credentials": {"notion_credentials": key},
                "name": "Preset",
                "description": "",
                "created_at": FIXED_NOW,
                "updated_at": FIXED_NOW,
                "webhook": None,
            }
        ),
    )

    response = client.post(
        "/presets",
        json={
            "graph_id": "graph-1",
            "graph_version": 1,
            "inputs": {},
            "credentials": {"notion_credentials": key},
            "name": "Preset",
            "description": "",
            "is_active": True,
        },
    )

    assert response.status_code == 200, response.text
    grants.assert_not_called()
    assert create.await_args.kwargs["expert_id"] is None
