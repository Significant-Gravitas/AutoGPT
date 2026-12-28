"""Tests for the experts API routes.

Pattern mirrors backend/api/features/library/routes_test.py: a local FastAPI
app, the global `mock_jwt_user` auth override fixture, and `experts_db` mocked
with AsyncMock at the route module's import site.
"""

import json
from datetime import UTC, date, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock

import fastapi
import fastapi.testclient
import prisma.models
import pytest
import pytest_mock
from autogpt_libs.auth.dependencies import get_optional_user_id, get_request_context
from autogpt_libs.auth.jwt_utils import get_jwt_payload
from pytest_snapshot.plugin import Snapshot

from backend.api.features.experts import experts_db
from backend.api.features.experts import reset as expert_reset_module
from backend.api.features.experts.errors import ExpertScheduleCleanupError
from backend.api.features.experts.models import (
    PROTECTED_SOUL_RULES,
    WEEKLY_BUDGET_MAX_CREDITS,
    Expert,
    ExpertActivity,
    ExpertActivityDay,
    ExpertDayOneItem,
    ExpertIdentity,
    ExpertPod,
    ExpertRun,
    ExpertSetupItem,
    ExpertSoulUpdate,
    ExpertWorkflowRef,
    HireResult,
    RaiseAttachment,
    RaiseAttachmentFailure,
    RaiseResult,
)
from backend.api.features.experts.reset import ExpertResetResult
from backend.api.features.experts.routes import public_router, router
from backend.api.features.store.skill_model import MarketplaceSkill
from backend.api.rest_api import app as rest_app
from backend.copilot.tools.skills import SkillWriteLockError
from backend.util.exceptions import ConflictError, NotFoundError
from backend.util.sandbox_limits import SandboxLimitError

app = fastapi.FastAPI()
app.include_router(public_router)
app.include_router(router)
# The real app's mapping, so dropping it from rest_api.py fails here too.
app.add_exception_handler(ConflictError, rest_app.exception_handlers[ConflictError])

client = fastapi.testclient.TestClient(app)

# The organization of mock_jwt_user's request context, which the routes pass on.
REQUEST_ORG = "test-org"


@pytest.fixture(autouse=True)
def setup_app_auth(mock_jwt_user):
    """Setup auth overrides for all tests in this module"""
    app.dependency_overrides[get_jwt_payload] = mock_jwt_user["get_jwt_payload"]
    app.dependency_overrides[get_request_context] = mock_jwt_user["get_request_context"]
    yield
    app.dependency_overrides.clear()


@pytest.fixture(autouse=True)
def experts_in_the_requests_org(
    mocker: pytest_mock.MockerFixture, mock_jwt_user
) -> AsyncMock:
    """Every expert route first checks, reading the database, that the expert
    is the caller's in the request's organization; each one asked about here
    is. Patched apart from the route's own ``experts_db`` reads."""
    org_id = mock_jwt_user["get_request_context"]().org_id

    async def in_the_requests_org(user_id: str, expert_id: str, **_kwargs):
        return _make_expert(id=expert_id, organization_id=org_id)

    lookup = AsyncMock(side_effect=in_the_requests_org)
    mocker.patch(
        "backend.api.features.experts.tenancy.experts_db",
        return_value=SimpleNamespace(get_expert=lookup),
    )
    return lookup


def test_an_expert_in_another_organization_is_not_found(
    mocker: pytest_mock.MockerFixture, experts_in_the_requests_org: AsyncMock
) -> None:
    experts_in_the_requests_org.side_effect = None
    experts_in_the_requests_org.return_value = _make_expert(
        organization_id="another-org"
    )
    route_read = mocker.patch(
        "backend.api.features.experts.routes.experts_db.get_expert",
        new_callable=AsyncMock,
        return_value=_make_expert(),
    )

    response = client.get("/experts/expert-1")

    assert response.status_code == 404
    route_read.assert_not_awaited()


def _make_expert(**overrides) -> Expert:
    values = {
        "id": "expert-1",
        "name": "Maria",
        "avatar_url": None,
        "role": "Marketing Specialist",
        "tagline": "Grows your audience",
        "bio": None,
        "skills": [],
        "identity": "You are Maria, a pragmatic marketing specialist.",
        "voice_preferences": "Direct and concise.",
        "boundaries": "Ask before external actions.",
        "protected_soul_rules": list(PROTECTED_SOUL_RULES),
        "is_template": False,
        "source_template_id": "template-1",
        "is_archived": False,
        "workflows": [],
    }
    values.update(overrides)
    return Expert(**values)


def _make_workflow_ref(**overrides) -> ExpertWorkflowRef:
    values = {
        "id": "workflow-ref-1",
        "store_listing_version_id": "listing-version-1",
        "library_agent_id": "library-agent-1",
        "graph_id": "graph-1",
        "name": "SEO Blog Writer",
        "description": "Writes SEO-optimized blog posts",
    }
    values.update(overrides)
    return ExpertWorkflowRef(**values)


def _make_raised_expert(
    *,
    name: str,
    role: str = "",
    voice_preferences: str = "",
    workflows: list[ExpertWorkflowRef] | None = None,
    **overrides,
) -> Expert:
    return _make_expert(
        name=name,
        role=role,
        tagline=None,
        identity=experts_db.raised_identity(name),
        voice_preferences=voice_preferences,
        boundaries="",
        source_template_id=None,
        workflows=workflows or [],
        **overrides,
    )


@pytest.mark.parametrize(
    "workflow_id, expected",
    [
        ("installed", 204),
        ("uninstalled", 404),
        ("installed", 404),  # The schedule changed since the owner saw it.
        ("installed", 409),  # The hire paused during the resume.
        ("installed", 409),  # A removal holds the expert's lease: retry.
    ],
)
def test_resume_one_expert_schedule(
    mocker: pytest_mock.MockerFixture,
    test_user_id: str,
    workflow_id: str,
    expected: int,
):
    expert = _make_expert(workflows=[_make_workflow_ref(schedule_id="morning")])
    installed = expert.workflows[0].id
    get_expert = mocker.patch.object(experts_db, "get_expert", return_value=expert)
    scheduler = AsyncMock()
    if expected == 409:
        scheduler.resume_expert_schedule.side_effect = ConflictError(
            "Could not lock this workflow. Please retry."
        )
    elif expected == 404 and workflow_id == "installed":
        scheduler.resume_expert_schedule.side_effect = NotFoundError("changed")
    mocker.patch(
        "backend.api.features.experts.scheduling.get_scheduler_client",
        return_value=scheduler,
    )

    response = client.post(
        "/experts/expert-1/schedules/morning/resume",
        json={
            "workflow_id": installed if workflow_id == "installed" else "gone",
            "fingerprint": "as-shown",
        },
    )

    assert response.status_code == expected
    get_expert.assert_awaited_once_with(test_user_id, "expert-1")
    if workflow_id == "uninstalled":
        scheduler.resume_expert_schedule.assert_not_awaited()
        return
    scheduler.pause_schedule.assert_not_awaited()
    # The scheduler reads its own job; the request carries only the
    # schedule in the URL, and the workflow and fingerprint the owner was
    # shown.
    scheduler.resume_expert_schedule.assert_awaited_once_with(
        user_id=test_user_id,
        expert_id="expert-1",
        workflow_id=installed,
        schedule_id="morning",
        fingerprint="as-shown",
    )


def test_resume_one_schedule_refuses_a_body_without_a_fingerprint(
    mocker: pytest_mock.MockerFixture,
):
    """The request must carry a fingerprint: a schedule's configuration in
    its place is refused. Extra fields next to a fingerprint are ignored, as
    the scheduler only reads the fingerprint."""
    mocker.patch.object(experts_db, "get_expert", return_value=_make_expert())
    scheduler = mocker.patch(
        "backend.api.features.experts.scheduling.get_scheduler_client"
    )

    response = client.post(
        "/experts/expert-1/schedules/morning/resume",
        json={
            "workflow_id": "workflow-1",
            "id": "morning",
            "cron": "0 9 * * *",
            "input_data": {},
        },
    )

    assert response.status_code == 422
    scheduler.assert_not_called()


@pytest.mark.parametrize("missing", [True, False])
def test_resume_one_schedule_requires_an_active_expert(
    mocker: pytest_mock.MockerFixture, missing: bool
):
    expert = None if missing else _make_expert(schedules_paused_at=datetime.now(UTC))
    mocker.patch.object(experts_db, "get_expert", return_value=expert)
    scheduler = mocker.patch(
        "backend.api.features.experts.scheduling.get_scheduler_client"
    )

    response = client.post(
        "/experts/expert-1/schedules/morning/resume",
        json={"workflow_id": "workflow-1", "fingerprint": "as-shown"},
    )

    assert response.status_code == (404 if missing else 409)
    scheduler.assert_not_called()


# ─── List templates ────────────────────────────────────────────────────


def test_list_expert_templates(
    mocker: pytest_mock.MockerFixture,
    configured_snapshot: Snapshot,
) -> None:
    template = _make_expert(
        id="template-1",
        is_template=True,
        source_template_id=None,
        day_one=[
            ExpertDayOneItem(
                title="Social listening on your brand",
                description="Tracks mentions across X, LinkedIn, Reddit, and news.",
                timing="first scan · 1 hr",
            )
        ],
        workflows=[
            _make_workflow_ref(library_agent_id=None, graph_id=None),
        ],
    )
    mock_list = mocker.patch(
        "backend.api.features.experts.routes.experts_db.list_templates",
        new_callable=AsyncMock,
        return_value=[template],
    )
    mocker.patch.object(
        prisma.models.ExpertSkillListing,
        "prisma",
        return_value=SimpleNamespace(find_many=AsyncMock(return_value=[])),
    )

    response = client.get("/experts/templates")

    assert response.status_code == 200
    data = response.json()
    assert len(data) == 1
    assert data[0]["id"] == "template-1"
    assert data[0]["is_template"] is True
    mock_list.assert_awaited_once_with(search_query=None, category=None, user_id=None)

    configured_snapshot.assert_match(
        json.dumps(data, indent=2, sort_keys=True), "expert_templates_list"
    )


@pytest.mark.parametrize("user_id", [None, "user-1"])
def test_list_expert_templates_forwards_search_and_category(
    mocker: pytest_mock.MockerFixture, user_id: str | None
) -> None:
    """The chip and the search box only work if both reach the db layer."""
    app.dependency_overrides[get_optional_user_id] = lambda: user_id
    mock_list = mocker.patch(
        "backend.api.features.experts.routes.experts_db.list_templates",
        new_callable=AsyncMock,
        return_value=[],
    )

    mocker.patch.object(
        prisma.models.ExpertSkillListing,
        "prisma",
        return_value=SimpleNamespace(find_many=AsyncMock(return_value=[])),
    )

    response = client.get(
        "/experts/templates", params={"search_query": "Maria", "category": "marketing"}
    )

    assert response.status_code == 200
    mock_list.assert_awaited_once_with(
        search_query="Maria", category="marketing", user_id=user_id
    )


@pytest.mark.parametrize("user_id", [None, "user-1"])
def test_list_expert_templates_links_live_hub_skills(
    mocker: pytest_mock.MockerFixture, user_id: str | None
) -> None:
    app.dependency_overrides[get_optional_user_id] = lambda: user_id
    rows_query = _mock_templates_with_hub_skill(mocker)

    response = client.get("/experts/templates")

    assert response.status_code == 200
    assert response.json()[0]["bundled_skills"] == [
        {
            "id": "listing-1",
            "slug": "brand-voice-guide",
            "title": "Brand voice guide",
            "description": "Keeps every draft on-brand.",
        }
    ]
    rows_query.assert_awaited_once()


def _mock_templates_with_hub_skill(mocker: pytest_mock.MockerFixture) -> AsyncMock:
    template = _make_expert(
        id="template-1",
        is_template=True,
        source_template_id=None,
    )
    mocker.patch(
        "backend.api.features.experts.routes.experts_db.list_templates",
        new_callable=AsyncMock,
        return_value=[template],
    )
    rows_query = AsyncMock(
        return_value=[
            SimpleNamespace(expertId="template-1", skillListingId="listing-1")
        ]
    )
    mocker.patch.object(
        prisma.models.ExpertSkillListing,
        "prisma",
        return_value=SimpleNamespace(find_many=rows_query),
    )
    mocker.patch(
        "backend.api.features.experts.experts_db.skill_db.get_live_skills",
        new_callable=AsyncMock,
        return_value={
            "listing-1": MarketplaceSkill(
                slug="brand-voice-guide",
                name="brand-voice-guide",
                title="Brand voice guide",
                description="Keeps every draft on-brand.",
                categories=[],
                required_providers=[],
                install_count=0,
            )
        },
    )
    return rows_query


# ─── Hire ──────────────────────────────────────────────────────────────


@pytest.fixture(autouse=True)
def mock_kickoff(mocker: pytest_mock.MockerFixture) -> AsyncMock:
    return mocker.patch(
        "backend.api.features.experts.routes.start_expert_kickoff",
        new_callable=AsyncMock,
    )


@pytest.mark.parametrize("surface", [None, "copilot"])
def test_hire_with_no_page_to_follow_sends_the_kickoff(
    mocker: pytest_mock.MockerFixture,
    mock_kickoff: AsyncMock,
    test_user_id: str,
    surface: str | None,
) -> None:
    mocker.patch(
        "backend.api.features.experts.routes.experts_db.hire_expert",
        new_callable=AsyncMock,
        return_value=HireResult(expert=_make_expert()),
    )

    response = client.post(
        "/experts", json={"template_id": "template-1", "surface": surface}
    )

    assert response.status_code == 200
    mock_kickoff.assert_awaited_once_with(
        test_user_id, "expert-1", organization_id="test-org", team_id="test-team"
    )


@pytest.mark.parametrize("surface", ["expert_page", "onboarding"])
def test_hire_from_a_page_leaves_the_kickoff_to_it(
    mocker: pytest_mock.MockerFixture,
    mock_kickoff: AsyncMock,
    surface: str,
) -> None:
    mocker.patch(
        "backend.api.features.experts.routes.experts_db.hire_expert",
        new_callable=AsyncMock,
        return_value=HireResult(expert=_make_expert()),
    )

    response = client.post(
        "/experts", json={"template_id": "template-1", "surface": surface}
    )

    assert response.status_code == 200
    mock_kickoff.assert_not_awaited()


def test_failed_hire_sends_no_kickoff(
    mocker: pytest_mock.MockerFixture,
    mock_kickoff: AsyncMock,
) -> None:
    mocker.patch(
        "backend.api.features.experts.routes.experts_db.hire_expert",
        new_callable=AsyncMock,
        side_effect=experts_db.ExpertLimitExceededError(20),
    )

    response = client.post("/experts", json={"template_id": "template-1"})

    assert response.status_code == 409
    mock_kickoff.assert_not_awaited()


def test_hire_expert_returns_expert(
    mocker: pytest_mock.MockerFixture,
    test_user_id: str,
) -> None:
    hired = _make_expert()
    mock_hire = mocker.patch(
        "backend.api.features.experts.routes.experts_db.hire_expert",
        new_callable=AsyncMock,
        return_value=HireResult(expert=hired),
    )

    response = client.post("/experts", json={"template_id": "template-1"})

    assert response.status_code == 200
    data = response.json()
    assert data["expert"]["id"] == "expert-1"
    mock_hire.assert_awaited_once_with(
        test_user_id, "template-1", None, None, organization_id=REQUEST_ORG
    )


def test_hire_expert_passes_the_hiring_surface_through(
    mocker: pytest_mock.MockerFixture,
    test_user_id: str,
) -> None:
    mock_hire = mocker.patch(
        "backend.api.features.experts.routes.experts_db.hire_expert",
        new_callable=AsyncMock,
        return_value=HireResult(expert=_make_expert()),
    )

    response = client.post(
        "/experts", json={"template_id": "template-1", "surface": "onboarding"}
    )

    assert response.status_code == 200
    mock_hire.assert_awaited_once_with(
        test_user_id,
        "template-1",
        None,
        "onboarding",
        organization_id=REQUEST_ORG,
    )


def test_hire_expert_rejects_an_unknown_surface(
    mocker: pytest_mock.MockerFixture,
) -> None:
    mock_hire = mocker.patch(
        "backend.api.features.experts.routes.experts_db.hire_expert",
        new_callable=AsyncMock,
    )

    response = client.post(
        "/experts", json={"template_id": "template-1", "surface": "somewhere"}
    )

    assert response.status_code == 422
    mock_hire.assert_not_awaited()


def test_hire_expert_twice_returns_same_expert_id(
    mocker: pytest_mock.MockerFixture,
) -> None:
    hired = _make_expert()
    mocker.patch(
        "backend.api.features.experts.routes.experts_db.hire_expert",
        new_callable=AsyncMock,
        return_value=HireResult(expert=hired),
    )

    first = client.post("/experts", json={"template_id": "template-1"})
    second = client.post("/experts", json={"template_id": "template-1"})

    assert first.status_code == 200
    assert second.status_code == 200
    assert first.json()["expert"]["id"] == second.json()["expert"]["id"]


def test_hire_expert_unknown_template_returns_404(
    mocker: pytest_mock.MockerFixture,
) -> None:
    mocker.patch(
        "backend.api.features.experts.routes.experts_db.hire_expert",
        new_callable=AsyncMock,
        side_effect=experts_db.ExpertTemplateNotFoundError("nope"),
    )

    response = client.post("/experts", json={"template_id": "nope"})

    assert response.status_code == 404


def test_hire_expert_at_cap_returns_409(
    mocker: pytest_mock.MockerFixture,
    configured_snapshot: Snapshot,
) -> None:
    mocker.patch(
        "backend.api.features.experts.routes.experts_db.hire_expert",
        new_callable=AsyncMock,
        side_effect=experts_db.ExpertLimitExceededError(20),
    )

    response = client.post("/experts", json={"template_id": "template-1"})

    assert response.status_code == 409
    assert response.json()["detail"] == {
        "code": "active_expert_limit",
        "limit": 20,
    }
    configured_snapshot.assert_match(
        json.dumps(response.json(), indent=2, sort_keys=True),
        "expert_hire_active_cap",
    )


# ─── Raise ─────────────────────────────────────────────────────────────


def test_create_raised_expert_returns_expert(
    mocker: pytest_mock.MockerFixture,
    test_user_id: str,
    configured_snapshot: Snapshot,
) -> None:
    raised = _make_raised_expert(id="raised-1", name="Otto")
    mock_create = mocker.patch(
        "backend.api.features.experts.routes.experts_db.create_raised_expert",
        new_callable=AsyncMock,
        return_value=RaiseResult(
            expert=raised,
            failed_attachments=[],
        ),
    )

    response = client.post("/experts/raise", json={"name": "Otto"})

    assert response.status_code == 200
    data = response.json()
    assert data["expert"]["id"] == "raised-1"
    assert data["expert"]["source_template_id"] is None
    assert data["failed_attachments"] == []
    mock_create.assert_awaited_once_with(
        test_user_id,
        "Otto",
        None,
        None,
        job_title=None,
        avatar_url=None,
        color=None,
        about=None,
        weekly_budget=None,
        attachments=[],
        organization_id=REQUEST_ORG,
        category=None,
    )
    configured_snapshot.assert_match(
        json.dumps(data, indent=2, sort_keys=True), "expert_raise_default"
    )


def test_create_raised_expert_passes_role_voice_budget_and_attachments(
    mocker: pytest_mock.MockerFixture,
    test_user_id: str,
    configured_snapshot: Snapshot,
) -> None:
    mock_create = mocker.patch(
        "backend.api.features.experts.routes.experts_db.create_raised_expert",
        new_callable=AsyncMock,
        return_value=RaiseResult(
            expert=_make_raised_expert(
                id="raised-2",
                name="Nova",
                role="Research Assistant",
                voice_preferences="Warm and detailed.",
                workflows=[_make_workflow_ref()],
            ),
            failed_attachments=[],
        ),
    )

    response = client.post(
        "/experts/raise",
        json={
            "name": "Nova",
            "role": "Research Assistant",
            "job_title": "  Market Research Analyst  ",
            "voice_preferences": "Warm and detailed.",
            "weekly_budget": 250,
            "attachments": [
                {
                    "kind": "workflow",
                    "source": "marketplace",
                    "id": "listing-version-1",
                }
            ],
        },
    )

    assert response.status_code == 200
    data = response.json()
    assert data["failed_attachments"] == []
    mock_create.assert_awaited_once_with(
        test_user_id,
        "Nova",
        "Research Assistant",
        "Warm and detailed.",
        job_title="Market Research Analyst",
        avatar_url=None,
        color=None,
        about=None,
        weekly_budget=250,
        attachments=[
            RaiseAttachment(
                kind="workflow", source="marketplace", id="listing-version-1"
            )
        ],
        organization_id=REQUEST_ORG,
        category=None,
    )
    configured_snapshot.assert_match(
        json.dumps(data, indent=2, sort_keys=True), "expert_raise_attachments"
    )


def test_create_raised_expert_trims_job_title_before_length_check(
    mocker: pytest_mock.MockerFixture,
) -> None:
    mock_create = mocker.patch(
        "backend.api.features.experts.routes.experts_db.create_raised_expert",
        new_callable=AsyncMock,
        return_value=RaiseResult(
            expert=_make_raised_expert(id="raised-3", name="Nova"),
            failed_attachments=[],
        ),
    )
    job_title = "j" * 100

    response = client.post(
        "/experts/raise",
        json={"name": "Nova", "job_title": f"  {job_title}  "},
    )

    assert response.status_code == 200
    assert mock_create.await_args.kwargs["job_title"] == job_title


def test_create_raised_expert_forwards_about(
    mocker: pytest_mock.MockerFixture,
    test_user_id: str,
) -> None:
    mock_create = mocker.patch(
        "backend.api.features.experts.routes.experts_db.create_raised_expert",
        new_callable=AsyncMock,
        return_value=RaiseResult(
            expert=_make_raised_expert(id="raised-4", name="Nova"),
            failed_attachments=[],
        ),
    )

    response = client.post(
        "/experts/raise",
        json={"name": "Nova", "about": "  Always cites a source.  "},
    )

    assert response.status_code == 200
    mock_create.assert_awaited_once_with(
        test_user_id,
        "Nova",
        None,
        None,
        job_title=None,
        avatar_url=None,
        color=None,
        about="Always cites a source.",
        weekly_budget=None,
        attachments=[],
        organization_id=REQUEST_ORG,
        category=None,
    )


def test_create_raised_expert_reports_attachment_installation_failure(
    mocker: pytest_mock.MockerFixture,
    test_user_id: str,
    configured_snapshot: Snapshot,
) -> None:
    mock_create = mocker.patch(
        "backend.api.features.experts.routes.experts_db.create_raised_expert",
        new_callable=AsyncMock,
        return_value=RaiseResult(
            expert=_make_raised_expert(id="raised-3", name="Nova"),
            failed_attachments=[
                RaiseAttachmentFailure(
                    kind="workflow",
                    source="marketplace",
                    id="listing-version-1",
                    reason="installation_failed",
                )
            ],
        ),
    )

    response = client.post(
        "/experts/raise",
        json={
            "name": "Nova",
            "attachments": [
                {
                    "kind": "workflow",
                    "source": "marketplace",
                    "id": "listing-version-1",
                }
            ],
        },
    )

    assert response.status_code == 200
    data = response.json()
    assert data["failed_attachments"][0]["reason"] == "installation_failed"
    mock_create.assert_awaited_once_with(
        test_user_id,
        "Nova",
        None,
        None,
        job_title=None,
        avatar_url=None,
        color=None,
        about=None,
        weekly_budget=None,
        attachments=[
            RaiseAttachment(
                kind="workflow", source="marketplace", id="listing-version-1"
            )
        ],
        organization_id=REQUEST_ORG,
        category=None,
    )
    configured_snapshot.assert_match(
        json.dumps(data, indent=2, sort_keys=True),
        "expert_raise_attachment_installation_failure",
    )


def test_create_raised_expert_requires_name(
    mocker: pytest_mock.MockerFixture,
    configured_snapshot: Snapshot,
) -> None:
    mock_create = mocker.patch(
        "backend.api.features.experts.routes.experts_db.create_raised_expert",
        new_callable=AsyncMock,
    )

    response = client.post("/experts/raise", json={"name": "   "})

    assert response.status_code == 422
    mock_create.assert_not_awaited()
    configured_snapshot.assert_match(
        json.dumps(response.json(), indent=2, sort_keys=True),
        "expert_raise_blank_name",
    )


def test_create_raised_expert_passes_avatar_and_color(
    mocker: pytest_mock.MockerFixture,
    test_user_id: str,
) -> None:
    mock_create = mocker.patch(
        "backend.api.features.experts.routes.experts_db.create_raised_expert",
        new_callable=AsyncMock,
        return_value=RaiseResult(
            expert=_make_raised_expert(id="raised-3", name="Nova"),
            failed_attachments=[],
        ),
    )

    response = client.post(
        "/experts/raise",
        json={
            "name": "Nova",
            "avatar_url": "  https://storage.googleapis.com/bucket/nova.png  ",
            "color": "  sky-300  ",
        },
    )

    assert response.status_code == 200
    mock_create.assert_awaited_once_with(
        test_user_id,
        "Nova",
        None,
        None,
        job_title=None,
        avatar_url="https://storage.googleapis.com/bucket/nova.png",
        color="sky-300",
        about=None,
        weekly_budget=None,
        attachments=[],
        organization_id=REQUEST_ORG,
        category=None,
    )


def test_create_raised_expert_accepts_relative_avatar_path(
    mocker: pytest_mock.MockerFixture,
) -> None:
    mock_create = mocker.patch(
        "backend.api.features.experts.routes.experts_db.create_raised_expert",
        new_callable=AsyncMock,
        return_value=RaiseResult(
            expert=_make_raised_expert(id="raised-4", name="Otto"),
            failed_attachments=[],
        ),
    )

    response = client.post(
        "/experts/raise",
        json={"name": "Otto", "avatar_url": "/experts/maria.svg"},
    )

    assert response.status_code == 200
    assert mock_create.await_args.kwargs["avatar_url"] == "/experts/maria.svg"


@pytest.mark.parametrize(
    "avatar_url",
    [
        "javascript:alert(1)",
        "data:image/svg+xml;base64,PHN2Zz48L3N2Zz4=",
        "//evil.example.com/x.png",
        "ftp://example.com/x.png",
    ],
)
def test_create_raised_expert_rejects_unsafe_avatar_url(
    mocker: pytest_mock.MockerFixture,
    avatar_url: str,
) -> None:
    mock_create = mocker.patch(
        "backend.api.features.experts.routes.experts_db.create_raised_expert",
        new_callable=AsyncMock,
    )

    response = client.post(
        "/experts/raise",
        json={"name": "Otto", "avatar_url": avatar_url},
    )

    assert response.status_code == 422
    mock_create.assert_not_awaited()


def test_create_raised_expert_treats_blank_avatar_and_color_as_unset(
    mocker: pytest_mock.MockerFixture,
) -> None:
    mock_create = mocker.patch(
        "backend.api.features.experts.routes.experts_db.create_raised_expert",
        new_callable=AsyncMock,
        return_value=RaiseResult(
            expert=_make_raised_expert(id="raised-5", name="Otto"),
            failed_attachments=[],
        ),
    )

    response = client.post(
        "/experts/raise",
        json={"name": "Otto", "avatar_url": "   ", "color": "   "},
    )

    assert response.status_code == 200
    assert mock_create.await_args.kwargs == {
        "job_title": None,
        "avatar_url": None,
        "color": None,
        "about": None,
        "weekly_budget": None,
        "attachments": [],
        "organization_id": REQUEST_ORG,
        "category": None,
    }


def test_create_raised_expert_in_an_area_passes_it_on_and_sends_the_kickoff(
    mocker: pytest_mock.MockerFixture,
    mock_kickoff: AsyncMock,
    test_user_id: str,
) -> None:
    mock_create = mocker.patch(
        "backend.api.features.experts.routes.experts_db.create_raised_expert",
        new_callable=AsyncMock,
        return_value=RaiseResult(
            expert=_make_raised_expert(id="raised-6", name="Invoice Chaser"),
            failed_attachments=[],
        ),
    )

    response = client.post(
        "/experts/raise",
        json={"name": "Invoice Chaser", "category": "finance", "kickoff": True},
    )

    assert response.status_code == 200
    assert mock_create.await_args.kwargs["category"] == "finance"
    mock_kickoff.assert_awaited_once_with(
        test_user_id, "raised-6", organization_id="test-org", team_id="test-team"
    )


def test_create_raised_expert_leaves_the_kickoff_to_the_page_by_default(
    mocker: pytest_mock.MockerFixture,
    mock_kickoff: AsyncMock,
) -> None:
    mocker.patch(
        "backend.api.features.experts.routes.experts_db.create_raised_expert",
        new_callable=AsyncMock,
        return_value=RaiseResult(
            expert=_make_raised_expert(id="raised-7", name="Otto"),
            failed_attachments=[],
        ),
    )

    response = client.post("/experts/raise", json={"name": "Otto"})

    assert response.status_code == 200
    mock_kickoff.assert_not_awaited()


def test_create_raised_expert_rejects_an_unknown_area(
    mocker: pytest_mock.MockerFixture,
) -> None:
    mock_create = mocker.patch(
        "backend.api.features.experts.routes.experts_db.create_raised_expert",
        new_callable=AsyncMock,
    )

    response = client.post(
        "/experts/raise", json={"name": "Otto", "category": "astrology"}
    )

    assert response.status_code == 422
    mock_create.assert_not_awaited()


@pytest.mark.parametrize(
    ("field", "value", "snapshot_name"),
    [
        ("name", "n" * 101, "expert_raise_name_too_long"),
        ("role", "r" * 101, "expert_raise_role_too_long"),
        (
            "voice_preferences",
            "v" * 4_001,
            "expert_raise_voice_preferences_too_long",
        ),
        ("weekly_budget", -1, "expert_raise_weekly_budget_negative"),
        ("color", "c" * 33, "expert_raise_color_too_long"),
        ("about", "a" * 10_001, "expert_raise_about_too_long"),
        (
            "avatar_url",
            f"https://cdn.example.com/{'a' * 2_001}.png",
            "expert_raise_avatar_url_too_long",
        ),
    ],
)
def test_create_raised_expert_rejects_overlong_fields(
    mocker: pytest_mock.MockerFixture,
    configured_snapshot: Snapshot,
    field: str,
    value: str,
    snapshot_name: str,
) -> None:
    mock_create = mocker.patch(
        "backend.api.features.experts.routes.experts_db.create_raised_expert",
        new_callable=AsyncMock,
    )
    payload = {"name": "Otto", field: value}

    response = client.post("/experts/raise", json=payload)

    assert response.status_code == 422
    mock_create.assert_not_awaited()
    configured_snapshot.assert_match(
        json.dumps(response.json(), indent=2, sort_keys=True), snapshot_name
    )


def test_create_raised_expert_at_cap_returns_409(
    mocker: pytest_mock.MockerFixture,
    configured_snapshot: Snapshot,
) -> None:
    mocker.patch(
        "backend.api.features.experts.routes.experts_db.create_raised_expert",
        new_callable=AsyncMock,
        side_effect=experts_db.ExpertLimitExceededError(20),
    )

    response = client.post("/experts/raise", json={"name": "Otto"})

    assert response.status_code == 409
    assert response.json()["detail"] == {
        "code": "active_expert_limit",
        "limit": 20,
    }
    configured_snapshot.assert_match(
        json.dumps(response.json(), indent=2, sort_keys=True),
        "expert_raise_active_cap",
    )


def test_create_raised_expert_at_lifetime_cap_returns_409(
    mocker: pytest_mock.MockerFixture,
    configured_snapshot: Snapshot,
) -> None:
    mocker.patch(
        "backend.api.features.experts.routes.experts_db.create_raised_expert",
        new_callable=AsyncMock,
        side_effect=experts_db.RaisedExpertLifetimeLimitExceededError(100),
    )

    response = client.post("/experts/raise", json={"name": "Otto"})

    assert response.status_code == 409
    assert response.json()["detail"] == {
        "code": "raised_expert_lifetime_limit",
        "limit": 100,
    }
    configured_snapshot.assert_match(
        json.dumps(response.json(), indent=2, sort_keys=True),
        "expert_raise_lifetime_cap",
    )


def test_create_raised_expert_unavailable_attachment_returns_404(
    mocker: pytest_mock.MockerFixture,
    configured_snapshot: Snapshot,
) -> None:
    mocker.patch(
        "backend.api.features.experts.routes.experts_db.create_raised_expert",
        new_callable=AsyncMock,
        side_effect=experts_db.FirstJobUnavailableError(
            "workflow", "marketplace", "listing-version-9"
        ),
    )

    response = client.post(
        "/experts/raise",
        json={
            "name": "Otto",
            "attachments": [
                {
                    "kind": "workflow",
                    "source": "marketplace",
                    "id": "listing-version-9",
                }
            ],
        },
    )

    assert response.status_code == 404
    assert response.json()["detail"] == {
        "code": "attachment_unavailable",
        "kind": "workflow",
        "source": "marketplace",
        "id": "listing-version-9",
    }
    configured_snapshot.assert_match(
        json.dumps(response.json(), indent=2, sort_keys=True),
        "expert_raise_attachment_unavailable",
    )


# ─── Get ───────────────────────────────────────────────────────────────


def test_get_expert_of_other_user_returns_404(
    mocker: pytest_mock.MockerFixture,
    test_user_id: str,
) -> None:
    mock_get = mocker.patch(
        "backend.api.features.experts.routes.experts_db.get_expert",
        new_callable=AsyncMock,
        return_value=None,
    )

    response = client.get("/experts/expert-1")

    assert response.status_code == 404
    mock_get.assert_awaited_once_with(
        test_user_id, "expert-1", include_credentials=True
    )


def test_get_expert_returns_expert(
    mocker: pytest_mock.MockerFixture,
    test_user_id: str,
) -> None:
    mock_get = mocker.patch(
        "backend.api.features.experts.routes.experts_db.get_expert",
        new_callable=AsyncMock,
        return_value=_make_expert(),
    )

    response = client.get("/experts/expert-1")

    assert response.status_code == 200
    assert response.json()["id"] == "expert-1"
    mock_get.assert_awaited_once_with(
        test_user_id, "expert-1", include_credentials=True
    )


def test_list_expert_identities_returns_lifetime_roster_projection(
    mocker: pytest_mock.MockerFixture,
    test_user_id: str,
) -> None:
    identities = [
        ExpertIdentity(
            id="expert-1",
            name="Maria",
            avatar_url=None,
            color="orange-500",
            role="Marketing Specialist",
            is_archived=True,
            created_at=datetime(2026, 11, 2, 9, 30, tzinfo=UTC),
        )
    ]
    mock_list = mocker.patch(
        "backend.api.features.experts.routes.experts_db.list_expert_identities",
        new_callable=AsyncMock,
        return_value=identities,
    )

    response = client.get("/experts/identities")

    assert response.status_code == 200
    assert response.json() == [
        {
            "id": "expert-1",
            "name": "Maria",
            "avatar_url": None,
            "color": "orange-500",
            "role": "Marketing Specialist",
            "job_title": None,
            "is_archived": True,
            "autopilot_mode": None,
            "created_at": "2026-11-02T09:30:00Z",
        }
    ]
    mock_list.assert_awaited_once_with(test_user_id, organization_id=REQUEST_ORG)


# ─── Runs ──────────────────────────────────────────────────────────────


def _make_run(**overrides) -> ExpertRun:
    values = {
        "execution_id": "exec-1",
        "graph_id": "graph-1",
        "agent_name": "SEO Blog Writer",
        "library_agent_id": "library-agent-1",
        "status": "completed",
        "output_type": "table",
        "output_key": "result",
        "needs_review": False,
        "started_at": None,
        "ended_at": None,
    }
    values.update(overrides)
    values["link"] = overrides.get(
        "link",
        "/library/agents/"
        f"{values['library_agent_id']}?activeTab=runs&activeItem="
        f"{values['execution_id']}",
    )
    return ExpertRun(**values)


def test_list_expert_runs_forwards_authenticated_user_and_serializes(
    mocker: pytest_mock.MockerFixture,
    test_user_id: str,
    configured_snapshot: Snapshot,
) -> None:
    runs = [_make_run(), _make_run(execution_id="exec-2", output_type="doc")]
    mock_list = mocker.patch(
        "backend.api.features.experts.routes.experts_db.list_expert_runs",
        new_callable=AsyncMock,
        return_value=runs,
    )

    response = client.get("/experts/expert-1/runs")

    assert response.status_code == 200
    data = response.json()
    assert [r["execution_id"] for r in data] == ["exec-1", "exec-2"]
    assert data[0]["output_type"] == "table"
    mock_list.assert_awaited_once_with(test_user_id, "expert-1")

    configured_snapshot.assert_match(
        f"{json.dumps(data, indent=2, sort_keys=True)}\n", "expert_runs_list"
    )


def test_list_expert_runs_unknown_expert_returns_404(
    mocker: pytest_mock.MockerFixture,
) -> None:
    mocker.patch(
        "backend.api.features.experts.routes.experts_db.list_expert_runs",
        new_callable=AsyncMock,
        side_effect=experts_db.ExpertNotFoundError("nope"),
    )

    response = client.get("/experts/nope/runs")

    assert response.status_code == 404


def test_get_expert_activity_forwards_authenticated_user_and_serializes(
    mocker: pytest_mock.MockerFixture,
    test_user_id: str,
    configured_snapshot: Snapshot,
) -> None:
    activity = ExpertActivity(
        timezone="Europe/Madrid",
        days=[
            ExpertActivityDay(day=date(2026, 9, 2), sessions=0, runs=0),
            ExpertActivityDay(day=date(2026, 9, 3), sessions=2, runs=1),
        ],
    )
    mock_get = mocker.patch(
        "backend.api.features.experts.routes.experts_db.get_expert_activity",
        new_callable=AsyncMock,
        return_value=activity,
    )

    response = client.get("/experts/expert-1/activity")

    assert response.status_code == 200
    data = response.json()
    assert data["timezone"] == "Europe/Madrid"
    assert [d["day"] for d in data["days"]] == ["2026-09-02", "2026-09-03"]
    assert data["days"][1] == {"day": "2026-09-03", "sessions": 2, "runs": 1}
    mock_get.assert_awaited_once_with(test_user_id, "expert-1")

    configured_snapshot.assert_match(
        f"{json.dumps(data, indent=2, sort_keys=True)}\n", "expert_activity"
    )


def test_get_expert_activity_unknown_expert_returns_404(
    mocker: pytest_mock.MockerFixture,
) -> None:
    mocker.patch(
        "backend.api.features.experts.routes.experts_db.get_expert_activity",
        new_callable=AsyncMock,
        side_effect=experts_db.ExpertNotFoundError("nope"),
    )

    response = client.get("/experts/nope/activity")

    assert response.status_code == 404


# ─── Soul ──────────────────────────────────────────────────────────────


def test_update_expert_soul_returns_updated_expert(
    mocker: pytest_mock.MockerFixture,
    test_user_id: str,
    configured_snapshot: Snapshot,
) -> None:
    updated = _make_expert(
        name="Mara",
        identity="You are Mara, a thoughtful strategist.",
        voice_preferences="Warm, concise, and direct.",
        boundaries="Never invent customer evidence.",
    )
    mock_update = mocker.patch(
        "backend.api.features.experts.routes.experts_db.update_soul",
        new_callable=AsyncMock,
        return_value=updated,
    )
    soul = {
        "name": "Mara",
        "identity": "You are Mara, a thoughtful strategist.",
        "voice_preferences": "Warm, concise, and direct.",
        "boundaries": "Never invent customer evidence.",
    }

    response = client.patch("/experts/expert-1/soul", json=soul)

    assert response.status_code == 200
    assert response.json()["name"] == "Mara"
    configured_snapshot.assert_match(
        f"{json.dumps(response.json(), indent=2, sort_keys=True)}\n",
        "expert_soul_update",
    )
    mock_update.assert_awaited_once_with(
        test_user_id, "expert-1", ExpertSoulUpdate(**soul)
    )


def test_update_expert_skills_replaces_the_list(
    mocker: pytest_mock.MockerFixture,
    test_user_id: str,
) -> None:
    updated = _make_expert(name="Maria", skills=["Deep Research", "SEO"])
    mock_update = mocker.patch(
        "backend.api.features.experts.routes.experts_db.update_skills",
        new_callable=AsyncMock,
        return_value=updated,
    )

    response = client.put(
        "/experts/expert-1/skills",
        json={"skills": [" Deep Research ", "SEO", "seo"]},
    )

    assert response.status_code == 200
    assert response.json()["skills"] == ["Deep Research", "SEO"]
    mock_update.assert_awaited_once_with(
        test_user_id,
        "expert-1",
        ["Deep Research", "SEO"],
        marketplace_listing_ids=[],
        remove=[],
    )


def test_update_expert_skills_passes_explicit_removals_through(
    mocker: pytest_mock.MockerFixture,
    test_user_id: str,
) -> None:
    mock_update = mocker.patch(
        "backend.api.features.experts.routes.experts_db.update_skills",
        new_callable=AsyncMock,
        return_value=_make_expert(name="Maria", skills=[]),
    )

    response = client.put("/experts/expert-1/skills", json={"remove": [" SEO ", "seo"]})

    assert response.status_code == 200
    mock_update.assert_awaited_once_with(
        test_user_id, "expert-1", [], marketplace_listing_ids=[], remove=["SEO"]
    )


def test_update_expert_skills_dedupes_names_by_skill_key(
    mocker: pytest_mock.MockerFixture,
    test_user_id: str,
) -> None:
    mock_update = mocker.patch(
        "backend.api.features.experts.routes.experts_db.update_skills",
        new_callable=AsyncMock,
        return_value=_make_expert(name="Maria", skills=[]),
    )

    response = client.put(
        "/experts/expert-1/skills",
        json={"remove": ["Deep Research", "deep_research", "deep-research"]},
    )

    assert response.status_code == 200
    mock_update.assert_awaited_once_with(
        test_user_id,
        "expert-1",
        [],
        marketplace_listing_ids=[],
        remove=["Deep Research"],
    )


def test_update_expert_skills_returns_400_when_a_listing_is_also_removed(
    mocker: pytest_mock.MockerFixture,
) -> None:
    mocker.patch(
        "backend.api.features.experts.routes.experts_db.update_skills",
        new_callable=AsyncMock,
        side_effect=ValueError("Skills cannot be both attached and removed: SEO"),
    )

    response = client.put(
        "/experts/expert-1/skills",
        json={"marketplace_listing_ids": ["listing-1"], "remove": ["SEO"]},
    )

    assert response.status_code == 400
    assert "both attached and removed" in response.json()["detail"]


def test_update_expert_skills_returns_409_when_a_removal_could_not_be_ordered(
    mocker: pytest_mock.MockerFixture,
) -> None:
    mocker.patch(
        "backend.api.features.experts.routes.experts_db.update_skills",
        new_callable=AsyncMock,
        side_effect=SkillWriteLockError("held elsewhere; try again"),
    )

    response = client.put("/experts/expert-1/skills", json={"remove": ["SEO"]})

    assert response.status_code == 409
    assert "try again" in response.json()["detail"]


def test_update_expert_skills_rejects_a_name_both_added_and_removed(
    mocker: pytest_mock.MockerFixture,
) -> None:
    mock_update = mocker.patch(
        "backend.api.features.experts.routes.experts_db.update_skills",
        new_callable=AsyncMock,
    )

    response = client.put(
        "/experts/expert-1/skills", json={"skills": ["SEO"], "remove": ["seo"]}
    )

    assert response.status_code == 422
    mock_update.assert_not_awaited()


def test_update_expert_skills_rejects_a_contradiction_spelled_two_ways(
    mocker: pytest_mock.MockerFixture,
) -> None:
    """The removal loop matches names by skill_name_key (case, spaces,
    underscores and hyphens folded), so the contradiction check must too, or
    "Deep Research" + remove "deep_research" would pass and then be removed."""
    mock_update = mocker.patch(
        "backend.api.features.experts.routes.experts_db.update_skills",
        new_callable=AsyncMock,
    )

    response = client.put(
        "/experts/expert-1/skills",
        json={"skills": ["Deep Research"], "remove": ["deep_research"]},
    )

    assert response.status_code == 422
    mock_update.assert_not_awaited()


def test_update_expert_skills_unknown_skill_returns_404(
    mocker: pytest_mock.MockerFixture,
) -> None:
    mocker.patch(
        "backend.api.features.experts.routes.experts_db.update_skills",
        new_callable=AsyncMock,
        side_effect=NotFoundError("Skill 'Nope' is not in your library"),
    )

    response = client.put("/experts/expert-1/skills", json={"skills": ["Nope"]})

    assert response.status_code == 404


def test_update_expert_skills_conflict_returns_409(
    mocker: pytest_mock.MockerFixture,
) -> None:
    mocker.patch(
        "backend.api.features.experts.routes.experts_db.update_skills",
        new_callable=AsyncMock,
        side_effect=ConflictError(
            "This expert's skills were changed by another update at the same time. "
            "Try again."
        ),
    )

    response = client.put("/experts/expert-1/skills", json={"skills": ["SEO"]})

    assert response.status_code == 409
    assert "Try again" in response.text


def test_update_expert_soul_not_found_returns_404(
    mocker: pytest_mock.MockerFixture,
) -> None:
    mock_update = mocker.patch(
        "backend.api.features.experts.routes.experts_db.update_soul",
        new_callable=AsyncMock,
        side_effect=experts_db.ExpertNotFoundError("expert-1"),
    )

    response = client.patch(
        "/experts/expert-1/soul",
        json={
            "name": "Mara",
            "identity": "You are Mara.",
            "voice_preferences": "Direct.",
            "boundaries": "Ask before sending.",
        },
    )

    assert response.status_code == 404
    mock_update.assert_awaited_once()


# ─── Avatar ────────────────────────────────────────────────────────────


def test_update_expert_budget_returns_updated_expert(
    mocker: pytest_mock.MockerFixture,
    test_user_id: str,
) -> None:
    mock_update = mocker.patch(
        "backend.api.features.experts.routes.experts_db.update_budget",
        new_callable=AsyncMock,
        return_value=_make_expert(weekly_budget=5_000),
    )

    response = client.patch("/experts/expert-1/budget", json={"weekly_budget": 5000})

    assert response.status_code == 200
    assert response.json()["weekly_budget"] == 5_000
    mock_update.assert_awaited_once_with(
        test_user_id,
        "expert-1",
        5_000,
        daily_budget=None,
        five_hour_budget=None,
        fields={"weekly_budget"},
    )


def test_update_expert_budget_null_restores_default(
    mocker: pytest_mock.MockerFixture,
    test_user_id: str,
) -> None:
    mock_update = mocker.patch(
        "backend.api.features.experts.routes.experts_db.update_budget",
        new_callable=AsyncMock,
        return_value=_make_expert(weekly_budget=None),
    )

    response = client.patch("/experts/expert-1/budget", json={"weekly_budget": None})

    assert response.status_code == 200
    assert response.json()["weekly_budget"] is None
    mock_update.assert_awaited_once_with(
        test_user_id,
        "expert-1",
        None,
        daily_budget=None,
        five_hour_budget=None,
        fields={"weekly_budget"},
    )


def test_update_expert_budget_sets_only_the_fields_sent(
    mocker: pytest_mock.MockerFixture,
    test_user_id: str,
) -> None:
    mock_update = mocker.patch(
        "backend.api.features.experts.routes.experts_db.update_budget",
        new_callable=AsyncMock,
        return_value=_make_expert(daily_budget=2_000, five_hour_budget=500),
    )

    response = client.patch(
        "/experts/expert-1/budget",
        json={"daily_budget": 2000, "five_hour_budget": 500},
    )

    assert response.status_code == 200
    body = response.json()
    assert (body["daily_budget"], body["five_hour_budget"]) == (2_000, 500)
    mock_update.assert_awaited_once_with(
        test_user_id,
        "expert-1",
        None,
        daily_budget=2_000,
        five_hour_budget=500,
        fields={"daily_budget", "five_hour_budget"},
    )


def test_update_expert_budget_null_removes_a_short_limit(
    mocker: pytest_mock.MockerFixture,
    test_user_id: str,
) -> None:
    mock_update = mocker.patch(
        "backend.api.features.experts.routes.experts_db.update_budget",
        new_callable=AsyncMock,
        return_value=_make_expert(),
    )

    response = client.patch("/experts/expert-1/budget", json={"daily_budget": None})

    assert response.status_code == 200
    assert mock_update.await_args.kwargs["fields"] == {"daily_budget"}
    assert mock_update.await_args.kwargs["daily_budget"] is None


def test_update_expert_budget_rejects_a_negative_short_limit(
    mocker: pytest_mock.MockerFixture,
) -> None:
    mock_update = mocker.patch(
        "backend.api.features.experts.routes.experts_db.update_budget",
        new_callable=AsyncMock,
    )

    response = client.patch("/experts/expert-1/budget", json={"five_hour_budget": -5})

    assert response.status_code == 422
    mock_update.assert_not_awaited()


@pytest.mark.parametrize("window", ["week", "day", "fivehour"])
def test_reset_expert_budget_window_returns_the_expert(
    mocker: pytest_mock.MockerFixture,
    test_user_id: str,
    window: str,
) -> None:
    mock_reset = mocker.patch(
        "backend.api.features.experts.routes.experts_db.reset_budget_window",
        new_callable=AsyncMock,
        return_value=_make_expert(),
    )

    response = client.post("/experts/expert-1/budget/reset", json={"window": window})

    assert response.status_code == 200
    mock_reset.assert_awaited_once_with(test_user_id, "expert-1", window)


def test_reset_expert_budget_window_rejects_an_unknown_window(
    mocker: pytest_mock.MockerFixture,
) -> None:
    mock_reset = mocker.patch(
        "backend.api.features.experts.routes.experts_db.reset_budget_window",
        new_callable=AsyncMock,
    )

    response = client.post("/experts/expert-1/budget/reset", json={"window": "year"})

    assert response.status_code == 422
    mock_reset.assert_not_awaited()


def test_reset_expert_budget_window_not_found_returns_404(
    mocker: pytest_mock.MockerFixture,
) -> None:
    mocker.patch(
        "backend.api.features.experts.routes.experts_db.reset_budget_window",
        new_callable=AsyncMock,
        side_effect=experts_db.ExpertNotFoundError("expert-1"),
    )

    response = client.post("/experts/expert-1/budget/reset", json={"window": "day"})

    assert response.status_code == 404


def test_reset_expert_budget_window_counter_failure_returns_503(
    mocker: pytest_mock.MockerFixture,
) -> None:
    mocker.patch(
        "backend.api.features.experts.routes.experts_db.reset_budget_window",
        new_callable=AsyncMock,
        side_effect=experts_db.BudgetResetFailedError("expert-1"),
    )

    response = client.post("/experts/expert-1/budget/reset", json={"window": "day"})

    assert response.status_code == 503


def test_update_expert_budget_rejects_negative(
    mocker: pytest_mock.MockerFixture,
) -> None:
    mock_update = mocker.patch(
        "backend.api.features.experts.routes.experts_db.update_budget",
        new_callable=AsyncMock,
    )

    response = client.patch("/experts/expert-1/budget", json={"weekly_budget": -1})

    assert response.status_code == 422
    mock_update.assert_not_awaited()


def test_update_expert_budget_accepts_the_upper_bound(
    mocker: pytest_mock.MockerFixture,
    test_user_id: str,
) -> None:
    mock_update = mocker.patch(
        "backend.api.features.experts.routes.experts_db.update_budget",
        new_callable=AsyncMock,
        return_value=_make_expert(weekly_budget=WEEKLY_BUDGET_MAX_CREDITS),
    )

    response = client.patch(
        "/experts/expert-1/budget", json={"weekly_budget": WEEKLY_BUDGET_MAX_CREDITS}
    )

    assert response.status_code == 200
    mock_update.assert_awaited_once_with(
        test_user_id,
        "expert-1",
        WEEKLY_BUDGET_MAX_CREDITS,
        daily_budget=None,
        five_hour_budget=None,
        fields={"weekly_budget"},
    )


def test_update_expert_budget_rejects_above_the_upper_bound(
    mocker: pytest_mock.MockerFixture,
) -> None:
    mock_update = mocker.patch(
        "backend.api.features.experts.routes.experts_db.update_budget",
        new_callable=AsyncMock,
    )

    response = client.patch(
        "/experts/expert-1/budget",
        json={"weekly_budget": WEEKLY_BUDGET_MAX_CREDITS + 1},
    )

    assert response.status_code == 422
    mock_update.assert_not_awaited()


def test_update_expert_budget_not_found_returns_404(
    mocker: pytest_mock.MockerFixture,
) -> None:
    mocker.patch(
        "backend.api.features.experts.routes.experts_db.update_budget",
        new_callable=AsyncMock,
        side_effect=experts_db.ExpertNotFoundError("expert-1"),
    )

    response = client.patch("/experts/expert-1/budget", json={"weekly_budget": 100})

    assert response.status_code == 404


def test_update_expert_avatar_returns_updated_expert(
    mocker: pytest_mock.MockerFixture,
    test_user_id: str,
) -> None:
    updated = _make_expert(avatar_url="https://cdn.example.com/mara.png")
    mocker.patch(
        "backend.api.features.experts.routes.experts_db.get_expert",
        new_callable=AsyncMock,
        return_value=_make_expert(),
    )
    mock_update = mocker.patch(
        "backend.api.features.experts.routes.experts_db.update_avatar",
        new_callable=AsyncMock,
        return_value=updated,
    )

    response = client.patch(
        "/experts/expert-1/avatar",
        json={"avatar_url": "https://cdn.example.com/mara.png"},
    )

    assert response.status_code == 200
    assert response.json()["avatar_url"] == "https://cdn.example.com/mara.png"
    mock_update.assert_awaited_once_with(
        test_user_id, "expert-1", "https://cdn.example.com/mara.png"
    )


def test_update_expert_avatar_rejects_unsafe_url(
    mocker: pytest_mock.MockerFixture,
) -> None:
    mock_update = mocker.patch(
        "backend.api.features.experts.routes.experts_db.update_avatar",
        new_callable=AsyncMock,
    )

    response = client.patch(
        "/experts/expert-1/avatar",
        json={"avatar_url": "javascript:alert(1)"},
    )

    assert response.status_code == 422
    mock_update.assert_not_awaited()


def test_update_expert_avatar_not_found_returns_404(
    mocker: pytest_mock.MockerFixture,
) -> None:
    mocker.patch(
        "backend.api.features.experts.routes.experts_db.get_expert",
        new_callable=AsyncMock,
        return_value=None,
    )
    mocker.patch(
        "backend.api.features.experts.routes.experts_db.update_avatar",
        new_callable=AsyncMock,
        side_effect=experts_db.ExpertNotFoundError("expert-1"),
    )

    response = client.patch("/experts/expert-1/avatar", json={"avatar_url": None})

    assert response.status_code == 404


def test_update_expert_soul_validates_field_lengths() -> None:
    response = client.patch(
        "/experts/expert-1/soul",
        json={
            "name": "x" * 101,
            "identity": "You are Maria.",
            "voice_preferences": "Direct.",
            "boundaries": "Ask before sending.",
        },
    )

    assert response.status_code == 422


@pytest.mark.parametrize("field", ["name", "identity"])
def test_update_expert_soul_rejects_blank_required_fields(
    field: str,
    mocker: pytest_mock.MockerFixture,
) -> None:
    mock_update = mocker.patch(
        "backend.api.features.experts.routes.experts_db.update_soul",
        new_callable=AsyncMock,
        return_value=_make_expert(),
    )
    soul = {
        "name": "Mara",
        "identity": "You are Mara.",
        "voice_preferences": "Direct.",
        "boundaries": "Ask before sending.",
    }
    soul[field] = "   "

    response = client.patch("/experts/expert-1/soul", json=soul)

    assert response.status_code == 422
    mock_update.assert_not_awaited()


def test_update_expert_soul_strips_required_fields(
    mocker: pytest_mock.MockerFixture,
) -> None:
    mock_update = mocker.patch(
        "backend.api.features.experts.routes.experts_db.update_soul",
        new_callable=AsyncMock,
        return_value=_make_expert(),
    )

    response = client.patch(
        "/experts/expert-1/soul",
        json={
            "name": "  Mara  ",
            "identity": "  You are Mara.  ",
            "voice_preferences": "Direct.",
            "boundaries": "Ask before sending.",
        },
    )

    assert response.status_code == 200
    soul = mock_update.await_args.args[2]
    assert soul.name == "Mara"
    assert soul.identity == "You are Mara."


# ─── Install workflow ──────────────────────────────────────────────────


def test_install_workflow_duplicate_returns_same_row_id(
    mocker: pytest_mock.MockerFixture,
    test_user_id: str,
) -> None:
    ref = _make_workflow_ref()
    mock_install = mocker.patch(
        "backend.api.features.experts.routes.experts_db.install_workflow",
        new_callable=AsyncMock,
        return_value=ref,
    )

    body = {"store_listing_version_id": "listing-version-1"}
    first = client.post("/experts/expert-1/workflows", json=body)
    second = client.post("/experts/expert-1/workflows", json=body)

    assert first.status_code == 200
    assert second.status_code == 200
    assert first.json()["id"] == second.json()["id"] == "workflow-ref-1"
    expected = mocker.call(
        test_user_id,
        "expert-1",
        store_listing_version_id="listing-version-1",
        library_agent_id=None,
    )
    assert mock_install.await_args_list == [expected, expected]


def test_remove_workflow_returns_204(
    mocker: pytest_mock.MockerFixture,
    test_user_id: str,
) -> None:
    mock_remove = mocker.patch(
        "backend.api.features.experts.routes.experts_db.remove_workflow",
        new_callable=AsyncMock,
        return_value=None,
    )

    response = client.delete("/experts/expert-1/workflows/workflow-ref-1")

    assert response.status_code == 204
    mock_remove.assert_awaited_once_with(test_user_id, "expert-1", "workflow-ref-1")


def test_remove_workflow_unknown_returns_404(
    mocker: pytest_mock.MockerFixture,
) -> None:
    mocker.patch(
        "backend.api.features.experts.routes.experts_db.remove_workflow",
        new_callable=AsyncMock,
        side_effect=NotFoundError("Workflow #missing not found on expert"),
    )

    response = client.delete("/experts/expert-1/workflows/missing")

    assert response.status_code == 404


def test_remove_workflow_cleanup_failure_returns_retryable_503(
    mocker: pytest_mock.MockerFixture,
    test_user_id: str,
) -> None:
    remove = mocker.patch(
        "backend.api.features.experts.routes.experts_db.remove_workflow",
        new_callable=AsyncMock,
        side_effect=ExpertScheduleCleanupError("internal schedule ID"),
    )

    response = client.delete("/experts/expert-1/workflows/workflow-ref-1")

    assert response.status_code == 503
    assert response.json() == {
        "detail": "Could not remove the workflow schedule. Please try again."
    }
    remove.assert_awaited_once_with(test_user_id, "expert-1", "workflow-ref-1")


def test_install_workflow_unknown_expert_returns_404(
    mocker: pytest_mock.MockerFixture,
) -> None:
    mocker.patch(
        "backend.api.features.experts.routes.experts_db.install_workflow",
        new_callable=AsyncMock,
        side_effect=experts_db.ExpertNotFoundError("nope"),
    )

    response = client.post(
        "/experts/nope/workflows", json={"store_listing_version_id": "listing-1"}
    )

    assert response.status_code == 404


def test_install_workflow_accepts_library_agent_id(
    mocker: pytest_mock.MockerFixture,
    test_user_id: str,
) -> None:
    ref = _make_workflow_ref()
    mock_install = mocker.patch(
        "backend.api.features.experts.routes.experts_db.install_workflow",
        new_callable=AsyncMock,
        return_value=ref,
    )

    response = client.post(
        "/experts/expert-1/workflows", json={"library_agent_id": "library-agent-1"}
    )

    assert response.status_code == 200
    assert mock_install.await_args == mocker.call(
        test_user_id,
        "expert-1",
        store_listing_version_id=None,
        library_agent_id="library-agent-1",
    )


def test_install_workflow_unknown_library_agent_returns_404(
    mocker: pytest_mock.MockerFixture,
) -> None:
    mocker.patch(
        "backend.api.features.experts.routes.experts_db.install_workflow",
        new_callable=AsyncMock,
        side_effect=NotFoundError("Library agent #nope not found"),
    )

    response = client.post(
        "/experts/expert-1/workflows", json={"library_agent_id": "nope"}
    )

    assert response.status_code == 404


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"store_listing_version_id": "listing-1", "library_agent_id": "agent-1"},
    ],
)
def test_install_workflow_requires_exactly_one_source(
    mocker: pytest_mock.MockerFixture, body: dict[str, str]
) -> None:
    mock_install = mocker.patch(
        "backend.api.features.experts.routes.experts_db.install_workflow",
        new_callable=AsyncMock,
    )

    response = client.post("/experts/expert-1/workflows", json=body)

    assert response.status_code == 422
    mock_install.assert_not_awaited()


# ─── Reset ─────────────────────────────────────────────────────────────


def test_reset_expert_returns_what_it_did(
    mocker: pytest_mock.MockerFixture, test_user_id: str
) -> None:
    done = ExpertResetResult(
        memory_nodes_erased=4,
        computer_erased=True,
        soul_reset=True,
        routines_reset=2,
        chats_archived=3,
        approvals_cleared=1,
    )
    reset = mocker.patch(
        "backend.api.features.experts.routes.expert_reset.reset_expert",
        new_callable=AsyncMock,
        return_value=done,
    )

    response = client.post("/experts/expert-1/reset")

    assert response.status_code == 200
    assert response.json() == done.model_dump()
    reset.assert_awaited_once_with(test_user_id, "expert-1")


def test_reset_of_an_expert_the_user_does_not_have_is_404(
    mocker: pytest_mock.MockerFixture,
) -> None:
    mocker.patch(
        "backend.api.features.experts.routes.expert_reset.reset_expert",
        new_callable=AsyncMock,
        side_effect=experts_db.ExpertNotFoundError("expert-1"),
    )

    assert client.post("/experts/expert-1/reset").status_code == 404


def test_reset_of_a_busy_expert_is_409(mocker: pytest_mock.MockerFixture) -> None:
    mocker.patch(
        "backend.api.features.experts.routes.expert_reset.reset_expert",
        new_callable=AsyncMock,
        side_effect=expert_reset_module.ExpertBusyError("Maria"),
    )

    response = client.post("/experts/expert-1/reset")

    assert response.status_code == 409
    assert response.json()["detail"] == (
        "Maria is still working. Reset once they finish."
    )


def test_reset_that_did_not_finish_asks_for_a_retry(
    mocker: pytest_mock.MockerFixture,
) -> None:
    mocker.patch(
        "backend.api.features.experts.routes.expert_reset.reset_expert",
        new_callable=AsyncMock,
        side_effect=RuntimeError("FalkorDB is down"),
    )

    response = client.post("/experts/expert-1/reset")

    assert response.status_code == 503
    assert "Try again" in response.json()["detail"]


# ─── Archive + list ────────────────────────────────────────────────────


def test_delete_then_list_excludes_archived(
    mocker: pytest_mock.MockerFixture,
    test_user_id: str,
) -> None:
    experts = [_make_expert(id="expert-1"), _make_expert(id="expert-2", name="Max")]

    async def _list_experts(user_id: str, organization_id: str) -> list[Expert]:
        assert (user_id, organization_id) == (test_user_id, REQUEST_ORG)
        return [e for e in experts if not e.is_archived]

    async def _archive_expert(user_id: str, expert_id: str) -> None:
        assert user_id == test_user_id
        for i, expert in enumerate(experts):
            if expert.id == expert_id:
                experts[i] = expert.model_copy(update={"is_archived": True})
                return
        raise experts_db.ExpertNotFoundError(expert_id)

    mocker.patch(
        "backend.api.features.experts.routes.experts_db.list_experts",
        new_callable=AsyncMock,
        side_effect=_list_experts,
    )
    mock_archive = mocker.patch(
        "backend.api.features.experts.routes.experts_db.archive_expert",
        new_callable=AsyncMock,
        side_effect=_archive_expert,
    )

    before = client.get("/experts")
    assert before.status_code == 200
    assert {e["id"] for e in before.json()} == {"expert-1", "expert-2"}

    delete_response = client.delete("/experts/expert-1")
    assert delete_response.status_code == 204
    mock_archive.assert_awaited_once_with(test_user_id, "expert-1")

    after = client.get("/experts")
    assert after.status_code == 200
    assert {e["id"] for e in after.json()} == {"expert-2"}


def test_delete_unknown_expert_returns_404(
    mocker: pytest_mock.MockerFixture,
) -> None:
    mocker.patch(
        "backend.api.features.experts.routes.experts_db.archive_expert",
        new_callable=AsyncMock,
        side_effect=experts_db.ExpertNotFoundError("nope"),
    )

    response = client.delete("/experts/nope")

    assert response.status_code == 404


def test_hire_existing_shared_expert_returns_generic_404(
    mocker: pytest_mock.MockerFixture,
) -> None:
    mocker.patch(
        "backend.api.features.experts.routes.experts_db.hire_expert",
        new_callable=AsyncMock,
        side_effect=experts_db.ExpertNotFoundError("shared-expert"),
    )

    response = client.post("/experts", json={"template_id": "template-1"})

    assert response.status_code == 404
    assert response.json() == {"detail": "Expert not found"}


def test_rehire_expert_workspace_unavailable_returns_503(
    mocker: pytest_mock.MockerFixture,
) -> None:
    mocker.patch(
        "backend.api.features.experts.routes.experts_db.hire_expert",
        new_callable=AsyncMock,
        side_effect=experts_db.ExpertPrivateTenancyNotFoundError("expert-1"),
    )

    response = client.post("/experts", json={"template_id": "template-1"})

    assert response.status_code == 503
    assert response.json() == {
        "detail": "Your expert workspace is still being set up. Try again shortly."
    }


def test_raise_expert_workspace_unavailable_returns_503(
    mocker: pytest_mock.MockerFixture,
) -> None:
    mocker.patch(
        "backend.api.features.experts.routes.experts_db.create_raised_expert",
        new_callable=AsyncMock,
        side_effect=experts_db.ExpertPrivateTenancyNotFoundError("Otto"),
    )

    response = client.post("/experts/raise", json={"name": "Otto"})

    assert response.status_code == 503
    assert response.json() == {
        "detail": "Your expert workspace is still being set up. Try again shortly."
    }


def test_rehire_dependency_unavailable_returns_503(
    mocker: pytest_mock.MockerFixture,
) -> None:
    mocker.patch(
        "backend.api.features.experts.routes.experts_db.hire_expert",
        new_callable=AsyncMock,
        side_effect=experts_db.ExpertHireUnavailableError("expert-1"),
    )

    response = client.post("/experts", json={"template_id": "template-1"})

    assert response.status_code == 503
    assert response.json() == {
        "detail": "Your expert is temporarily unavailable. Try again shortly."
    }


# ─── Pods ──────────────────────────────────────────────────────────────


def _make_pod(**overrides) -> ExpertPod:
    values = {
        "id": "pod-1",
        "name": "Growth",
        "created_at": "2026-08-14T00:00:00Z",
    }
    values.update(overrides)
    return ExpertPod(**values)


def test_create_pod_returns_pod(
    mocker: pytest_mock.MockerFixture,
    test_user_id: str,
    configured_snapshot: Snapshot,
) -> None:
    mock_create = mocker.patch(
        "backend.api.features.experts.routes.experts_db.create_pod",
        new_callable=AsyncMock,
        return_value=_make_pod(),
    )

    response = client.post("/experts/pods", json={"name": "Growth"})

    assert response.status_code == 200
    assert response.json()["name"] == "Growth"
    mock_create.assert_awaited_once_with(
        test_user_id, "Growth", organization_id=REQUEST_ORG
    )
    configured_snapshot.assert_match(
        json.dumps(response.json(), indent=2, sort_keys=True), "expert_pod_create"
    )


def test_create_pod_strips_name(
    mocker: pytest_mock.MockerFixture,
    test_user_id: str,
) -> None:
    mock_create = mocker.patch(
        "backend.api.features.experts.routes.experts_db.create_pod",
        new_callable=AsyncMock,
        return_value=_make_pod(),
    )

    response = client.post("/experts/pods", json={"name": "  Growth  "})

    assert response.status_code == 200
    mock_create.assert_awaited_once_with(
        test_user_id, "Growth", organization_id=REQUEST_ORG
    )


@pytest.mark.parametrize("name", ["", "   "])
def test_create_pod_rejects_blank_name(
    name: str,
    mocker: pytest_mock.MockerFixture,
    configured_snapshot: Snapshot,
) -> None:
    mock_create = mocker.patch(
        "backend.api.features.experts.routes.experts_db.create_pod",
        new_callable=AsyncMock,
        return_value=_make_pod(),
    )

    response = client.post("/experts/pods", json={"name": name})

    assert response.status_code == 422
    mock_create.assert_not_awaited()
    if name == "   ":
        configured_snapshot.assert_match(
            json.dumps(response.json(), indent=2, sort_keys=True),
            "expert_pod_create_blank_name",
        )


def test_create_pod_rejects_name_over_max_length(
    mocker: pytest_mock.MockerFixture,
) -> None:
    mock_create = mocker.patch(
        "backend.api.features.experts.routes.experts_db.create_pod",
        new_callable=AsyncMock,
        return_value=_make_pod(),
    )

    response = client.post("/experts/pods", json={"name": "x" * 101})

    assert response.status_code == 422
    mock_create.assert_not_awaited()


def test_create_pod_at_limit_returns_409(
    mocker: pytest_mock.MockerFixture,
) -> None:
    mocker.patch(
        "backend.api.features.experts.routes.experts_db.create_pod",
        new_callable=AsyncMock,
        side_effect=experts_db.ExpertPodLimitReachedError(experts_db.MAX_PODS_PER_USER),
    )

    response = client.post("/experts/pods", json={"name": "Growth"})

    assert response.status_code == 409
    assert str(experts_db.MAX_PODS_PER_USER) in response.json()["detail"]


def test_create_pod_duplicate_name_returns_409(
    mocker: pytest_mock.MockerFixture,
) -> None:
    mocker.patch(
        "backend.api.features.experts.routes.experts_db.create_pod",
        new_callable=AsyncMock,
        side_effect=experts_db.ExpertPodNameTakenError("Growth"),
    )

    response = client.post("/experts/pods", json={"name": "Growth"})

    assert response.status_code == 409


def test_list_pods_returns_user_pods(
    mocker: pytest_mock.MockerFixture,
    test_user_id: str,
    configured_snapshot: Snapshot,
) -> None:
    mock_list = mocker.patch(
        "backend.api.features.experts.routes.experts_db.list_pods",
        new_callable=AsyncMock,
        return_value=[_make_pod()],
    )

    response = client.get("/experts/pods")

    assert response.status_code == 200
    data = response.json()
    assert data[0]["id"] == "pod-1"
    # Membership is not embedded — clients group from Expert.pod_id, so the
    # listing must not carry a members payload at all.
    assert "members" not in data[0]
    mock_list.assert_awaited_once_with(test_user_id, organization_id=REQUEST_ORG)
    configured_snapshot.assert_match(
        json.dumps(data, indent=2, sort_keys=True), "expert_pods_list"
    )


def test_pods_route_is_not_shadowed_by_expert_detail(
    mocker: pytest_mock.MockerFixture,
) -> None:
    """ "/pods" must win over "/{expert_id}", which only holds while the pod
    routes stay declared first. Fails loudly if they are ever reordered."""
    mock_list = mocker.patch(
        "backend.api.features.experts.routes.experts_db.list_pods",
        new_callable=AsyncMock,
        return_value=[_make_pod()],
    )
    mock_get = mocker.patch(
        "backend.api.features.experts.routes.experts_db.get_expert",
        new_callable=AsyncMock,
        return_value=_make_expert(),
    )

    response = client.get("/experts/pods")

    assert response.status_code == 200
    mock_list.assert_awaited_once()
    mock_get.assert_not_awaited()


def test_assign_pod_returns_updated_expert(
    mocker: pytest_mock.MockerFixture,
    test_user_id: str,
    configured_snapshot: Snapshot,
) -> None:
    mock_assign = mocker.patch(
        "backend.api.features.experts.routes.experts_db.assign_pod",
        new_callable=AsyncMock,
        return_value=_make_expert(pod_id="pod-1"),
    )

    response = client.patch("/experts/expert-1/pod", json={"pod_id": "pod-1"})

    assert response.status_code == 200
    assert response.json()["pod_id"] == "pod-1"
    mock_assign.assert_awaited_once_with(test_user_id, "expert-1", "pod-1")
    configured_snapshot.assert_match(
        json.dumps(response.json(), indent=2, sort_keys=True), "expert_pod_assign"
    )


def test_assign_pod_null_detaches(
    mocker: pytest_mock.MockerFixture,
    test_user_id: str,
) -> None:
    mock_assign = mocker.patch(
        "backend.api.features.experts.routes.experts_db.assign_pod",
        new_callable=AsyncMock,
        return_value=_make_expert(pod_id=None),
    )

    response = client.patch("/experts/expert-1/pod", json={"pod_id": None})

    assert response.status_code == 200
    assert response.json()["pod_id"] is None
    mock_assign.assert_awaited_once_with(test_user_id, "expert-1", None)


def test_assign_pod_requires_explicit_pod_id(
    mocker: pytest_mock.MockerFixture,
) -> None:
    """An empty body must not be interpreted as a detach."""
    mock_assign = mocker.patch(
        "backend.api.features.experts.routes.experts_db.assign_pod",
        new_callable=AsyncMock,
        return_value=_make_expert(pod_id=None),
    )

    response = client.patch("/experts/expert-1/pod", json={})

    assert response.status_code == 422
    mock_assign.assert_not_awaited()


def test_assign_pod_unknown_expert_returns_404(
    mocker: pytest_mock.MockerFixture,
) -> None:
    mocker.patch(
        "backend.api.features.experts.routes.experts_db.assign_pod",
        new_callable=AsyncMock,
        side_effect=experts_db.ExpertNotFoundError("nope"),
    )

    response = client.patch("/experts/nope/pod", json={"pod_id": "pod-1"})

    assert response.status_code == 404
    assert response.json()["detail"] == "Expert or pod not found"


def test_assign_pod_unknown_pod_returns_404(
    mocker: pytest_mock.MockerFixture,
) -> None:
    mocker.patch(
        "backend.api.features.experts.routes.experts_db.assign_pod",
        new_callable=AsyncMock,
        side_effect=experts_db.ExpertPodNotFoundError("nope"),
    )

    response = client.patch("/experts/expert-1/pod", json={"pod_id": "nope"})

    assert response.status_code == 404
    assert response.json()["detail"] == "Expert or pod not found"


# ─── Setup items ───────────────────────────────────────────────────────


def test_list_expert_setup_items_is_not_swallowed_by_the_expert_route(
    mocker: pytest_mock.MockerFixture,
) -> None:
    item = ExpertSetupItem(
        expert_id="expert-1",
        expert_name="Maria",
        expert_avatar_url=None,
        workflow_id="wf-1",
        workflow_name="SEO Audit",
        library_agent_id="library-agent-1",
        providers=["notion"],
        resolution="connect",
    )
    mock_list = mocker.patch(
        "backend.api.features.experts.routes.expert_setup.list_setup_items",
        new_callable=AsyncMock,
        return_value=[item],
    )

    response = client.get("/experts/setup")

    assert response.status_code == 200
    assert response.json()[0]["resolution"] == "connect"
    assert response.json()[0]["providers"] == ["notion"]
    mock_list.assert_awaited_once()


# --- Computer -----------------------------------------------------------------


def test_get_expert_computer_describes_the_experts_boxes(
    mocker: pytest_mock.MockerFixture,
    test_user_id: str,
) -> None:
    from backend.copilot.computer import ComputerInfo

    mocker.patch(
        "backend.api.features.experts.routes.experts_db.get_expert",
        new_callable=AsyncMock,
        return_value=_make_expert(),
    )
    describe = mocker.patch(
        "backend.api.features.experts.routes.describe_computer",
        new_callable=AsyncMock,
        return_value=ComputerInfo(
            owner_kind="expert", owner_id="expert-1", e2b_active=True
        ),
    )

    response = client.get("/experts/expert-1/computer")

    assert response.status_code == 200
    body = response.json()
    assert body["owner_kind"] == "expert" and body["owner_id"] == "expert-1"
    owner, mounts = describe.await_args.args
    assert owner.kind == "expert" and owner.id == "expert-1"
    assert set(mounts) == {"/home/user/workspace", "/home/user/shared"}


def test_get_expert_computer_unknown_expert_returns_404(
    mocker: pytest_mock.MockerFixture,
) -> None:
    mocker.patch(
        "backend.api.features.experts.routes.experts_db.get_expert",
        new_callable=AsyncMock,
        return_value=None,
    )
    assert client.get("/experts/nope/computer").status_code == 404


def test_start_expert_desktop_returns_the_stream(
    mocker: pytest_mock.MockerFixture,
) -> None:
    from backend.blocks.desktop._api import DesktopStream

    mocker.patch(
        "backend.api.features.experts.routes.experts_db.get_expert",
        new_callable=AsyncMock,
        return_value=_make_expert(),
    )
    config = mocker.patch("backend.api.features.experts.routes.ChatConfig")
    config.return_value.active_e2b_api_key = "e2b-key"
    open_desktop = mocker.patch(
        "backend.api.features.experts.routes.open_desktop_from_ui",
        new_callable=AsyncMock,
        return_value=(
            DesktopStream(url="https://6080-sbx.e2b.app/vnc.html", sandbox_id="sbx"),
            True,
            True,
        ),
    )

    response = client.post("/experts/expert-1/computer/desktop")

    assert response.status_code == 200
    assert response.json()["url"] == "https://6080-sbx.e2b.app/vnc.html"
    owner = open_desktop.await_args.args[0]
    assert owner.kind == "expert" and owner.id == "expert-1"


def test_start_expert_desktop_failure_is_a_502_with_a_fixed_message(
    mocker: pytest_mock.MockerFixture,
) -> None:
    mocker.patch(
        "backend.api.features.experts.routes.experts_db.get_expert",
        new_callable=AsyncMock,
        return_value=_make_expert(),
    )
    config = mocker.patch("backend.api.features.experts.routes.ChatConfig")
    config.return_value.active_e2b_api_key = "e2b-key"
    mocker.patch(
        "backend.api.features.experts.routes.open_desktop_from_ui",
        new_callable=AsyncMock,
        side_effect=RuntimeError("sandbox sbx-123 rejected by api.e2b.app"),
    )
    response = client.post("/experts/expert-1/computer/desktop")
    assert response.status_code == 502
    # The provider's words stay in the log, never in the response.
    assert response.json()["detail"] == "Failed to start the desktop."


def test_start_expert_desktop_refused_under_a_sandbox_limit_is_a_429_saying_so(
    mocker: pytest_mock.MockerFixture,
) -> None:
    mocker.patch(
        "backend.api.features.experts.routes.experts_db.get_expert",
        new_callable=AsyncMock,
        return_value=_make_expert(),
    )
    config = mocker.patch("backend.api.features.experts.routes.ChatConfig")
    config.return_value.active_e2b_api_key = "e2b-key"
    mocker.patch(
        "backend.api.features.experts.routes.open_desktop_from_ui",
        new_callable=AsyncMock,
        side_effect=SandboxLimitError("Too many sandboxes are running right now."),
    )
    response = client.post("/experts/expert-1/computer/desktop")
    assert response.status_code == 429
    assert response.json()["detail"] == "Too many sandboxes are running right now."


def test_start_expert_desktop_past_the_usage_allowance_is_a_429_and_opens_nothing(
    mocker: pytest_mock.MockerFixture,
) -> None:
    """No turn's admission stands behind the Computer tab's open, so the route
    itself must refuse a box on the platform's E2B key once the allowance is spent."""
    mocker.patch(
        "backend.api.features.experts.routes.experts_db.get_expert",
        new_callable=AsyncMock,
        return_value=_make_expert(),
    )
    config = mocker.patch("backend.api.features.experts.routes.ChatConfig")
    config.return_value.active_e2b_api_key = "e2b-key"
    mocker.patch(
        "backend.copilot.computer.platform_spend_refusal",
        new_callable=AsyncMock,
        return_value="You've reached your daily usage limit.",
    )
    mocker.patch("backend.copilot.computer._charge_box_time", new_callable=AsyncMock)
    open_desktop = mocker.patch(
        "backend.copilot.computer.open_desktop", new_callable=AsyncMock
    )
    response = client.post("/experts/expert-1/computer/desktop")
    assert response.status_code == 429
    assert response.json()["detail"] == "You've reached your daily usage limit."
    open_desktop.assert_not_awaited()


def test_start_expert_desktop_without_e2b_is_503(
    mocker: pytest_mock.MockerFixture,
) -> None:
    mocker.patch(
        "backend.api.features.experts.routes.experts_db.get_expert",
        new_callable=AsyncMock,
        return_value=_make_expert(),
    )
    config = mocker.patch("backend.api.features.experts.routes.ChatConfig")
    config.return_value.active_e2b_api_key = None
    assert client.post("/experts/expert-1/computer/desktop").status_code == 503


def test_existing_custom_avatar_can_be_kept_without_review(mocker):
    expert = _make_expert(avatar_url="https://example.com/old.png")
    mocker.patch(
        "backend.api.features.experts.routes.experts_db.get_expert",
        new_callable=AsyncMock,
        return_value=expert,
    )
    mocker.patch(
        "backend.api.features.experts.routes.experts_db.update_avatar",
        new_callable=AsyncMock,
        return_value=expert,
    )
    response = client.patch(
        "/experts/expert-1/avatar", json={"avatar_url": expert.avatar_url}
    )
    assert response.status_code == 200


# ─── Approval mode ─────────────────────────────────────────────────────


@pytest.fixture
def auto_mode_on(mocker: pytest_mock.MockerFixture) -> AsyncMock:
    return mocker.patch(
        "backend.api.features.experts.routes.is_feature_enabled",
        new_callable=AsyncMock,
        return_value=True,
    )


def test_update_expert_mode_returns_updated_expert(
    mocker: pytest_mock.MockerFixture,
    test_user_id: str,
    auto_mode_on: AsyncMock,
) -> None:
    mock_update = mocker.patch(
        "backend.api.features.experts.routes.experts_db.update_autopilot_mode",
        new_callable=AsyncMock,
        return_value=_make_expert(autopilot_mode="ask_first"),
    )

    response = client.patch(
        "/experts/expert-1/mode", json={"autopilot_mode": "ask_first"}
    )

    assert response.status_code == 200
    assert response.json()["autopilot_mode"] == "ask_first"
    mock_update.assert_awaited_once_with(test_user_id, "expert-1", "ask_first")


def test_update_expert_mode_null_restores_platform_default(
    mocker: pytest_mock.MockerFixture,
    test_user_id: str,
    auto_mode_on: AsyncMock,
) -> None:
    mock_update = mocker.patch(
        "backend.api.features.experts.routes.experts_db.update_autopilot_mode",
        new_callable=AsyncMock,
        return_value=_make_expert(autopilot_mode=None),
    )

    response = client.patch("/experts/expert-1/mode", json={"autopilot_mode": None})

    assert response.status_code == 200
    assert response.json()["autopilot_mode"] is None
    mock_update.assert_awaited_once_with(test_user_id, "expert-1", None)


def test_update_expert_mode_rejects_an_unknown_mode(
    mocker: pytest_mock.MockerFixture,
    auto_mode_on: AsyncMock,
) -> None:
    mock_update = mocker.patch(
        "backend.api.features.experts.routes.experts_db.update_autopilot_mode",
        new_callable=AsyncMock,
    )

    response = client.patch("/experts/expert-1/mode", json={"autopilot_mode": "yolo"})

    assert response.status_code == 422
    mock_update.assert_not_awaited()


def test_update_expert_mode_rejects_a_body_without_a_mode(
    mocker: pytest_mock.MockerFixture,
    auto_mode_on: AsyncMock,
) -> None:
    """Only an explicit null clears the default; an empty body is not a clear."""
    mock_update = mocker.patch(
        "backend.api.features.experts.routes.experts_db.update_autopilot_mode",
        new_callable=AsyncMock,
    )

    response = client.patch("/experts/expert-1/mode", json={})

    assert response.status_code == 422
    mock_update.assert_not_awaited()


def test_update_expert_mode_not_found_returns_404(
    mocker: pytest_mock.MockerFixture,
    auto_mode_on: AsyncMock,
) -> None:
    """Templates, archived and other users' experts all read as missing."""
    mocker.patch(
        "backend.api.features.experts.routes.experts_db.update_autopilot_mode",
        new_callable=AsyncMock,
        side_effect=experts_db.ExpertNotFoundError("expert-1"),
    )

    response = client.patch(
        "/experts/expert-1/mode", json={"autopilot_mode": "unsupervised"}
    )

    assert response.status_code == 404


def test_update_expert_mode_is_refused_while_the_flag_is_off(
    mocker: pytest_mock.MockerFixture,
) -> None:
    """Not a 404: the UI needs to tell the expert apart from the feature."""
    mocker.patch(
        "backend.api.features.experts.routes.is_feature_enabled",
        new_callable=AsyncMock,
        return_value=False,
    )
    mock_update = mocker.patch(
        "backend.api.features.experts.routes.experts_db.update_autopilot_mode",
        new_callable=AsyncMock,
    )

    response = client.patch(
        "/experts/expert-1/mode", json={"autopilot_mode": "ask_first"}
    )

    assert response.status_code == 403
    assert response.json()["detail"] == "feature_disabled"
    mock_update.assert_not_awaited()
