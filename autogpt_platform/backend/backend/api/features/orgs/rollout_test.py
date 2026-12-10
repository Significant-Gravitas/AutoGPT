"""Creating or converting an organization needs SHOW_ORG_SETTINGS for the
caller; every other organization route is left as it was."""

from datetime import datetime, timezone
from unittest.mock import AsyncMock

import fastapi
import fastapi.testclient
import pytest
from autogpt_libs.auth import get_request_context
from autogpt_libs.auth.jwt_utils import get_jwt_payload
from autogpt_libs.auth.models import RequestContext

from backend.api.features.orgs.model import OrgResponse
from backend.api.features.orgs.routes import router as org_router
from backend.util.feature_flag import Flag

ORG_ID = "org-personal"
REFUSED = (
    "Creating organizations is not enabled for this account. Being a member "
    "of someone else's organization doesn't enable it."
)
CREATED = OrgResponse(
    id="org-new",
    name="Acme",
    slug="acme",
    avatar_url=None,
    description=None,
    is_personal=False,
    member_count=1,
    created_at=datetime(2026, 12, 10, tzinfo=timezone.utc),
)


@pytest.fixture
def app(mocker, mock_jwt_user) -> fastapi.FastAPI:
    app = fastapi.FastAPI()
    app.include_router(org_router, prefix="/orgs")
    app.dependency_overrides[get_jwt_payload] = mock_jwt_user["get_jwt_payload"]
    owner = RequestContext(
        user_id=mock_jwt_user["user_id"],
        org_id=ORG_ID,
        team_id=None,
        is_org_owner=True,
        is_org_admin=True,
        is_org_billing_manager=False,
        is_team_admin=True,
        is_team_billing_manager=False,
        seat_status="ACTIVE",
    )
    app.dependency_overrides[get_request_context] = lambda: owner
    return app


@pytest.fixture
def org_db(mocker):
    db = mocker.patch("backend.api.features.orgs.routes.org_db")
    db.create_org = AsyncMock(return_value=CREATED)
    db.convert_personal_org = AsyncMock(return_value=CREATED)
    return db


@pytest.fixture
def posthog_answers(mocker, monkeypatch):
    """Sets what PostHog answers SHOW_ORG_SETTINGS with, with no install
    override; returns the mock so a test can see who it was asked for."""
    for name in (
        "FORCE_FLAG_SHOW_ORG_SETTINGS",
        "NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS",
        "FORCE_ALL_FLAGS",
        "NEXT_PUBLIC_FORCE_ALL_FLAGS",
    ):
        monkeypatch.delenv(name, raising=False)
    read = mocker.patch("backend.util.feature_flag._evaluate_flag_value")

    def answer(enabled: bool | None, authoritative: bool = True):
        # None: PostHog couldn't answer, so the read falls back to its default.
        # authoritative=False: PostHog answered, but for a user whose details
        # couldn't be read, so the answer isn't the account's own.
        read.side_effect = lambda key, user_id, default=None, **_: (
            (default, False) if enabled is None else (enabled, authoritative)
        )
        return read

    return answer


def _create(app: fastapi.FastAPI):
    return fastapi.testclient.TestClient(app).post(
        "/orgs", json={"name": "Acme", "slug": "acme"}
    )


def _convert(app: fastapi.FastAPI):
    return fastapi.testclient.TestClient(app).post(f"/orgs/{ORG_ID}/convert")


ROUTES = pytest.mark.parametrize(
    "call, db_call",
    [(_create, "create_org"), (_convert, "convert_personal_org")],
    ids=["create", "convert"],
)


@ROUTES
@pytest.mark.parametrize(
    "posthog, authoritative",
    [(False, True), (None, True), (True, False)],
    ids=["off", "unanswered", "on-without-the-accounts-details"],
)
def test_refused_unless_the_flag_is_on_for_the_account(
    app, org_db, posthog_answers, mock_jwt_user, call, db_call, posthog, authoritative
):
    read = posthog_answers(posthog, authoritative)

    response = call(app)

    assert response.status_code == 403
    assert response.json()["detail"] == REFUSED
    getattr(org_db, db_call).assert_not_awaited()
    read.assert_called_once()
    assert read.call_args.args[:2] == (
        Flag.SHOW_ORG_SETTINGS.value,
        mock_jwt_user["user_id"],
    )


@ROUTES
def test_allowed_when_the_flag_is_on_for_the_account(
    app, org_db, posthog_answers, call, db_call
):
    posthog_answers(True)

    response = call(app)

    assert response.status_code == 200
    assert response.json()["id"] == CREATED.id
    getattr(org_db, db_call).assert_awaited_once()


@ROUTES
@pytest.mark.parametrize(
    "forced, posthog, status",
    [("true", False, 200), ("false", True, 403)],
    ids=["forced-on", "forced-off"],
)
def test_the_install_override_decides_over_posthog(
    app, org_db, posthog_answers, monkeypatch, call, db_call, forced, posthog, status
):
    read = posthog_answers(posthog)
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", forced)

    response = call(app)

    assert response.status_code == status
    assert getattr(org_db, db_call).await_count == (1 if status == 200 else 0)
    read.assert_not_called()


def test_other_org_routes_ignore_the_flag(app, org_db, posthog_answers):
    """Existing team organizations keep working with the flag off."""
    read = posthog_answers(False)
    org_db.list_user_orgs = AsyncMock(return_value=[CREATED])
    org_db.delete_org = AsyncMock()
    client = fastapi.testclient.TestClient(app)

    assert client.get("/orgs").status_code == 200
    assert client.delete(f"/orgs/{ORG_ID}").status_code == 204
    read.assert_not_called()
