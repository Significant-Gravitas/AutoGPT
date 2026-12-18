"""v1's routes on the organization's workflows and runs, and the dependency
they share, `require_permission_in_organization`.

Every member's role in the organization and its teams covers these, a billing
manager's included (`../resource_roles_db_test.py` checks it against
Postgres). What the dependency adds is the organization: a credential that
names none acts in its owner's personal one.
"""

import inspect
from datetime import UTC, datetime
from unittest.mock import AsyncMock

import pytest
import pytest_mock
from fastapi import HTTPException
from fastapi.dependencies.models import Dependant
from fastapi.routing import APIRoute
from prisma.enums import APIKeyPermission

from backend.api.external.middleware import require_permission_in_organization
from backend.api.external.v1.app import v1_app
from backend.data.auth.base import APIAuthorizationInfo

RESOURCE_CHECK = require_permission_in_organization().__code__

# The v1 routes that run or change the organization's workflows and runs, a
# single block's run included.
RESOURCE_ROUTES = {
    "POST /blocks/{block_id}/execute",
    "POST /graphs",
    "POST /graphs/{graph_id}/execute/{graph_version}",
    "GET /graphs/{graph_id}/executions/{graph_exec_id}/results",
    "POST /tools/run-agent",
}


def _auth(organization_id: str | None, team_id: str | None = None):
    return APIAuthorizationInfo(
        user_id="user-1",
        scopes=list(APIKeyPermission),
        type="api_key",
        created_at=datetime.now(UTC),
        organization_id=organization_id,
        team_id_restriction=team_id,
    )


def test_these_routes_and_no_other_go_through_the_resource_check():
    checked = {key for key, route in _routes() if _uses_the_check(route.dependant)}

    assert checked == RESOURCE_ROUTES


@pytest.mark.parametrize("team_id", [None, "team-1"], ids=["org home", "team"])
async def test_a_credential_in_an_organization_acts_there(
    mocker: pytest_mock.MockFixture, team_id: str | None
):
    """Whatever its owner's role there: no role is read."""
    default_team = mocker.patch(
        "backend.api.external.middleware.get_user_default_team",
        new_callable=AsyncMock,
    )
    auth = _auth("org-1", team_id)

    assert await require_permission_in_organization()(auth=auth) is auth
    default_team.assert_not_awaited()


async def test_a_credential_without_an_organization_acts_in_the_personal_one(
    mocker: pytest_mock.MockFixture,
):
    mocker.patch(
        "backend.api.external.middleware.get_user_default_team",
        new_callable=AsyncMock,
        return_value=("personal-org", "personal-team"),
    )

    bound = await require_permission_in_organization()(auth=_auth(None))

    assert (bound.organization_id, bound.team_id_restriction) == ("personal-org", None)


async def test_a_credential_without_an_organization_is_refused_without_a_personal_one(
    mocker: pytest_mock.MockFixture,
):
    mocker.patch(
        "backend.api.external.middleware.get_user_default_team",
        new_callable=AsyncMock,
        return_value=(None, None),
    )

    with pytest.raises(HTTPException) as raised:
        await require_permission_in_organization()(auth=_auth(None))

    assert raised.value.status_code == 403


def _routes():
    for route in v1_app.routes:
        if isinstance(route, APIRoute):
            for method in route.methods:
                yield f"{method} {route.path}", route


def _uses_the_check(dependant: Dependant) -> bool:
    return any(
        (inspect.isfunction(dep.call) and dep.call.__code__ is RESOURCE_CHECK)
        or _uses_the_check(dep)
        for dep in dependant.dependencies
    )
