"""Without organizations, an account acts only in its own personal org and, when
a request names a team, that org's default team (`backend.api.org_rollout`).

The request context reads whether its org is personal and its team the default
along with the caller's membership, so the rollout check answers from it: it
refuses every other scope as before, and reads nothing more to do so.
"""

from unittest.mock import AsyncMock

import httpx
import pytest
from pytest_mock import MockerFixture

from backend.api import org_rollout
from backend.api.features.orgs.db import get_user_default_team
from backend.api.request_path.conftest import Account, Accounts

pytestmark = pytest.mark.asyncio(loop_scope="session")

REFUSED = "Organization collaboration is not enabled for this account"


@pytest.fixture
def default_team_lookup(mocker: MockerFixture) -> AsyncMock:
    """The rollout check's own lookup of the personal org and its default
    team, still doing it, so a test can tell whether it ran."""
    return mocker.patch.object(
        org_rollout,
        "get_user_default_team",
        AsyncMock(wraps=get_user_default_team),
    )


async def test_the_personal_scope_is_served_without_looking_up_the_default_team(
    api: httpx.AsyncClient, accounts: Accounts, default_team_lookup: AsyncMock
):
    me = await accounts.personal()

    response = await api.get("/api/library/agents", headers=me.headers())

    assert response.status_code == 200, response.text
    default_team_lookup.assert_not_awaited()


async def _team_org(accounts: Accounts, me: Account) -> dict[str, str]:
    owner = await accounts.personal()
    org_id, team_id = await accounts.team_org(owner)
    await accounts.join(me, org_id, team_id)
    return {"org_id": org_id, "team_id": team_id}


async def _another_team_of_my_personal_org(
    accounts: Accounts, me: Account
) -> dict[str, str]:
    return {"org_id": me.org_id, "team_id": await accounts.team(me.org_id, me)}


async def _someone_elses_personal_org(
    accounts: Accounts, me: Account
) -> dict[str, str]:
    owner = await accounts.personal()
    await accounts.join(me, owner.org_id, owner.team_id)
    return {"org_id": owner.org_id, "team_id": owner.team_id}


@pytest.mark.parametrize(
    "scope",
    [_team_org, _another_team_of_my_personal_org, _someone_elses_personal_org],
    ids=["a team org", "another team of my personal org", "a personal org not mine"],
)
async def test_any_other_scope_is_refused_without_looking_up_the_default_team(
    api: httpx.AsyncClient,
    accounts: Accounts,
    default_team_lookup: AsyncMock,
    scope,
):
    """Each scope is one the caller is an active member of, so the request
    context accepts it, and the refusal is the rollout check's."""
    me = await accounts.personal()

    response = await api.get(
        "/api/library/agents", headers=me.headers(**await scope(accounts, me))
    )

    assert response.status_code == 403, response.text
    assert response.json()["detail"] == REFUSED
    default_team_lookup.assert_not_awaited()
