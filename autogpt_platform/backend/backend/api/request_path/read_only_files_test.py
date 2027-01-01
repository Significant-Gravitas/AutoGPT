"""Files once an organization's plan has ended, end to end through the real app: what is
there still opens, its preview too, and nothing is added. An organization that never had
a plan, and a person without one of their own, get no preview, as before."""

import uuid
from collections.abc import AsyncIterator, Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import AsyncMock

import httpx
import pytest
import pytest_asyncio
from prisma.types import OrganizationSubscriptionCreateInput
from pydantic import BaseModel
from pytest_mock import MockerFixture

from backend.api.request_path.conftest import Account, Accounts
from backend.data.db import prisma
from backend.data.org_plan import forget_org_plan
from backend.util.workspace_storage import LocalWorkspaceStorage

pytestmark = pytest.mark.asyncio(loop_scope="session")

TEXT = b"Holiday list"


class Company(BaseModel):
    owner: Account
    member: Account
    org_id: str
    general: str

    def headers(self, person: Account) -> dict[str, str]:
        return person.headers(self.org_id, self.general)


@pytest.fixture(autouse=True)
def plans_count(
    monkeypatch: pytest.MonkeyPatch,
    no_schedules: None,
    real_entitlement: None,
    set_platform_payment: Callable[[bool], None],
) -> None:
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")
    set_platform_payment(True)


@pytest.fixture(autouse=True)
def files_kept_here(mocker: MockerFixture, tmp_path: Path) -> None:
    storage = LocalWorkspaceStorage(str(tmp_path))
    for where in (
        "backend.util.workspace.get_workspace_storage",
        "backend.api.features.workspace.routes.get_workspace_storage",
        "backend.api.features.workspace.preview.get_workspace_storage",
    ):
        mocker.patch(where, return_value=storage)
    mocker.patch("backend.util.workspace.scan_content_safe", AsyncMock())


@pytest_asyncio.fixture(loop_scope="session")
async def company(accounts: Accounts) -> AsyncIterator[Company]:
    """An organization with a plan, and a member with no plan of their own."""
    owner, member = await accounts.personal(), await accounts.personal()
    org_id, general = await accounts.team_org(owner)
    await accounts.join(member, org_id, general)
    company = Company(owner=owner, member=member, org_id=org_id, general=general)
    await _plan(company, days=30)
    yield company
    await _no_plan(company)


async def test_a_file_still_opens_once_the_plan_has_ended(
    api: httpx.AsyncClient, company: Company
) -> None:
    headers = company.headers(company.member)
    file_id = await _uploaded(api, headers)
    assert (await _preview(api, file_id, headers)).status_code == 200

    await _plan(company, days=-1)

    shown = await _preview(api, file_id, headers)
    assert (shown.status_code, shown.content) == (200, TEXT)
    whole = await api.get(f"/api/workspace/files/{file_id}/download", headers=headers)
    assert whole.status_code == 200, whole.text
    # Read-only: nothing new.
    refused = await _upload(api, headers)
    assert refused.status_code == 402, refused.text


async def test_only_its_own_reader_opens_it(
    api: httpx.AsyncClient, accounts: Accounts, company: Company
) -> None:
    """The ended plan lets nobody at a file they couldn't open before."""
    file_id = await _uploaded(api, company.headers(company.member))
    stranger = await accounts.personal()
    await _plan(company, days=-1)

    for person, status in ((company.owner, 404), (stranger, 403)):
        answered = await _preview(api, file_id, company.headers(person))
        assert answered.status_code == status, answered.text
    await prisma.orgmember.update_many(
        where={"orgId": company.org_id, "userId": company.member.user_id},
        data={"status": "SUSPENDED"},
    )
    answered = await _preview(api, file_id, company.headers(company.member))
    assert answered.status_code == 403, answered.text


async def test_a_plan_called_off_did_not_end(
    api: httpx.AsyncClient, company: Company
) -> None:
    headers = company.headers(company.member)
    file_id = await _uploaded(api, headers)
    await _plan(company, days=-1, status="canceled")

    refused = await _preview(api, file_id, headers)
    assert refused.status_code == 402, refused.text


@pytest.mark.parametrize("closed", ["deletedAt", "archivedAt", "left the team"])
async def test_the_ended_plan_opens_nothing_that_is_closed(
    api: httpx.AsyncClient, accounts: Accounts, company: Company, closed: str
) -> None:
    """An organization that is gone or archived, and a team the person has left."""
    member = company.member
    team = await accounts.team(company.org_id, member)
    headers = member.headers(company.org_id, team)
    file_id = await _uploaded(api, headers)
    await _plan(company, days=-1)
    assert (await _preview(api, file_id, headers)).status_code == 200

    if closed == "deletedAt":
        await prisma.organization.update(
            where={"id": company.org_id}, data={"deletedAt": datetime.now(UTC)}
        )
    elif closed == "archivedAt":
        await prisma.organization.update(
            where={"id": company.org_id}, data={"archivedAt": datetime.now(UTC)}
        )
    else:
        await prisma.teammember.delete_many(where={"teamId": team})
    forget_org_plan(company.org_id)

    refused = await _preview(api, file_id, headers)
    assert refused.status_code == 403, refused.text


async def test_without_a_plan_that_ended_there_is_no_preview(
    api: httpx.AsyncClient, company: Company
) -> None:
    member = company.member
    file_id = await _uploaded(api, company.headers(member))
    await prisma.user.update(
        where={"id": member.user_id}, data={"subscriptionTier": "BUSINESS"}
    )
    own = await _uploaded(api, member.headers())
    await prisma.user.update(
        where={"id": member.user_id}, data={"subscriptionTier": "NO_TIER"}
    )
    await _plan(company, days=-1)

    # Their own file needs their own plan, and the company's end doesn't open it.
    assert (await _preview(api, own, member.headers())).status_code == 402
    through = await _preview(api, own, company.headers(member))
    assert through.status_code == 404, through.text

    await _no_plan(company)
    refused = await _preview(api, file_id, company.headers(member))
    assert refused.status_code == 402, refused.text


async def _plan(company: Company, *, days: int, status: str = "active") -> None:
    """*company*'s plan, with *days* until its end date, or since."""
    await _no_plan(company)
    plan: OrganizationSubscriptionCreateInput = {
        "organizationId": company.org_id,
        "planTier": "BUSINESS",
        "status": status,
        "seats": 6,
        "endsAt": datetime.now(UTC) + timedelta(days=days),
    }
    await prisma.organizationsubscription.create(data=plan)
    forget_org_plan(company.org_id)


async def _no_plan(company: Company) -> None:
    await prisma.organizationsubscription.delete_many(
        where={"organizationId": company.org_id}
    )
    forget_org_plan(company.org_id)


async def _upload(api: httpx.AsyncClient, headers: dict[str, str]) -> httpx.Response:
    return await api.post(
        "/api/workspace/files/upload",
        files={"file": (f"{uuid.uuid4().hex}.txt", TEXT, "text/plain")},
        headers=headers,
    )


async def _uploaded(api: httpx.AsyncClient, headers: dict[str, str]) -> str:
    uploaded = await _upload(api, headers)
    assert uploaded.status_code == 200, uploaded.text
    return uploaded.json()["file_id"]


async def _preview(
    api: httpx.AsyncClient, file_id: str, headers: dict[str, str]
) -> httpx.Response:
    return await api.get(f"/api/workspace/files/{file_id}/preview", headers=headers)
