"""Who may list an organization's invitations, end to end through the real app
and Postgres: its owner, admins and billing managers. A billing manager reads
the list, expired ones included, and does nothing with it."""

from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta

import httpx
import pytest
import pytest_asyncio
from prisma.models import OrgInvitation
from pydantic import BaseModel

from backend.api.request_path.conftest import Account, Accounts
from backend.data.db import prisma

pytestmark = pytest.mark.asyncio(loop_scope="session")

EVERYTHING = {"include_expired": "true"}


class Company(BaseModel):
    owner: Account
    admin: Account
    billing: Account
    member: Account
    stranger: Account
    org_id: str
    general: str
    finance: str
    waiting: str
    expired: str

    def path(self, rest: str = "") -> str:
        return f"/api/orgs/{self.org_id}/invitations{rest}"

    def headers(self, person: Account) -> dict[str, str]:
        return person.headers(self.org_id, self.general)


@pytest.fixture(autouse=True)
def organizations_on(monkeypatch: pytest.MonkeyPatch, no_schedules: None) -> None:
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")


@pytest_asyncio.fixture(loop_scope="session")
async def company(accounts: Accounts) -> AsyncIterator[Company]:
    owner, admin, billing, member, stranger = [
        await accounts.personal() for _ in range(5)
    ]
    org_id, general = await accounts.team_org(owner)
    for person in (admin, billing, member):
        await accounts.join(person, org_id, general)
    for person, role in ((admin, "isAdmin"), (billing, "isBillingManager")):
        await prisma.orgmember.update_many(
            where={"orgId": org_id, "userId": person.user_id}, data={role: True}
        )
    # A private team only its admin is in.
    finance = await accounts.team(org_id, admin)
    await prisma.team.update(where={"id": finance}, data={"joinPolicy": "PRIVATE"})
    waiting = await _invitation(org_id, [general, finance], owner, days=3)
    expired = await _invitation(org_id, [general], owner, days=-3)
    yield Company(
        owner=owner,
        admin=admin,
        billing=billing,
        member=member,
        stranger=stranger,
        org_id=org_id,
        general=general,
        finance=finance,
        waiting=waiting.id,
        expired=expired.id,
    )


async def test_a_billing_manager_reads_who_is_invited_as_an_admin_does(
    api: httpx.AsyncClient, company: Company
) -> None:
    async def listed(person: Account, params: dict[str, str]) -> httpx.Response:
        answered = await api.get(
            company.path(), params=params, headers=company.headers(person)
        )
        assert answered.status_code == 200, answered.text
        return answered

    by_owner = await listed(company.owner, EVERYTHING)
    by_admin = await listed(company.admin, EVERYTHING)
    by_billing = await listed(company.billing, EVERYTHING)
    still_waiting = await listed(company.billing, {})

    assert by_billing.json() == by_admin.json() == by_owner.json()
    assert {row["id"] for row in by_billing.json()} == {
        company.waiting,
        company.expired,
    }
    [row] = still_waiting.json()
    assert row["id"] == company.waiting
    # With the teams they would join, one the billing manager isn't in too.
    assert row["team_ids"] == [company.general, company.finance]
    # Everything it says about one: no link, and no token, which is all a
    # link needs.
    assert {key for row in by_billing.json() for key in row} == {
        "id",
        "email",
        "is_admin",
        "is_billing_manager",
        "expires_at",
        "created_at",
        "team_ids",
        "invited_by",
        "invited_by_user_id",
        "teams",
    }
    for row in await _rows(company):
        assert row.token not in by_billing.text


async def test_each_says_who_sent_it_and_names_its_teams(
    api: httpx.AsyncClient, accounts: Accounts, company: Company
) -> None:
    open_team = await accounts.team(company.org_id, company.owner)
    board = await accounts.team(company.org_id, company.admin)
    deleted = await accounts.team(company.org_id, company.owner)
    for team_id, name in ((open_team, "Sales"), (board, "Board"), (deleted, "Old")):
        await prisma.team.update(where={"id": team_id}, data={"name": name})
    await prisma.team.update(where={"id": board}, data={"joinPolicy": "PRIVATE"})
    await prisma.team.update(
        where={"id": deleted}, data={"archivedAt": datetime.now(UTC)}
    )
    elsewhere, _ = await accounts.team_org(company.stranger)
    other = await accounts.team(elsewhere, company.stranger)
    await prisma.user.update(
        where={"id": company.owner.user_id}, data={"name": "Olive Owner"}
    )
    teams = [board, deleted, other, open_team]
    by_admin = await _invitation(company.org_id, teams, company.admin, days=2)

    async def told(
        person: Account,
    ) -> dict[str, tuple[str, str | None, list[object]]]:
        answered = await api.get(
            company.path(), params=EVERYTHING, headers=company.headers(person)
        )
        assert answered.status_code == 200, answered.text
        return {
            row["id"]: (
                row["invited_by_user_id"],
                row["invited_by"],
                [(t["id"], t["name"], t["is_private"]) for t in row["teams"]],
            )
            for row in answered.json()
        }

    general = await prisma.team.find_unique_or_raise(where={"id": company.general})
    finance = await prisma.team.find_unique_or_raise(where={"id": company.finance})
    in_general = [(general.id, general.name, False)]
    # The admin gave no name, so goes by the address the member list shows.
    address = f"{company.admin.user_id}@example.com"
    # Board is private, and only the admin is in it.
    in_two = [(board, "Board", True), (open_team, "Sales", False)]
    expected = {
        company.waiting: (
            company.owner.user_id,
            "Olive Owner",
            [*in_general, (finance.id, finance.name, True)],
        ),
        company.expired: (company.owner.user_id, "Olive Owner", in_general),
        by_admin.id: (company.admin.user_id, address, in_two),
    }
    for person in (company.owner, company.admin, company.billing):
        assert await told(person) == expected

    # A sender who is no member any more and has no name stays unnamed: their address
    # is for the member list only. Of a deleted account, only the id is left.
    for sender in (company.stranger.user_id, "erased"):
        await prisma.orginvitation.update(
            where={"id": by_admin.id}, data={"invitedByUserId": sender}
        )
        told_now = await told(company.billing)
        assert told_now[by_admin.id] == (sender, None, in_two)


async def test_a_billing_manager_does_nothing_with_an_invitation(
    api: httpx.AsyncClient, company: Company
) -> None:
    before = [row.model_dump() for row in await _rows(company)]
    headers = company.headers(company.billing)
    calls: list[tuple[str, str, dict[str, object] | None]] = [
        ("POST", company.path(), {"email": "new@example.com"}),
        *[
            call
            for invitation_id in (company.waiting, company.expired)
            for call in (
                ("POST", company.path(f"/{invitation_id}/resend"), None),
                ("DELETE", company.path(f"/{invitation_id}"), None),
                ("POST", f"/api/invitations/by-id/{invitation_id}/accept", None),
                ("POST", f"/api/invitations/by-id/{invitation_id}/decline", None),
            )
        ],
    ]

    for method, path, body in calls:
        answered = await api.request(method, path, json=body, headers=headers)
        assert answered.status_code in (403, 404), (method, path, answered.text)

    assert [row.model_dump() for row in await _rows(company)] == before


async def test_nobody_else_reads_who_is_invited(
    api: httpx.AsyncClient, company: Company
) -> None:
    """A plain member, someone in another organization, a billing manager of
    another one, and one who was this one's until a moment ago."""

    async def refused(person: Account, **headers: str) -> None:
        for params in ({}, EVERYTHING):
            answered = await api.get(
                company.path(),
                params=params,
                headers=headers or company.headers(person),
            )
            assert answered.status_code == 403, answered.text
            assert company.waiting not in answered.text

    await refused(company.member)
    await refused(company.stranger)
    # Theirs to read in their own organization is not theirs to read here.
    await refused(company.stranger, **company.stranger.headers())

    removed = await api.delete(
        f"/api/orgs/{company.org_id}/members/{company.billing.user_id}",
        headers=company.headers(company.owner),
    )
    assert removed.status_code == 204, removed.text
    await refused(company.billing)


async def test_whose_billing_role_was_taken_away_reads_it_no_more(
    api: httpx.AsyncClient, company: Company
) -> None:
    headers = company.headers(company.billing)
    assert (await api.get(company.path(), headers=headers)).status_code == 200
    changed = await api.patch(
        f"/api/orgs/{company.org_id}/members/{company.billing.user_id}",
        json={"is_billing_manager": False},
        headers=company.headers(company.owner),
    )
    assert changed.status_code == 200, changed.text

    refused = await api.get(company.path(), headers=headers)
    assert refused.status_code == 403, refused.text


async def _invitation(
    org_id: str, team_ids: list[str], inviter: Account, *, days: int
) -> OrgInvitation:
    return await prisma.orginvitation.create(
        data={
            "orgId": org_id,
            "email": f"invited-{days}@example.com",
            "invitedByUserId": inviter.user_id,
            "expiresAt": datetime.now(UTC) + timedelta(days=days),
            "teamIds": team_ids,
        }
    )


async def _rows(company: Company) -> list[OrgInvitation]:
    return await prisma.orginvitation.find_many(
        where={"orgId": company.org_id}, order={"id": "asc"}
    )
