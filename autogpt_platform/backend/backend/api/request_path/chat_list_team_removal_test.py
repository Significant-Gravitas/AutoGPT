"""At an organization's home the chat list takes in the chats of the teams
the reader is active in, and of no other, end to end through the real app
and database. A person being taken out of a team is no longer active in it
from the removal's first step, while their chats there stay until a later
step deletes them: in between, neither the list nor the sidebar's groups show
those chats."""

import asyncio

import httpx
import pytest

from backend.api.features.orgs import member_removal
from backend.api.request_path.conftest import Account, Accounts
from backend.copilot.model import create_chat_session
from backend.data.db import prisma
from backend.util.testing import cancel_left_running

pytestmark = pytest.mark.asyncio(loop_scope="session")


@pytest.fixture
def organizations_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")


def _at_home(account: Account, org_id: str) -> dict[str, str]:
    """A call at the organization's home: no team named."""
    return {**account.signed_in(), "X-Org-Id": org_id}


async def _listed(api: httpx.AsyncClient, headers: dict[str, str]) -> set[str]:
    listed = await api.get("/api/chat/sessions", params={"limit": 100}, headers=headers)
    assert listed.status_code == 200, listed.text
    return {chat["id"] for chat in listed.json()["sessions"]}


async def _grouped(api: httpx.AsyncClient, headers: dict[str, str]) -> set[str]:
    grouped = await api.get(
        "/api/chat/session-groups", params={"limit": 100}, headers=headers
    )
    assert grouped.status_code == 200, grouped.text
    return {
        chat["id"] for group in grouped.json()["groups"] for chat in group["sessions"]
    }


async def test_a_person_being_taken_out_of_a_team_no_longer_lists_its_chats(
    api: httpx.AsyncClient,
    accounts: Accounts,
    organizations_on: None,
    no_schedules: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    owner = await accounts.personal()
    org_id, general = await accounts.team_org(owner)
    member = await accounts.personal()
    await accounts.join(member, org_id, general)
    team = await accounts.team(org_id, member)
    chats = {
        where: (
            await create_chat_session(
                member.user_id,
                dry_run=False,
                organization_id=org_id,
                team_id=team_id,
            )
        ).session_id
        for where, team_id in (("home", None), ("general", general), ("team", team))
    }
    before = await _listed(api, _at_home(member, org_id))

    # The removal, held after its first step (their membership suspended)
    # and before the step that deletes their chats there.
    held, go_on = asyncio.Event(), asyncio.Event()
    clear_their_part = member_removal._clear_their_part

    async def clear_once_let_go(*args, **kwargs) -> None:
        held.set()
        await go_on.wait()
        await clear_their_part(*args, **kwargs)

    monkeypatch.setattr(member_removal, "_clear_their_part", clear_once_let_go)
    removal = asyncio.create_task(
        api.delete(
            f"/api/orgs/{org_id}/workspaces/{team}/members/{member.user_id}",
            headers=_at_home(owner, org_id),
        )
    )
    try:
        await asyncio.wait_for(held.wait(), timeout=60)
        membership = await prisma.teammember.find_first(
            where={"teamId": team, "userId": member.user_id}
        )
        kept = await prisma.chatsession.find_unique(where={"id": chats["team"]})
        during = await _listed(api, _at_home(member, org_id))
        during_grouped = await _grouped(api, _at_home(member, org_id))
        naming_the_team = await api.get(
            "/api/chat/sessions", headers=member.headers(org_id, team)
        )
        go_on.set()
        removed = await asyncio.wait_for(removal, timeout=120)
    finally:
        go_on.set()
        await cancel_left_running(removal)
    after = await _listed(api, _at_home(member, org_id))

    assert {
        "listed before": before,
        "their membership while held": membership and membership.status,
        "their chat in the team, still stored": kept is not None,
        "listed while held": during,
        "grouped while held": during_grouped,
        "listing the team while held": naming_the_team.status_code,
        "the removal": removed.status_code,
        "listed after": after,
    } == {
        "listed before": set(chats.values()),
        "their membership while held": "SUSPENDED",
        "their chat in the team, still stored": True,
        "listed while held": {chats["home"], chats["general"]},
        "grouped while held": {chats["home"], chats["general"]},
        # The request's context refuses a team they aren't active in.
        "listing the team while held": 403,
        "the removal": 204,
        "listed after": {chats["home"], chats["general"]},
    }
