"""A v2 key deletes a run, a library folder or a preset as the web app lets
its owner delete it, where the item lives, end to end through the real app:
a member whose role in the team can't delete it there gets the same refusal
through their key, the team's admin deletes it, and an admin being taken out
of the team, their membership suspended as a removal's first step leaves it,
is refused, by the delete's own check under the scope's locks when that
happens after the delete found the item.
"""

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from types import ModuleType
from typing import Literal

import httpx
import pytest
import pytest_asyncio
from prisma.enums import APIKeyPermission
from pydantic import BaseModel

from backend.api.external.v2 import runs as v2_runs
from backend.api.external.v2.library import folders as v2_folders
from backend.api.external.v2.library import presets as v2_presets
from backend.api.request_path.conftest import LOCK_WAIT, Account, Accounts
from backend.data import execution as execution_db
from backend.data.auth import api_key
from backend.data.db import prisma
from backend.data.tenancy import TEAM_ROLE_REFUSAL

pytestmark = pytest.mark.asyncio(loop_scope="session")

Kind = Literal["run", "folder", "preset"]
KINDS: list[Kind] = ["run", "folder", "preset"]
WEB_PATHS: dict[Kind, str] = {
    "run": "/api/executions/{id}",
    "folder": "/api/library/folders/{id}",
    "preset": "/api/library/presets/{id}",
}
V2_PATHS: dict[Kind, str] = {
    "run": "/api/v2/runs/{id}",
    "folder": "/api/v2/library/folders/{id}",
    "preset": "/api/v2/library/presets/{id}",
}


@pytest.fixture(autouse=True)
def organizations_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")


class Scene(BaseModel):
    """Someone in Squad, a team of a company organization, with an item of
    theirs there and a v2 key of theirs for the organization."""

    caller: Account
    org_id: str
    squad: str
    kind: Kind
    item_id: str
    key: dict[str, str]

    def delete_in_the_web_app(self, api: httpx.AsyncClient):
        return api.delete(
            WEB_PATHS[self.kind].format(id=self.item_id),
            headers=self.caller.headers(self.org_id, self.squad),
        )

    def delete_with_the_key(self, api: httpx.AsyncClient):
        return api.delete(V2_PATHS[self.kind].format(id=self.item_id), headers=self.key)

    async def suspend_in_squad(self) -> None:
        await prisma.teammember.update(
            where={
                "teamId_userId": {"teamId": self.squad, "userId": self.caller.user_id}
            },
            data={"status": "SUSPENDED"},
        )

    async def still_there(self) -> bool:
        where = {"id": self.item_id}
        if self.kind == "run":
            run = await prisma.agentgraphexecution.find_unique(where=where)
            return run is not None and not run.isDeleted
        if self.kind == "folder":
            folder = await prisma.libraryfolder.find_unique(where=where)
            return folder is not None and not folder.isDeleted
        preset = await prisma.agentpreset.find_unique(where=where)
        return preset is not None and not preset.isDeleted


MakeScene = Callable[..., Awaitable[Scene]]


@pytest_asyncio.fixture(loop_scope="session")
async def scene(accounts: Accounts) -> AsyncIterator[MakeScene]:
    made: list[Scene] = []

    async def make(kind: Kind, *, team_admin: bool) -> Scene:
        owner, caller = await accounts.personal(), await accounts.personal()
        org_id, general = await accounts.team_org(owner)
        await accounts.join(caller, org_id, general)
        squad = await accounts.team(org_id, owner)
        await prisma.teammember.create(
            data={
                "teamId": squad,
                "userId": caller.user_id,
                "status": "ACTIVE",
                "isAdmin": team_admin,
            }
        )
        _, plaintext = await api_key.create_api_key(
            name="v2 deletes",
            user_id=caller.user_id,
            permissions=list(APIKeyPermission),
            organization_id=org_id,
        )
        made.append(
            Scene(
                caller=caller,
                org_id=org_id,
                squad=squad,
                kind=kind,
                item_id=await _item(accounts, kind, caller, org_id, squad),
                key={"X-API-Key": plaintext},
            )
        )
        return made[-1]

    try:
        yield make
    finally:
        # A preset holds on to its workflow, which the accounts' clean-up
        # deletes.
        callers = [made_scene.caller.user_id for made_scene in made]
        await prisma.agentpreset.delete_many(where={"userId": {"in": callers}})
        await prisma.libraryfolder.delete_many(where={"userId": {"in": callers}})
        await prisma.apikey.delete_many(where={"userId": {"in": callers}})


async def _item(
    accounts: Accounts, kind: Kind, caller: Account, org_id: str, team_id: str
) -> str:
    if kind == "folder":
        folder = await prisma.libraryfolder.create(
            data={
                "userId": caller.user_id,
                "name": "Plans",
                "organizationId": org_id,
                "teamId": team_id,
            }
        )
        return folder.id
    workflow = await accounts.workflow(caller, org_id, team_id)
    if kind == "run":
        run = await execution_db.create_graph_execution(
            graph_id=workflow.graph_id,
            graph_version=1,
            starting_nodes_input=[],
            inputs={},
            user_id=caller.user_id,
            organization_id=org_id,
            team_id=team_id,
        )
        return run.id
    preset = await prisma.agentpreset.create(
        data={
            "name": "Weekly report",
            "description": "",
            "userId": caller.user_id,
            "agentGraphId": workflow.graph_id,
            "agentGraphVersion": 1,
            "organizationId": org_id,
            "teamId": team_id,
        }
    )
    return preset.id


@pytest.mark.parametrize("kind", KINDS)
async def test_a_member_who_cant_delete_it_in_the_web_app_cant_with_their_key(
    api: httpx.AsyncClient, scene: MakeScene, kind: Kind
):
    member = await scene(kind, team_admin=False)

    in_the_web_app = await member.delete_in_the_web_app(api)
    with_the_key = await member.delete_with_the_key(api)

    assert (in_the_web_app.status_code, in_the_web_app.json()["detail"]) == (
        403,
        TEAM_ROLE_REFUSAL,
    )
    assert (with_the_key.status_code, with_the_key.json()["error"]["message"]) == (
        403,
        TEAM_ROLE_REFUSAL,
    ), with_the_key.text
    assert await member.still_there()


@pytest.mark.parametrize("kind", KINDS)
async def test_the_teams_admin_deletes_it_with_their_key(
    api: httpx.AsyncClient, scene: MakeScene, kind: Kind
):
    admin = await scene(kind, team_admin=True)

    with_the_key = await admin.delete_with_the_key(api)

    assert with_the_key.status_code == 204, with_the_key.text
    assert not await admin.still_there()


# A run or a folder in a team its owner isn't active in isn't reached at all,
# as the web app's lists leave it out; a preset is, and the delete's own check
# refuses it.
SUSPENDED_ANSWER: dict[Kind, int] = {"run": 404, "folder": 404, "preset": 403}


@pytest.mark.parametrize("kind", KINDS)
async def test_an_admin_being_taken_out_of_the_team_cant_delete_it_with_their_key(
    api: httpx.AsyncClient, scene: MakeScene, kind: Kind
):
    leaving = await scene(kind, team_admin=True)
    await leaving.suspend_in_squad()

    with_the_key = await leaving.delete_with_the_key(api)

    assert with_the_key.status_code == SUSPENDED_ANSWER[kind], with_the_key.text
    assert await leaving.still_there()


# Where each delete finds its item, before its check where the item lives.
LOOKUPS: dict[Kind, tuple[ModuleType, str]] = {
    "run": (v2_runs, "_assert_own_run_in_tenant"),
    "folder": (v2_folders, "folder_in_tenant"),
    "preset": (v2_presets, "_preset_in_tenant"),
}


@pytest.mark.parametrize("kind", KINDS)
async def test_an_admin_taken_out_after_the_lookup_is_refused_by_the_deletes_check(
    api: httpx.AsyncClient,
    scene: MakeScene,
    kind: Kind,
    monkeypatch: pytest.MonkeyPatch,
):
    """The delete finds the item while its admin is still in the team, and
    they are taken out before its check: the check, under the scope's locks,
    sees their place there gone and refuses, so nothing is deleted."""
    leaving = await scene(kind, team_admin=True)
    module, name = LOOKUPS[kind]
    find = getattr(module, name)

    async def found_then_taken_out(*args, **kwargs):
        item = await find(*args, **kwargs)
        await leaving.suspend_in_squad()
        return item

    monkeypatch.setattr(module, name, found_then_taken_out)

    with_the_key = await asyncio.wait_for(leaving.delete_with_the_key(api), LOCK_WAIT)

    assert (with_the_key.status_code, with_the_key.json()["error"]["message"]) == (
        403,
        "Resource scope is inactive",
    ), with_the_key.text
    assert await leaving.still_there()
