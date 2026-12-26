"""What the v2 delete tests act on (`v2_delete_roles_test.py`,
`v2_delete_removal_test.py`): someone in Squad, a team of a company
organization, with a run, a library folder or a preset of theirs there, and a
v2 key of theirs for the organization.
"""

import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Literal

import httpx
from prisma.enums import APIKeyPermission, OrgMemberStatus
from pydantic import BaseModel

from backend.api.request_path.conftest import Account, Accounts
from backend.data import execution as execution_db
from backend.data.auth import api_key
from backend.data.db import prisma
from backend.util.json import SafeJson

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
            data={"status": OrgMemberStatus.SUSPENDED},
        )

    async def still_there(self) -> bool:
        if self.kind == "run":
            run = await prisma.agentgraphexecution.find_unique(
                where={"id": self.item_id}
            )
            return run is not None and not run.isDeleted
        if self.kind == "folder":
            folder = await prisma.libraryfolder.find_unique(where={"id": self.item_id})
            return folder is not None and not folder.isDeleted
        preset = await prisma.agentpreset.find_unique(where={"id": self.item_id})
        return preset is not None and not preset.isDeleted


MakeScene = Callable[..., Awaitable[Scene]]


@asynccontextmanager
async def scenes(accounts: Accounts) -> AsyncIterator[MakeScene]:
    """Makes scenes (`make_scene`), and once done removes what the accounts'
    clean-up can't delete before it: a preset holds on to its workflow, and a
    webhook to its maker and team."""
    made: list[Scene] = []

    async def make(kind: Kind, *, team_admin: bool, webhook: bool = False) -> Scene:
        made.append(
            await make_scene(accounts, kind, team_admin=team_admin, webhook=webhook)
        )
        return made[-1]

    try:
        yield make
    finally:
        callers = [scene.caller.user_id for scene in made]
        await prisma.agentpreset.delete_many(where={"userId": {"in": callers}})
        await prisma.integrationwebhook.delete_many(where={"userId": {"in": callers}})
        await prisma.libraryfolder.delete_many(where={"userId": {"in": callers}})
        await prisma.apikey.delete_many(where={"userId": {"in": callers}})


async def make_scene(
    accounts: Accounts, kind: Kind, *, team_admin: bool, webhook: bool = False
) -> Scene:
    """A scene whose caller is Squad's admin or a plain member of it; a
    preset's has a webhook trigger when *webhook*."""
    owner, caller = await accounts.personal(), await accounts.personal()
    org_id, general = await accounts.team_org(owner)
    await accounts.join(caller, org_id, general)
    squad = await accounts.team(org_id, owner)
    await prisma.teammember.create(
        data={
            "teamId": squad,
            "userId": caller.user_id,
            "status": OrgMemberStatus.ACTIVE,
            "isAdmin": team_admin,
        }
    )
    _, plaintext = await api_key.create_api_key(
        name="v2 deletes",
        user_id=caller.user_id,
        permissions=list(APIKeyPermission),
        organization_id=org_id,
    )
    return Scene(
        caller=caller,
        org_id=org_id,
        squad=squad,
        kind=kind,
        item_id=await _item(accounts, kind, caller, org_id, squad, webhook),
        key={"X-API-Key": plaintext},
    )


async def _item(
    accounts: Accounts,
    kind: Kind,
    caller: Account,
    org_id: str,
    team_id: str,
    webhook: bool,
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
    webhook_id = await _webhook(caller, org_id, team_id) if webhook else None
    preset = await prisma.agentpreset.create(
        data={
            "name": "Weekly report",
            "description": "",
            "userId": caller.user_id,
            "agentGraphId": workflow.graph_id,
            "agentGraphVersion": 1,
            "organizationId": org_id,
            "teamId": team_id,
            "webhookId": webhook_id,
        }
    )
    return preset.id


async def _webhook(caller: Account, org_id: str, team_id: str) -> str:
    webhook = await prisma.integrationwebhook.create(
        data={
            "userId": caller.user_id,
            "provider": "github",
            "credentialsId": "",
            "webhookType": "repo",
            "resource": "acme/plans",
            "events": ["push"],
            "config": SafeJson({}),
            "secret": uuid.uuid4().hex,
            "providerWebhookId": "",
            "organizationId": org_id,
            "teamId": team_id,
        }
    )
    return webhook.id
