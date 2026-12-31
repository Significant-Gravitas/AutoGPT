"""Who adds and changes the workflows an organization shares with all its members,
end to end through the real app: its owner and admins, until its settings let every
member. Every member sees and runs them, and works on a copy in a team of theirs."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest
import pytest_asyncio
from prisma.enums import APIKeyPermission, OwnerType
from pydantic import BaseModel

from backend.api.features.library import db as library_db
from backend.api.request_path.conftest import Account, Accounts, Workflow
from backend.data import graph as graph_db
from backend.data import ownership
from backend.data.auth.api_key import create_api_key
from backend.data.db import prisma
from backend.data.ownership import SharedAction
from backend.executor.scheduler import GraphExecutionJobInfo
from backend.util.clients import get_scheduler_client
from backend.util.exceptions import NotAuthorizedError

pytestmark = pytest.mark.asyncio(loop_scope="session")

REFUSED = (403, ownership.ADMINS_MANAGE_IT)
MANAGERS = ("owner", "admin")
OTHERS = ("member", "billing_manager")


class Company(BaseModel):
    owner: Account
    admin: Account
    member: Account
    billing_manager: Account
    outsider: Account
    org_id: str
    team: str

    def person(self, name: str) -> Account:
        return getattr(self, name)

    def at_home(self, person: Account) -> dict[str, str]:
        """In the organization with no team open."""
        return {**person.signed_in(), "X-Org-Id": self.org_id}


@pytest.fixture(autouse=True)
def organizations_on(monkeypatch: pytest.MonkeyPatch, no_schedules: None) -> None:
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")


@pytest_asyncio.fixture(loop_scope="session")
async def company(accounts: Accounts) -> Company:
    owner, admin, member, billing, outsider = [
        await accounts.personal() for _ in range(5)
    ]
    org_id, general = await accounts.team_org(owner)
    for person in (admin, member, billing):
        await accounts.join(person, org_id, general)
    await prisma.orgmember.update_many(
        where={"orgId": org_id, "userId": admin.user_id}, data={"isAdmin": True}
    )
    await prisma.orgmember.update_many(
        where={"orgId": org_id, "userId": billing.user_id},
        data={"isBillingManager": True},
    )
    return Company(
        owner=owner,
        admin=admin,
        member=member,
        billing_manager=billing,
        outsider=outsider,
        org_id=org_id,
        team=await accounts.team(org_id, member),
    )


async def test_its_owner_and_admins_manage_them_until_every_member_may(
    api: httpx.AsyncClient, company: Company
) -> None:
    before = await _their_workflow(api, company)
    assert (await _shown(api, company, company.member)) == "ADMINS"
    for name in MANAGERS:
        await _manages(api, company, company.person(name))
    for name in OTHERS:
        await _only_reads(api, company, company.person(name), before)

    await _let(api, company, "MEMBERS")
    assert (await _shown(api, company, company.member)) == "MEMBERS"
    for name in (*MANAGERS, *OTHERS):
        await _manages(api, company, company.person(name))

    # What members made meanwhile stays; they no longer change it.
    theirs = await _made(api, company, company.member)
    await _let(api, company, "ADMINS")
    await _only_reads(api, company, company.member, theirs)
    assert (await _save(api, company, company.admin, theirs)).status_code == 200


async def test_a_member_works_on_a_copy_in_their_team(
    api: httpx.AsyncClient, company: Company
) -> None:
    theirs = await _their_workflow(api, company)
    in_the_team = company.member.headers(company.org_id, company.team)

    copy = await api.post(
        f"/api/library/agents/{theirs.library_agent_id}/fork", headers=in_the_team
    )

    assert copy.status_code == 200, copy.text
    copied = await prisma.agentgraph.find_many(where={"id": copy.json()["graph_id"]})
    assert [(row.ownerType, row.teamId) for row in copied] == [
        (OwnerType.TEAM, company.team)
    ]
    assert await prisma.agentgraph.count(where={"id": theirs.graph_id}) == 1


async def test_every_member_schedules_one_while_only_admins_change_them(
    api: httpx.AsyncClient, company: Company, monkeypatch: pytest.MonkeyPatch
) -> None:
    theirs = await _their_workflow(api, company)
    assert (await _shown(api, company, company.member)) == "ADMINS"
    add = AsyncMock(side_effect=_scheduled)
    monkeypatch.setattr(get_scheduler_client(), "add_execution_schedule", add)

    async def schedules(person: Account) -> httpx.Response:
        return await api.post(
            f"/api/graphs/{theirs.graph_id}/schedules",
            json={"name": "Mondays", "cron": "0 9 * * 1", "inputs": {}},
            headers=company.at_home(person),
        )

    for name in (*OTHERS, *MANAGERS):
        person = company.person(name)
        made = await schedules(person)
        assert made.status_code == 200, made.text
        made_for = made.json()
        assert (made_for["user_id"], made_for["organization_id"]) == (
            person.user_id,
            company.org_id,
        )
    asked = add.await_count
    assert (await schedules(company.outsider)).status_code in (403, 404)
    assert add.await_count == asked


async def test_a_change_under_way_as_the_setting_changes_follows_the_new_one(
    api: httpx.AsyncClient, company: Company, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One made outside a request, as Otto's are: a request holds the organization's
    lock from its start, so the setting waits for it."""
    theirs = await _their_workflow(api, company)
    await _let(api, company, "MEMBERS")
    in_the_library = library_db.live_resource_access_barrier

    @asynccontextmanager
    async def once_the_setting_changed(*args: Any, **more: Any) -> AsyncIterator[bool]:
        monkeypatch.setattr(library_db, "live_resource_access_barrier", in_the_library)
        await _let(api, company, "ADMINS")
        async with in_the_library(*args, **more) as allowed:
            yield allowed

    monkeypatch.setattr(
        library_db, "live_resource_access_barrier", once_the_setting_changed
    )
    with pytest.raises(NotAuthorizedError, match=ownership.ADMINS_MANAGE_IT):
        await library_db.update_library_agent(
            theirs.library_agent_id,
            company.member.user_id,
            is_favorite=True,
            organization_id=company.org_id,
        )

    entry = await prisma.libraryagent.find_unique_or_raise(
        where={"id": theirs.library_agent_id}
    )
    assert entry.isFavorite is False


async def test_who_is_not_in_the_organization_gets_nowhere(
    api: httpx.AsyncClient, company: Company
) -> None:
    theirs = await _their_workflow(api, company)
    await _let(api, company, "MEMBERS")

    for answer in (
        await _create(api, company, company.outsider, "builder"),
        await _save(api, company, company.outsider, theirs),
    ):
        assert answer.status_code in (403, 404), answer.text


@pytest.mark.parametrize("version", ["/external-api/v1/graphs", "/api/v2/graphs"])
async def test_an_api_key_adds_there_what_its_person_may(
    api: httpx.AsyncClient, company: Company, version: str
) -> None:
    for name, may in (("admin", True), ("member", False)):
        _, key = await create_api_key(
            name="company workflows",
            user_id=company.person(name).user_id,
            permissions=list(APIKeyPermission),
            organization_id=company.org_id,
        )
        answer = await api.post(
            version, json=_graph().model_dump(mode="json"), headers={"X-API-Key": key}
        )
        assert answer.is_success is may, answer.text
        if not may:
            assert answer.status_code == 403
            assert ownership.ADMINS_MANAGE_IT in answer.text


async def test_a_workflow_of_ones_own_is_given_only_by_who_may_add_there(
    api: httpx.AsyncClient, accounts: Accounts, company: Company
) -> None:
    for name, may in (("admin", True), ("member", False)):
        person = company.person(name)
        own = await prisma.agentgraph.create(
            data={
                "name": "From before",
                "userId": person.user_id,
                "organizationId": company.org_id,
            }
        )
        answer = await api.post(
            f"/api/graphs/{own.id}/give-to-team", headers=company.at_home(person)
        )
        assert answer.is_success is may, answer.text
        row = await prisma.agentgraph.find_first_or_raise(where={"id": own.id})
        assert row.ownerType == (OwnerType.ORG if may else OwnerType.USER)


async def test_only_the_owner_and_admins_change_it_and_a_change_is_recorded(
    api: httpx.AsyncClient, company: Company
) -> None:
    for name in (*OTHERS, "outsider"):
        refused = await _set(api, company, company.person(name), "MEMBERS")
        assert refused.status_code == 403, refused.text
    unknown = await _set(api, company, company.owner, "EVERYONE")
    assert unknown.status_code == 422
    await prisma.organization.update(
        where={"id": company.org_id},
        data={"settings": '{"memory": {"holdBuffer": false}}'},
    )
    for change in ("MEMBERS", "MEMBERS"):
        assert (await _set(api, company, company.admin, change)).is_success

    [row] = await prisma.auditlog.find_many(where={"entityId": company.org_id})
    assert (row.action, row.actorUserId, row.beforeJson, row.afterJson) == (
        "COMPANY_WORKFLOW_MANAGERS_CHANGED",
        company.admin.user_id,
        {"companyWorkflowManagers": "ADMINS"},
        {"companyWorkflowManagers": "MEMBERS"},
    )
    shown = (
        await api.get(
            f"/api/orgs/{company.org_id}", headers=company.at_home(company.owner)
        )
    ).json()
    assert shown["memory_hold_buffer"] is False


async def test_a_personal_organization_has_no_such_setting(
    api: httpx.AsyncClient, company: Company
) -> None:
    me = company.member

    refused = await api.patch(
        f"/api/orgs/{me.org_id}",
        json={"company_workflow_managers": "MEMBERS"},
        headers=me.headers(),
    )
    made = await api.post("/api/graphs", json=_body("builder"), headers=me.headers())

    assert refused.status_code == 400, refused.text
    assert made.status_code == 200, made.text


async def _manages(api: httpx.AsyncClient, company: Company, person: Account) -> None:
    theirs = await _their_workflow(api, company)
    for source in ("builder", "upload"):
        made = await _create(api, company, person, source)
        assert made.status_code == 200, made.text
        assert (made.json()["owner_type"], made.json()["team_id"]) == ("ORG", None)
    for change in (
        await _save(api, company, person, theirs),
        await _activate(api, company, person, theirs),
        await _favourite(api, company, person, theirs),
        await _copy_there(api, company, person, theirs),
    ):
        assert change.status_code == 200, change.text


async def _only_reads(
    api: httpx.AsyncClient, company: Company, person: Account, theirs: Workflow
) -> None:
    rows = await prisma.agentgraph.count(where={"organizationId": company.org_id})
    for refused in (
        await _create(api, company, person, "builder"),
        await _create(api, company, person, "upload"),
        await _save(api, company, person, theirs),
        await _activate(api, company, person, theirs),
        await _favourite(api, company, person, theirs),
        await _copy_there(api, company, person, theirs),
    ):
        assert (refused.status_code, refused.json()["detail"]) == REFUSED
    assert rows == await prisma.agentgraph.count(
        where={"organizationId": company.org_id}
    )
    for path in (
        f"/api/graphs/{theirs.graph_id}",
        f"/api/library/agents/{theirs.library_agent_id}",
    ):
        read = await api.get(path, headers=company.at_home(person))
        assert read.status_code == 200, read.text
    run = await ownership.shared_role_refusal(
        person.user_id, company.org_id, None, SharedAction.RUN
    )
    assert run is None


async def _their_workflow(api: httpx.AsyncClient, company: Company) -> Workflow:
    return await _made(api, company, company.owner)


async def _made(api: httpx.AsyncClient, company: Company, person: Account) -> Workflow:
    made = await _create(api, company, person, "builder")
    assert made.status_code == 200, made.text
    entry = await prisma.libraryagent.find_first_or_raise(
        where={"agentGraphId": made.json()["id"]}
    )
    return Workflow(graph_id=made.json()["id"], library_agent_id=entry.id)


async def _create(
    api: httpx.AsyncClient, company: Company, person: Account, source: str
) -> httpx.Response:
    return await api.post(
        "/api/graphs", json=_body(source), headers=company.at_home(person)
    )


async def _save(
    api: httpx.AsyncClient, company: Company, person: Account, workflow: Workflow
) -> httpx.Response:
    graph = _graph().model_copy(update={"id": workflow.graph_id})
    return await api.put(
        f"/api/graphs/{workflow.graph_id}",
        json=graph.model_dump(mode="json"),
        headers=company.at_home(person),
    )


async def _activate(
    api: httpx.AsyncClient, company: Company, person: Account, workflow: Workflow
) -> httpx.Response:
    return await api.put(
        f"/api/graphs/{workflow.graph_id}/versions/active",
        json={"active_graph_version": 1},
        headers=company.at_home(person),
    )


async def _favourite(
    api: httpx.AsyncClient, company: Company, person: Account, workflow: Workflow
) -> httpx.Response:
    path = f"/api/library/agents/{workflow.library_agent_id}"
    return await api.patch(
        path, json={"is_favorite": True}, headers=company.at_home(person)
    )


async def _copy_there(
    api: httpx.AsyncClient, company: Company, person: Account, workflow: Workflow
) -> httpx.Response:
    return await api.post(
        f"/api/library/agents/{workflow.library_agent_id}/fork",
        headers=company.at_home(person),
    )


async def _scheduled(**asked: Any) -> GraphExecutionJobInfo:
    """The scheduler's answer, once its own check, which each run repeats, lets the
    person run the workflow."""
    await graph_db.validate_graph_execution_permissions(
        user_id=asked["user_id"],
        graph_id=asked["graph_id"],
        graph_version=asked["graph_version"],
        organization_id=asked["organization_id"],
        team_id_restriction=asked["team_id"],
    )
    of_the_job = {
        k: v for k, v in asked.items() if k in GraphExecutionJobInfo.model_fields
    }
    return GraphExecutionJobInfo(id="job", next_run_time="", **of_the_job)


async def _set(
    api: httpx.AsyncClient, company: Company, person: Account, managers: str
) -> httpx.Response:
    return await api.patch(
        f"/api/orgs/{company.org_id}",
        json={"company_workflow_managers": managers},
        headers=company.at_home(person),
    )


async def _let(api: httpx.AsyncClient, company: Company, managers: str) -> None:
    changed = await _set(api, company, company.owner, managers)
    assert changed.status_code == 200, changed.text
    assert changed.json()["company_workflow_managers"] == managers


async def _shown(api: httpx.AsyncClient, company: Company, person: Account) -> str:
    organization = await api.get(
        f"/api/orgs/{company.org_id}", headers=company.at_home(person)
    )
    return organization.json()["company_workflow_managers"]


def _graph() -> graph_db.Graph:
    return graph_db.Graph(name="Weekly brief", description="")


def _body(source: str) -> dict[str, Any]:
    return {"graph": _graph().model_dump(mode="json"), "source": source}
