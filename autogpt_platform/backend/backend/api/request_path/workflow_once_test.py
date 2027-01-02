"""A workflow stands once on an expert, whichever version is installed, for a team's expert
and for a person's own. Through the real routes and Postgres."""

import asyncio
from collections.abc import AsyncIterator, Coroutine
from typing import Any, TypeVar
from unittest.mock import AsyncMock

import httpx
import prisma.models
import pytest
import pytest_asyncio
from prisma import Prisma
from prisma.enums import APIKeyPermission, SubmissionStatus
from pydantic import BaseModel
from pytest_mock import MockerFixture

from backend.api.features.experts import (
    scheduling,
    team_expert_workflows,
    workflow_once,
)
from backend.api.features.library import db as library_db
from backend.api.features.library import shared_entries
from backend.api.request_path.conftest import Account, Accounts
from backend.api.request_path.team_experts_test import (
    Scene,
    _hire,
    organizations_on,
    scene,
)
from backend.copilot.dream import scope_jobs
from backend.copilot.executor import utils as turn_utils
from backend.data.auth import api_key
from backend.data.checked_writes_test_support import SideBySide
from backend.data.db import DATABASE_URL, add_param
from backend.data.db import prisma as db
from backend.util.background import _background_tasks
from backend.util.testing import cancel_left_running

T = TypeVar("T")

__all__ = ["organizations_on", "scene"]

pytestmark = pytest.mark.asyncio(loop_scope="session")


class Owner(BaseModel):
    """Whose expert it is, and how they install on it."""

    person: Account
    path: str
    headers: dict[str, str]
    expert_id: str
    # Of the library entries it may add.
    entries: dict[str, Any]

    async def installs(self, api: httpx.AsyncClient, **source: str) -> dict[str, Any]:
        answer = await api.post(
            f"{self.path}/workflows", json=source, headers=self.headers
        )
        assert answer.status_code == 200, answer.text
        return answer.json()

    async def has(self) -> list[tuple[str, int]]:
        """Each workflow on the expert, and its version."""
        rows = await db.expertworkflow.find_many(
            where={"expertId": self.expert_id}, include={"LibraryAgent": True}
        )
        return [
            (row.LibraryAgent.agentGraphId, row.LibraryAgent.agentGraphVersion)
            for row in rows
            if row.LibraryAgent
        ]

    async def library(self) -> int:
        return await db.libraryagent.count(where={**self.entries, "isDeleted": False})


class Pool:
    """The app's connections to the database, as many as a test says."""

    async def of(self, connections: int) -> None:
        """A query waits a minute for one, and then fails."""
        url = add_param(DATABASE_URL, "connection_limit", str(connections))
        await self._connect({"url": add_param(url, "pool_timeout", "60")})

    async def as_before(self) -> None:
        await self._connect(None)

    async def _connect(self, datasource: Any) -> None:
        await db.disconnect()
        db._datasource = datasource
        await db.connect()


@pytest_asyncio.fixture(loop_scope="session")
async def pool(scene: Scene) -> AsyncIterator[Pool]:
    pool = Pool()
    yield pool
    await pool.as_before()


@pytest.fixture(params=["a team's", "a person's own"])
def kind(request: pytest.FixtureRequest) -> str:
    return request.param


async def test_another_version_installs_nothing_and_says_so(
    api: httpx.AsyncClient, scene: Scene, kind: str
) -> None:
    owner = await _owner(scene, kind)
    first = await owner.installs(api, store_listing_version_id=scene.listing_id)
    assert first["already_there"] is None
    [(graph_id, version)] = await owner.has()
    kept = await owner.library()
    newer = await _next_version(scene.listing_id)

    again = await owner.installs(api, store_listing_version_id=newer)
    same = await owner.installs(api, store_listing_version_id=scene.listing_id)

    assert again["already_there"] == "older_version"
    assert same["already_there"] == "this_version"
    assert _id(again) == _id(same) == _id(first)
    assert await owner.has() == [(graph_id, version)]
    assert await owner.library() == kept


@pytest.mark.parametrize("way", ["library first", "listed anew", "updated since"])
async def test_one_version_comes_once_whichever_way(
    api: httpx.AsyncClient, scene: Scene, kind: str, way: str
) -> None:
    """The listing's version on the expert's row isn't the one that is asked for, and
    the workflow's version is."""
    owner = await _owner(scene, kind)
    asked = scene.listing_id
    await owner.installs(api, store_listing_version_id=scene.listing_id)
    row = await db.expertworkflow.find_first_or_raise(
        where={"expertId": owner.expert_id}
    )
    assert row.libraryAgentId is not None
    if way == "library first":
        await db.expertworkflow.delete(where={"id": row.id})
        await owner.installs(api, library_agent_id=row.libraryAgentId)
    elif way == "listed anew":
        asked = await _next_version(scene.listing_id, of_the_workflow=False)
    else:
        asked = await _next_version(scene.listing_id)
        await db.libraryagent.update(
            where={"id": row.libraryAgentId},
            data={
                "AgentGraph": {
                    "connect": {
                        "graphVersionId": {
                            "id": (await owner.has())[0][0],
                            "version": 2,
                        }
                    }
                }
            },
        )

    again = await owner.installs(api, store_listing_version_id=asked)

    assert len(await owner.has()) == 1
    assert again["already_there"] == "this_version"


async def test_an_install_on_an_expert_is_no_listing_added_by_the_person(
    api: httpx.AsyncClient, scene: Scene, kind: str, mocker: MockerFixture
) -> None:
    added = mocker.patch.object(library_db, "track_listing_added_to_library")
    owner = await _owner(scene, kind)

    await owner.installs(api, store_listing_version_id=scene.listing_id)

    added.assert_not_called()


async def test_another_workflow_is_one_more(
    api: httpx.AsyncClient, scene: Scene, kind: str
) -> None:
    owner = await _owner(scene, kind)
    await owner.installs(api, store_listing_version_id=scene.listing_id)

    other = await owner.installs(api, store_listing_version_id=scene.other_listing_id)

    assert other["already_there"] is None
    assert len(await owner.has()) == 2


async def test_one_from_the_library_is_the_same_workflow(
    api: httpx.AsyncClient, scene: Scene, kind: str
) -> None:
    """An older install left an entry for each version."""
    owner = await _owner(scene, kind)
    newer = await _next_version(scene.listing_id)
    await owner.installs(api, store_listing_version_id=newer)
    row = await db.expertworkflow.find_first_or_raise(
        where={"expertId": owner.expert_id}, include={"LibraryAgent": True}
    )
    assert row.LibraryAgent is not None
    older = await _entry_like(row.LibraryAgent, version=1)

    again = await owner.installs(api, library_agent_id=older)

    assert (again["already_there"], _id(again)) == ("newer_version", row.id)
    assert len(await owner.has()) == 1


async def test_two_versions_at_once_make_one(
    api: httpx.AsyncClient, scene: Scene, kind: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each looks, and would find nothing, before the other installs."""
    owner = await _owner(scene, kind)
    newer = await _next_version(scene.listing_id)
    kept = await owner.library()
    find, both = workflow_once.find_workflow, SideBySide()

    async def together(client: Prisma, *asked: Any) -> Any:
        found = await find(client, *asked)
        # The look that counts is the one in the transaction that writes.
        if client.is_transaction():
            await both.meet(client)
        return found

    monkeypatch.setattr(workflow_once, "find_workflow", together)
    monkeypatch.setattr(
        "backend.api.features.experts.team_expert_workflows.find_workflow", together
    )

    answers = await _all(
        *(
            owner.installs(api, store_listing_version_id=version)
            for version in (scene.listing_id, newer)
        )
    )

    # By which of them was first: the older or the newer one.
    there = [answer["already_there"] for answer in answers]
    assert there in ([None, "older_version"], ["newer_version", None])
    assert len({_id(answer) for answer in answers}) == 1
    assert len(await owner.has()) == 1
    # A person's library gets the workflow before the expert does, so each version can be
    # in it. A team's gets what its expert has.
    assert await owner.library() - kept in ((1,) if kind == "a team's" else (1, 2))


@pytest.mark.parametrize(
    "kinds",
    [
        ("a person's own", "another person's"),
        ("a person's own", "a team's"),
        ("raised", "a person's own"),
        ("raised", "raised by another"),
    ],
    ids=" and ".join,
)
async def test_two_experts_get_the_same_workflow_at_once(
    api: httpx.AsyncClient,
    scene: Scene,
    kinds: tuple[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each has written its library entry before the other writes its expert's row, if
    nothing holds one of them back. Writing that row locks the workflow."""
    both = SideBySide()

    def together(write: Any) -> Any:
        async def written(*args: Any, **asked: Any) -> Any:
            entry = await write(*args, **asked)
            await both.meet(args[0] if isinstance(args[0], Prisma) else None)
            return entry

        return written

    for where, name in (
        (library_db, "add_store_agent_to_library"),
        (shared_entries, "keep_listing_for_team"),
    ):
        monkeypatch.setattr(where, name, together(getattr(where, name)))

    async def gets_it(kind: str) -> str:
        if not kind.startswith("raised"):
            owner = await _owner(scene, kind)
            await owner.installs(api, store_listing_version_id=scene.listing_id)
            return owner.expert_id
        person = scene.member if kind == "raised" else scene.outsider
        return await _raises(api, person, marketplace=scene.listing_id)

    for expert_id in await _all(*(gets_it(kind) for kind in kinds)):
        assert await db.expertworkflow.count(where={"expertId": expert_id}) == 1


async def test_one_from_the_marketplace_and_one_from_the_library_at_once(
    api: httpx.AsyncClient, scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The same library entry for two experts of one person. The one from the library
    takes the entry's row and then the workflow's; the other must not hold the
    workflow's while it writes the entry."""
    first, second, third = [await _owner(scene, "a person's own") for _ in range(3)]
    entry_id = (await first.installs(api, store_listing_version_id=scene.listing_id))[
        "library_agent_id"
    ]
    add, others = (
        library_db.add_store_agent_to_library,
        list[asyncio.Task[Any]](),
    )

    async def once_the_other_is_at_it(*args: Any, **asked: Any) -> Any:
        others.append(
            asyncio.create_task(third.installs(api, library_agent_id=entry_id))
        )
        # It is done by then, unless something holds it.
        await asyncio.wait(others, timeout=10)
        return await add(*args, **asked)

    monkeypatch.setattr(
        library_db, "add_store_agent_to_library", once_the_other_is_at_it
    )

    try:
        await second.installs(api, store_listing_version_id=scene.listing_id)
        await asyncio.gather(*others)
    finally:
        await cancel_left_running(*others)

    for owner in (second, third):
        assert len(await owner.has()) == 1


async def test_one_install_needs_one_connection(
    api: httpx.AsyncClient, scene: Scene, kind: str, pool: Pool
) -> None:
    """From the Marketplace, and the same workflow from the library."""
    owner, other = await _owner(scene, kind), await _owner(scene, kind)

    await pool.of(1)

    await owner.installs(api, store_listing_version_id=scene.listing_id)
    row = await db.expertworkflow.find_first_or_raise(
        where={"expertId": owner.expert_id}
    )
    assert row.libraryAgentId is not None
    if kind == "a person's own":
        await other.installs(api, library_agent_id=row.libraryAgentId)
        raised = await _raises(
            api, scene.lead, marketplace=scene.listing_id, library=row.libraryAgentId
        )
        assert await db.expertworkflow.count(where={"expertId": raised}) == 1


async def test_more_installs_at_once_than_the_pool_has_connections(
    api: httpx.AsyncClient, scene: Scene, kind: str, pool: Pool
) -> None:
    """None holds a connection while it waits for another, or they would all wait."""
    owners = [await _owner(scene, kind) for _ in range(6)]

    await pool.of(2)

    await _all(
        *(
            owner.installs(api, store_listing_version_id=scene.listing_id)
            for owner in owners
        )
    )
    for owner in owners:
        assert len(await owner.has()) == 1


@pytest.mark.parametrize("times", [1, 2])
async def test_an_entry_that_gives_way_before_the_expert_has_it(
    api: httpx.AsyncClient,
    scene: Scene,
    kind: str,
    times: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The library has the next version in an entry of its own, and that one moves to
    the version being installed, and so takes the new entry's place. A person's install
    then finds that one. When it happens again, and for a team's, whose lock says who is
    next, it is refused: nothing is on the expert, and asking again does it."""
    owner = await _owner(scene, kind)
    entry = await _entry_of(owner, api, scene)
    await db.expertworkflow.delete_many(where={"expertId": owner.expert_id})
    await _next_version(scene.listing_id)
    where, name = (
        (library_db, "add_store_agent_to_library")
        if kind == "a person's own"
        else (shared_entries, "keep_listing_for_team")
    )
    write, happened = getattr(where, name), list[str]()

    async def written(*args: Any, **asked: Any) -> Any:
        found = await write(*args, **asked)
        if len(happened) < times:
            other = await _entry_like(entry, version=2)
            happened.append(other)
            moved = await api.patch(
                f"/api/library/agents/{other}",
                json={"graph_version": 1},
                headers=owner.headers,
            )
            assert moved.status_code == 200, moved.text
        return found

    monkeypatch.setattr(where, name, written)

    async def asks() -> httpx.Response:
        return await api.post(
            f"{owner.path}/workflows",
            json={"store_listing_version_id": scene.listing_id},
            headers=owner.headers,
        )

    answer = await asks()

    assert happened
    if kind == "a person's own" and times == 1:
        assert answer.status_code == 200, answer.text
    else:
        assert answer.status_code == 409, answer.text
        assert "Try again" in answer.json()["detail"]
        assert await db.expertworkflow.count(where={"expertId": owner.expert_id}) == 0
        monkeypatch.setattr(where, name, write)
        assert (await asks()).status_code == 200
    row = await db.expertworkflow.find_first_or_raise(
        where={"expertId": owner.expert_id}
    )
    assert row.libraryAgentId == happened[-1]


async def test_an_entry_updated_before_the_expert_has_it(
    api: httpx.AsyncClient, scene: Scene, kind: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The expert has it as the library does, as when the update comes a second later,
    and what the install returns says so."""
    owner = await _owner(scene, kind)
    await _entry_of(owner, api, scene)
    await db.expertworkflow.delete_many(where={"expertId": owner.expert_id})
    await _next_version(scene.listing_id)
    where, name = (
        (library_db, "add_store_agent_to_library")
        if kind == "a person's own"
        else (shared_entries, "keep_listing_for_team")
    )
    write = getattr(where, name)

    async def written(*args: Any, **asked: Any) -> Any:
        found = await write(*args, **asked)
        moved = await api.patch(
            f"/api/library/agents/{found.id}",
            json={"graph_version": 2},
            headers=owner.headers,
        )
        assert moved.status_code == 200, moved.text
        return found

    monkeypatch.setattr(where, name, written)

    user_id, expert_id = owner.person.user_id, owner.expert_id
    if kind == "a person's own":
        attached = await workflow_once.attach_marketplace_workflow(
            user_id,
            expert_id,
            scene.listing_id,
            organization_id=owner.person.org_id,
            team_id=owner.person.team_id,
        )
    else:
        attached = await team_expert_workflows.add_marketplace_workflow(
            user_id, scene.org_id, scene.squad, expert_id, scene.listing_id
        )

    assert (attached.already_there, attached.graph_version) == (None, 2)
    assert [version for _, version in await owner.has()] == [2]


async def test_a_listing_withdrawn_since_returns_the_one_there(
    api: httpx.AsyncClient, scene: Scene, kind: str
) -> None:
    """It may not be installed any more, which only a new one is asked for. Who doesn't
    manage the expert hears no more than before."""
    owner = await _owner(scene, kind)
    first = await owner.installs(api, store_listing_version_id=scene.listing_id)
    for listing_id in (scene.listing_id, scene.other_listing_id):
        await db.storelistingversion.update(
            where={"id": listing_id}, data={"isAvailable": False}
        )

    again = await owner.installs(api, store_listing_version_id=scene.listing_id)

    assert (_id(again), again["already_there"]) == (_id(first), "this_version")
    new = await api.post(
        f"{owner.path}/workflows",
        json={"store_listing_version_id": scene.other_listing_id},
        headers=owner.headers,
    )
    assert new.status_code == 404, new.text
    for person in (scene.member, scene.outsider, scene.stranger):
        told = [
            await api.post(
                f"{owner.path}/workflows",
                json={"store_listing_version_id": listing_id},
                headers=person.headers(),
            )
            for listing_id in (scene.listing_id, scene.other_listing_id)
        ]
        assert told[0].status_code in (403, 404), told[0].text
        assert told[0].json() == told[1].json()
        assert told[0].status_code == told[1].status_code
    assert len(await owner.has()) == 1


async def test_an_older_version_of_a_withdrawn_listing_is_refused_like_it(
    api: httpx.AsyncClient, scene: Scene, kind: str
) -> None:
    """There is nothing in the Marketplace to update it to. A newer one is returned."""
    owner = await _owner(scene, kind)
    first = await owner.installs(api, store_listing_version_id=scene.listing_id)
    newer = await _next_version(scene.listing_id)
    await db.storelistingversion.update(
        where={"id": newer}, data={"isAvailable": False}
    )

    refused = await api.post(
        f"{owner.path}/workflows",
        json={"store_listing_version_id": newer},
        headers=owner.headers,
    )

    assert refused.status_code == 404, refused.text
    await db.libraryagent.update_many(
        where=owner.entries, data={"agentGraphVersion": 2}
    )
    await db.storelistingversion.update(
        where={"id": scene.listing_id}, data={"isAvailable": False}
    )
    again = await owner.installs(api, store_listing_version_id=scene.listing_id)
    assert (_id(again), again["already_there"]) == (_id(first), "newer_version")


async def test_a_version_never_approved_is_not_found_on_an_expert_that_has_another(
    api: httpx.AsyncClient, scene: Scene, kind: str
) -> None:
    owner = await _owner(scene, kind)
    await owner.installs(api, store_listing_version_id=scene.listing_id)
    pending = await _next_version(scene.listing_id, of_the_workflow=False)
    await db.storelistingversion.update(
        where={"id": pending}, data={"submissionStatus": SubmissionStatus.PENDING}
    )

    refused = await api.post(
        f"{owner.path}/workflows",
        json={"store_listing_version_id": pending},
        headers=owner.headers,
    )

    assert refused.status_code == 404, refused.text


async def test_whose_expert_it_is_comes_before_what_is_installed(
    api: httpx.AsyncClient, scene: Scene, kind: str
) -> None:
    """A listing that doesn't exist, and one that does, get somebody else the same plain
    refusal."""
    owner = await _owner(scene, kind)

    async def asks(headers: dict[str, str], listing_id: str) -> httpx.Response:
        return await api.post(
            f"{owner.path}/workflows",
            json={"store_listing_version_id": listing_id},
            headers=headers,
        )

    assert (await asks(owner.headers, "no-such-listing")).status_code == 404
    for person in (scene.member, scene.outsider, scene.stranger):
        unknown = await asks(person.headers(), "no-such-listing")
        known = await asks(person.headers(), scene.listing_id)
        assert unknown.status_code in (403, 404), unknown.text
        assert (unknown.status_code, unknown.json()) == (
            known.status_code,
            known.json(),
        )


async def test_once_removed_the_newer_version_can_be_installed(
    api: httpx.AsyncClient, scene: Scene, kind: str
) -> None:
    owner = await _owner(scene, kind)
    first = await owner.installs(api, store_listing_version_id=scene.listing_id)
    gone = await api.delete(
        f"{owner.path}/workflows/{_id(first)}", headers=owner.headers
    )
    assert gone.status_code == 204, gone.text
    newer = await _next_version(scene.listing_id)

    anew = await owner.installs(api, store_listing_version_id=newer)

    assert anew["already_there"] is None
    assert [version for _, version in await owner.has()] == [2]


async def test_one_whose_library_entry_was_deleted_is_installed_afresh(
    api: httpx.AsyncClient, scene: Scene, kind: str
) -> None:
    owner = await _owner(scene, kind)
    await owner.installs(api, store_listing_version_id=scene.listing_id)
    await db.libraryagent.update_many(where=owner.entries, data={"isDeleted": True})
    newer = await _next_version(scene.listing_id)

    anew = await owner.installs(api, store_listing_version_id=newer)

    assert anew["already_there"] is None
    assert await owner.library() == 1


async def test_updating_it_in_the_library_moves_the_expert(
    api: httpx.AsyncClient, scene: Scene, kind: str
) -> None:
    """The way to the newer version: nothing is installed again for it."""
    owner = await _owner(scene, kind)
    first = await owner.installs(api, store_listing_version_id=scene.listing_id)
    newer = await _next_version(scene.listing_id)
    row = await db.expertworkflow.find_first_or_raise(
        where={"expertId": owner.expert_id}
    )

    updated = await api.patch(
        f"/api/library/agents/{row.libraryAgentId}",
        json={"graph_version": 2},
        headers=owner.headers,
    )

    assert updated.status_code == 200, updated.text
    assert [version for _, version in await owner.has()] == [2]
    again = await owner.installs(api, store_listing_version_id=newer)
    assert (again["already_there"], _id(again)) == ("this_version", _id(first))


async def test_a_team_hiring_again_gets_no_second_version_of_what_it_has(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    """The roster moved on to a newer version meanwhile."""
    expert_id = (await _hire(api, scene)).json()["expert"]["id"]
    gone = await api.delete(
        scene.experts(f"/{expert_id}"), headers=scene.headers(scene.lead)
    )
    assert gone.status_code == 204, gone.text
    newer = await _next_version(scene.listing_id)
    await db.expertworkflow.update_many(
        where={"expertId": scene.template_id}, data={"storeListingVersionId": newer}
    )

    back = (await _hire(api, scene)).json()["expert"]

    assert (back["id"], back["setup_status"]) == (expert_id, "ready")
    assert len(back["workflows"]) == 1


async def test_a_person_hiring_again_gets_no_second_version_either(
    api: httpx.AsyncClient,
    scene: Scene,
    monkeypatch: pytest.MonkeyPatch,
    mocker: MockerFixture,
) -> None:
    """And no hire counts as a listing that the person added to their library."""
    person = scene.lead
    added = mocker.patch.object(library_db, "track_listing_added_to_library")
    monkeypatch.setattr(turn_utils, "enqueue_copilot_turn", AsyncMock())
    scheduler = AsyncMock()
    scheduler.get_execution_schedules.return_value = []
    for where in (scheduling, scope_jobs):
        monkeypatch.setattr(where, "get_scheduler_client", lambda: scheduler)

    async def hires() -> dict[str, Any]:
        hired = await api.post(
            "/api/experts",
            json={"template_id": scene.template_id},
            headers=person.headers(),
        )
        assert hired.status_code == 200, hired.text
        expert = hired.json()["expert"]
        # Its workflows are installed behind the answer.
        await asyncio.gather(
            *(task for task in _background_tasks if expert["id"] in task.get_name())
        )
        return expert

    first = await hires()
    [installed] = await db.expertworkflow.find_many(where={"expertId": first["id"]})
    gone = await api.delete(f"/api/experts/{first['id']}", headers=person.headers())
    assert gone.is_success, gone.text
    newer = await _next_version(scene.listing_id)
    await db.expertworkflow.update_many(
        where={"expertId": scene.template_id}, data={"storeListingVersionId": newer}
    )

    back = await hires()

    assert back["id"] == first["id"]
    [kept] = await db.expertworkflow.find_many(where={"expertId": first["id"]})
    assert kept.id == installed.id
    added.assert_not_called()


async def test_one_raised_with_two_versions_has_one(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    person, newer = scene.lead, await _next_version(scene.listing_id)

    raised = await api.post(
        "/api/experts/raise",
        json={
            "name": "Ada",
            "attachments": [
                {"kind": "workflow", "source": "marketplace", "id": version}
                for version in (scene.listing_id, newer)
            ],
        },
        headers=person.headers(),
    )

    assert raised.status_code == 200, raised.text
    assert raised.json()["failed_attachments"] == []
    expert_id = raised.json()["expert"]["id"]
    assert await db.expertworkflow.count(where={"expertId": expert_id}) == 1


async def test_a_teams_entry_takes_only_a_version_that_the_marketplace_has(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    """Also not one that the manager who asks wrote themselves."""
    owner = await _owner(scene, "a team's")
    await owner.installs(api, store_listing_version_id=scene.listing_id)
    newer = await _next_version(scene.listing_id)
    await db.storelistingversion.update(
        where={"id": newer}, data={"submissionStatus": SubmissionStatus.PENDING}
    )
    row = await db.expertworkflow.find_first_or_raise(
        where={"expertId": owner.expert_id}, include={"LibraryAgent": True}
    )
    assert row.LibraryAgent is not None

    async def asks() -> int:
        refused = await api.patch(
            f"/api/library/agents/{row.libraryAgentId}",
            json={"graph_version": 2},
            headers=owner.headers,
        )
        return refused.status_code

    assert await asks() == 404
    await db.agentgraph.update_many(
        where={"id": row.LibraryAgent.agentGraphId},
        data={
            "userId": scene.lead.user_id,
            "organizationId": scene.lead.org_id,
            "teamId": scene.lead.team_id,
        },
    )
    assert await asks() == 404
    assert [version for _, version in await owner.has()] == [1]


async def test_a_teams_entry_that_takes_the_place_of_an_experts_changes_nothing_of_it(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    """Somebody in the team who doesn't manage its experts, and a Marketplace workflow
    that the team keeps in two versions."""
    owner = await _owner(scene, "a team's")
    entry = await _entry_of(owner, api, scene)
    await _next_version(scene.listing_id)
    other = await _entry_like(entry, version=2)
    headers = scene.member.headers(scene.org_id, scene.squad)

    async def moves(**sent: Any) -> int:
        answer = await api.patch(
            f"/api/library/agents/{other}",
            json={"graph_version": 1, **sent},
            headers=headers,
        )
        return answer.status_code

    assert await moves(is_archived=True) == 403
    kept = await db.libraryagent.find_unique_or_raise(where={"id": entry.id})
    assert (kept.isArchived, kept.agentGraphVersion) == (False, 1)
    assert await moves() == 200
    row = await db.expertworkflow.find_first_or_raise(
        where={"expertId": owner.expert_id}, include={"LibraryAgent": True}
    )
    assert row.LibraryAgent is not None
    assert (row.libraryAgentId, row.LibraryAgent.isArchived) == (other, False)


async def test_a_teams_entry_takes_no_version_that_another_team_holds(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    """Also for somebody who may change both teams' workflows."""
    owner = await _owner(scene, "a team's")
    entry = await _entry_of(owner, api, scene)
    await _next_version(scene.listing_id)
    await db.agentgraph.update_many(
        where={"id": entry.agentGraphId, "version": 2},
        data={
            "userId": None,
            "ownerType": "TEAM",
            "organizationId": scene.org_id,
            "teamId": scene.general,
        },
    )

    refused = await api.patch(
        f"/api/library/agents/{entry.id}",
        json={"graph_version": 2},
        headers=owner.headers,
    )

    assert refused.status_code == 404, refused.text
    assert [version for _, version in await owner.has()] == [1]


async def test_a_key_for_the_company_moves_it_to_no_version_of_ones_own_elsewhere(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    """The asker wrote the workflow in their personal organization and lists it. Their key
    for the company reaches no version there, as for an entry of their own; in the app,
    where they may act in both, the team's entry moves."""
    owner = await _owner(scene, "a team's")
    entry = await _entry_of(owner, api, scene)
    await _next_version(scene.listing_id)
    await db.agentgraph.update_many(
        where={"id": entry.agentGraphId},
        data={
            "userId": scene.lead.user_id,
            "organizationId": scene.lead.org_id,
            "teamId": scene.lead.team_id,
        },
    )
    _, key = await api_key.create_api_key(
        name="the company's",
        user_id=scene.lead.user_id,
        permissions=list(APIKeyPermission),
        organization_id=scene.org_id,
        team_id_restriction=scene.squad,
    )

    refused = await api.patch(
        f"/api/v2/library/agents/{entry.id}",
        json={"graph_version": 2},
        headers={"X-API-Key": key},
    )

    assert refused.status_code == 403, refused.text
    assert [version for _, version in await owner.has()] == [1]
    moved = await api.patch(
        f"/api/library/agents/{entry.id}",
        json={"graph_version": 2},
        headers=owner.headers,
    )
    assert moved.status_code == 200, moved.text


async def test_the_same_version_sent_along_is_no_move(
    api: httpx.AsyncClient, scene: Scene, kind: str
) -> None:
    """Its listing was withdrawn since, and another field is changed."""
    owner = await _owner(scene, kind)
    entry = await _entry_of(owner, api, scene)
    await db.storelistingversion.update(
        where={"id": scene.listing_id}, data={"isAvailable": False}
    )

    for sent in ({"graph_version": 1, "is_favorite": True}, {"graph_version": 1}):
        answer = await api.patch(
            f"/api/library/agents/{entry.id}", json=sent, headers=owner.headers
        )
        assert answer.status_code == 200, answer.text
        assert answer.json()["graph_version"] == 1
        assert answer.json()["is_favorite"] is True


@pytest.mark.parametrize("who", ["a member", "another team's manager", "a stranger"])
async def test_nobody_else_installs_on_it_or_updates_it(
    api: httpx.AsyncClient, scene: Scene, accounts: Accounts, who: str
) -> None:
    owner = await _owner(scene, "a team's")
    await owner.installs(api, store_listing_version_id=scene.listing_id)
    newer = await _next_version(scene.listing_id)
    row = await db.expertworkflow.find_first_or_raise(
        where={"expertId": owner.expert_id}
    )
    if who == "a member":
        person, teams = scene.member, [scene.squad, scene.general]
    elif who == "a stranger":
        person, teams = scene.stranger, []
    else:
        person = scene.outsider
        theirs = await accounts.team(scene.org_id, person)
        await db.teammember.update_many(
            where={"teamId": theirs, "userId": person.user_id}, data={"isAdmin": True}
        )
        teams = [theirs, scene.general]
    contexts = [person.headers(), *(person.headers(scene.org_id, t) for t in teams)]

    answers = []
    for headers in contexts:
        for version in (scene.listing_id, newer):
            answers.append(
                await api.post(
                    f"{owner.path}/workflows",
                    json={"store_listing_version_id": version},
                    headers=headers,
                )
            )
        answers.append(
            await api.patch(
                f"/api/library/agents/{row.libraryAgentId}",
                json={"graph_version": 2},
                headers=headers,
            )
        )

    assert {answer.status_code for answer in answers} <= {403, 404}
    assert [version for _, version in await owner.has()] == [1]


def _id(answer: dict[str, Any]) -> str:
    return answer.get("workflow_id") or answer["id"]


async def _owner(scene: Scene, kind: str) -> Owner:
    """An expert without workflows."""
    if kind == "a team's":
        made = await db.expert.create(
            data={
                "name": "Theirs",
                "role": "",
                "identity": "",
                "ownerType": "TEAM",
                "visibility": "TEAM",
                "organizationId": scene.org_id,
                "teamId": scene.squad,
            }
        )
        return Owner(
            person=scene.lead,
            path=scene.experts(f"/{made.id}"),
            headers=scene.lead.headers(scene.org_id, scene.squad),
            expert_id=made.id,
            entries={"teamId": scene.squad, "userId": None},
        )
    person = scene.owner if kind == "another person's" else scene.lead
    made = await db.expert.create(
        data={
            "name": "Mine",
            "role": "",
            "identity": "",
            "ownerUserId": person.user_id,
            "organizationId": person.org_id,
            "teamId": person.team_id,
        }
    )
    return Owner(
        person=person,
        path=f"/api/experts/{made.id}",
        headers=person.headers(),
        expert_id=made.id,
        entries={"userId": person.user_id},
    )


async def _raises(api: httpx.AsyncClient, person: Account, **attachments: str) -> str:
    """An expert of *person*'s, created with a workflow from each source."""
    raised = await api.post(
        "/api/experts/raise",
        json={
            "name": "Ada",
            "attachments": [
                {"kind": "workflow", "source": source, "id": id}
                for source, id in attachments.items()
            ],
        },
        headers=person.headers(),
    )
    assert raised.status_code == 200, raised.text
    assert raised.json()["failed_attachments"] == []
    return raised.json()["expert"]["id"]


async def _all(*calls: Coroutine[Any, Any, T]) -> list[T]:
    """Every answer, or none left running once one fails."""
    tasks = [asyncio.create_task(call) for call in calls]
    try:
        return await asyncio.gather(*tasks)
    finally:
        await cancel_left_running(*tasks)


async def _entry_of(
    owner: Owner, api: httpx.AsyncClient, scene: Scene
) -> prisma.models.LibraryAgent:
    """The library entry of the listing, once it is installed on the expert."""
    await owner.installs(api, store_listing_version_id=scene.listing_id)
    row = await db.expertworkflow.find_first_or_raise(
        where={"expertId": owner.expert_id}, include={"LibraryAgent": True}
    )
    assert row.LibraryAgent is not None
    return row.LibraryAgent


async def _next_version(
    listing_version_id: str, *, of_the_workflow: bool = True
) -> str:
    """The listing's next version, approved: of the workflow's next version, or of the
    same one, with other words."""
    listed = await db.storelistingversion.find_unique_or_raise(
        where={"id": listing_version_id}, include={"AgentGraph": True}
    )
    graph = listed.AgentGraph
    assert graph is not None
    if of_the_workflow:
        await db.agentgraph.create(
            data={
                "id": graph.id,
                "version": graph.version + 1,
                "name": graph.name,
                "userId": graph.userId,
                "organizationId": graph.organizationId,
                "teamId": graph.teamId,
                "isActive": True,
            }
        )
    newer = await db.storelistingversion.create(
        data={
            "storeListingId": listed.storeListingId,
            "agentGraphId": graph.id,
            "agentGraphVersion": graph.version + (1 if of_the_workflow else 0),
            "version": listed.version + 1,
            "name": listed.name,
            "subHeading": "",
            "description": "",
            "imageUrls": [],
            "categories": [],
            "submissionStatus": SubmissionStatus.APPROVED,
            "organizationId": listed.organizationId,
            "teamId": listed.teamId,
        }
    )
    return newer.id


async def _entry_like(entry: prisma.models.LibraryAgent, *, version: int) -> str:
    made = await db.libraryagent.create(
        data={
            "AgentGraph": {
                "connect": {
                    "graphVersionId": {"id": entry.agentGraphId, "version": version}
                }
            },
            **({"User": {"connect": {"id": entry.userId}}} if entry.userId else {}),
            **({"Team": {"connect": {"id": entry.teamId}}} if entry.teamId else {}),
            "ownerType": entry.ownerType,
            "scopeKey": entry.scopeKey,
            "organizationId": entry.organizationId,
        }
    )
    return made.id
