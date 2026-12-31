"""Which library entry answers for a workflow that has several in one team: the
person's own, else the one the team keeps, else a teammate's. End to end through
the real app and Postgres, with a marketplace workflow two members and the team
itself have added."""

import asyncio
import uuid
from collections.abc import AsyncIterator, Callable, Coroutine
from typing import Any, Literal
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
import pytest_asyncio
from prisma.actions import LibraryAgentActions
from prisma.enums import AgentExecutionStatus, OwnerType, SubmissionStatus
from pydantic import BaseModel
from pytest_mock import MockerFixture

from backend.api.external.v2 import graphs as v2_graphs
from backend.api.external.v2.tenancy import TenantContext
from backend.api.features.graph_executions.review import service as review_service
from backend.api.features.library import db as library_db
from backend.api.features.library._get_many import get_library_agents_by_ids
from backend.api.request_path.conftest import (
    LOCK_HOLD,
    LOCK_WAIT,
    Account,
    Accounts,
)
from backend.blocks.io import AgentInputBlock
from backend.blocks.time_blocks import GetCurrentTimeBlock
from backend.copilot import tools
from backend.copilot.model import create_chat_session, get_or_create_builder_session
from backend.copilot.tools import run_agent
from backend.copilot.tools.utils import get_or_create_library_agent
from backend.data import graph as graph_db
from backend.data.checked_writes_test_support import (
    lock_held,
    sessions_waiting_behind,
)
from backend.data.db import prisma
from backend.data.execution import GraphExecutionEntry
from backend.data.org_credit import OrgCreditModel
from backend.data.profile import ensure_profile
from backend.executor import utils as execution_utils
from backend.util.exceptions import NotFoundError
from backend.util.json import SafeJson, loads
from backend.util.testing import cancel_left_running

pytestmark = pytest.mark.asyncio(loop_scope="session")

Whose = Literal["ann", "ben", "team"]


class Scene(BaseModel):
    """A team of two, and a marketplace workflow."""

    ann: Account
    ben: Account
    org_id: str
    team_id: str
    graph_id: str
    slug: str

    def headers(self, person: Account) -> dict[str, str]:
        return person.headers(self.org_id, self.team_id)


@pytest_asyncio.fixture(loop_scope="session")
async def scene(
    accounts: Accounts, monkeypatch: pytest.MonkeyPatch, no_schedules: None
) -> AsyncIterator[Scene]:
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")
    ann, ben, publisher = [await accounts.personal() for _ in range(3)]
    org_id, general = await accounts.team_org(ann)
    await accounts.join(ben, org_id, general)
    await ensure_profile(publisher.user_id, f"{publisher.user_id}@example.com")
    graph_id, slug = await _published(publisher)
    try:
        yield Scene(
            ann=ann,
            ben=ben,
            org_id=org_id,
            team_id=general,
            graph_id=graph_id,
            slug=slug,
        )
    finally:
        await prisma.agentgraphexecution.delete_many(where={"organizationId": org_id})
        await prisma.chatsession.delete_many(where={"organizationId": org_id})
        await prisma.libraryagent.delete_many(where={"agentGraphId": graph_id})
        await prisma.storelisting.delete_many(where={"owningUserId": publisher.user_id})


@pytest.fixture
def no_embedding(mocker: MockerFixture) -> None:
    """A saved workflow gets its place in the search in the background."""
    mocker.patch.object(library_db, "schedule_library_agent_embedding")


@pytest.fixture
def queue(mocker: MockerFixture) -> AsyncMock:
    """Where a run is handed to the executor."""
    mocker.patch.object(OrgCreditModel, "get_credits", AsyncMock(return_value=1000))
    publish = AsyncMock()
    mocker.patch.object(
        execution_utils,
        "get_async_execution_queue",
        AsyncMock(return_value=MagicMock(publish_message=publish)),
    )
    return publish


@pytest.mark.parametrize(
    ("added", "bens"),
    [
        (["ann", "team", "ben"], "ben"),
        (["ben", "team", "ann"], "ben"),
        (["ann", "team"], "team"),
        (["team", "ann"], "team"),
        # To look at it, and to make a copy.
        (["ann"], "ann"),
    ],
)
async def test_the_nearest_entry_answers_for_the_workflow(
    api: httpx.AsyncClient, scene: Scene, added: list[Whose], bens: Whose
) -> None:
    entries = {whose: await _add(scene, whose) for whose in added}

    found = await api.get(
        f"/api/library/agents/by-graph/{scene.graph_id}",
        headers=scene.headers(scene.ben),
    )

    assert found.status_code == 200, found.text
    assert found.json()["id"] == entries[bens]


@pytest.mark.parametrize("way", ["builder", "external API"])
async def test_a_run_asks_as_the_person_saved_it(
    api: httpx.AsyncClient, scene: Scene, queue: AsyncMock, way: str
) -> None:
    """The team's workflow, which Ann has an entry of her own for. Ben, who has none,
    saves the team's setting, and it doesn't count for her."""
    made = await _anns_too(scene)

    async def save(person: Account, asks: bool) -> None:
        await _save(api, scene, person, made.graph_id, asks, way)

    async def saved() -> dict[str, bool]:
        rows = await prisma.libraryagent.find_many(
            where={"agentGraphId": made.graph_id}
        )
        return {
            row.id: graph_db.GraphSettings.model_validate(
                row.settings
            ).human_in_the_loop_safe_mode
            for row in rows
        }

    async def runs_ask() -> tuple[bool, bool]:
        asked: list[bool] = []
        for person in (scene.ben, scene.ann):
            started = await api.post(
                f"/api/graphs/{made.graph_id}/execute/1",
                json={"inputs": {}, "credentials_inputs": {}},
                headers=scene.headers(person),
            )
            assert started.status_code == 200, started.text
            message = queue.await_args.kwargs["message"]
            entry = GraphExecutionEntry.model_validate_json(message)
            asked.append(entry.execution_context.human_in_the_loop_safe_mode)
        return asked[0], asked[1]

    assert await runs_ask() == (True, True)
    await save(scene.ben, False)
    assert await saved() == {made.teams: False, made.anns: True}
    assert await runs_ask() == (False, True)
    await save(scene.ann, False)
    await save(scene.ben, True)
    assert await runs_ask() == (True, False)


@pytest.mark.parametrize("way", ["builder", "external API"])
@pytest.mark.parametrize("whose", ["the person's own", "the team's"])
async def test_a_setting_holds_for_a_run_of_each_version(
    api: httpx.AsyncClient, scene: Scene, queue: AsyncMock, way: str, whose: str
) -> None:
    """With an entry for each of two versions, whose settings differ. What isn't sent
    stays as each entry has it."""
    person = scene.ann if whose == "the person's own" else scene.ben
    made = await _anns_too(scene)
    owner = {"userId": person.user_id}
    if person == scene.ben:
        owner = {"ownerType": OwnerType.TEAM}
    newer = _clock(made.graph_id)
    newer.version, newer.is_active = 2, False
    await graph_db.create_graph(
        graph_db.make_graph_model(newer, scene.ben.user_id),
        scene.ben.user_id,
        organization_id=scene.org_id,
        team_id=scene.team_id,
    )
    await prisma.libraryagent.create(
        data={
            **owner,
            "agentGraphId": made.graph_id,
            "agentGraphVersion": 2,
            "organizationId": scene.org_id,
            "teamId": scene.team_id,
            "settings": SafeJson(
                {"human_in_the_loop_safe_mode": False, "builder_chat_session_id": "v2"}
            ),
        }
    )
    await prisma.libraryagent.update(
        where={"id": made.anns if person == scene.ann else made.teams},
        data={"settings": SafeJson({"builder_chat_session_id": "v1"})},
    )

    async def chats() -> dict[int, str | None]:
        rows = await prisma.libraryagent.find_many(
            where={"agentGraphId": made.graph_id, "userId": owner.get("userId")}
        )
        return {
            row.agentGraphVersion: graph_db.GraphSettings.model_validate(
                row.settings
            ).builder_chat_session_id
            for row in rows
        }

    async def asks(version: int) -> bool:
        started = await api.post(
            f"/api/graphs/{made.graph_id}/execute/{version}",
            json={"inputs": {}, "credentials_inputs": {}},
            headers=scene.headers(person),
        )
        assert started.status_code == 200, started.text
        message = queue.await_args.kwargs["message"]
        context = GraphExecutionEntry.model_validate_json(message).execution_context
        return context.human_in_the_loop_safe_mode

    assert [await asks(1), await asks(2)] == [True, False]
    for wanted in (True, False):
        await _save(api, scene, person, made.graph_id, wanted, way)
        assert [await asks(1), await asks(2)] == [wanted, wanted]
        assert await chats() == {1: "v1", 2: "v2"}


@pytest.mark.parametrize(
    ("archived", "counts"),
    [
        ([], "anns"),
        (["anns"], "teams"),
        (["teams"], "anns"),
        (["anns", "teams"], "anns"),
    ],
)
async def test_a_live_entry_comes_before_an_archived_one(
    api: httpx.AsyncClient,
    scene: Scene,
    queue: AsyncMock,
    archived: list[str],
    counts: str,
) -> None:
    """The team's before Ann's own archived one: what the page shows is what a run
    does."""
    made = await _anns_too(scene)
    ids = {"anns": made.anns, "teams": made.teams}
    for whose, entry_id in ids.items():
        await prisma.libraryagent.update(
            where={"id": entry_id},
            data={
                "isArchived": whose in archived,
                "settings": SafeJson({"human_in_the_loop_safe_mode": whose != counts}),
            },
        )
    place = (scene.org_id, scene.team_id)
    person = scene.ann.user_id

    opened = await api.get(
        f"/api/library/agents/by-graph/{made.graph_id}",
        headers=scene.headers(scene.ann),
    )
    settings = await graph_db.get_graph_settings(person, made.graph_id, 1, *place)
    assert settings.human_in_the_loop_safe_mode is False
    refs = await library_db.get_library_agent_refs_by_graph_ids(
        person, [made.graph_id], *place
    )
    assert [ref.id for ref in refs] == [ids[counts]]
    linked = await library_db.get_library_agent_id_by_graph_id(
        person, made.graph_id, *place
    )
    assert linked == ids[counts]
    for entry_id in ids.values():
        # Opened by its own address too, and as a card in a chat.
        if entry_id == made.anns or entry_id == ids[counts]:
            await _shows_it_doesnt_ask(api, scene, entry_id, made.anns)
    if len(archived) == 2:
        # Neither opened nor started from the team's pages.
        assert opened.status_code == 404, opened.text
        return
    assert opened.json()["id"] == ids[counts]
    started = await api.post(
        f"/api/graphs/{made.graph_id}/execute/1",
        json={"inputs": {}, "credentials_inputs": {}},
        headers=scene.headers(scene.ann),
    )
    assert started.status_code == 200, started.text
    message = queue.await_args.kwargs["message"]
    context = GraphExecutionEntry.model_validate_json(message).execution_context
    assert context.human_in_the_loop_safe_mode is False


async def test_a_setting_is_saved_for_every_version_or_for_none(
    scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    entries = [await _add(scene, "ben", version) for version in (1, 2)]
    asks_not = graph_db.GraphSettings(human_in_the_loop_safe_mode=False)
    write = LibraryAgentActions.update
    written: list[str] = []

    async def only_the_first(self: LibraryAgentActions, **kwargs: Any) -> Any:
        if written:
            raise RuntimeError("cut off")
        row = await write(self, **kwargs)
        assert row and row.settings == asks_not.model_dump()
        written.append(row.id)
        return row

    with monkeypatch.context() as cut:
        cut.setattr(LibraryAgentActions, "update", only_the_first)
        with pytest.raises(RuntimeError, match="cut off"):
            await library_db.save_graph_settings(
                entries[0], scene.ben.user_id, asks_not
            )
    assert len(written) == 1
    assert await _stored(entries) == [graph_db.GraphSettings()] * 2

    await library_db.save_graph_settings(entries[0], scene.ben.user_id, asks_not)
    assert await _stored(entries) == [asks_not] * 2


async def test_a_save_answers_with_what_it_stored(scene: Scene) -> None:
    """Without the characters the database can't keep."""
    entry = await _add(scene, "ben")
    answered = await library_db.save_graph_settings(
        entry,
        scene.ben.user_id,
        graph_db.GraphSettings(builder_chat_session_id="cha\x00t"),
    )
    assert answered.builder_chat_session_id == "chat"
    assert await _stored([entry]) == [answered]


async def test_two_saves_go_one_after_the_other(
    accounts: Accounts, scene: Scene
) -> None:
    """The second keeps what the first one set, and all versions end alike. Each takes
    the entries by id, so that neither holds one the other took first."""
    _, entries = await _two_versions(accounts, scene, newer_first=True)
    earlier, last = entries
    saves: list[asyncio.Task] = []
    try:
        async with prisma.tx(timeout=LOCK_HOLD) as first:
            await first.execute_raw(_SET, last, '{"builder_chat_session_id": "first"}')
            for entry, asks in zip(entries, (True, False)):
                save = library_db.save_graph_settings(
                    entry,
                    scene.ben.user_id,
                    graph_db.GraphSettings(human_in_the_loop_safe_mode=asks),
                )
                saves.append(asyncio.create_task(save))
            async with asyncio.timeout(LOCK_WAIT):
                while await sessions_waiting_behind(first) < 2:
                    await asyncio.sleep(0.05)
            # Asked here: this one and the two saves have every connection CI gives.
            free = await first.query_raw(f"{_HOLD} SKIP LOCKED", earlier)
            assert not free, "a save waits for the later entry without the earlier one"
        await asyncio.gather(*saves)
    finally:
        await cancel_left_running(*saves)

    stored = dict(zip(entries, await _stored(entries)))
    assert stored[last].builder_chat_session_id == "first"
    assert stored[earlier].builder_chat_session_id is None
    assert len({each.human_in_the_loop_safe_mode for each in stored.values()}) == 1


@pytest.mark.parametrize("version", [None, 2], ids=["alone", "with a new version"])
async def test_noting_the_builders_chat_keeps_a_setting_saved_meanwhile(
    scene: Scene, no_embedding: None, version: int | None
) -> None:
    """Asking first, switched on while the chat is being noted, stays on."""
    entry = await _add(scene, "ben")
    await library_db.save_graph_settings(
        entry,
        scene.ben.user_id,
        graph_db.GraphSettings(human_in_the_loop_safe_mode=False),
    )
    switched_on = '{"human_in_the_loop_safe_mode": true}'
    async with lock_held(_SET, entry, switched_on) as saving:
        noting = asyncio.create_task(
            library_db.update_library_agent(
                entry,
                scene.ben.user_id,
                graph_version=version,
                settings=graph_db.GraphSettings(builder_chat_session_id="chat"),
            )
        )
        try:
            await saving.let_go(waiters=1)
            await noting
        finally:
            await cancel_left_running(noting)

    assert await _stored([entry]) == [
        graph_db.GraphSettings(
            human_in_the_loop_safe_mode=True, builder_chat_session_id="chat"
        )
    ]


@pytest.mark.parametrize(
    "change",
    [
        "a new version",
        "deleting its folder",
        "moving it to a folder",
        "deleting the workflow",
        "deleting the team's workflow",
        "giving it to the team",
    ],
)
async def test_a_save_and_another_change_of_the_entries_never_block_each_other(
    accounts: Accounts, scene: Scene, no_embedding: None, change: str
) -> None:
    """Of two entries, the later one is held until both wait. A change that took that
    one first would then want the other, which the save holds."""
    ben, place = scene.ben.user_id, (scene.org_id, scene.team_id)
    folder = await library_db.create_folder(ben, "Briefs", None, None, None, *place)
    teams = change == "deleting the team's workflow"
    graph_id, entries = await _two_versions(
        accounts,
        scene,
        teams=teams,
        folder_id=folder.id if change == "deleting its folder" else None,
        # Found by version there, so the later one has to come first by version.
        newer_first=change == "deleting the workflow",
    )
    changes: dict[str, Callable[[], Coroutine[Any, Any, Any]]] = {
        "a new version": lambda: library_db.update_library_agent(
            entries[0], ben, graph_version=2
        ),
        "deleting its folder": lambda: library_db.delete_folder(
            folder.id, ben, True, *place
        ),
        "moving it to a folder": lambda: library_db.bulk_move_agents_to_folder(
            entries, folder.id, ben, *place
        ),
        "deleting the workflow": lambda: graph_db.delete_graph_permanently(
            graph_id, ben, *place
        ),
        "deleting the team's workflow": lambda: (
            graph_db.delete_shared_graph_permanently(graph_id, *place)
        ),
        "giving it to the team": lambda: graph_db.give_graph_to_team(
            graph_id, user_id=ben, organization_id=scene.org_id
        ),
    }
    async with lock_held(_HOLD, entries[1]) as held:
        changing = asyncio.create_task(changes[change]())
        saving: list[asyncio.Task] = []
        try:
            await held.waiting(1)
            saving.append(
                asyncio.create_task(
                    library_db.save_graph_settings(
                        entries[0],
                        ben,
                        graph_db.GraphSettings(human_in_the_loop_safe_mode=False),
                    )
                )
            )
            await held.let_go(waiters=2)
            await changing
            [saved] = await asyncio.gather(*saving, return_exceptions=True)
        finally:
            await cancel_left_running(changing, *saving)

    left = await prisma.libraryagent.find_many(
        where={"agentGraphId": graph_id, "userId": None if teams else ben}
    )
    if change in ("a new version", "deleting its folder", "moving it to a folder"):
        assert saved == graph_db.GraphSettings(human_in_the_loop_safe_mode=False)
        assert await _stored([row.id for row in left]) == [saved] * len(left)
        assert len(left) == (1 if change == "a new version" else 2)
    else:
        # Theirs no more when the save's turn came.
        assert isinstance(saved, NotFoundError), saved
        assert not left


async def test_only_entries_that_are_held_and_still_match_come_back(
    scene: Scene,
) -> None:
    """While they are waited for, one is deleted and another is restored."""
    stays, goes, comes = entries = [
        await _add(scene, "ben"),
        await _add(scene, "ann"),
        await _add(scene, "team"),
    ]
    await prisma.libraryagent.update(where={"id": comes}, data={"isDeleted": True})

    async def held_entries() -> list[str]:
        async with prisma.tx() as tx:
            held = await graph_db.lock_library_entries(
                tx, {"id": {"in": entries}, "isDeleted": False}
            )
            return [entry.id for entry in held]

    async with lock_held(_DELETE_ONLY, entries, goes) as change:
        taking = asyncio.create_task(held_entries())
        try:
            await change.let_go(waiters=1)
            assert await taking == [stays]
        finally:
            await cancel_left_running(taking)


async def test_an_entry_moving_elsewhere_takes_the_one_it_replaces_there_in_order(
    accounts: Accounts, scene: Scene, no_embedding: None
) -> None:
    """A save puts the workflow's new version in Ben's own space, where he has an
    entry for it, while he takes both entries out of their folders."""
    ben, own = scene.ben.user_id, (scene.ben.org_id, scene.ben.team_id)
    graph_id, [there, moving] = await _two_versions(accounts, scene, newer_first=True)
    place = {"organizationId": own[0], "teamId": own[1]}
    newer = {"id": graph_id, "version": 2}
    await prisma.libraryagent.delete_many(where={"id": there})
    await prisma.agentgraph.update_many(where=newer, data=place)
    await prisma.libraryagent.create(
        data={
            "id": there,
            "userId": ben,
            "agentGraphId": graph_id,
            "agentGraphVersion": 2,
            **place,
        }
    )
    for entry_id, at in ((there, own), (moving, (scene.org_id, scene.team_id))):
        folder = await library_db.create_folder(ben, "Briefs", None, None, None, *at)
        await prisma.libraryagent.update_many(
            where={"id": entry_id}, data={"folderId": folder.id}
        )

    async with lock_held(_HOLD, moving) as held:
        changing = asyncio.create_task(
            library_db.update_agent_version_in_library(
                ben,
                graph_id,
                2,
                scene.org_id,
                scene.team_id,
                moving,
                version_tenancy=own,
            )
        )
        beside: list[asyncio.Task] = []
        try:
            await held.waiting(1)
            beside.append(
                asyncio.create_task(
                    library_db.bulk_move_agents_to_folder([there, moving], None, ben)
                )
            )
            await held.let_go(waiters=2)
            await asyncio.gather(changing, *beside)
        finally:
            await cancel_left_running(changing, *beside)

    [left] = await prisma.libraryagent.find_many(where={"agentGraphId": graph_id})
    assert (left.id, left.agentGraphVersion, left.folderId) == (moving, 2, None)
    assert (left.organizationId, left.teamId) == own


async def _two_versions(
    accounts: Accounts,
    scene: Scene,
    *,
    teams: bool = False,
    folder_id: str | None = None,
    newer_first: bool = False,
) -> tuple[str, list[str]]:
    """A workflow of Ben's or the team's own, with an entry for each of two versions,
    in the order they are locked in. The first is the last one written."""
    graph_id = await accounts.own_workflow(scene.ben, scene.org_id, scene.team_id)
    await prisma.libraryagent.delete_many(where={"agentGraphId": graph_id})
    place = {"organizationId": scene.org_id, "teamId": scene.team_id}
    owner = {"userId": scene.ben.user_id}
    await prisma.agentgraph.create(
        data={"id": graph_id, "version": 2, **owner, **place}
    )
    if teams:
        owner = {"ownerType": OwnerType.TEAM}
        await prisma.agentgraph.update_many(
            where={"id": graph_id}, data={"userId": None, **owner}
        )
    entries = [f"a-{uuid.uuid4()}", f"b-{uuid.uuid4()}"]
    versions = (2, 1) if newer_first else (1, 2)
    for entry_id, version in reversed(list(zip(entries, versions))):
        await prisma.libraryagent.create(
            data={
                "id": entry_id,
                "agentGraphId": graph_id,
                "agentGraphVersion": version,
                "folderId": folder_id,
                **owner,
                **place,
            }
        )
    return graph_id, entries


_HOLD = 'SELECT 1 FROM "LibraryAgent" WHERE "id" = $1 FOR UPDATE'
_DELETE_ONLY = (
    'UPDATE "LibraryAgent" SET "isDeleted" = ("id" = $2) WHERE "id" = ANY($1::text[])'
)
_SET = 'UPDATE "LibraryAgent" SET "settings" = $2::jsonb WHERE "id" = $1'


async def test_who_may_only_look_at_the_teams_workflow_saves_nothing(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    """An admin of the organization who isn't in the team."""
    made = await _anns_too(scene)
    ben = {"userId": scene.ben.user_id}
    await prisma.teammember.delete_many(where={"teamId": scene.team_id, **ben})
    await prisma.orgmember.update_many(
        where={"orgId": scene.org_id, **ben}, data={"isAdmin": True}
    )
    refused = await api.patch(
        f"/api/graphs/{made.graph_id}/settings",
        json={"human_in_the_loop_safe_mode": False},
        headers=scene.headers(scene.ben),
    )
    assert refused.status_code == 403, refused.text
    # And where it is saved, whoever asks.
    with pytest.raises(NotFoundError):
        await library_db.save_graph_settings(
            made.teams,
            scene.ben.user_id,
            graph_db.GraphSettings(human_in_the_loop_safe_mode=False),
        )
    assert await _stored([made.teams]) == [graph_db.GraphSettings()]


@pytest.mark.parametrize("asks", [True, False])
async def test_a_run_that_goes_on_after_a_review_asks_as_the_teams_entry_says(
    api: httpx.AsyncClient, scene: Scene, queue: AsyncMock, asks: bool
) -> None:
    """Ben, who runs it, has only that one. It started without asking."""
    made = await _anns_too(scene)
    await prisma.libraryagent.update(
        where={"id": made.teams},
        data={"settings": SafeJson({"human_in_the_loop_safe_mode": False})},
    )
    started = await api.post(
        f"/api/graphs/{made.graph_id}/execute/1",
        json={"inputs": {}, "credentials_inputs": {}},
        headers=scene.headers(scene.ben),
    )
    assert started.status_code == 200, started.text
    run = started.json()["id"]
    await prisma.agentgraphexecution.update(
        where={"id": run}, data={"executionStatus": AgentExecutionStatus.REVIEW}
    )
    await prisma.libraryagent.update(
        where={"id": made.teams},
        data={"settings": SafeJson({"human_in_the_loop_safe_mode": asks})},
    )
    queue.reset_mock()
    place = (scene.org_id, scene.team_id)

    # As the last answer to its reviews does.
    await review_service._resume(
        scene.ben.user_id,
        run,
        made.graph_id,
        1,
        run_scope=place,
        organization_id=scene.org_id,
        team_id=scene.team_id,
    )

    message = queue.await_args.kwargs["message"]
    entry = GraphExecutionEntry.model_validate_json(message)
    assert entry.graph_exec_id == run
    assert entry.execution_context.human_in_the_loop_safe_mode is asks


async def test_a_save_moves_the_entry_of_the_workflows_owner(
    scene: Scene, no_embedding: None
) -> None:
    """As Otto saves a change. The workflow is the team's, and Ann, who saves it, has
    an entry of her own for it too."""
    made = await _anns_too(scene)

    saved, entry = await library_db.update_graph_in_library(
        _clock(made.graph_id), scene.ann.user_id, scene.org_id, scene.team_id
    )

    assert (saved.version, entry.id, entry.graph_version) == (2, made.teams, 2)
    own = await prisma.libraryagent.find_unique_or_raise(where={"id": made.anns})
    assert own.agentGraphVersion == 1


async def test_a_save_moves_the_persons_own_entry_of_their_own_workflow(
    accounts: Accounts, scene: Scene, no_embedding: None
) -> None:
    """From before a team owned new work, with another member's entry for it."""
    graph_id = await accounts.own_workflow(scene.ann, scene.org_id, scene.team_id)
    own = await prisma.libraryagent.find_first_or_raise(
        where={"agentGraphId": graph_id}
    )
    bens = await prisma.libraryagent.create(
        data={
            "userId": scene.ben.user_id,
            "agentGraphId": graph_id,
            "agentGraphVersion": 1,
            "organizationId": scene.org_id,
            "teamId": scene.team_id,
        }
    )

    _, entry = await library_db.update_graph_in_library(
        _clock(graph_id), scene.ann.user_id, scene.org_id, scene.team_id
    )

    assert (entry.id, entry.graph_version) == (own.id, 2)
    left = await prisma.libraryagent.find_unique_or_raise(where={"id": bens.id})
    assert left.agentGraphVersion == 1


async def test_a_create_sent_again_adds_the_entry_of_the_workflows_owner(
    scene: Scene, mocker: MockerFixture
) -> None:
    """The first send stopped before it added the team's, and Ann has kept one of her
    own since."""
    mocker.patch.object(library_db, "add_generated_agent_image", AsyncMock())
    mocker.patch.object(library_db, "schedule_library_agent_embedding")
    key = str(uuid.uuid4())

    async def create() -> str:
        _, entry = await library_db.create_graph_in_library(
            _clock(),
            scene.ann.user_id,
            organization_id=scene.org_id,
            team_id=scene.team_id,
            new_graph_id=key,
        )
        return entry.id

    first = await create()
    await prisma.libraryagent.delete(where={"id": first})
    anns = await prisma.libraryagent.create(
        data={
            "userId": scene.ann.user_id,
            "agentGraphId": key,
            "agentGraphVersion": 1,
            "organizationId": scene.org_id,
            "teamId": scene.team_id,
        }
    )

    again = await create()

    assert again != anns.id
    entry = await prisma.libraryagent.find_unique_or_raise(where={"id": again})
    assert (entry.userId, entry.ownerType) == (None, OwnerType.TEAM)


async def test_the_builders_chat_is_noted_in_the_persons_own_entry_only(
    scene: Scene,
) -> None:
    made = await _anns_too(scene)
    place = (scene.org_id, scene.team_id)
    chats = {
        person.user_id: await get_or_create_builder_session(
            person.user_id, made.graph_id, *place
        )
        for person in (scene.ann, scene.ben)
    }

    noted = {
        row.id: graph_db.GraphSettings.model_validate(
            row.settings
        ).builder_chat_session_id
        for row in await prisma.libraryagent.find_many(
            where={"agentGraphId": made.graph_id}
        )
    }
    assert noted == {made.anns: chats[scene.ann.user_id].session_id, made.teams: None}
    for person in (scene.ann, scene.ben):
        found = await get_or_create_builder_session(
            person.user_id, made.graph_id, *place
        )
        assert found.session_id == chats[person.user_id].session_id


async def test_otto_takes_the_teams_entry_and_adds_none_beside_it(scene: Scene) -> None:
    made = await _anns_too(scene)
    graph = await graph_db.get_graph(
        made.graph_id,
        1,
        user_id=scene.ben.user_id,
        organization_id=scene.org_id,
        team_id=scene.team_id,
    )
    assert graph is not None

    entry = await get_or_create_library_agent(
        graph,
        scene.ben.user_id,
        organization_id=scene.org_id,
        team_id=scene.team_id,
    )

    assert entry.id == made.teams
    assert not await prisma.libraryagent.count(
        where={"agentGraphId": made.graph_id, "userId": scene.ben.user_id}
    )


async def test_a_workflow_a_teammate_added_too_runs_from_the_persons_own_entry(
    scene: Scene, mocker: MockerFixture, queue: AsyncMock
) -> None:
    """Asked for in a chat, by its listing. The first run adds it."""
    mocker.patch.object(run_agent, "_safe_link_to_chat_share", AsyncMock())
    # A new entry gets its picture and its place in the search in the background.
    mocker.patch.object(library_db, "add_generated_agent_image", AsyncMock())
    mocker.patch.object(library_db, "schedule_library_agent_embedding")
    await _add(scene, "ann")
    chat = await create_chat_session(
        scene.ben.user_id,
        dry_run=False,
        organization_id=scene.org_id,
        team_id=scene.team_id,
    )

    async def run() -> dict[str, Any]:
        answered = await tools.execute_tool(
            "run_capability",
            {
                "id": "tool:run_agent",
                "input": {"username_agent_slug": scene.slug, "use_defaults": True},
            },
            scene.ben.user_id,
            chat,
            "call",
            disabled_groups=(),
            disabled_tools=(),
        )
        return loads(str(answered.output))

    for _ in range(2):
        answer = await run()
        assert answer["type"] == "execution_started", answer
    assert (
        await prisma.libraryagent.count(
            where={"agentGraphId": scene.graph_id, "userId": scene.ben.user_id}
        )
        == 1
    )


async def test_a_run_is_named_and_linked_by_the_nearest_entry(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    """Ann keeps a newer version, under a name of her own."""
    await _add(scene, "ann", version=2)
    teams = await _add(scene, "team")
    place = (scene.org_id, scene.team_id)

    async def named() -> tuple[str, str | None, list[str | None]]:
        person = scene.ben.user_id
        refs = await library_db.get_library_agent_refs_by_graph_ids(
            person, [scene.graph_id], *place
        )
        linked = await library_db.get_library_agent_id_by_graph_id(
            person, scene.graph_id, *place
        )
        opened = await api.get(
            f"/api/library/agents/by-graph/{scene.graph_id}",
            headers=scene.headers(scene.ben),
        )
        return opened.json()["id"], linked, [ref.id for ref in refs]

    assert await named() == (teams, teams, [teams])
    own = await _add(scene, "ben", version=2)
    assert await named() == (own, own, [own])
    # An older version, added later: no version is named, so the newer one.
    await _add(scene, "ben", version=1)
    assert await named() == (own, own, [own])


async def test_an_entry_without_a_name_is_named_by_the_version_it_keeps(
    scene: Scene,
) -> None:
    """An entry saved with no name of its own, as the builder saves one, takes its
    graph version's name, so a rename in a newer version shows. A name of its own
    still wins."""
    await prisma.agentgraph.update_many(
        where={"id": scene.graph_id, "version": 2}, data={"name": "Weekly digest"}
    )
    place = (scene.org_id, scene.team_id)

    async def named() -> list[str]:
        refs = await library_db.get_library_agent_refs_by_graph_ids(
            scene.ann.user_id, [scene.graph_id], *place
        )
        return [ref.name for ref in refs]

    await _add(scene, "ann", version=1)
    assert await named() == ["Weekly brief"]
    newer = await _add(scene, "ann", version=2)
    assert await named() == ["Weekly digest"]
    await prisma.libraryagent.update(where={"id": newer}, data={"name": "Ann's brief"})
    assert await named() == ["Ann's brief"]


async def test_a_teammates_setting_is_neither_shown_nor_changed(
    api: httpx.AsyncClient, accounts: Accounts, scene: Scene
) -> None:
    """Ben can open a workflow of Ann's own by its link, and it isn't in his list.
    What the page says is what counts for him, who has no entry for it."""
    graph_id = await accounts.own_workflow(scene.ann, scene.org_id, scene.team_id)
    await _save(api, scene, scene.ann, graph_id, False, "builder")

    async def shown_to(person: Account) -> dict[str, Any]:
        opened = await api.get(
            f"/api/library/agents/by-graph/{graph_id}", headers=scene.headers(person)
        )
        assert opened.status_code == 200, opened.text
        listed = await api.get("/api/library/agents", headers=scene.headers(person))
        assert listed.status_code == 200, listed.text
        entries = [e for e in listed.json()["agents"] if e["graph_id"] == graph_id]
        assert [(e["id"], e["settings"]) for e in entries] == (
            [(opened.json()["id"], opened.json()["settings"])]
            if person == scene.ann
            else []
        )
        return opened.json()

    anns, bens = await shown_to(scene.ann), await shown_to(scene.ben)
    # The same entry, which he can copy.
    assert bens["id"] == anns["id"]
    assert anns["settings"]["human_in_the_loop_safe_mode"] is False
    assert bens["settings"] == graph_db.GraphSettings().model_dump()
    refused = await api.patch(
        f"/api/graphs/{graph_id}/settings",
        json={"human_in_the_loop_safe_mode": True},
        headers=scene.headers(scene.ben),
    )
    assert refused.status_code == 404, refused.text
    assert (await shown_to(scene.ann))["settings"] == anns["settings"]


async def test_in_the_personal_space_each_version_has_its_entry(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    ben = scene.ben
    entries = {
        version: await _entry(scene, ben, ben.org_id, ben.team_id, version)
        for version in (1, 2)
    }
    # Nothing in the team counts here.
    await _add(scene, "ben")

    for version, entry in entries.items():
        found = await api.get(
            f"/api/library/agents/by-graph/{scene.graph_id}",
            params={"version": version},
            headers=ben.headers(),
        )
        assert found.json()["id"] == entry, found.text


async def _shows_it_doesnt_ask(
    api: httpx.AsyncClient, scene: Scene, entry_id: str, own: str
) -> None:
    page = await api.get(
        f"/api/library/agents/{entry_id}", headers=scene.headers(scene.ann)
    )
    assert page.status_code == 200, page.text
    assert page.json()["settings"]["human_in_the_loop_safe_mode"] is False
    if entry_id == own:
        [card] = await get_library_agents_by_ids([entry_id], scene.ann.user_id)
        assert card.settings.human_in_the_loop_safe_mode is False


async def _stored(entries: list[str]) -> list[graph_db.GraphSettings]:
    rows = await prisma.libraryagent.find_many(where={"id": {"in": entries}})
    settings = {row.id: row.settings for row in rows}
    return [graph_db.GraphSettings.model_validate(settings[each]) for each in entries]


async def _add(scene: Scene, whose: Whose, version: int = 1) -> str:
    person = {"ann": scene.ann, "ben": scene.ben, "team": None}[whose]
    return await _entry(scene, person, scene.org_id, scene.team_id, version)


async def _save(
    api: httpx.AsyncClient,
    scene: Scene,
    person: Account,
    graph_id: str,
    asks: bool,
    way: str,
) -> None:
    """Save whether the workflow asks first."""
    if way == "builder":
        answer = await api.patch(
            f"/api/graphs/{graph_id}/settings",
            json={"human_in_the_loop_safe_mode": asks},
            headers=scene.headers(person),
        )
        assert answer.status_code == 200, answer.text
        assert answer.json()["human_in_the_loop_safe_mode"] is asks
        return
    key = TenantContext(
        user_id=person.user_id,
        scopes=[],
        type="api_key",
        organization_id=scene.org_id,
        team_id=scene.team_id,
        team_id_restriction=scene.team_id,
    )
    # Sending nothing changes nothing, and answers with what is saved.
    for sent in (asks, None):
        settings = v2_graphs.GraphSettings(human_in_the_loop_safe_mode=sent)
        saved = await v2_graphs.update_graph_settings(graph_id, settings, key)
        assert saved.human_in_the_loop_safe_mode is asks


def _clock(graph_id: str | None = None) -> graph_db.Graph:
    """A workflow that says the time."""
    step = graph_db.Node(
        block_id=GetCurrentTimeBlock().id, input_default={"trigger": "now"}
    )
    named = {"id": graph_id} if graph_id else {}
    return graph_db.Graph(name="Clock", description="", nodes=[step], **named)


class TeamsWorkflow(BaseModel):
    """A workflow the team owns, with its entry, and one of Ann's own beside it, as
    a member may have who kept it before it was given to the team."""

    graph_id: str
    teams: str
    anns: str


async def _anns_too(scene: Scene) -> TeamsWorkflow:
    graph = await graph_db.create_graph(
        graph_db.make_graph_model(_clock(), scene.ben.user_id),
        scene.ben.user_id,
        organization_id=scene.org_id,
        team_id=scene.team_id,
    )
    [teams, anns] = [
        await prisma.libraryagent.create(
            data={
                **owner,
                "agentGraphId": graph.id,
                "agentGraphVersion": 1,
                "organizationId": scene.org_id,
                "teamId": scene.team_id,
            }
        )
        for owner in ({"ownerType": OwnerType.TEAM}, {"userId": scene.ann.user_id})
    ]
    return TeamsWorkflow(graph_id=graph.id, teams=teams.id, anns=anns.id)


async def _entry(
    scene: Scene, person: Account | None, org_id: str, team_id: str, version: int
) -> str:
    owner = {"userId": person.user_id} if person else {"ownerType": OwnerType.TEAM}
    entry = await prisma.libraryagent.create(
        data={
            **owner,
            "agentGraphId": scene.graph_id,
            "agentGraphVersion": version,
            "organizationId": org_id,
            "teamId": team_id,
        }
    )
    return entry.id


async def _published(publisher: Account) -> tuple[str, str]:
    """A workflow with two versions in the marketplace: its id, and its address
    there."""
    graph_id = str(uuid.uuid4())
    for version in (1, 2):
        await graph_db.create_graph(
            graph_db.make_graph_model(
                graph_db.Graph(
                    id=graph_id,
                    version=version,
                    name="Weekly brief",
                    description="",
                    nodes=[
                        graph_db.Node(
                            block_id=AgentInputBlock().id,
                            input_default={"name": "brief", "value": "This week"},
                        )
                    ],
                ),
                publisher.user_id,
            ),
            publisher.user_id,
            organization_id=publisher.org_id,
            team_id=publisher.team_id,
        )
    listing = await prisma.storelisting.create(
        data={
            "slug": f"brief-{uuid.uuid4().hex[:8]}",
            "agentGraphId": graph_id,
            "owningUserId": publisher.user_id,
            "owningOrgId": publisher.org_id,
            "hasApprovedVersion": True,
        }
    )
    for version in (2, 1):
        listed = await prisma.storelistingversion.create(
            data={
                "storeListingId": listing.id,
                "version": version,
                "agentGraphId": graph_id,
                "agentGraphVersion": version,
                "name": "Weekly brief",
                "subHeading": "",
                "description": "",
                "imageUrls": [],
                "categories": [],
                "submissionStatus": SubmissionStatus.APPROVED,
                "organizationId": publisher.org_id,
                "teamId": publisher.team_id,
            }
        )
    await prisma.storelisting.update(
        where={"id": listing.id}, data={"activeVersionId": listed.id}
    )
    profile = await prisma.profile.find_first_or_raise(
        where={"userId": publisher.user_id}
    )
    return graph_id, f"{profile.username}/{listing.slug}"
