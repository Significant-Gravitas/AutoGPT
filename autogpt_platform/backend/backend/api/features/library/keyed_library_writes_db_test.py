"""The library writes Otto's tools make, each sent twice, against Postgres,
through the database manager's own app and the retrying client Otto's
executor uses (`backend.data.keyed_writes`): a folder, a preset, a
webhook-triggered preset, a new workflow, a new version of one, a copy of
somebody else's, and the deletes of a folder and a preset.

The client sends a call again when its answer is lost, with the same key. A
create finds what its first send made and answers with it, and two sends of
one key at once make one row: both miss it, held at their insert until both
have reached it, and the second is refused on the key and answers with the
first's row. A resent delete finds the row already deleted, by its first
send, and answers as that send did; a first send that finds nothing is still
refused."""

import asyncio
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
import pytest_asyncio

from backend.api.features.library import _schedule_info
from backend.api.features.library import db as library_db
from backend.api.features.library import triggers
from backend.api.features.library.model import LibraryAgentPresetCreatable
from backend.api.request_path.conftest import Account, Accounts
from backend.data import graph as graph_db
from backend.data import integrations
from backend.data.acting_for import acting_for
from backend.data.checked_writes_test_support import (
    LosesTheFirstAnswer,
    advisory_lock_held,
    calls,
    database_manager,
    row_held,
)
from backend.data.db import prisma
from backend.data.db_manager import DatabaseManager
from backend.data.integrations import Webhook
from backend.integrations.providers import ProviderName
from backend.util.exceptions import NotAuthorizedError, NotFoundError

pytestmark = pytest.mark.asyncio(loop_scope="session")


class _Library(Accounts):
    """Accounts, and their presets and webhooks, which go before the
    workflows and people they refer to when the test ends."""

    async def clean_up(self) -> None:
        mine = {"userId": {"in": self._user_ids}}
        await prisma.agentpreset.delete_many(where=mine)
        await prisma.integrationwebhook.delete_many(where=mine)
        await super().clean_up()


@pytest_asyncio.fixture(loop_scope="session")
async def accounts() -> AsyncIterator[Accounts]:
    connected_here = not prisma.is_connected()
    if connected_here:
        await prisma.connect()
    made = _Library()
    try:
        yield made
    finally:
        try:
            await made.clean_up()
        finally:
            if connected_here:
                await prisma.disconnect()


@pytest.fixture(autouse=True)
def _no_scheduler(monkeypatch: pytest.MonkeyPatch) -> None:
    """A library entry's read asks the scheduler for schedules; there are
    none."""
    scheduler = SimpleNamespace(
        get_graph_execution_schedules=AsyncMock(return_value=[])
    )
    monkeypatch.setattr(_schedule_info, "get_scheduler_client", lambda: scheduler)


def _losing(method: str) -> LosesTheFirstAnswer:
    return LosesTheFirstAnswer(DatabaseManager().build_fastapi_app(), method)


# ---------- a folder ----------


async def _folder(
    client: Any, me: Account, key: str, *, team_named: bool = True
) -> Any:
    return await client.create_folder(
        user_id=me.user_id,
        name="Plans",
        organization_id=me.org_id,
        team_id=me.team_id if team_named else None,
        folder_id=key,
    )


async def _folders(me: Account) -> list[tuple[str, bool]]:
    rows = await prisma.libraryfolder.find_many(where={"userId": me.user_id})
    return [(row.id, row.isDeleted) for row in rows]


@pytest.mark.parametrize("team_named", [True, False], ids=["its-team", "no-team"])
async def test_a_folder_whose_answer_is_lost_is_made_once(
    accounts: Accounts, monkeypatch: pytest.MonkeyPatch, team_named: bool
):
    """The resend finds the folder its first send made, rather than reading
    its name as already taken; also when the personal organization is named
    without a team, which the database stores as its default team."""
    me = await accounts.personal()
    key = str(uuid.uuid4())
    transport = _losing("create_folder")

    async with database_manager(monkeypatch, transport) as (client, _):
        made = await _folder(client, me, key, team_named=team_named)

    assert {
        "lost": transport.lost,
        "answers": transport.statuses,
        "answered": made.id,
        "folders": await _folders(me),
    } == {
        "lost": ["create_folder"],
        "answers": [200, 200],
        "answered": key,
        "folders": [(key, False)],
    }


async def test_two_sends_of_one_folder_at_once_make_it_once(
    accounts: Accounts, monkeypatch: pytest.MonkeyPatch
):
    me = await accounts.personal()
    key = str(uuid.uuid4())

    async with database_manager(monkeypatch) as (client, _):
        async with row_held("User", me.user_id) as held:
            sends = asyncio.gather(_folder(client, me, key), _folder(client, me, key))
            try:
                await held.let_go(2)
            finally:
                answers = await sends

    assert {
        "answered": [folder.id for folder in answers],
        "folders": await _folders(me),
    } == {"answered": [key, key], "folders": [(key, False)]}


async def _delete_folder(client: Any, me: Account, folder_id: str) -> None:
    await client.delete_folder(
        folder_id=folder_id,
        user_id=me.user_id,
        organization_id=me.org_id,
        team_id_restriction=me.team_id,
    )


async def test_a_folder_delete_whose_answer_is_lost_answers_deleted(
    accounts: Accounts, monkeypatch: pytest.MonkeyPatch
):
    """The resend finds the folder deleted by its first send and answers as
    it did, rather than "not found"; a first send that finds it gone is
    refused."""
    me = await accounts.personal()
    folder = await library_db.create_folder(
        me.user_id, "Plans", organization_id=me.org_id, team_id=me.team_id
    )
    transport = _losing("delete_folder")

    async with database_manager(monkeypatch, transport) as (client, _):
        await _delete_folder(client, me, folder.id)
    async with database_manager(monkeypatch) as (client, _):
        with pytest.raises(NotFoundError):
            await _delete_folder(client, me, folder.id)

    assert {
        "lost": transport.lost,
        "answers": transport.statuses,
        "folders": await _folders(me),
    } == {
        "lost": ["delete_folder"],
        "answers": [200, 200],
        "folders": [(folder.id, True)],
    }


# ---------- a preset ----------


def _preset(graph_id: str) -> LibraryAgentPresetCreatable:
    return LibraryAgentPresetCreatable(
        graph_id=graph_id,
        graph_version=1,
        name="Weekly",
        description="",
        inputs={},
        credentials={},
        is_active=True,
    )


async def _create_preset(client: Any, me: Account, graph_id: str, key: str) -> Any:
    return await client.create_preset(
        user_id=me.user_id,
        preset=_preset(graph_id),
        organization_id=me.org_id,
        team_id=me.team_id,
        preset_id=key,
    )


async def _presets(me: Account) -> list[tuple[str, bool]]:
    rows = await prisma.agentpreset.find_many(where={"userId": me.user_id})
    return [(row.id, row.isDeleted) for row in rows]


async def test_a_preset_whose_answer_is_lost_is_made_once(
    accounts: Accounts, monkeypatch: pytest.MonkeyPatch
):
    """The resend finds the preset its first send made, before the count of
    presets it now adds to."""
    me = await accounts.personal()
    workflow = await accounts.workflow(me)
    key = str(uuid.uuid4())
    transport = _losing("create_preset")

    async with database_manager(monkeypatch, transport) as (client, _):
        made = await _create_preset(client, me, workflow.graph_id, key)

    assert {
        "lost": transport.lost,
        "answers": transport.statuses,
        "answered": made.id,
        "presets": await _presets(me),
    } == {
        "lost": ["create_preset"],
        "answers": [200, 200],
        "answered": key,
        "presets": [(key, False)],
    }


async def test_two_sends_of_one_preset_at_once_make_it_once(
    accounts: Accounts, monkeypatch: pytest.MonkeyPatch
):
    """Both look the preset up before either has made it, and wait for the
    lock that orders a user's preset creates, held here."""
    me = await accounts.personal()
    workflow = await accounts.workflow(me)
    key = str(uuid.uuid4())

    async with database_manager(monkeypatch) as (client, _):
        async with advisory_lock_held(f"preset-creation:{me.user_id}") as held:
            sends = asyncio.gather(
                _create_preset(client, me, workflow.graph_id, key),
                _create_preset(client, me, workflow.graph_id, key),
            )
            try:
                await held.let_go(2)
            finally:
                answers = await sends

    assert {
        "answered": [preset.id for preset in answers],
        "presets": await _presets(me),
    } == {"answered": [key, key], "presets": [(key, False)]}


async def test_a_preset_sent_again_without_access_is_refused(
    accounts: Accounts, monkeypatch: pytest.MonkeyPatch
):
    """The resend is checked as its first send was, inside the barrier that
    checks the user's access, before its preset is looked up: once that
    access is gone, it is refused, not answered with the preset."""
    me = await accounts.personal()
    workflow = await accounts.workflow(me)
    key = str(uuid.uuid4())

    def send() -> Any:
        return library_db.create_preset(
            me.user_id,
            _preset(workflow.graph_id),
            organization_id=me.org_id,
            team_id=me.team_id,
            preset_id=key,
        )

    first = await send()

    @asynccontextmanager
    async def access_gone(*_args: Any) -> AsyncIterator[bool]:
        yield False

    monkeypatch.setattr(library_db, "live_resource_access_barrier", access_gone)
    with pytest.raises(NotAuthorizedError):
        await send()

    assert first.id == key


async def _delete_preset(client: Any, me: Account, preset_id: str) -> None:
    await client.delete_preset_with_webhook_cleanup(
        user_id=me.user_id,
        preset_id=preset_id,
        organization_id=me.org_id,
        team_id=me.team_id,
    )


async def test_a_preset_delete_whose_answer_is_lost_answers_deleted(
    accounts: Accounts, monkeypatch: pytest.MonkeyPatch
):
    me = await accounts.personal()
    workflow = await accounts.workflow(me)
    preset = await library_db.create_preset(
        me.user_id,
        _preset(workflow.graph_id),
        organization_id=me.org_id,
        team_id=me.team_id,
    )
    transport = _losing("delete_preset_with_webhook_cleanup")

    async with database_manager(monkeypatch, transport) as (client, _):
        await _delete_preset(client, me, preset.id)
    async with database_manager(monkeypatch) as (client, _):
        with pytest.raises(NotFoundError):
            await _delete_preset(client, me, preset.id)

    assert {
        "lost": transport.lost,
        "answers": transport.statuses,
        "presets": await _presets(me),
    } == {
        "lost": ["delete_preset_with_webhook_cleanup"],
        "answers": [200, 200],
        "presets": [(preset.id, True)],
    }


# ---------- a new workflow, and a new version of one ----------


async def _new_workflow(client: Any, me: Account, key: str) -> Any:
    return await client.create_graph_in_library(
        graph_db.Graph(name="New", description=""),
        me.user_id,
        organization_id=me.org_id,
        team_id=me.team_id,
        new_graph_id=key,
    )


async def _versions(graph_id: str) -> list[tuple[int, str | None]]:
    rows = await prisma.agentgraph.find_many(
        where={"id": graph_id}, order={"version": "asc"}
    )
    return [(row.version, row.saveKey) for row in rows]


async def _entries(me: Account, graph_id: str) -> list[int]:
    rows = await prisma.libraryagent.find_many(
        where={"userId": me.user_id, "agentGraphId": graph_id}
    )
    return [row.agentGraphVersion for row in rows]


async def test_a_new_workflow_whose_answer_is_lost_is_saved_once(
    accounts: Accounts, monkeypatch: pytest.MonkeyPatch
):
    """The resend finds version 1 of the workflow under the id its caller
    minted, and answers with it and its library entry."""
    me = await accounts.personal()
    key = str(uuid.uuid4())
    transport = _losing("create_graph_in_library")

    async with database_manager(monkeypatch, transport) as (client, _):
        saved, entry = await _new_workflow(client, me, key)

    assert {
        "lost": transport.lost,
        "answers": transport.statuses,
        "answered": (saved.id, entry.graph_id),
        "versions": await _versions(key),
        "entries": await _entries(me, key),
    } == {
        "lost": ["create_graph_in_library"],
        "answers": [200, 200],
        "answered": (key, key),
        "versions": [(1, key)],
        "entries": [1],
    }


async def test_two_sends_of_one_new_workflow_at_once_save_it_once(
    accounts: Accounts, monkeypatch: pytest.MonkeyPatch
):
    """Both wait at the workflow's insert, behind its owner's row held
    here: the second is refused on its id and finds the first's."""
    me = await accounts.personal()
    key = str(uuid.uuid4())

    async with database_manager(monkeypatch) as (client, _):
        async with row_held("User", me.user_id) as held:
            sends = asyncio.gather(
                _new_workflow(client, me, key), _new_workflow(client, me, key)
            )
            try:
                await held.let_go(2)
            finally:
                answers = await sends

    assert {
        "answered": [saved.id for saved, _ in answers],
        "versions": await _versions(key),
        "entries": await _entries(me, key),
    } == {"answered": [key, key], "versions": [(1, key)], "entries": [1]}


async def test_a_send_that_missed_the_new_workflow_before_it_was_saved_saves_it_once(
    accounts: Accounts, monkeypatch: pytest.MonkeyPatch
):
    """The second send looks the workflow up before the first has saved it,
    and saves only once the first has: it numbers its own version 2 of the
    id, which the save key on version 1 refuses, and it answers with the
    first's workflow."""
    me = await accounts.personal()
    key = str(uuid.uuid4())
    real_lookup = library_db._workflow_made
    looked, first_saved = asyncio.Event(), asyncio.Event()

    async def lookup(*args: Any) -> Any:
        found = await real_lookup(*args)
        if not looked.is_set():
            looked.set()
            await first_saved.wait()
        return found

    monkeypatch.setattr(library_db, "_workflow_made", lookup)

    def send() -> Any:
        return library_db.create_graph_in_library(
            graph_db.Graph(name="New", description=""),
            me.user_id,
            organization_id=me.org_id,
            team_id=me.team_id,
            new_graph_id=key,
        )

    second = asyncio.create_task(send())
    try:
        async with asyncio.timeout(30):
            await looked.wait()
        first, _ = await send()
    finally:
        first_saved.set()
        second_saved, _ = await second

    assert {
        "answered": [first.id, second_saved.id],
        "versions": await _versions(key),
        "entries": await _entries(me, key),
    } == {"answered": [key, key], "versions": [(1, key)], "entries": [1]}


async def test_a_new_workflow_resent_after_a_later_save_keeps_its_one_entry(
    accounts: Accounts, monkeypatch: pytest.MonkeyPatch
):
    """The workflow is made, then saved again, which moves its library entry
    to version 2, and then the create's resend arrives: it finds version 1
    and answers with it and the entry as it stands, rather than adding a
    second entry, at version 1."""
    me = await accounts.personal()
    monkeypatch.setattr(library_db, "on_graph_deactivate", AsyncMock())
    key = str(uuid.uuid4())

    async with database_manager(monkeypatch) as (client, _):
        await _new_workflow(client, me, key)
        await _save(client, me, key, str(uuid.uuid4()))
        resent, entry = await _new_workflow(client, me, key)

    assert {
        "answered": (resent.version, entry.graph_version),
        "entries": await _entries(me, key),
    } == {"answered": (1, 2), "entries": [2]}


async def _save(client: Any, me: Account, graph_id: str, key: str) -> Any:
    return await client.update_graph_in_library(
        graph_db.Graph(id=graph_id, name="Saved", description=f"Edited {key}"),
        me.user_id,
        organization_id=me.org_id,
        team_id=me.team_id,
        save_key=key,
    )


async def test_a_save_whose_answer_is_lost_adds_one_version(
    accounts: Accounts, monkeypatch: pytest.MonkeyPatch
):
    """The resend finds the version its first send saved under its key and
    answers with it, the library entry on it, replacing nothing: the first
    send replaced version 1. A later save, another key, adds the next
    version."""
    me = await accounts.personal()
    workflow, _ = await library_db.create_graph_in_library(
        graph_db.Graph(name="Saved", description=""),
        me.user_id,
        organization_id=me.org_id,
        team_id=me.team_id,
    )
    deactivate = AsyncMock()
    monkeypatch.setattr(library_db, "on_graph_deactivate", deactivate)
    first, later = str(uuid.uuid4()), str(uuid.uuid4())
    transport = _losing("update_graph_in_library")

    async with database_manager(monkeypatch, transport) as (client, _):
        saved, entry = await _save(client, me, workflow.id, first)
        next_saved, _ = await _save(client, me, workflow.id, later)

    assert {
        "lost": transport.lost,
        "answers": transport.statuses,
        "answered": [(saved.version, entry.graph_version), next_saved.version],
        "versions": await _versions(workflow.id),
        "entries": await _entries(me, workflow.id),
        "replaced": [call.args[0].version for call in deactivate.await_args_list],
    } == {
        "lost": ["update_graph_in_library"],
        "answers": [200, 200, 200],
        "answered": [(2, 2), 3],
        "versions": [(1, None), (2, first), (3, later)],
        "entries": [3],
        "replaced": [1, 2],
    }


async def _active(graph_id: str) -> list[int]:
    rows = await prisma.agentgraph.find_many(
        where={"id": graph_id, "isActive": True}, order={"version": "asc"}
    )
    return [row.version for row in rows]


async def test_a_save_resent_after_a_later_save_leaves_the_later_one_standing(
    accounts: Accounts, monkeypatch: pytest.MonkeyPatch
):
    """Save A lands, then save B, then A's resend: it finds A's version and
    answers with it, and leaves B's version where B put it, the entry on it
    and active, rather than pointing them back at A's."""
    me = await accounts.personal()
    workflow, _ = await library_db.create_graph_in_library(
        graph_db.Graph(name="Saved", description=""),
        me.user_id,
        organization_id=me.org_id,
        team_id=me.team_id,
    )
    monkeypatch.setattr(library_db, "on_graph_deactivate", AsyncMock())
    save_a, save_b = str(uuid.uuid4()), str(uuid.uuid4())

    async with database_manager(monkeypatch) as (client, _):
        first, _ = await _save(client, me, workflow.id, save_a)
        later, _ = await _save(client, me, workflow.id, save_b)
        resent, entry = await _save(client, me, workflow.id, save_a)

    assert {
        "answered": [first.version, later.version, resent.version],
        "entry answered": entry.graph_version,
        "versions": await _versions(workflow.id),
        "entries": await _entries(me, workflow.id),
        "active": await _active(workflow.id),
    } == {
        "answered": [2, 3, 2],
        "entry answered": 3,
        "versions": [(1, None), (2, save_a), (3, save_b)],
        "entries": [3],
        "active": [3],
    }


async def test_a_save_resent_after_a_rollback_leaves_the_rollback_standing(
    accounts: Accounts, monkeypatch: pytest.MonkeyPatch
):
    """Save A lands, then the person makes version 1 active again, as the
    workflow's version picker does, and then A's resend arrives: it finds
    A's version, which the rollback turned off, and answers with it, leaving
    version 1 active and the entry on it, rather than pointing the entry
    back at A's version."""
    me = await accounts.personal()
    workflow, _ = await library_db.create_graph_in_library(
        graph_db.Graph(name="Saved", description=""),
        me.user_id,
        organization_id=me.org_id,
        team_id=me.team_id,
    )
    monkeypatch.setattr(library_db, "on_graph_deactivate", AsyncMock())
    key = str(uuid.uuid4())

    async with database_manager(monkeypatch) as (client, _):
        first, _ = await _save(client, me, workflow.id, key)
        # What `PUT /graphs/{id}/versions/active` writes.
        await graph_db.set_graph_active_version(
            graph_id=workflow.id,
            version=1,
            user_id=me.user_id,
            organization_id=me.org_id,
            team_id=me.team_id,
        )
        await library_db.update_agent_version_in_library(
            me.user_id,
            workflow.id,
            1,
            organization_id=me.org_id,
            team_id=me.team_id,
        )
        resent, entry = await _save(client, me, workflow.id, key)

    assert {
        "answered": [first.version, resent.version],
        "entry answered": entry.graph_version,
        "versions": await _versions(workflow.id),
        "entries": await _entries(me, workflow.id),
        "active": await _active(workflow.id),
    } == {
        "answered": [2, 2],
        "entry answered": 1,
        "versions": [(1, None), (2, key)],
        "entries": [1],
        "active": [1],
    }


async def test_a_save_resent_after_its_first_send_stopped_short_finishes_it(
    accounts: Accounts, monkeypatch: pytest.MonkeyPatch
):
    """The first send saved its version, active, and stopped before it
    activated it, so both it and version 1 are active. The resend finds its
    version and finishes the save as that send would have: version 1 is
    deactivated, its webhooks given up (`on_graph_deactivate`), and the
    entry points at the saved version."""
    me = await accounts.personal()
    workflow, _ = await library_db.create_graph_in_library(
        graph_db.Graph(name="Saved", description=""),
        me.user_id,
        organization_id=me.org_id,
        team_id=me.team_id,
    )
    deactivate = AsyncMock()
    monkeypatch.setattr(library_db, "on_graph_deactivate", deactivate)
    key = str(uuid.uuid4())
    stopped_short = graph_db.make_graph_model(
        graph_db.Graph(id=workflow.id, name="Saved", description="Edited"),
        me.user_id,
    )
    stopped_short.reassign_ids(user_id=me.user_id, reassign_graph_id=False)
    library_db._numbered(stopped_short, 2)
    await graph_db.create_graph(
        stopped_short,
        me.user_id,
        organization_id=me.org_id,
        team_id=me.team_id,
        save_key=key,
    )
    assert await _active(workflow.id) == [1, 2]

    async with database_manager(monkeypatch) as (client, _):
        resent, entry = await _save(client, me, workflow.id, key)

    assert {
        "answered": (resent.version, entry.graph_version),
        "versions": await _versions(workflow.id),
        "active": await _active(workflow.id),
        "replaced": [call.args[0].version for call in deactivate.await_args_list],
    } == {
        "answered": (2, 2),
        "versions": [(1, None), (2, key)],
        "active": [2],
        "replaced": [1],
    }


async def test_two_sends_of_one_save_at_once_add_one_version(
    accounts: Accounts, monkeypatch: pytest.MonkeyPatch
):
    """Both number the version 2 and wait at its insert, behind the owner's
    row held here: the second is refused, finds the version under its key,
    and points the library entry at it as the first did."""
    me = await accounts.personal()
    workflow, _ = await library_db.create_graph_in_library(
        graph_db.Graph(name="Saved", description=""),
        me.user_id,
        organization_id=me.org_id,
        team_id=me.team_id,
    )
    key = str(uuid.uuid4())

    async with database_manager(monkeypatch) as (client, _):
        async with row_held("User", me.user_id) as held:
            sends = asyncio.gather(
                _save(client, me, workflow.id, key), _save(client, me, workflow.id, key)
            )
            try:
                await held.let_go(2)
            finally:
                answers = await sends

    assert {
        "answered": [saved.version for saved, _ in answers],
        "versions": await _versions(workflow.id),
        "entries": await _entries(me, workflow.id),
    } == {"answered": [2, 2], "versions": [(1, None), (2, key)], "entries": [2]}


async def test_a_copy_whose_answer_is_lost_is_saved_once(
    accounts: Accounts, monkeypatch: pytest.MonkeyPatch
):
    """A save of somebody else's workflow saves a copy, a new workflow,
    under the save's key: the resend finds that copy."""
    me, publisher = await accounts.personal(), await accounts.personal()
    theirs = await accounts.workflow(publisher)
    key = str(uuid.uuid4())
    transport = _losing("update_graph_in_library")

    async with database_manager(monkeypatch, transport) as (client, _):
        copy, _ = await _save(client, me, theirs.graph_id, key)

    copies = await prisma.agentgraph.find_many(where={"forkedFromId": theirs.graph_id})
    assert {
        "lost": transport.lost,
        "answered": copy.id,
        "copies": [(row.id, row.version) for row in copies],
    } == {
        "lost": ["update_graph_in_library"],
        "answered": key,
        "copies": [(key, 1)],
    }


# ---------- a webhook-triggered preset ----------


class _Provider:
    """The provider's side of a trigger's setup, stood in for: each
    registration makes the user a webhook row, and each prune is recorded.
    The workflow it triggers is real; its trigger node is stood in for."""

    def __init__(
        self, monkeypatch: pytest.MonkeyPatch, me: Account, graph_id: str
    ) -> None:
        self.me = me
        self.registered: list[str] = []
        self.pruned: list[str] = []
        node = MagicMock(id="trigger-node")
        node.block.webhook_config = SimpleNamespace(provider=ProviderName.GITHUB)
        graph = MagicMock(
            id=graph_id,
            version=1,
            user_id=me.user_id,
            organization_id=me.org_id,
            team_id=me.team_id,
            webhook_input_node=node,
        )
        monkeypatch.setattr(triggers, "get_graph", AsyncMock(return_value=graph))
        monkeypatch.setattr(
            triggers, "make_node_credentials_input_map", lambda *_args: {}
        )
        monkeypatch.setattr(
            triggers, "validate_and_construct_node_execution_input", AsyncMock()
        )
        monkeypatch.setattr(triggers, "setup_webhook_for_block", self._register)
        monkeypatch.setattr(triggers, "_prune_dangling_webhook", self._prune)

    async def _register(self, **_kwargs: Any) -> tuple[Webhook, None]:
        webhook = await integrations.create_webhook(
            Webhook(
                id=str(uuid.uuid4()),
                user_id=self.me.user_id,
                provider=ProviderName.GITHUB,
                credentials_id="",
                webhook_type="repo",
                resource="owner/repo",
                events=["push"],
                secret="secret",
                provider_webhook_id="",
                organization_id=self.me.org_id,
                team_id=self.me.team_id,
            )
        )
        self.registered.append(webhook.id)
        return webhook, None

    async def _prune(self, _user_id: str, webhook_id: str) -> None:
        self.pruned.append(webhook_id)

    async def set_up(self, client: Any, graph_id: str, key: str) -> Any:
        return await client.setup_triggered_preset(
            user_id=self.me.user_id,
            graph_id=graph_id,
            graph_version=1,
            name="On a push",
            description="",
            trigger_config={},
            agent_credentials={},
            organization_id=self.me.org_id,
            team_id=self.me.team_id,
            preset_id=key,
        )


async def test_a_trigger_whose_answer_is_lost_is_set_up_once(
    accounts: Accounts, monkeypatch: pytest.MonkeyPatch
):
    """The resend finds the preset its first send made, before a second
    webhook is registered with the provider for it. Sent for the user's
    scope, both sends are checked where they write: the resend answers under
    the call's check too."""
    me = await accounts.personal()
    workflow = await accounts.workflow(me)
    provider = _Provider(monkeypatch, me, workflow.graph_id)
    key = str(uuid.uuid4())
    transport = _losing("setup_triggered_preset")
    unchecked = calls("setup_triggered_preset", "unchecked")

    async with database_manager(monkeypatch, transport) as (client, _):
        with acting_for(me.user_id, me.org_id, me.team_id, "create"):
            made = await provider.set_up(client, workflow.graph_id, key)

    assert {
        "lost": transport.lost,
        "answered": (made.id, made.webhook_id),
        "presets": await _presets(me),
        "registered": provider.registered,
        "pruned": provider.pruned,
        "answered unchecked": calls("setup_triggered_preset", "unchecked") - unchecked,
    } == {
        "lost": ["setup_triggered_preset"],
        "answered": (key, provider.registered[0]),
        "presets": [(key, False)],
        "registered": [made.webhook_id],
        "pruned": [],
        "answered unchecked": 0,
    }


async def test_two_sends_of_one_trigger_at_once_keep_one_webhook(
    accounts: Accounts, monkeypatch: pytest.MonkeyPatch
):
    """Both miss the preset and register a webhook, then wait for the lock
    that orders a user's preset creates, held here. The second finds the
    first's preset, and prunes the webhook it registered, attached to
    nothing."""
    me = await accounts.personal()
    workflow = await accounts.workflow(me)
    provider = _Provider(monkeypatch, me, workflow.graph_id)
    key = str(uuid.uuid4())

    async with database_manager(monkeypatch) as (client, _):
        async with advisory_lock_held(f"preset-creation:{me.user_id}") as held:
            sends = asyncio.gather(
                provider.set_up(client, workflow.graph_id, key),
                provider.set_up(client, workflow.graph_id, key),
            )
            try:
                await held.let_go(2)
            finally:
                answers = await sends

    attached = {preset.webhook_id for preset in answers}
    assert {
        "answered": [preset.id for preset in answers],
        "presets": await _presets(me),
        "attached": len(attached),
        "pruned": sorted(provider.pruned),
    } == {
        "answered": [key, key],
        "presets": [(key, False)],
        "attached": 1,
        "pruned": sorted(set(provider.registered) - attached),
    }
